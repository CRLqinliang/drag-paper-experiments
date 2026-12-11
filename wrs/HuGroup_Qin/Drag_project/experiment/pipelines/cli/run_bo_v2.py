"""CLI for the revised D_BS/lex four-case BO studies.

Reuses ``bo_common.BORunner``'s WRS/robot/EBM/cache loading (so this CLI
does not duplicate that initialization code), but delegates the actual
per-trial optimization to ``experiment.protocol_v2.bo_v2``'s v3 pieces
(``sample_weights_v3``/``evaluate_trial_on_calibration_set_v3``/
``bo_objective_fixed_scale``) -- see ``experiment/protocol_v2/README.md``
migration item 1 and the "Stabilized BO Rerun" plan.

Memory-safety design (see README "Update 12" for the investigation this
came from): repeated ``repair_trajectory_v2`` calls with VARYING
``ProposalWeights`` (i.e. real BO trials, each sampling new weights) grow
this process's RSS by roughly 100-300 MB per calibration-task call and
this growth is NOT reclaimed by ``malloc_trim`` -- almost certainly
long-lived native (Panda3D/ODE/bullet) allocations inside WRS's
collision/IK stack that are outside this codebase's control, not a
Python-level reference leak (repeating IDENTICAL calls does not grow RSS
at all). Rather than trying to patch third-party native allocator
behavior, this CLI runs a bounded number of trials in each Optuna worker
SUBPROCESS (``--trials_per_worker``) against a persistent SQLite study, so
the OS reclaims all fragmented memory when each worker exits; growth is
bounded to O(trials_per_worker) regardless of ``--n_trials``. A defensive
``--max_rss_mb`` per-worker circuit breaker stops a worker early (its
completed trials are already durably saved) as a second line of defense
if growth is ever faster than expected.

Calibration caching (plan Sec. 4 "Cache each task's fitted tau0, initial
HG-DP result, and normalization data so they are not recomputed in every
trial"): the DRIVER selects the calibration task IDs and computes the
fixed ``ComponentScales``/``FixedScales`` ONCE (persisted to
``{case}_calibration.json`` in ``--out_dir`` so a resumed/restarted driver
does not recompute them either). Each WORKER subprocess then builds
``repair_v2.TaskContext`` for every calibration task ONCE at startup (fit +
resample + initial HG-DP verify + local-cost closure) and reuses it across
every trial in that worker's batch -- only the fresh-process-per-batch
restart (for the native-memory reason above) still repeats this, not every
single trial.

Usage:
    python -m experiment.pipelines.cli.run_bo_v2 \\
        --base_config experiment/pipelines/pipeline_configs/core_exp.example.json \\
        --cache experiment/trajectory_cache/data/bspline_near_infeasible_full_bottle_57.pkl \\
        --case feasible_preserve --n_cal 30 --n_trials 30 --S 10 --K 5 \\
        --out_dir experiment/results/paper/bo_v4_dbs/feasible_preserve
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch

from experiment.lib.core.config import load_experiment_config
from experiment.pipelines.experiments.bo_common import BORunner
from experiment.pipelines.experiments.repair_common import trajectory_row_to_trajectory
from experiment.protocol_v2.bo_objectives import FixedScales, bo_objective_fixed_scale, default_eps_t
from experiment.protocol_v2.bo_v2 import (
    CASE_FIXED_NUISANCE,
    CASE_SEARCH_SPACE_V3,
    CalibrationTask,
    compute_bo_fixed_scales,
    evaluate_trial_on_calibration_set_v3,
    sample_weights_v3,
    weights_for_scale_reference,
)
from experiment.protocol_v2.proposal import ComponentScales
from experiment.protocol_v2.repair_v2 import (
    PROTOCOL_VERSION,
    RepairConfig,
    TaskContext,
    compute_calibration_scales,
    load_task_context_numeric,
    precompute_task_context,
    save_task_context_numeric,
    shared_context_cache_dir,
    structural_config_fingerprint,
)

_CASES = ("feasible_preserve", "feasible_connectivity", "infeasible_preserve", "infeasible_connectivity")
_DEFAULT_CACHE = "experiment/trajectory_cache/data/bspline_near_infeasible_full_bottle_57.pkl"


def _load_calibration(checkpoint_path: str, device: torch.device, fa_rt=None) -> tuple[float, float]:
    """Prefer calibration already attached to ``fa_rt`` (avoids a second full
    checkpoint load after ``BORunner`` has constructed the runtime).
    """
    if fa_rt is not None and getattr(fa_rt, "h_e", None) is not None and getattr(fa_rt, "t_e", None) is not None:
        return float(fa_rt.h_e), float(fa_rt.t_e)
    from family_aware_ebm.utils.checkpoint import get_calibration, load_checkpoint
    ckpt = load_checkpoint(checkpoint_path, device)
    cal = get_calibration(ckpt, required=True)
    return float(cal["h_e"]), float(cal["t_e"])


def _select_tasks(runner: BORunner, case: str, n: int, seed: int) -> list[str]:
    """Select ``n`` trajectory IDs from the correct initial-status split for
    ``case`` (feasible tasks for FP/FC, infeasible for IP/IC), determined
    the same way ``bo_common.BORunner.prepare`` does (legacy Full-DP
    ``success`` on the initial trajectory -- reused only as a fast,
    already-cached split label, NOT as the j_shgdp_v1 hard-pass verdict
    used by the actual BO objective; a small fraction of tasks selected
    this way can turn out to have the OPPOSITE hard-pass verdict under the
    live verifier -- see ``repair_v2.repair_trajectory_v2``'s FP-projection
    docstring -- and that is fine, the case dispatch inside
    ``repair_trajectory_v2`` always uses the live verdict).
    """
    import random

    want_feasible = case.startswith("feasible")
    matching = []
    for tid in runner.all_trajectory_ids():
        tr = runner.trs_by_id[tid]
        ok = bool((tr.get("full_dp") or {}).get("success", False))
        if ok == want_feasible:
            matching.append(tid)
    rng = random.Random(seed)
    rng.shuffle(matching)
    if len(matching) < n:
        raise SystemExit(
            f"[run_bo_v2] case={case!r} needs n_cal={n} tasks from the "
            f"{'feasible' if want_feasible else 'infeasible'} split but the cache only has "
            f"{len(matching)}; use a larger --cache or a smaller --n_cal."
        )
    return matching[:n]


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="j_shgdp_v2_normalized four-case BO study")
    p.add_argument("--base_config", required=True)
    p.add_argument("--cache", default=_DEFAULT_CACHE)
    p.add_argument("--family_aware_checkpoint", default=None)
    p.add_argument("--case", required=True, choices=_CASES)
    p.add_argument("--n_cal", type=int, default=30, help="calibration task count (plan: 30)")
    p.add_argument("--n_trials", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--eps_t", type=float, default=None,
        help=(
            "Secondary-term weight inside the case-specific BO loss. "
            "Default is 0.1 for every case. "
            "Pass explicitly to override."
        ),
    )
    p.add_argument("--S", type=int, default=10)
    p.add_argument("--K", type=int, default=5)
    p.add_argument("--opt_steps", type=int, default=10)
    p.add_argument(
        "--grad_clip_norm", type=float, default=5.0,
        help="Langevin gradient L2-norm clip in normalized control space; 0/negative disables.",
    )
    p.add_argument(
        "--noise_anneal_final_frac", type=float, default=0.3,
        help="Final-step noise_std multiplier for the fixed linear anneal schedule; 1.0 disables annealing.",
    )
    p.add_argument(
        "--r_theta", type=float, default=1.0,
        help="Yaw-to-length conversion factor for J_dev's SE(2) metric (object footprint radius, or 1.0 for raw radians).",
    )
    p.add_argument("--opt_scale_xy", type=float, default=0.05)
    p.add_argument("--opt_scale_theta", type=float, default=0.3)
    p.add_argument(
        "--init_perturb_std", type=float, default=0.1,
        help="Per-chain initial perturbation std in normalized control coordinates",
    )
    p.add_argument(
        "--disable_fp_projection", action="store_true",
        help=argparse.SUPPRESS,  # deprecated: revised protocol never projects FP
    )
    p.add_argument("--out_dir", required=True)
    p.add_argument(
        "--device", default=None,
        help=(
            "Device for the EBM (fa_rt); defaults to the base config's own "
            "'device' field. protocol_v2's SoftDP/HG-DP tensors always stay "
            "on CPU regardless of this setting -- ebm_bridge.make_local_cost_fn "
            "moves the EBM's output back to CPU internally (see "
            "protocol_v2/README.md device-placement note), so 'cuda' and "
            "'cpu' are both safe here; 'cuda' only changes where the EBM "
            "forward/backward pass itself runs."
        ),
    )
    p.add_argument(
        "--trials_per_worker", type=int, default=5,
        help=(
            "Run this many Optuna trials per subprocess, then restart a "
            "fresh subprocess for the next batch, so the OS reclaims the "
            "native-allocator growth seen across trials with varying "
            "weights (see module docstring / README device/memory notes). "
            "Set to >= n_trials to disable batching (single process, NOT "
            "recommended for a full-scale n_cal=30 run)."
        ),
    )
    p.add_argument(
        "--max_rss_mb", type=float, default=14000.0,
        help=(
            "Defensive per-worker circuit breaker: stop the CURRENT "
            "worker's optimize loop (after its in-flight trial finishes "
            "and is saved) if its RSS exceeds this, even if it hasn't "
            "finished --trials_per_worker trials yet. The driver simply "
            "spawns a fresh worker for the remaining trials."
        ),
    )
    p.add_argument("--_worker_storage", default=None, help=argparse.SUPPRESS)
    p.add_argument("--_worker_study_name", default=None, help=argparse.SUPPRESS)
    p.add_argument("--_worker_n_trials", type=int, default=None, help=argparse.SUPPRESS)
    return p


def _base_cfg_for(args, runner: BORunner) -> RepairConfig:
    return RepairConfig(
        weights=weights_for_scale_reference(args.case), S=args.S, K=args.K, opt_steps=args.opt_steps,
        lr=0.02, noise_std=0.02, n_ctrl=8, degree=3,
        mu_rg=1.0, mu_sw=1.0, t_h=0.5, tau_joint=runner.tau_joint,
        family_joints=runner.family_joints, b_pre=0.05, optimizer="langevin",
        r_theta=args.r_theta,
        grad_clip_norm=(args.grad_clip_norm if args.grad_clip_norm > 0 else None),
        noise_anneal_final_frac=args.noise_anneal_final_frac,
        apply_fp_projection=False,
        opt_scale_xy=args.opt_scale_xy,
        opt_scale_theta=args.opt_scale_theta,
        init_perturb_std=args.init_perturb_std,
    )


def _calibration_json_path(out_dir: Path, case: str) -> Path:
    return out_dir / f"{case}_calibration.json"


def _load_or_build_calibration(
    args, runner: BORunner, h_e: float, t_e: float, base_cfg: RepairConfig,
) -> tuple[list[str], ComponentScales, FixedScales, list[TaskContext] | None]:
    """Select calibration task IDs and compute fixed scales ONCE, persisting
    them so a restarted driver (or a `--case`-matching resume) does not
    recompute them, and so every worker subprocess uses IDENTICAL task IDs
    and scales regardless of when it was spawned.

    When scales are freshly computed, the built ``TaskContext`` list is also
    returned so the caller can reuse it instead of calling
    ``precompute_task_context`` a second time in the same process.
    """
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cal_path = _calibration_json_path(out_dir, args.case)
    if cal_path.exists():
        blob = json.loads(cal_path.read_text(encoding="utf-8"))
        if (
            blob.get("protocol_version") == PROTOCOL_VERSION
            and blob.get("n_cal") == args.n_cal
            and blob.get("seed") == args.seed
        ):
            print(f"[run_bo_v2] reusing persisted calibration -> {cal_path}", flush=True)
            scales = ComponentScales(**{
                ("scale_cmp" if k == "scale_geo" else k): v
                for k, v in blob["scales"].items()
            })
            bo_scales = FixedScales(**blob["bo_scales"])
            return list(blob["task_ids"]), scales, bo_scales, None
        print(
            f"[run_bo_v2] WARNING: {cal_path} is incompatible "
            f"(protocol/n_cal/seed={blob.get('protocol_version')}/{blob.get('n_cal')}/{blob.get('seed')}, "
            f"want {PROTOCOL_VERSION}/{args.n_cal}/{args.seed}); recomputing.",
            flush=True,
        )

    tids = _select_tasks(runner, args.case, args.n_cal, args.seed)
    contexts: list[TaskContext] = []
    for tid in tids:
        tr = runner.trs_by_id[tid]
        tau0 = trajectory_row_to_trajectory(tr)
        grasp_ids = sorted(int(k) for k in tr["grasps"].keys())
        grasp_by_id = {gid: runner.grasp_collect._grasp_list[gid] for gid in grasp_ids}
        pos0 = torch.as_tensor(tau0.pos[0], dtype=torch.float32)
        rot0 = torch.as_tensor(tau0.rotmat[0], dtype=torch.float32)
        contexts.append(precompute_task_context(
            runner.robot, runner.obj_cmodel, grasp_by_id, grasp_ids, tau0.se2, pos0, rot0,
            runner.fa_rt, runner.gf_cpu, h_e, t_e, base_cfg, task_id=tid,
        ))

    weights_ref = weights_for_scale_reference(args.case)
    scales = compute_calibration_scales(contexts, weights_ref, base_cfg)
    bo_scales = compute_bo_fixed_scales(contexts, base_cfg, component_scales=scales)
    n_finite_hard_pass = sum(1 for c in contexts if c.initial_hard_pass)
    print(
        f"[run_bo_v2] case={args.case} calibration tasks ({len(tids)}): {tids}",
        flush=True,
    )
    print(
        f"[run_bo_v2] calibration scales: scale_sdp={scales.scale_sdp:.4g} scale_pos={scales.scale_pos:.4g} "
        f"scale_btl={scales.scale_btl:.4g} scale_dev={scales.scale_dev:.4g} scale_cmp={scales.scale_cmp:.4g} "
        f"| bo j_scale={bo_scales.j_scale:.4g} dev_scale={bo_scales.dev_scale:.4g} "
        f"| {n_finite_hard_pass}/{len(tids)} tasks are ALREADY initial_hard_pass under the live verifier "
        f"(expected {'high' if args.case.startswith('feasible') else 'low, a few is normal'} for the "
        f"{'feasible' if args.case.startswith('feasible') else 'infeasible'} split)",
        flush=True,
    )
    cal_path.write_text(json.dumps({
        "protocol_version": PROTOCOL_VERSION, "case": args.case, "n_cal": args.n_cal, "seed": args.seed,
        "task_ids": tids,
        "scales": {
            "scale_sdp": scales.scale_sdp, "scale_pos": scales.scale_pos, "scale_btl": scales.scale_btl,
            "scale_dev": scales.scale_dev, "scale_cmp": scales.scale_cmp,
        },
        "bo_scales": {"j_scale": bo_scales.j_scale, "dev_scale": bo_scales.dev_scale},
    }, indent=2), encoding="utf-8")
    return tids, scales, bo_scales, contexts


def _load_or_precompute_task_context(
    *,
    args,
    runner: BORunner,
    h_e: float,
    t_e: float,
    base_cfg: RepairConfig,
    tid: str,
    fingerprint: str,
    cache_dir: Path,
    existing: TaskContext | None,
) -> TaskContext:
    if existing is not None:
        return existing
    cache_path = cache_dir / f"{tid}.pt"
    tr = runner.trs_by_id[tid]
    tau0 = trajectory_row_to_trajectory(tr)
    grasp_ids = sorted(int(k) for k in tr["grasps"].keys())
    grasp_by_id = {gid: runner.grasp_collect._grasp_list[gid] for gid in grasp_ids}
    pos0 = torch.as_tensor(tau0.pos[0], dtype=torch.float32)
    rot0 = torch.as_tensor(tau0.rotmat[0], dtype=torch.float32)
    loaded = load_task_context_numeric(
        cache_path,
        fingerprint=fingerprint,
        fa_rt=runner.fa_rt,
        grasp_feat_cpu=runner.gf_cpu,
        grasp_ids=grasp_ids,
        pos0=pos0,
        rot0=rot0,
        h_e=h_e,
        t_e=t_e,
    )
    if loaded is not None:
        print(f"[run_bo_v2] loaded TaskContext cache -> {cache_path}", flush=True)
        return loaded
    ctx = precompute_task_context(
        runner.robot, runner.obj_cmodel, grasp_by_id, grasp_ids, tau0.se2, pos0, rot0,
        runner.fa_rt, runner.gf_cpu, h_e, t_e, base_cfg, task_id=tid,
    )
    try:
        save_task_context_numeric(cache_path, ctx, fingerprint)
        print(f"[run_bo_v2] wrote TaskContext cache -> {cache_path}", flush=True)
    except Exception as exc:
        print(f"[run_bo_v2] WARNING: failed to write TaskContext cache ({cache_path}): {exc}", flush=True)
    return ctx


def _load_tasks_and_context(args) -> tuple[BORunner, float, float, list[CalibrationTask], RepairConfig, FixedScales]:
    cfg = load_experiment_config(str(Path(args.base_config).expanduser().resolve()))
    if args.device is not None:
        cfg.device = args.device
    fa_ckpt = args.family_aware_checkpoint or str(getattr(cfg, "family_aware_checkpoint", "") or "")
    if not fa_ckpt:
        raise SystemExit("--family_aware_checkpoint (or config field) is required")

    t0 = time.perf_counter()
    runner = BORunner(cfg, args.cache, family_aware_checkpoint=fa_ckpt)
    h_e, t_e = _load_calibration(fa_ckpt, runner.fa_rt.device, fa_rt=runner.fa_rt)
    print(f"[run_bo_v2] loaded calibration h_e={h_e:.4f} t_e={t_e:.4f}", flush=True)

    base_cfg = _base_cfg_for(args, runner)
    tids, scales, bo_scales, built_contexts = _load_or_build_calibration(
        args, runner, h_e, t_e, base_cfg,
    )
    base_cfg_with_scales = replace(base_cfg, scales=scales)
    fingerprint = structural_config_fingerprint(
        base_cfg_with_scales,
        cache_path=args.cache,
        checkpoint_path=fa_ckpt,
    )
    cache_dir = shared_context_cache_dir(Path(args.out_dir), args.case)
    built_by_id = {c.task_id: c for c in (built_contexts or [])}

    tasks: list[CalibrationTask] = []
    for tid in tids:
        tr = runner.trs_by_id[tid]
        tau0 = trajectory_row_to_trajectory(tr)
        grasp_ids = sorted(int(k) for k in tr["grasps"].keys())
        grasp_by_id = {gid: runner.grasp_collect._grasp_list[gid] for gid in grasp_ids}
        pos0 = torch.as_tensor(tau0.pos[0], dtype=torch.float32)
        rot0 = torch.as_tensor(tau0.rotmat[0], dtype=torch.float32)
        context = _load_or_precompute_task_context(
            args=args, runner=runner, h_e=h_e, t_e=t_e, base_cfg=base_cfg_with_scales,
            tid=tid, fingerprint=fingerprint, cache_dir=cache_dir,
            existing=built_by_id.get(tid),
        )
        # Persist contexts that were just built for scales as well.
        if tid in built_by_id:
            try:
                save_task_context_numeric(cache_dir / f"{tid}.pt", context, fingerprint)
            except Exception:
                pass
        tasks.append(CalibrationTask(
            task_id=tid, grasp_by_id=grasp_by_id, grasp_ids=grasp_ids,
            initial_se2=tau0.se2, pos0=pos0, rot0=rot0, context=context,
        ))
    print(
        f"[run_bo_v2] task contexts ready ({len(tasks)}) in {time.perf_counter() - t0:.1f}s "
        f"fingerprint={fingerprint} cache_dir={cache_dir}",
        flush=True,
    )
    return runner, h_e, t_e, tasks, base_cfg_with_scales, bo_scales


def _pause_requested(out_dir: str | Path) -> bool:
    return (Path(out_dir) / "PAUSE_REQUESTED").exists()


def _run_worker(args) -> None:
    """Run up to ``args._worker_n_trials`` Optuna trials against the
    persistent SQLite study, then exit (memory-safety design: see module
    docstring). Trials are saved to storage as they complete, so this
    process can be killed/restarted freely without losing progress.
    """
    import optuna
    import psutil

    if _pause_requested(args.out_dir):
        print(
            f"[run_bo_v2:worker] PAUSE_REQUESTED present under {args.out_dir}; "
            f"exiting without claiming new trials.",
            flush=True,
        )
        # Non-zero so an already-running (pre-pause-aware) driver stops
        # spawning batches instead of tight-looping on empty workers.
        raise SystemExit(75)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    runner, h_e, t_e, tasks, base_cfg, bo_scales = _load_tasks_and_context(args)
    preference = "preserve" if args.case.endswith("preserve") else "connectivity"
    eps_t = default_eps_t(args.case) if args.eps_t is None else float(args.eps_t)
    space = CASE_SEARCH_SPACE_V3[args.case]
    print(
        f"[run_bo_v2:worker] case={args.case} eps_t={eps_t} protocol={PROTOCOL_VERSION} "
        f"search_dims={list(space)} fixed_nuisance={CASE_FIXED_NUISANCE[args.case]}",
        flush=True,
    )
    proc = psutil.Process()

    def objective(trial: "optuna.Trial") -> float:
        if _pause_requested(args.out_dir):
            # Refuse new work after an in-flight trial boundary.
            raise optuna.TrialPruned("PAUSE_REQUESTED")
        t_trial = time.perf_counter()
        rss0 = proc.memory_info().rss / 1e6
        weights, noise_std, lr = sample_weights_v3(trial, args.case)
        outcomes = evaluate_trial_on_calibration_set_v3(
            runner.robot, runner.obj_cmodel, runner.fa_rt, runner.gf_cpu, h_e, t_e,
            tasks, preference, base_cfg, weights, noise_std, lr,
        )
        value = bo_objective_fixed_scale(args.case, outcomes, bo_scales, eps_t=eps_t)
        rss_mb = proc.memory_info().rss / 1e6
        print(
            f"[run_bo_v2:worker] trial {trial.number} value={value:.6f} "
            f"wall={time.perf_counter() - t_trial:.1f}s rss={rss_mb:.0f}MB "
            f"(delta_rss={rss_mb - rss0:+.0f}MB)",
            flush=True,
        )
        return value

    def rss_circuit_breaker(study: "optuna.Study", trial: "optuna.trial.FrozenTrial") -> None:
        if _pause_requested(args.out_dir):
            print(
                f"[run_bo_v2:worker] PAUSE_REQUESTED after trial {trial.number}; stopping worker.",
                flush=True,
            )
            study.stop()
            return
        rss_mb = proc.memory_info().rss / 1e6
        max_rss = float(args.max_rss_mb)
        override = Path(args.out_dir) / "max_rss_mb.override"
        if override.exists():
            try:
                max_rss = float(override.read_text(encoding="utf-8").strip().split()[0])
            except (ValueError, OSError, IndexError):
                pass
        if rss_mb > max_rss:
            print(
                f"[run_bo_v2:worker] RSS {rss_mb:.0f}MB > --max_rss_mb {max_rss:.0f}MB "
                f"after trial {trial.number}; stopping this worker early (driver will spawn a "
                f"fresh one for the remaining trials).",
                flush=True,
            )
            study.stop()

    study = optuna.load_study(study_name=args._worker_study_name, storage=args._worker_storage)
    study.optimize(
        objective, n_trials=args._worker_n_trials, show_progress_bar=False,
        callbacks=[rss_circuit_breaker],
    )


def _run_driver(args) -> None:
    """Spawn worker subprocesses in batches of ``--trials_per_worker``
    trials each (restarting the OS process between batches to reclaim
    native-allocator memory growth -- see module docstring), until
    ``--n_trials`` total trials exist in the shared SQLite study, then
    load the final study and write the summary JSON.
    """
    import optuna

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # A new DB name prevents accidental resume of pre-D_BS/pre-lex studies.
    storage = f"sqlite:///{(out_dir / f'{args.case}_v4_scaled_study.db').resolve()}"
    study_name = f"{args.case}_seed{args.seed}_{PROTOCOL_VERSION}"
    eps_t = default_eps_t(args.case) if args.eps_t is None else float(args.eps_t)
    print(
        f"[run_bo_v2] {PROTOCOL_VERSION} BO: case={args.case} eps_t={eps_t} n_cal={args.n_cal} "
        f"S={args.S} K={args.K} opt_steps={args.opt_steps} "
        f"search_space={CASE_SEARCH_SPACE_V3[args.case]}",
        flush=True,
    )
    study = optuna.create_study(
        study_name=study_name, storage=storage, direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=args.seed), load_if_exists=True,
    )
    n_already = len(study.trials)
    if n_already:
        print(f"[run_bo_v2] resuming existing study with {n_already} trials already completed", flush=True)

    t0 = time.perf_counter()
    remaining = args.n_trials - n_already
    batch_num = 0
    while remaining > 0:
        if _pause_requested(out_dir):
            print(
                f"[run_bo_v2] PAUSE_REQUESTED under {out_dir}; "
                f"driver exiting with {args.n_trials - remaining}/{args.n_trials} trials done. "
                f"Remove PAUSE_REQUESTED and re-run to resume.",
                flush=True,
            )
            return
        n_this_batch = min(args.trials_per_worker, remaining)
        batch_num += 1
        print(
            f"[run_bo_v2] spawning worker batch {batch_num}: {n_this_batch} trials "
            f"({args.n_trials - remaining}/{args.n_trials} done so far)",
            flush=True,
        )
        cmd = [
            sys.executable, "-m", "experiment.pipelines.cli.run_bo_v2",
            "--base_config", args.base_config, "--cache", args.cache,
            "--case", args.case, "--n_cal", str(args.n_cal), "--n_trials", str(args.n_trials),
            "--seed", str(args.seed), "--S", str(args.S),
            "--K", str(args.K), "--opt_steps", str(args.opt_steps), "--out_dir", args.out_dir,
            "--max_rss_mb", str(args.max_rss_mb),
            "--grad_clip_norm", str(args.grad_clip_norm),
            "--noise_anneal_final_frac", str(args.noise_anneal_final_frac),
            "--r_theta", str(args.r_theta),
            "--opt_scale_xy", str(args.opt_scale_xy),
            "--opt_scale_theta", str(args.opt_scale_theta),
            "--init_perturb_std", str(args.init_perturb_std),
            "--_worker_storage", storage, "--_worker_study_name", study_name,
            "--_worker_n_trials", str(n_this_batch),
        ]
        if args.eps_t is not None:
            cmd += ["--eps_t", str(args.eps_t)]
        if args.family_aware_checkpoint:
            cmd += ["--family_aware_checkpoint", args.family_aware_checkpoint]
        if args.device:
            cmd += ["--device", args.device]
        result = subprocess.run(cmd)
        if result.returncode == 75:
            print(
                f"[run_bo_v2] worker batch {batch_num} reported PAUSE_REQUESTED "
                f"(exit 75); driver stopping. Remove PAUSE_REQUESTED and re-run to resume.",
                flush=True,
            )
            return
        if result.returncode != 0:
            raise SystemExit(
                f"[run_bo_v2] worker batch {batch_num} exited with code {result.returncode}; "
                f"study state up to the last completed trial is preserved in {storage}, "
                f"re-run the same command to resume."
            )
        study = optuna.load_study(study_name=study_name, storage=storage)
        remaining = args.n_trials - len(study.trials)
    elapsed = time.perf_counter() - t0

    cal_blob = json.loads(_calibration_json_path(out_dir, args.case).read_text(encoding="utf-8"))
    result = {
        "protocol_version": PROTOCOL_VERSION,
        "case": args.case,
        "eps_t": eps_t,
        "search_space": CASE_SEARCH_SPACE_V3[args.case],
        "fixed_nuisance": CASE_FIXED_NUISANCE[args.case],
        "n_cal": args.n_cal, "n_trials": args.n_trials, "seed": args.seed,
        "S": args.S, "K": args.K, "opt_steps": args.opt_steps,
        "grad_clip_norm": args.grad_clip_norm, "noise_anneal_final_frac": args.noise_anneal_final_frac,
        "r_theta": args.r_theta, "apply_fp_projection": False,
        "opt_scale_xy": args.opt_scale_xy,
        "opt_scale_theta": args.opt_scale_theta,
        "init_perturb_std": args.init_perturb_std,
        "calibration_task_ids": cal_blob["task_ids"],
        "component_scales": cal_blob["scales"],
        "bo_scales": cal_blob["bo_scales"],
        "best_value": study.best_value,
        "best_params": study.best_params,
        "elapsed_sec": elapsed,
        "trials": [{"number": t.number, "value": t.value, "params": t.params} for t in study.trials],
    }
    (out_dir / f"{args.case}_best.json").write_text(json.dumps(result, indent=2))
    print(f"[run_bo_v2] done in {elapsed:.1f}s -> {out_dir / f'{args.case}_best.json'}")
    print(f"[run_bo_v2] best_value={study.best_value} best_params={study.best_params}")


def main() -> None:
    args = _build_parser().parse_args()
    if args._worker_storage is not None:
        _run_worker(args)
    else:
        _run_driver(args)


if __name__ == "__main__":
    main()
