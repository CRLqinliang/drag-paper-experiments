"""IC-only two-stage BO CLI (``j_shgdp_v6_ic_pareto``).

Stage 1: ``--n_unique`` unique Optuna configs without proposal HG-DP
         (dual surrogate: F_conn, F_pre).
Stage 2: HG-DP-verify ``--stage2_top`` diverse Stage-1 representatives,
         apply near-best recovery gate, freeze utopia knee.

Usage:
    python -m experiment.pipelines.cli.run_bo_ic \\
        --base_config experiment/pipelines/pipeline_configs/core_exp.example.json \\
        --n_cal 30 --n_unique 80 --stage2_top 12 \\
        --out_dir experiment/results/paper/bo_ic
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch

# dataclasses.replace is used for RepairConfig and ProposalWeights.

from experiment.lib.core.config import load_experiment_config
from experiment.pipelines.cli import run_bo_v2 as bo_v2_cli
from experiment.pipelines.experiments.bo_common import BORunner
from experiment.pipelines.experiments.repair_common import trajectory_row_to_trajectory
from experiment.protocol_v2.bo_ic import (
    CASE_IC,
    CASE_SEARCH_SPACE_IC,
    IC_FIXED_RUNTIME,
    RECOVERY_GATE_TOLERANCE,
    STAGE1_UNIQUE_TARGET,
    STAGE2_DIVERSE_TOP,
    bo_proxy_stage1_ic,
    evaluate_trial_stage1_ic,
    evaluate_trial_stage2_ic,
    freeze_knee_from_stage2,
    params_fingerprint_ic,
    sample_weights_ic,
    select_stage2_candidates_from_stage1,
    selection_scales_from_fixed,
    serialize_search_space_ic,
    stage2_metrics,
    weights_from_params_ic,
)
from experiment.protocol_v2.bo_objectives import FixedScales
from experiment.protocol_v2.bo_v2 import CalibrationTask, compute_bo_fixed_scales, weights_for_scale_reference
from experiment.protocol_v2.proposal import ComponentScales
from experiment.protocol_v2.repair_v2 import (
    PROTOCOL_VERSION,
    RepairConfig,
    compute_calibration_scales,
    precompute_task_context,
)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base_config", required=True)
    p.add_argument("--cache", default=bo_v2_cli._DEFAULT_CACHE)
    p.add_argument("--family_aware_checkpoint", default=None)
    p.add_argument("--n_cal", type=int, default=30)
    p.add_argument("--n_unique", type=int, default=STAGE1_UNIQUE_TARGET)
    p.add_argument("--stage2_top", type=int, default=STAGE2_DIVERSE_TOP)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--S", type=int, default=10)
    p.add_argument("--K", type=int, default=5)
    p.add_argument("--opt_steps", type=int, default=5)
    p.add_argument("--grad_clip_norm", type=float, default=5.0)
    p.add_argument("--noise_anneal_final_frac", type=float, default=0.3)
    p.add_argument("--r_theta", type=float, default=1.0)
    p.add_argument("--opt_scale_xy", type=float, default=0.05)
    p.add_argument("--opt_scale_theta", type=float, default=0.3)
    p.add_argument("--init_perturb_std", type=float, default=0.1)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--device", default=None)
    p.add_argument("--stage", choices=("both", "1", "2"), default="both")
    p.add_argument(
        "--require_live_hard_fail",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Filter calibration to live initial HG-DP hard-fail tasks (default: true)",
    )
    p.add_argument(
        "--stage2_inprocess",
        action="store_true",
        help="Evaluate Stage-2 configs in-process (debug only; leaks native HG-DP memory).",
    )
    # Internal: one-config Stage-2 worker (subprocess memory reclaim).
    p.add_argument("--_stage2_worker_index", type=int, default=None, help=argparse.SUPPRESS)
    p.add_argument("--_stage2_worker_out", default=None, help=argparse.SUPPRESS)
    return p


def _base_cfg(args, runner: BORunner) -> RepairConfig:
    return RepairConfig(
        weights=weights_for_scale_reference(CASE_IC),
        S=args.S, K=args.K, opt_steps=args.opt_steps,
        lr=float(IC_FIXED_RUNTIME["lr"]), noise_std=0.02, n_ctrl=8, degree=3,
        mu_rg=1.0, mu_sw=1.0, t_h=0.5, tau_joint=runner.tau_joint,
        family_joints=runner.family_joints, b_pre=0.05, optimizer="langevin",
        r_theta=args.r_theta,
        grad_clip_norm=(args.grad_clip_norm if args.grad_clip_norm > 0 else None),
        noise_anneal_final_frac=args.noise_anneal_final_frac,
        apply_fp_projection=False,
        opt_scale_xy=args.opt_scale_xy,
        opt_scale_theta=args.opt_scale_theta,
        init_perturb_std=args.init_perturb_std,
        init_corr_length=float(IC_FIXED_RUNTIME["init_corr_length"]),
        verify_topk=True,
        gamma_cmp=0.0,
    )


def _build_tasks(runner, tids, h_e, t_e, base_cfg) -> list[CalibrationTask]:
    tasks: list[CalibrationTask] = []
    for tid in tids:
        tr = runner.trs_by_id[tid]
        tau0 = trajectory_row_to_trajectory(tr)
        grasp_ids = sorted(int(k) for k in tr["grasps"].keys())
        grasp_by_id = {gid: runner.grasp_collect._grasp_list[gid] for gid in grasp_ids}
        pos0 = torch.as_tensor(tau0.pos[0], dtype=torch.float32)
        rot0 = torch.as_tensor(tau0.rotmat[0], dtype=torch.float32)
        ctx = precompute_task_context(
            runner.robot, runner.obj_cmodel, grasp_by_id, grasp_ids, tau0.se2, pos0, rot0,
            runner.fa_rt, runner.gf_cpu, h_e, t_e, base_cfg, task_id=tid,
        )
        tasks.append(CalibrationTask(
            task_id=tid, grasp_by_id=grasp_by_id, grasp_ids=grasp_ids,
            initial_se2=tau0.se2, pos0=pos0, rot0=rot0, context=ctx,
        ))
    return tasks


def _calibration_path(out_dir: Path) -> Path:
    return out_dir / "calibration.json"


def _load_or_build_ic_calibration(args, runner, h_e, t_e, base_cfg):
    """Select live hard-fail IC tasks and freeze component/fixed scales."""
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cal_path = _calibration_path(out_dir)
    if cal_path.exists():
        blob = json.loads(cal_path.read_text(encoding="utf-8"))
        if (
            blob.get("protocol_version") == PROTOCOL_VERSION
            and blob.get("n_cal") == args.n_cal
            and blob.get("seed") == args.seed
            and blob.get("case") == CASE_IC
        ):
            print(f"[run_bo_ic] reusing persisted calibration -> {cal_path}", flush=True)
            scales = ComponentScales(**blob["scales"])
            bo_scales = FixedScales(**blob["bo_scales"])
            return list(blob["task_ids"]), scales, bo_scales
        print(
            f"[run_bo_ic] WARNING: {cal_path} incompatible; recomputing.",
            flush=True,
        )

    # Oversample from legacy infeasible split, then keep live hard-fail.
    # Live HG-DP can flip many legacy-infeasible IDs to hard-pass, so pull a
    # large pool (or the entire matching split) before filtering.
    import random as _random
    want_feasible = False
    matching = []
    for tid in runner.all_trajectory_ids():
        tr = runner.trs_by_id[tid]
        ok = bool((tr.get("full_dp") or {}).get("success", False))
        if ok == want_feasible:
            matching.append(tid)
    rng = _random.Random(args.seed)
    rng.shuffle(matching)
    pool_ids = matching  # scan the full infeasible split if needed

    contexts = []
    hard_fail_ids: list[str] = []
    for tid in pool_ids:
        tr = runner.trs_by_id[tid]
        tau0 = trajectory_row_to_trajectory(tr)
        grasp_ids = sorted(int(k) for k in tr["grasps"].keys())
        grasp_by_id = {gid: runner.grasp_collect._grasp_list[gid] for gid in grasp_ids}
        pos0 = torch.as_tensor(tau0.pos[0], dtype=torch.float32)
        rot0 = torch.as_tensor(tau0.rotmat[0], dtype=torch.float32)
        ctx = precompute_task_context(
            runner.robot, runner.obj_cmodel, grasp_by_id, grasp_ids, tau0.se2, pos0, rot0,
            runner.fa_rt, runner.gf_cpu, h_e, t_e, base_cfg, task_id=tid,
        )
        live_fail = not bool(ctx.initial_result.hard_pass)
        if args.require_live_hard_fail and not live_fail:
            continue
        hard_fail_ids.append(tid)
        contexts.append(ctx)
        if len(hard_fail_ids) >= args.n_cal:
            break

    if len(hard_fail_ids) < args.n_cal:
        raise SystemExit(
            f"[run_bo_ic] only found {len(hard_fail_ids)} live hard-fail tasks; "
            f"need n_cal={args.n_cal}. Enlarge --cache or relax filter."
        )

    tids = hard_fail_ids[: args.n_cal]
    contexts = contexts[: args.n_cal]
    weights_ref = weights_for_scale_reference(CASE_IC)
    scales = compute_calibration_scales(contexts, weights_ref, base_cfg)
    bo_scales = compute_bo_fixed_scales(contexts, base_cfg, component_scales=scales)
    blob = {
        "protocol_version": PROTOCOL_VERSION,
        "case": CASE_IC,
        "n_cal": args.n_cal,
        "seed": args.seed,
        "require_live_hard_fail": bool(args.require_live_hard_fail),
        "task_ids": tids,
        "initial_hard_pass": [False] * len(tids),
        "scales": asdict(scales),
        "bo_scales": asdict(bo_scales),
    }
    cal_path.write_text(json.dumps(blob, indent=2) + "\n", encoding="utf-8")
    print(f"[run_bo_ic] wrote calibration -> {cal_path}", flush=True)
    return tids, scales, bo_scales


def _decoded_params(trial) -> dict[str, float]:
    attrs = dict(trial.user_attrs)
    out: dict[str, float] = {}
    for key in ("lambda_sdp", "lambda_pos", "lambda_dev", "noise_std"):
        if key in attrs:
            out[key] = float(attrs[key])
    out.setdefault("lambda_cmp", 0.0)
    out.setdefault("lr", float(IC_FIXED_RUNTIME["lr"]))
    return out


def _unique_complete_fingerprints(study) -> set[tuple]:
    from optuna.trial import TrialState

    seen: set[tuple] = set()
    for trial in study.trials:
        if trial.state != TrialState.COMPLETE:
            continue
        params = _decoded_params(trial)
        for name, choices in CASE_SEARCH_SPACE_IC.items():
            if name not in params and f"{name}_idx" in trial.params:
                params[name] = float(choices[int(trial.params[f"{name}_idx"])])
        seen.add(params_fingerprint_ic(params))
    return seen


def run_stage1(args, runner, tasks, base_cfg, scales, bo_scales, out_dir: Path) -> Path:
    import optuna
    from optuna.trial import TrialState

    fa_ckpt = args.family_aware_checkpoint or str(getattr(args, "_fa_ckpt", "") or "")
    h_e, t_e = bo_v2_cli._load_calibration(fa_ckpt, runner.fa_rt.device, fa_rt=runner.fa_rt)
    cfg = replace(
        base_cfg,
        scales=scales,
        selection_scales=selection_scales_from_fixed(bo_scales, scales),
    )
    storage = f"sqlite:///{out_dir / 'stage1_study.db'}"
    # Dual-objective study; NSGA-II for diversity.
    study = optuna.create_study(
        directions=["minimize", "minimize"],
        study_name="ic_v6_stage1",
        storage=storage,
        load_if_exists=True,
        sampler=optuna.samplers.NSGAIISampler(seed=args.seed),
    )

    def objective(trial: "optuna.Trial"):
        # Skip already-evaluated fingerprints by asking for params first.
        weights, noise_std, lr = sample_weights_ic(trial)
        params = {
            "lambda_sdp": float(weights.lambda_sdp),
            "lambda_pos": float(weights.lambda_pos),
            "lambda_dev": float(weights.lambda_dev),
            "noise_std": float(noise_std),
            "lambda_cmp": 0.0,
            "lr": float(lr),
        }
        fp = params_fingerprint_ic(params)
        trial.set_user_attr("fingerprint", list(fp))
        seen = _unique_complete_fingerprints(study)
        # Exclude the current trial (not COMPLETE yet) — seen only has COMPLETE.
        if fp in seen:
            # Duplicate: return cached objectives if any prior COMPLETE match.
            for t in study.trials:
                if t.state != TrialState.COMPLETE:
                    continue
                p = _decoded_params(t)
                for name, choices in CASE_SEARCH_SPACE_IC.items():
                    if name not in p and f"{name}_idx" in t.params:
                        p[name] = float(choices[int(t.params[f"{name}_idx"])])
                if params_fingerprint_ic(p) == fp and t.values is not None:
                    return float(t.values[0]), float(t.values[1])
        outcomes = evaluate_trial_stage1_ic(
            runner.robot, runner.obj_cmodel, runner.fa_rt, runner.gf_cpu,
            h_e, t_e, tasks, cfg, weights, noise_std, lr,
        )
        f_conn, f_pre = bo_proxy_stage1_ic(outcomes)
        trial.set_user_attr("F_conn_surr", float(f_conn))
        trial.set_user_attr("F_pre_surr", float(f_pre))
        trial.set_user_attr("per_task", [
            {
                "task_id": o.task_id,
                "connectivity": float(o.connectivity),
                "dev": float(o.dev),
                "j_cmp": float(o.j_cmp),
            }
            for o in outcomes
        ])
        return float(f_conn), float(f_pre)

    # Prune stalled RUNNING trials.
    try:
        for t in list(study.trials):
            if t.state == TrialState.RUNNING:
                study.tell(t.number, state=TrialState.FAIL)
                print(f"[run_bo_ic] marked stalled RUNNING trial {t.number} as FAIL", flush=True)
    except Exception as exc:  # pragma: no cover
        print(f"[run_bo_ic] warn: could not prune RUNNING trials: {exc}", flush=True)

    target = int(args.n_unique)
    # Cap total optimization attempts to avoid infinite duplicate loops.
    max_attempts = max(target * 5, target + 50)
    attempts = 0
    while len(_unique_complete_fingerprints(study)) < target and attempts < max_attempts:
        need = target - len(_unique_complete_fingerprints(study))
        batch = min(5, need)
        print(
            f"[run_bo_ic] Stage-1: unique={len(_unique_complete_fingerprints(study))}/{target}; "
            f"optimizing +{batch}",
            flush=True,
        )
        study.optimize(objective, n_trials=batch)
        attempts += batch

    unique_count = len(_unique_complete_fingerprints(study))
    if unique_count < target:
        print(
            f"[run_bo_ic] WARNING: only {unique_count}/{target} unique configs after "
            f"{attempts} attempts",
            flush=True,
        )

    rows = []
    seen: set[tuple] = set()
    for trial in study.trials:
        if trial.state != TrialState.COMPLETE or trial.values is None:
            continue
        params = _decoded_params(trial)
        for name, choices in CASE_SEARCH_SPACE_IC.items():
            if name not in params and f"{name}_idx" in trial.params:
                params[name] = float(choices[int(trial.params[f"{name}_idx"])])
        params["lambda_cmp"] = 0.0
        fp = params_fingerprint_ic(params)
        if fp in seen:
            continue
        seen.add(fp)
        rows.append({
            "config_id": f"s1_{trial.number}",
            "trial_number": trial.number,
            "F_conn_surr": float(trial.values[0]),
            "F_pre_surr": float(trial.values[1]),
            "params": params,
            "fingerprint": list(fp),
            "per_task": trial.user_attrs.get("per_task"),
        })

    trials_path = out_dir / "stage1_trials.json"
    trials_path.write_text(json.dumps({
        "protocol_version": PROTOCOL_VERSION,
        "case": CASE_IC,
        "stage": 1,
        "n_unique": len(rows),
        "target_unique": target,
        "search_space": serialize_search_space_ic(),
        "trials": rows,
    }, indent=2) + "\n", encoding="utf-8")

    diverse = select_stage2_candidates_from_stage1(rows, k=int(args.stage2_top))
    diverse_path = out_dir / "stage1_diverse12.json"
    diverse_path.write_text(json.dumps({
        "protocol_version": PROTOCOL_VERSION,
        "k": int(args.stage2_top),
        "configs": diverse,
    }, indent=2) + "\n", encoding="utf-8")

    # Also write a ranking-compatible alias used by stage 2.
    rank_path = out_dir / "stage1_pareto.json"
    from experiment.protocol_v2.pareto_utils import ObjectivePoint, pareto_front_2d
    pts = [
        ObjectivePoint(r["config_id"], r["F_conn_surr"], r["F_pre_surr"], meta={"row": r})
        for r in rows
    ]
    front = pareto_front_2d(pts)
    rank_path.write_text(json.dumps({
        "protocol_version": PROTOCOL_VERSION,
        "pareto_config_ids": [p.config_id for p in front],
        "n_trials_unique": len(rows),
    }, indent=2) + "\n", encoding="utf-8")
    print(
        f"[run_bo_ic] Stage-1 done: unique={len(rows)} pareto={len(front)} "
        f"diverse={len(diverse)} -> {trials_path}",
        flush=True,
    )
    return diverse_path


def _stage2_partial_path(out_dir: Path) -> Path:
    return out_dir / "stage2_results.partial.json"


def _load_stage2_partial(out_dir: Path) -> dict[str, dict]:
    path = _stage2_partial_path(out_dir)
    if not path.exists():
        return {}
    blob = json.loads(path.read_text(encoding="utf-8"))
    rows = blob.get("results", []) if isinstance(blob, dict) else []
    out: dict[str, dict] = {}
    for row in rows:
        cid = str(row.get("config_id", ""))
        if cid:
            out[cid] = row
    return out


def _save_stage2_partial(out_dir: Path, results: list[dict]) -> None:
    path = _stage2_partial_path(out_dir)
    path.write_text(json.dumps({
        "protocol_version": PROTOCOL_VERSION,
        "case": CASE_IC,
        "stage": 2,
        "results": results,
    }, indent=2) + "\n", encoding="utf-8")


def _eval_one_stage2_config(
    args,
    runner,
    tasks,
    cfg,
    bo_scales,
    entry: dict,
    index: int,
) -> dict:
    fa_ckpt = args.family_aware_checkpoint or str(getattr(args, "_fa_ckpt", "") or "")
    h_e, t_e = bo_v2_cli._load_calibration(fa_ckpt, runner.fa_rt.device, fa_rt=runner.fa_rt)
    params = dict(entry["params"])
    params.setdefault("lambda_cmp", 0.0)
    weights, noise_std, lr = weights_from_params_ic(params)
    weights = replace(weights, lambda_cmp=0.0, lambda_len=0.0, lambda_cur=0.0)
    t0 = time.perf_counter()
    outcomes = evaluate_trial_stage2_ic(
        runner.robot, runner.obj_cmodel, runner.fa_rt, runner.gf_cpu,
        h_e, t_e, tasks, cfg, weights, noise_std, lr,
    )
    metrics = stage2_metrics(outcomes, bo_scales)
    return {
        "config_id": entry.get("config_id", f"s2_{index}"),
        "rank": index,
        "stage1_F_conn": entry.get("F_conn_surr"),
        "stage1_F_pre": entry.get("F_pre_surr"),
        "params": params,
        "fingerprint": list(params_fingerprint_ic(params)),
        "elapsed_sec": time.perf_counter() - t0,
        "metrics": metrics,
    }


def _run_stage2_worker(args, runner, tasks, base_cfg, scales, bo_scales) -> int:
    """Evaluate a single Stage-2 config and write its row JSON (subprocess)."""
    diverse_path = Path(args.out_dir) / "stage1_diverse12.json"
    diverse = json.loads(diverse_path.read_text(encoding="utf-8"))["configs"]
    idx = int(args._stage2_worker_index)
    if idx < 0 or idx >= len(diverse):
        raise SystemExit(f"invalid --_stage2_worker_index {idx}")
    cfg = replace(
        base_cfg,
        scales=scales,
        selection_scales=selection_scales_from_fixed(bo_scales, scales),
    )
    row = _eval_one_stage2_config(args, runner, tasks, cfg, bo_scales, diverse[idx], idx)
    out_path = Path(args._stage2_worker_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
    print(
        f"[run_bo_ic:worker] stage2 i={idx} R5={row['metrics']['R_5']:.3f} "
        f"J={row['metrics']['mean_j_shgdp_rec_n']:.4g} "
        f"D={row['metrics']['mean_j_dev_rec_n']:.4g} "
        f"params={row['params']} -> {out_path}",
        flush=True,
    )
    return 0


def run_stage2(args, runner, tasks, base_cfg, scales, bo_scales, out_dir: Path, diverse_path: Path) -> Path:
    cfg = replace(
        base_cfg,
        scales=scales,
        selection_scales=selection_scales_from_fixed(bo_scales, scales),
    )
    diverse = json.loads(diverse_path.read_text(encoding="utf-8"))["configs"]
    print(f"[run_bo_ic] Stage-2: verifying {len(diverse)} configs", flush=True)

    done = _load_stage2_partial(out_dir)
    results: list[dict] = []
    worker_dir = out_dir / "stage2_workers"
    worker_dir.mkdir(parents=True, exist_ok=True)

    for i, entry in enumerate(diverse):
        config_id = str(entry.get("config_id", f"s2_{i}"))
        if config_id in done:
            row = done[config_id]
            results.append(row)
            print(
                f"[run_bo_ic] stage2 i={i} RESUME "
                f"R5={row['metrics']['R_5']:.3f} "
                f"J={row['metrics']['mean_j_shgdp_rec_n']:.4g} "
                f"D={row['metrics']['mean_j_dev_rec_n']:.4g} "
                f"params={row['params']}",
                flush=True,
            )
            continue

        if args.stage2_inprocess:
            row = _eval_one_stage2_config(args, runner, tasks, cfg, bo_scales, entry, i)
        else:
            # One config per subprocess so native HG-DP memory is reclaimed.
            worker_out = worker_dir / f"{config_id}.json"
            if worker_out.exists():
                worker_out.unlink()
            cmd = [
                sys.executable, "-m", "experiment.pipelines.cli.run_bo_ic",
                "--base_config", str(Path(args.base_config).expanduser().resolve()),
                "--out_dir", str(out_dir.resolve()),
                "--n_cal", str(args.n_cal),
                "--n_unique", str(args.n_unique),
                "--stage2_top", str(args.stage2_top),
                "--seed", str(args.seed),
                "--S", str(args.S),
                "--K", str(args.K),
                "--opt_steps", str(args.opt_steps),
                "--grad_clip_norm", str(args.grad_clip_norm),
                "--noise_anneal_final_frac", str(args.noise_anneal_final_frac),
                "--r_theta", str(args.r_theta),
                "--opt_scale_xy", str(args.opt_scale_xy),
                "--opt_scale_theta", str(args.opt_scale_theta),
                "--init_perturb_std", str(args.init_perturb_std),
                "--stage", "2",
                "--cache", str(args.cache),
                "--_stage2_worker_index", str(i),
                "--_stage2_worker_out", str(worker_out),
            ]
            if args.device is not None:
                cmd.extend(["--device", str(args.device)])
            if args.family_aware_checkpoint:
                cmd.extend(["--family_aware_checkpoint", str(args.family_aware_checkpoint)])
            elif getattr(args, "_fa_ckpt", None):
                cmd.extend(["--family_aware_checkpoint", str(args._fa_ckpt)])
            print(f"[run_bo_ic] stage2 subprocess i={i} config_id={config_id}", flush=True)
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            proc = subprocess.run(cmd, cwd=str(Path.cwd()), env=env)
            if proc.returncode != 0:
                raise SystemExit(
                    f"[run_bo_ic] Stage-2 worker failed for i={i} "
                    f"config_id={config_id} rc={proc.returncode}"
                )
            if not worker_out.exists():
                raise SystemExit(f"[run_bo_ic] missing worker output {worker_out}")
            row = json.loads(worker_out.read_text(encoding="utf-8"))

        results.append(row)
        done[config_id] = row
        _save_stage2_partial(out_dir, list(done.values()))
        print(
            f"[run_bo_ic] stage2 i={i} R5={row['metrics']['R_5']:.3f} "
            f"J={row['metrics']['mean_j_shgdp_rec_n']:.4g} "
            f"D={row['metrics']['mean_j_dev_rec_n']:.4g} "
            f"params={row['params']}",
            flush=True,
        )

    # Stable order matching diverse list.
    by_id = {str(r.get("config_id")): r for r in results}
    results = [by_id[str(e.get("config_id", f"s2_{i}"))] for i, e in enumerate(diverse)]

    decision = freeze_knee_from_stage2(results, tolerance=RECOVERY_GATE_TOLERANCE)
    stage2_path = out_dir / "stage2_results.json"
    stage2_path.write_text(json.dumps({
        "protocol_version": PROTOCOL_VERSION,
        "case": CASE_IC,
        "stage": 2,
        "K": args.K,
        "results": results,
        "decision": {
            k: v for k, v in decision.items() if k != "knee"
        },
    }, indent=2) + "\n", encoding="utf-8")

    pareto_path = out_dir / "stage2_pareto.json"
    pareto_path.write_text(json.dumps({
        "protocol_version": PROTOCOL_VERSION,
        "gated_config_ids": decision["gated_config_ids"],
        "pareto_config_ids": decision["pareto_config_ids"],
        "knee_config_id": decision["knee_config_id"],
        "paired_sensitivity": decision["paired_sensitivity"],
        "ideal_distances": decision["ideal_distances"],
        "gate_tolerance": decision["gate_tolerance"],
    }, indent=2) + "\n", encoding="utf-8")

    knee_row = decision["knee"]
    if knee_row is None:
        raise SystemExit("[run_bo_ic] Stage-2 produced no knee (empty gated/pareto set)")

    knee_params = dict(knee_row["params"])
    knee_params["lambda_cmp"] = 0.0
    knee_blob = {
        "protocol_version": PROTOCOL_VERSION,
        "case": CASE_IC,
        "bo_stage": "2",
        "best_value": None,
        "best_params": knee_params,
        "component_scales": {
            "scale_sdp": scales.scale_sdp,
            "scale_pos": scales.scale_pos,
            "scale_btl": scales.scale_btl,
            "scale_dev": scales.scale_dev,
            "scale_cmp": scales.scale_cmp,
        },
        "bo_scales": asdict(bo_scales),
        "selection_scales": asdict(selection_scales_from_fixed(bo_scales, scales)),
        "r_theta": args.r_theta,
        "grad_clip_norm": args.grad_clip_norm if args.grad_clip_norm > 0 else None,
        "noise_anneal_final_frac": args.noise_anneal_final_frac,
        "opt_scale_xy": args.opt_scale_xy,
        "opt_scale_theta": args.opt_scale_theta,
        "init_perturb_std": args.init_perturb_std,
        "init_corr_length": float(IC_FIXED_RUNTIME["init_corr_length"]),
        "apply_fp_projection": False,
        "calibration_task_ids": [t.task_id for t in tasks],
        "n_cal": args.n_cal,
        "seed": args.seed,
        "search_space": serialize_search_space_ic(),
        "knee_metrics": knee_row["metrics"],
        "stage2_results_path": str(stage2_path),
        "note": "Three-term IC knee (lambda_cmp=0). J_cmp adoption is decided separately.",
    }
    knee_path = out_dir / "knee.json"
    knee_path.write_text(json.dumps(knee_blob, indent=2) + "\n", encoding="utf-8")
    # Compatibility alias for bo_weights loaders that look for *_best.json.
    best_dir = out_dir / CASE_IC
    best_dir.mkdir(parents=True, exist_ok=True)
    (best_dir / f"{CASE_IC}_best.json").write_text(
        json.dumps(knee_blob, indent=2) + "\n", encoding="utf-8",
    )
    print(f"[run_bo_ic] froze knee -> {knee_path}", flush=True)
    return knee_path


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_experiment_config(str(Path(args.base_config).expanduser().resolve()))
    if args.device is not None:
        cfg.device = args.device
    extra = getattr(cfg, "extra", None) or {}
    fa_ckpt = (
        args.family_aware_checkpoint
        or str(getattr(cfg, "family_aware_checkpoint", "") or "")
        or str(extra.get("family_aware_checkpoint", "") or "")
    )
    if not fa_ckpt:
        raise SystemExit("--family_aware_checkpoint (or config field) is required")
    runner = BORunner(cfg, args.cache, family_aware_checkpoint=fa_ckpt)
    args._fa_ckpt = fa_ckpt
    h_e, t_e = bo_v2_cli._load_calibration(fa_ckpt, runner.fa_rt.device, fa_rt=runner.fa_rt)
    base_cfg = _base_cfg(args, runner)

    tids, scales, bo_scales = _load_or_build_ic_calibration(args, runner, h_e, t_e, base_cfg)
    tasks = _build_tasks(runner, tids, h_e, t_e, replace(base_cfg, scales=scales))
    # Attach selection scales for Stage-2 / diagnostic consistency.
    base_cfg = replace(
        base_cfg,
        scales=scales,
        selection_scales=selection_scales_from_fixed(bo_scales, scales),
    )

    if args._stage2_worker_index is not None:
        if not args._stage2_worker_out:
            raise SystemExit("--_stage2_worker_out is required with --_stage2_worker_index")
        return _run_stage2_worker(args, runner, tasks, base_cfg, scales, bo_scales)

    diverse_path = out_dir / "stage1_diverse12.json"
    if args.stage in ("both", "1"):
        diverse_path = run_stage1(args, runner, tasks, base_cfg, scales, bo_scales, out_dir)
    if args.stage in ("both", "2"):
        if not diverse_path.exists():
            raise SystemExit(f"missing Stage-1 diverse set: {diverse_path}")
        run_stage2(args, runner, tasks, base_cfg, scales, bo_scales, out_dir, diverse_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
