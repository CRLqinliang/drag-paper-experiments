"""CLI for the j_shgdp_v1 Exp.1 common-pool consistency experiment
(protocol_v2).

Reuses ``bo_common.BORunner``'s WRS/robot/EBM/cache loading (same pattern
as ``run_bo_v2.py``), builds one common proposal pool per task via
``experiment.protocol_v2.exp1_v2.build_common_pool_for_task``, and
aggregates every task's pool with ``experiment.protocol_v2.exp1_metrics``
-- this is the real experiment driver ``consistency.py`` (the legacy
J_SDP/J_pose/J_bal version) is being superseded by; see
``experiment/protocol_v2/README.md`` migration item 1. It is a NEW file
rather than an edit to ``consistency.py`` because the two use materially
different pool-construction/scoring conventions (this one is
paper-native ``J_pos``/``J_sdp``/``J_pr`` + live HG-DP verification per
``protocol_v2``), matching how ``run_bo_v2.py`` was added next to
(not written into) ``bo_common.py``.

Memory-safety design (same investigation/rationale as ``run_bo_v2.py``'s
module docstring -- see also README "Update 12"): building a task's common
pool calls ``langevin_search`` with 5 DIFFERENT ``ProposalWeights``
variants (``_optimizer_variants``) plus random perturbations, and this
kind of varying-parameter repeated WRS IK/collision-check load grows this
process's RSS by roughly 100-300 MB per task and is not reclaimed by
``malloc_trim`` (near-certainly native Panda3D/ODE/bullet allocations
inside WRS, not a Python-level leak). So both the calibration-task pass
(fitting ``FrozenScale``) and the test-task pass run in bounded batches of
``--tasks_per_worker`` inside fresh subprocess workers, restarting between
batches so the OS reclaims the growth; a defensive ``--max_rss_mb``
circuit breaker stops a worker early (its finished tasks are already
written to disk) as a second line of defense.

Usage:
    python -m experiment.pipelines.cli.run_exp1_v2 \\
        --base_config experiment/pipelines/pipeline_configs/core_exp.example.json \\
        --n_tasks 20 --n_random 4 --n_optimized 4 \\
        --out_dir experiment/results/paper/exp1_v2
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from experiment.lib.core.config import load_experiment_config
from experiment.pipelines.experiments.bo_common import BORunner
from experiment.pipelines.experiments.repair_common import trajectory_row_to_trajectory
from experiment.protocol_v2 import exp1_metrics as m
from experiment.protocol_v2.exp1_v2 import (
    Exp1TaskResult,
    FrozenScale,
    build_candidates,
    build_common_pool_for_task,
    frozen_scale_from_raw,
)
from experiment.protocol_v2.exp1_metrics import PoolEntry
from experiment.protocol_v2.proposal import ProposalWeights
from experiment.protocol_v2.repair_v2 import RepairConfig
from experiment.protocol_v2.stats import bootstrap_ci

_DEFAULT_CACHE = "experiment/trajectory_cache/data/bspline_near_infeasible_smoke_bottle_57.pkl"
_METHODS = (
    "random", "ebm_only", "ebm_softdp", "btl_only", "bal_only",
    "sdp_plus_pose", "sdp_plus_pose_plus_btl", "sdp_plus_pose_plus_bal", "full_pr",
)
_K_LIST = (1, 3, 5, 10)


def _load_calibration(checkpoint_path: str, device: torch.device) -> tuple[float, float]:
    from family_aware_ebm.utils.checkpoint import get_calibration, load_checkpoint
    ckpt = load_checkpoint(checkpoint_path, device)
    cal = get_calibration(ckpt, required=True)
    return float(cal["h_e"]), float(cal["t_e"])


def _select_tasks(all_tids: list[str], n: int, seed: int) -> list[str]:
    import random
    tids = list(all_tids)
    random.Random(seed).shuffle(tids)
    return tids[:n]


def _load_all_trajectory_ids(cache_path: str) -> list[str]:
    """Task-ID selection only needs the cache blob's trajectory list, not a
    full WRS robot/EBM load -- avoids paying that ~20-40s/~2GB setup cost
    in the driver process for something ``BORunner.__init__`` normally
    bundles it with."""
    from experiment.lib.io.exp1_precomputed import load_any_cache
    blob = load_any_cache(Path(cache_path).expanduser().resolve())
    return [str(t.get("trajectory_id", "")) for t in (blob.get("trajectories") or [])]


def _task_loader(runner: BORunner, tid: str):
    """Load one task's (grasp_by_id, grasp_ids, initial_se2, pos0, rot0)
    from the already-loaded ``BORunner`` cache."""
    tr = runner.trs_by_id[tid]
    tau0 = trajectory_row_to_trajectory(tr)
    grasp_ids = sorted(int(k) for k in tr["grasps"].keys())
    grasp_by_id = {gid: runner.grasp_collect._grasp_list[gid] for gid in grasp_ids}
    pos0 = torch.as_tensor(tau0.pos[0], dtype=torch.float32)
    rot0 = torch.as_tensor(tau0.rotmat[0], dtype=torch.float32)
    return grasp_by_id, grasp_ids, tau0.se2, pos0, rot0


def _aggregate(task_results: list[Exp1TaskResult]) -> dict:
    all_pool = [e for r in task_results for e in r.pool]
    per_method: dict[str, dict] = {}
    for method in _METHODS:
        rhos, taus = [], []
        for r in task_results:
            if not r.pool:
                continue
            rho, tau = m.rank_correlation(r.pool, method)
            if rho is not None:
                rhos.append(rho)
            if tau is not None:
                taus.append(tau)
        sweeps = [m.k_sweep(r.pool, method, _K_LIST) for r in task_results if r.pool]
        h_k_mean = [float(np.nanmean([s["H_K"][ki] for s in sweeps])) for ki in range(len(_K_LIST))] if sweeps else [float("nan")] * len(_K_LIST)
        s_k_mean = [float(np.nanmean([s["S_K"][ki] for s in sweeps])) for ki in range(len(_K_LIST))] if sweeps else [float("nan")] * len(_K_LIST)
        g_k_finite = [
            [s["G_K"][ki] for s in sweeps if np.isfinite(s["G_K"][ki])]
            for ki in range(len(_K_LIST))
        ]
        g_k_mean = [float(np.mean(vals)) if vals else float("nan") for vals in g_k_finite]
        auroc, ap = m.hard_pass_auroc_ap(all_pool, method)
        rho_point, rho_ci = bootstrap_ci(rhos)
        tau_point, tau_ci = bootstrap_ci(taus)
        per_method[method] = {
            "spearman_rho_mean": rho_point, "spearman_rho_ci95": rho_ci,
            "kendall_tau_mean": tau_point, "kendall_tau_ci95": tau_ci,
            "n_tasks_with_rank_corr": len(rhos),
            "hard_pass_auroc": auroc, "hard_pass_ap": ap,
            "k_list": list(_K_LIST), "H_K_mean": h_k_mean, "S_K_mean": s_k_mean, "G_K_mean": g_k_mean,
        }
    return {
        "n_tasks": len(task_results),
        "n_tasks_initial_hard_pass": sum(1 for r in task_results if r.initial_hard_pass),
        "n_pool_entries_total": len(all_pool),
        "n_pool_entries_hard_pass": sum(1 for e in all_pool if e.hard_pass),
        "methods": per_method,
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="j_shgdp_v1 Exp.1 common-pool consistency")
    p.add_argument("--base_config", required=True)
    p.add_argument("--cache", default=_DEFAULT_CACHE)
    p.add_argument("--family_aware_checkpoint", default=None)
    p.add_argument("--n_tasks", type=int, default=20)
    p.add_argument(
        "--n_calibration_tasks", type=int, default=5,
        help=(
            "Disjoint task set used only to fit the frozen z-score scale "
            "(paper: 'a fixed validation-set scale, which is frozen for "
            "the test proposal pools'); set to 0 to fall back to an "
            "in-pool z-score per test task instead (documented fallback, "
            "e.g. for tiny smoke runs where a separate calibration set "
            "isn't worth the extra HG-DP calls)."
        ),
    )
    p.add_argument("--n_random", type=int, default=4)
    p.add_argument("--n_optimized", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--S", type=int, default=8, help="B-spline control points")
    p.add_argument("--opt_steps", type=int, default=10)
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
        "--tasks_per_worker", type=int, default=3,
        help=(
            "Process this many tasks per subprocess, then restart a fresh "
            "subprocess for the next batch (memory-safety design, see "
            "module docstring). Set to >= max(n_tasks, n_calibration_tasks) "
            "to disable batching (single process, NOT recommended at full "
            "scale)."
        ),
    )
    p.add_argument(
        "--max_rss_mb", type=float, default=14000.0,
        help="Defensive per-worker circuit breaker, same semantics as run_bo_v2.py.",
    )
    p.add_argument("--_worker_role", choices=("calibration", "test"), default=None, help=argparse.SUPPRESS)
    p.add_argument("--_worker_task_ids", default=None, help=argparse.SUPPRESS)
    p.add_argument("--_worker_out_file", default=None, help=argparse.SUPPRESS)
    p.add_argument("--_worker_frozen_scale", default=None, help=argparse.SUPPRESS)
    p.add_argument("--_worker_seed_offset", type=int, default=0, help=argparse.SUPPRESS)
    return p


def _load_runner_and_calibration(args) -> tuple[BORunner, float, float]:
    cfg = load_experiment_config(str(Path(args.base_config).expanduser().resolve()))
    if args.device is not None:
        cfg.device = args.device
    fa_ckpt = args.family_aware_checkpoint or str(getattr(cfg, "family_aware_checkpoint", "") or "")
    if not fa_ckpt:
        raise SystemExit("--family_aware_checkpoint (or config field) is required")
    runner = BORunner(cfg, args.cache, family_aware_checkpoint=fa_ckpt)
    h_e, t_e = _load_calibration(fa_ckpt, runner.fa_rt.device)
    print(f"[run_exp1_v2] loaded calibration h_e={h_e:.4f} t_e={t_e:.4f}", flush=True)
    return runner, h_e, t_e


def _base_cfg_and_weights(runner: BORunner, args) -> tuple[ProposalWeights, RepairConfig]:
    weights = ProposalWeights(
        lambda_sdp=1.0, lambda_pos=0.3, lambda_btl=0.1, lambda_dev=0.3, lambda_cmp=0.05,
        lambda_ctl=0.02, t_s=0.5, t_p=0.5, t_b=0.3,
    )
    base_cfg = RepairConfig(
        weights=weights, S=args.S, K=3, opt_steps=args.opt_steps,
        lr=0.02, noise_std=0.02, n_ctrl=8, degree=3,
        mu_rg=1.0, mu_sw=1.0, t_h=0.5, tau_joint=runner.tau_joint,
        family_joints=runner.family_joints, b_pre=0.05, optimizer="langevin",
    )
    return weights, base_cfg


def _rss_mb() -> float:
    import psutil
    return psutil.Process().memory_info().rss / 1e6


def _effective_max_rss_mb(args) -> float:
    """Allow a live bump via ``{out_dir}/max_rss_mb.override`` without restarting the driver."""
    override = Path(args.out_dir) / "max_rss_mb.override"
    if override.exists():
        try:
            return float(override.read_text(encoding="utf-8").strip().split()[0])
        except (ValueError, OSError, IndexError):
            pass
    return float(args.max_rss_mb)


def _run_worker(args) -> None:
    """Process ``args._worker_task_ids`` (JSON list) for the given role,
    writing incremental results to ``args._worker_out_file`` as each task
    finishes (so a killed/circuit-broken worker never loses already-done
    tasks), then exit. See module docstring for the memory-safety design.
    """
    runner, h_e, t_e = _load_runner_and_calibration(args)
    weights, base_cfg = _base_cfg_and_weights(runner, args)
    task_ids = json.loads(args._worker_task_ids)
    out_path = Path(args._worker_out_file)
    done: list[dict] = []

    def flush():
        out_path.write_text(json.dumps(done))

    for i, tid in enumerate(task_ids):
        grasp_by_id, grasp_ids, initial_se2, pos0, rot0 = _task_loader(runner, tid)
        seed = args.seed + args._worker_seed_offset + i
        t0 = time.perf_counter()
        if args._worker_role == "calibration":
            raw_scores, _hard, _tau0_pass, _se2 = build_candidates(
                runner.robot, runner.obj_cmodel, grasp_by_id, grasp_ids, initial_se2, pos0, rot0,
                runner.fa_rt, runner.gf_cpu, h_e, t_e, weights, base_cfg,
                n_random=args.n_random, n_optimized=args.n_optimized,
                random_perturb_std=0.02, seed=seed,
            )
            done.append({
                "task_id": tid,
                "j_pos": [s["j_pos"] for s in raw_scores],
                "j_sdp": [s["j_sdp"] for s in raw_scores],
                "j_btl": [s["j_btl"] for s in raw_scores],
                "j_bal": [s["j_bal"] for s in raw_scores],
            })
        else:
            frozen_scale = FrozenScale(**json.loads(args._worker_frozen_scale)) if args._worker_frozen_scale else None
            result = build_common_pool_for_task(
                tid, runner.robot, runner.obj_cmodel, grasp_by_id, grasp_ids, initial_se2,
                pos0, rot0, runner.fa_rt, runner.gf_cpu, h_e, t_e, weights, base_cfg,
                n_random=args.n_random, n_optimized=args.n_optimized, seed=seed,
                frozen_scale=frozen_scale,
            )
            done.append({
                "task_id": result.task_id, "initial_hard_pass": result.initial_hard_pass,
                "pool": [
                    {
                        "proposal_id": e.proposal_id, "scores": e.scores,
                        "j_shgdp": e.j_shgdp, "hard_pass": e.hard_pass,
                        "n_rg_bar": e.n_rg_bar, "n_sw_bar": e.n_sw_bar,
                        "n_rg_star": e.n_rg_star, "n_sw_star": e.n_sw_star,
                        "log_n_paths_by_k": list(e.log_n_paths_by_k) if e.log_n_paths_by_k is not None else None,
                        "log_n_paths_total": e.log_n_paths_total,
                    }
                    for e in result.pool
                ],
            })
        flush()
        rss_mb = _rss_mb()
        max_rss = _effective_max_rss_mb(args)
        print(
            f"[run_exp1_v2:worker:{args._worker_role}] task {i+1}/{len(task_ids)} {tid} "
            f"({time.perf_counter()-t0:.1f}s) rss={rss_mb:.0f}MB",
            flush=True,
        )
        if rss_mb > max_rss:
            print(
                f"[run_exp1_v2:worker] RSS {rss_mb:.0f}MB > --max_rss_mb {max_rss:.0f}MB; "
                f"stopping this worker early after {i+1}/{len(task_ids)} tasks (driver will spawn "
                f"a fresh one for the rest).",
                flush=True,
            )
            break


def _spawn_worker_batches(args, role: str, task_ids: list[str], frozen_scale: FrozenScale | None, out_dir: Path) -> list[dict]:
    """Split ``task_ids`` into ``--tasks_per_worker``-sized batches, spawn
    one fresh subprocess per batch (retrying any batch a circuit-broken
    worker only partially completed), and return every task's result dict
    (calibration: raw score lists; test: pool dump) in the original order.
    """
    results_by_tid: dict[str, dict] = {}
    remaining = list(task_ids)
    batch_num = 0
    seed_offset = 0
    while remaining:
        batch = remaining[: args.tasks_per_worker]
        batch_num += 1
        out_file = out_dir / f"_{role}_batch{batch_num}.json"
        print(f"[run_exp1_v2] spawning {role} worker batch {batch_num}: {len(batch)} tasks {batch}", flush=True)
        cmd = [
            sys.executable, "-m", "experiment.pipelines.cli.run_exp1_v2",
            "--base_config", args.base_config, "--cache", args.cache,
            "--n_tasks", str(args.n_tasks), "--n_calibration_tasks", str(args.n_calibration_tasks),
            "--n_random", str(args.n_random), "--n_optimized", str(args.n_optimized),
            "--seed", str(args.seed), "--S", str(args.S), "--opt_steps", str(args.opt_steps),
            "--out_dir", str(out_dir), "--tasks_per_worker", str(args.tasks_per_worker),
            "--max_rss_mb", str(args.max_rss_mb),
            "--_worker_role", role, "--_worker_task_ids", json.dumps(batch),
            "--_worker_out_file", str(out_file), "--_worker_seed_offset", str(seed_offset),
        ]
        if args.family_aware_checkpoint:
            cmd += ["--family_aware_checkpoint", args.family_aware_checkpoint]
        if args.device:
            cmd += ["--device", args.device]
        if frozen_scale is not None:
            cmd += ["--_worker_frozen_scale", json.dumps(dataclasses.asdict(frozen_scale))]
        result = subprocess.run(cmd)
        if result.returncode != 0:
            raise SystemExit(f"[run_exp1_v2] {role} worker batch {batch_num} exited with code {result.returncode}")
        batch_results = json.loads(out_file.read_text()) if out_file.exists() else []
        for r in batch_results:
            results_by_tid[r["task_id"]] = r
        n_done_this_batch = len(batch_results)
        seed_offset += n_done_this_batch
        remaining = remaining[n_done_this_batch:]  # circuit-broken workers may finish < len(batch)
    return [results_by_tid[tid] for tid in task_ids]


def main() -> None:
    args = _build_parser().parse_args()
    if args._worker_role is not None:
        _run_worker(args)
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Driver: task selection only (cheap; no WRS robot/EBM loading needed
    # here -- that only happens inside the batch worker subprocesses).
    all_tids = _load_all_trajectory_ids(args.cache)
    all_selected = _select_tasks(all_tids, args.n_tasks + args.n_calibration_tasks, args.seed)
    calib_tids = all_selected[: args.n_calibration_tasks]
    tids = all_selected[args.n_calibration_tasks:]
    print(f"[run_exp1_v2] {len(calib_tids)} calibration tasks: {calib_tids}")
    print(f"[run_exp1_v2] {len(tids)} test tasks: {tids}")

    t0 = time.perf_counter()
    frozen_scale = None
    if calib_tids:
        calib_results = _spawn_worker_batches(args, "calibration", calib_tids, None, out_dir)
        all_pos = [v for r in calib_results for v in r["j_pos"]]
        all_sdp = [v for r in calib_results for v in r["j_sdp"]]
        all_btl = [v for r in calib_results for v in r["j_btl"]]
        all_bal = [v for r in calib_results for v in r.get("j_bal", [])]
        frozen_scale = frozen_scale_from_raw(all_pos, all_sdp, all_btl, all_bal)
        print(f"[run_exp1_v2] fit frozen scale on {len(calib_tids)} calibration tasks: {frozen_scale}", flush=True)

    test_results = _spawn_worker_batches(args, "test", tids, frozen_scale, out_dir)
    task_results = [
        Exp1TaskResult(
            task_id=r["task_id"], initial_hard_pass=r["initial_hard_pass"],
            pool=[PoolEntry(**e) for e in r["pool"]],
        )
        for r in test_results
    ]
    elapsed = time.perf_counter() - t0

    summary = _aggregate(task_results)
    summary["elapsed_sec"] = elapsed
    summary["task_ids"] = tids
    summary["calibration_task_ids"] = calib_tids
    summary["frozen_scale"] = dataclasses.asdict(frozen_scale) if frozen_scale is not None else None

    (out_dir / "exp1_v2_summary.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "exp1_v2_pools.json").write_text(json.dumps(test_results, indent=2))
    print(f"[run_exp1_v2] done in {elapsed:.1f}s -> {out_dir / 'exp1_v2_summary.json'}")


if __name__ == "__main__":
    main()
