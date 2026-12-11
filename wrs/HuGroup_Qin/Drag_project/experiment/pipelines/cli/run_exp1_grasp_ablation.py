"""Exp.1 grasp-only SoftDP ablation: build a FRESH common pool per task with
live HG-DP verification (no dependence on reproducing a previously saved
pool's candidates -- Langevin optimization is not bit-reproducible across
processes/devices, so joining by index against an old pool is fragile).

For each task, ``build_candidates`` (family-aware fa_rt) generates the
candidate pool AND verifies every unique candidate with HG-DP exactly once
(paper-exact pool construction). The SAME unique ``se2`` geometries are then
re-scored with a grasp-only EBM's SoftDP (``ebm_softdp_no_beta``), so both
scores are compared on identical trajectories with no alignment assumption.

Writes ``exp1_v2_summary.json`` / ``exp1_v2_pools.json`` in the same schema
as ``run_exp1_v2.py`` (plus the extra ``ebm_softdp_no_beta`` score), so
``plot_exp1_v2.py --out_dir <this out_dir>`` regenerates paper Fig.2/Fig.3
with the grasp-only ablation panel/curve included automatically.

Usage:
    python -m experiment.pipelines.cli.run_exp1_grasp_ablation \\
        --base_config experiment/pipelines/pipeline_configs/core_exp.example.json \\
        --cache experiment/trajectory_cache/data/bspline_near_infeasible_full_bottle_57.pkl \\
        --family_aware_checkpoint family_aware_ebm/checkpoints/family_aware_ebm/best.pt \\
        --grasp_only_checkpoint family_aware_ebm/checkpoints/grasp_only_ebm/best.pt \\
        --tasks_from_summary experiment/results/paper/exp1_v2_mu1/exp1_v2_summary.json \\
        --out_dir experiment/results/paper/exp1_v2_mu1_grasp_ablation \\
        --S 30 --opt_steps 10 --tasks_per_worker 2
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
from experiment.lib.models.family_aware_adapter import FamilyAwareRuntime
from experiment.pipelines.experiments.bo_common import BORunner
from experiment.protocol_v2.ebm_bridge import make_local_cost_fn
from experiment.protocol_v2.exp1_v2 import (
    Exp1TaskResult,
    FrozenScale,
    build_candidates,
)
from experiment.protocol_v2.mode_index import ModeIndex, action_matrix
from experiment.protocol_v2.proposal import ProposalWeights, compute_j_pr
from experiment.protocol_v2.repair_v2 import RepairConfig

_METHODS_LIST = (
    "random", "ebm_only", "ebm_softdp_no_beta", "ebm_softdp", "sdp_plus_pose",
)
_K_LIST = (1, 3, 5, 10)


def _cal(path: str, device: torch.device) -> tuple[float, float]:
    from family_aware_ebm.utils.checkpoint import get_calibration, load_checkpoint
    ckpt = load_checkpoint(path, device)
    cal = get_calibration(ckpt, required=True)
    return float(cal["h_e"]), float(cal["t_e"])


def _task_loader(runner: BORunner, tid: str):
    from experiment.pipelines.experiments.repair_common import trajectory_row_to_trajectory
    tr = runner.trs_by_id[tid]
    tau0 = trajectory_row_to_trajectory(tr)
    grasp_ids = sorted(int(k) for k in tr["grasps"].keys())
    grasp_by_id = {gid: runner.grasp_collect._grasp_list[gid] for gid in grasp_ids}
    pos0 = torch.as_tensor(tau0.pos[0], dtype=torch.float32)
    rot0 = torch.as_tensor(tau0.rotmat[0], dtype=torch.float32)
    return grasp_by_id, grasp_ids, tau0.se2, pos0, rot0


def _rss_mb() -> float:
    import psutil
    return psutil.Process().memory_info().rss / 1e6


def _weights_cfg(runner: BORunner, args) -> tuple[ProposalWeights, RepairConfig]:
    weights = ProposalWeights(
        lambda_sdp=1.0, lambda_pos=0.3, lambda_btl=0.1, lambda_dev=0.3, lambda_cmp=0.05,
        lambda_ctl=0.02, t_s=0.5, t_p=0.5, t_b=0.3,
    )
    cfg = RepairConfig(
        weights=weights, S=args.S, K=3, opt_steps=args.opt_steps,
        lr=0.02, noise_std=0.02, n_ctrl=8, degree=3,
        mu_rg=1.0, mu_sw=1.0, t_h=0.5, tau_joint=runner.tau_joint,
        family_joints=runner.family_joints, b_pre=0.05, optimizer="langevin",
    )
    return weights, cfg


def _run_one_task(
    *,
    tid: str,
    runner: BORunner,
    fa_rt_no: FamilyAwareRuntime,
    h_e_plus: float,
    t_e_plus: float,
    h_e_no: float,
    t_e_no: float,
    weights: ProposalWeights,
    cfg: RepairConfig,
    frozen: FrozenScale,
    seed: int,
    n_random: int,
    n_optimized: int,
) -> dict:
    grasp_by_id, grasp_ids, initial_se2, pos0, rot0 = _task_loader(runner, tid)
    raw_scores, hard_results, tau0_hard_pass, unique_se2 = build_candidates(
        runner.robot, runner.obj_cmodel, grasp_by_id, grasp_ids, initial_se2, pos0, rot0,
        runner.fa_rt, runner.gf_cpu, h_e_plus, t_e_plus, weights, cfg,
        n_random=n_random, n_optimized=n_optimized,
        random_perturb_std=0.02, seed=seed,
    )
    K = len(grasp_ids)
    mode_index = ModeIndex(num_grasps=K, num_families=8)
    A = action_matrix(mode_index, cfg.mu_rg, cfg.mu_sw, dtype=torch.float64)
    cost_no = make_local_cost_fn(fa_rt_no, runner.gf_cpu, grasp_ids, pos0, rot0, h_e_no, t_e_no)
    n_int = cfg.n_ctrl - 2
    ctrl0 = torch.zeros(cfg.n_ctrl, 3, dtype=torch.float64)  # unused beyond shape for J_dev, which we discard
    dummy_delta = torch.zeros(n_int, 3, dtype=torch.float64)

    rng = np.random.default_rng(seed + 777)
    pool_entries = []
    for i, se2 in enumerate(unique_se2):
        s_values = np.linspace(0.0, 1.0, se2.shape[0])
        p_bar = torch.as_tensor(se2, dtype=torch.float64)
        _, terms_no = compute_j_pr(p_bar, s_values, cost_no, A, ctrl0, dummy_delta, weights)
        hres = hard_results[i]
        z_pos = frozen.z("j_pos", raw_scores[i]["j_pos"])
        z_sdp = frozen.z("j_sdp", raw_scores[i]["j_sdp"])
        pool_entries.append({
            "proposal_id": f"{tid}_p{i}",
            "scores": {
                "random": float(rng.random()),
                "ebm_only": float(raw_scores[i]["j_pos"]),
                "ebm_softdp": float(raw_scores[i]["j_sdp"]),
                "ebm_softdp_no_beta": float(terms_no.j_sdp),
                "sdp_plus_pose": float(z_sdp + z_pos),
            },
            "j_shgdp": float(hres.j_shgdp) if hres.hard_pass else float("inf"),
            "hard_pass": bool(hres.hard_pass),
            "n_rg_bar": hres.n_rg_bar,
            "n_sw_bar": hres.n_sw_bar,
            "n_rg_star": hres.n_rg_star,
            "n_sw_star": hres.n_sw_star,
            "log_n_paths_by_k": None,
            "log_n_paths_total": None,
        })
    return {
        "task_id": tid,
        "initial_hard_pass": bool(tau0_hard_pass),
        "pool": pool_entries,
    }


def _run_worker(args) -> None:
    cfg = load_experiment_config(str(Path(args.base_config).expanduser().resolve()))
    if args.device is not None:
        cfg.device = args.device
    runner = BORunner(cfg, args.cache, family_aware_checkpoint=args.family_aware_checkpoint)
    h_e_plus, t_e_plus = _cal(args.family_aware_checkpoint, runner.fa_rt.device)
    go = str(Path(args.grasp_only_checkpoint).resolve())
    fa_rt_no = FamilyAwareRuntime.from_checkpoint(go, device=runner.fa_rt.device)
    h_e_no, t_e_no = _cal(go, runner.fa_rt.device)
    weights, base_cfg = _weights_cfg(runner, args)
    frozen = FrozenScale(**json.loads(args._worker_frozen_scale))

    task_ids = json.loads(args._worker_task_ids)
    out_path = Path(args._worker_out_file)
    done: list[dict] = []

    def flush():
        out_path.write_text(json.dumps(done))

    for i, tid in enumerate(task_ids):
        seed = args.seed + args._worker_seed_offset + i
        t0 = time.perf_counter()
        result = _run_one_task(
            tid=tid, runner=runner, fa_rt_no=fa_rt_no,
            h_e_plus=h_e_plus, t_e_plus=t_e_plus, h_e_no=h_e_no, t_e_no=t_e_no,
            weights=weights, cfg=base_cfg, frozen=frozen, seed=seed,
            n_random=args.n_random, n_optimized=args.n_optimized,
        )
        done.append(result)
        flush()
        print(
            f"[grasp_ablation:worker] {tid} n={len(result['pool'])} "
            f"n_hard_pass={sum(1 for e in result['pool'] if e['hard_pass'])} "
            f"({time.perf_counter() - t0:.1f}s) rss={_rss_mb():.0f}MB",
            flush=True,
        )
        if _rss_mb() > args.max_rss_mb:
            print("[grasp_ablation:worker] RSS high; stopping early", flush=True)
            break


def _spawn(args, task_ids: list[str], frozen: FrozenScale, out_dir: Path) -> list[dict]:
    results: list[dict] = []
    remaining = list(task_ids)
    seed_offset = 0
    batch_idx = 0
    while remaining:
        batch = remaining[: args.tasks_per_worker]
        batch_idx += 1
        out_file = out_dir / f"_batch{batch_idx}.json"
        cmd = [
            sys.executable, "-m", "experiment.pipelines.cli.run_exp1_grasp_ablation",
            "--base_config", args.base_config,
            "--cache", args.cache,
            "--family_aware_checkpoint", args.family_aware_checkpoint,
            "--grasp_only_checkpoint", args.grasp_only_checkpoint,
            "--out_dir", str(out_dir),
            "--n_random", str(args.n_random),
            "--n_optimized", str(args.n_optimized),
            "--seed", str(args.seed),
            "--S", str(args.S),
            "--opt_steps", str(args.opt_steps),
            "--tasks_per_worker", str(args.tasks_per_worker),
            "--max_rss_mb", str(args.max_rss_mb),
            "--_worker_task_ids", json.dumps(batch),
            "--_worker_out_file", str(out_file),
            "--_worker_seed_offset", str(seed_offset),
            "--_worker_frozen_scale", json.dumps(dataclasses.asdict(frozen)),
        ]
        if args.device:
            cmd += ["--device", args.device]
        print(f"[grasp_ablation] spawn batch {batch_idx}: {batch}", flush=True)
        subprocess.run(cmd, check=True)
        batch_done = json.loads(out_file.read_text()) if out_file.exists() else []
        results.extend(batch_done)
        n_done = len(batch_done)
        seed_offset += n_done
        remaining = remaining[n_done:]
        if n_done == 0:
            raise RuntimeError(f"empty batch {batch_idx}")
    return results


def _aggregate(task_results: list[Exp1TaskResult]) -> dict:
    import experiment.protocol_v2.exp1_metrics as m
    from experiment.protocol_v2.stats import bootstrap_ci

    all_pool = [e for r in task_results for e in r.pool]
    per_method: dict[str, dict] = {}
    for method in _METHODS_LIST:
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


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Exp.1 grasp-only SoftDP ablation (fresh pool + live HG-DP)")
    p.add_argument("--base_config", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--family_aware_checkpoint", required=True)
    p.add_argument(
        "--grasp_only_checkpoint",
        default="family_aware_ebm/checkpoints/grasp_only_ebm/best.pt",
    )
    p.add_argument(
        "--tasks_from_summary", default=None,
        help="Reuse the test task_ids and frozen_scale from an existing exp1_v2_summary.json",
    )
    p.add_argument("--out_dir", required=True)
    p.add_argument("--n_random", type=int, default=4)
    p.add_argument("--n_optimized", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--S", type=int, default=30)
    p.add_argument("--opt_steps", type=int, default=10)
    p.add_argument("--device", default=None)
    p.add_argument("--tasks_per_worker", type=int, default=2)
    p.add_argument("--max_rss_mb", type=float, default=10000.0)
    p.add_argument("--_worker_task_ids", default=None, help=argparse.SUPPRESS)
    p.add_argument("--_worker_out_file", default=None, help=argparse.SUPPRESS)
    p.add_argument("--_worker_seed_offset", type=int, default=0, help=argparse.SUPPRESS)
    p.add_argument("--_worker_frozen_scale", default=None, help=argparse.SUPPRESS)
    return p


def main() -> None:
    args = _parser().parse_args()
    if args._worker_task_ids:
        _run_worker(args)
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    src_summary = json.loads(Path(args.tasks_from_summary).read_text())
    task_ids = list(src_summary["task_ids"])
    frozen = FrozenScale(**src_summary["frozen_scale"])
    print(f"[grasp_ablation] {len(task_ids)} tasks from {args.tasks_from_summary}", flush=True)
    print(f"[grasp_ablation] reusing frozen scale: {frozen}", flush=True)

    t0 = time.perf_counter()
    batch_results = _spawn(args, task_ids, frozen, out_dir)
    from experiment.protocol_v2.exp1_metrics import PoolEntry
    task_results = [
        Exp1TaskResult(
            task_id=r["task_id"], initial_hard_pass=r["initial_hard_pass"],
            pool=[PoolEntry(**e) for e in r["pool"]],
        )
        for r in batch_results
    ]
    elapsed = time.perf_counter() - t0

    summary = _aggregate(task_results)
    summary["elapsed_sec"] = elapsed
    summary["task_ids"] = task_ids
    summary["calibration_task_ids"] = src_summary.get("calibration_task_ids", [])
    summary["frozen_scale"] = dataclasses.asdict(frozen)
    summary["grasp_only_checkpoint"] = str(Path(args.grasp_only_checkpoint).resolve())
    summary["rescored_from"] = args.tasks_from_summary
    summary["methods_list"] = list(_METHODS_LIST)
    summary["mode"] = "fresh_common_pool_with_hgdp"

    (out_dir / "exp1_v2_summary.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "exp1_v2_pools.json").write_text(json.dumps(batch_results, indent=2))
    print(f"[grasp_ablation] done in {elapsed:.1f}s -> {out_dir}", flush=True)
    for method in ("ebm_only", "ebm_softdp_no_beta", "ebm_softdp", "sdp_plus_pose"):
        s = summary["methods"][method]
        print(
            f"  {method}: rho={s['spearman_rho_mean']:.4f} kappa={s['kendall_tau_mean']:.4f} "
            f"H_K={s['H_K_mean']} G_K={[round(x, 2) for x in s['G_K_mean']]}",
            flush=True,
        )


if __name__ == "__main__":
    main()
