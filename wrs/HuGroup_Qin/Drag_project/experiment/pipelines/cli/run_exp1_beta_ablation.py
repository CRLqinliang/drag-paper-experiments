"""CLI: Exp.1 common-pool β ablation (+β family-aware vs −β grasp-only).

Regenerates the same candidate geometries as the saved Exp.1 pool (same
seeds / Langevin variants, family-aware EBM for proposal generation),
skips HG-DP, scores SoftDP with both checkpoints, and joins hard metrics
from ``exp1_v2_pools_with_counts.json``.

Usage:
    python -m experiment.pipelines.cli.run_exp1_beta_ablation \\
        --base_config experiment/pipelines/pipeline_configs/core_exp.example.json \\
        --cache experiment/trajectory_cache/data/bspline_near_infeasible_smoke_bottle_57.pkl \\
        --pools_json experiment/results/paper/exp1_v2/exp1_v2_pools_with_counts.json \\
        --grasp_only_checkpoint family_aware_ebm/checkpoints/grasp_only_ebm/best.pt \\
        --out_dir experiment/results/paper/exp1_beta_ablation
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

from experiment.lib.core.config import load_experiment_config
from experiment.lib.models.family_aware_adapter import FamilyAwareRuntime
from experiment.pipelines.experiments.bo_common import BORunner
from experiment.pipelines.experiments.repair_common import trajectory_row_to_trajectory
from experiment.protocol_v2.exp1_beta_ablation import (
    AblationEntry,
    aggregate_ablation,
    dump_task_entries,
    load_saved_pools,
    rescore_task_against_pool,
    write_ablation_tex,
)
from experiment.protocol_v2.proposal import ProposalWeights
from experiment.protocol_v2.repair_v2 import RepairConfig
from family_aware_ebm.utils.checkpoint import get_calibration, load_checkpoint

_DEFAULT_CACHE = "experiment/trajectory_cache/data/bspline_near_infeasible_smoke_bottle_57.pkl"
_DEFAULT_POOLS = "experiment/results/paper/exp1_v2/exp1_v2_pools_with_counts.json"
_DEFAULT_GRASP_ONLY = "family_aware_ebm/checkpoints/grasp_only_ebm/best.pt"


def _cal(ckpt_path: str, device: torch.device) -> tuple[float, float]:
    ckpt = load_checkpoint(ckpt_path, device)
    cal = get_calibration(ckpt, required=True)
    return float(cal["h_e"]), float(cal["t_e"])


def _task_loader(runner: BORunner, tid: str):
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


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Exp.1 β ablation on common pool")
    p.add_argument("--base_config", required=True)
    p.add_argument("--cache", default=_DEFAULT_CACHE)
    p.add_argument("--pools_json", default=_DEFAULT_POOLS)
    p.add_argument("--family_aware_checkpoint", default=None)
    p.add_argument("--grasp_only_checkpoint", default=_DEFAULT_GRASP_ONLY)
    p.add_argument("--out_dir", default="experiment/results/paper/exp1_beta_ablation")
    p.add_argument("--n_random", type=int, default=4)
    p.add_argument("--n_optimized", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--S", type=int, default=8)
    p.add_argument("--opt_steps", type=int, default=10)
    p.add_argument("--device", default=None)
    p.add_argument("--tasks_per_worker", type=int, default=2)
    p.add_argument("--max_rss_mb", type=float, default=8000.0)
    p.add_argument("--match_rel_tol", type=float, default=0.05)
    p.add_argument("--_worker_task_ids", default=None, help=argparse.SUPPRESS)
    p.add_argument("--_worker_out_file", default=None, help=argparse.SUPPRESS)
    p.add_argument("--_worker_seed_offset", type=int, default=0, help=argparse.SUPPRESS)
    return p


def _weights_and_cfg(runner: BORunner, args) -> tuple[ProposalWeights, RepairConfig]:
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


def _run_worker(args) -> None:
    cfg = load_experiment_config(str(Path(args.base_config).expanduser().resolve()))
    if args.device is not None:
        cfg.device = args.device
    fa_ckpt = args.family_aware_checkpoint or str(getattr(cfg, "family_aware_checkpoint", "") or "")
    if not fa_ckpt:
        raise SystemExit("family_aware_checkpoint required")
    go_ckpt = str(Path(args.grasp_only_checkpoint).expanduser().resolve())

    runner = BORunner(cfg, args.cache, family_aware_checkpoint=fa_ckpt)
    h_e_plus, t_e_plus = _cal(fa_ckpt, runner.fa_rt.device)
    fa_rt_no = FamilyAwareRuntime.from_checkpoint(go_ckpt, device=runner.fa_rt.device)
    h_e_no, t_e_no = _cal(go_ckpt, runner.fa_rt.device)
    print(
        f"[beta_ablation] +β h_e={h_e_plus:.4f} t_e={t_e_plus:.4f} | "
        f"−β h_e={h_e_no:.4f} t_e={t_e_no:.4f}",
        flush=True,
    )

    weights, base_cfg = _weights_and_cfg(runner, args)
    pools = load_saved_pools(Path(args.pools_json))
    task_ids = json.loads(args._worker_task_ids)
    out_path = Path(args._worker_out_file)
    done: list[dict] = []

    def flush():
        out_path.write_text(json.dumps(done))

    for i, tid in enumerate(task_ids):
        if tid not in pools:
            raise SystemExit(f"task {tid} missing from pools JSON")
        grasp_by_id, grasp_ids, initial_se2, pos0, rot0 = _task_loader(runner, tid)
        seed = args.seed + args._worker_seed_offset + i
        t0 = time.perf_counter()
        entries = rescore_task_against_pool(
            task_id=tid,
            pool_entries=pools[tid],
            grasp_by_id=grasp_by_id,
            grasp_ids=grasp_ids,
            initial_se2=initial_se2,
            pos0=pos0,
            rot0=rot0,
            fa_rt_plus=runner.fa_rt,
            fa_rt_no=fa_rt_no,
            grasp_feat_cpu=runner.gf_cpu,
            h_e_plus=h_e_plus,
            t_e_plus=t_e_plus,
            h_e_no=h_e_no,
            t_e_no=t_e_no,
            weights=weights,
            cfg=base_cfg,
            seed=seed,
            n_random=args.n_random,
            n_optimized=args.n_optimized,
            match_rel_tol=args.match_rel_tol,
        )
        match_frac = float(sum(1 for e in entries if e.match_ok) / max(len(entries), 1))
        done.append({
            "task_id": tid,
            "entries": [
                {**e.__dict__} for e in entries
            ],
            "match_frac": match_frac,
            "elapsed_sec": time.perf_counter() - t0,
        })
        flush()
        print(
            f"[beta_ablation:worker] {tid} n={len(entries)} match={match_frac:.2f} "
            f"({done[-1]['elapsed_sec']:.1f}s) rss={_rss_mb():.0f}MB",
            flush=True,
        )
        if _rss_mb() > args.max_rss_mb:
            print(
                f"[beta_ablation:worker] RSS {_rss_mb():.0f}MB > {args.max_rss_mb}; stopping early",
                flush=True,
            )
            break


def _spawn(args, task_ids: list[str], out_dir: Path) -> list[dict]:
    results: list[dict] = []
    seed_offset = 0
    remaining = list(task_ids)
    batch_idx = 0
    while remaining:
        batch = remaining[: args.tasks_per_worker]
        batch_idx += 1
        out_file = out_dir / f"_batch{batch_idx}.json"
        cmd = [
            sys.executable, "-m", "experiment.pipelines.cli.run_exp1_beta_ablation",
            "--base_config", args.base_config,
            "--cache", args.cache,
            "--pools_json", args.pools_json,
            "--grasp_only_checkpoint", args.grasp_only_checkpoint,
            "--out_dir", str(out_dir),
            "--n_random", str(args.n_random),
            "--n_optimized", str(args.n_optimized),
            "--seed", str(args.seed),
            "--S", str(args.S),
            "--opt_steps", str(args.opt_steps),
            "--tasks_per_worker", str(args.tasks_per_worker),
            "--max_rss_mb", str(args.max_rss_mb),
            "--match_rel_tol", str(args.match_rel_tol),
            "--_worker_task_ids", json.dumps(batch),
            "--_worker_out_file", str(out_file),
            "--_worker_seed_offset", str(seed_offset),
        ]
        if args.family_aware_checkpoint:
            cmd += ["--family_aware_checkpoint", args.family_aware_checkpoint]
        if args.device:
            cmd += ["--device", args.device]
        print(f"[beta_ablation] spawn batch {batch_idx}: {batch}", flush=True)
        subprocess.run(cmd, check=True)
        batch_done = json.loads(out_file.read_text()) if out_file.exists() else []
        results.extend(batch_done)
        n_done = len(batch_done)
        seed_offset += n_done
        remaining = remaining[n_done:]
        if n_done == 0:
            raise RuntimeError(f"batch {batch_idx} produced no results")
    return results


def main() -> None:
    args = _build_parser().parse_args()
    if args._worker_task_ids:
        _run_worker(args)
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pools = load_saved_pools(Path(args.pools_json))
    # Preserve Exp.1 task order from summary if available; else pools order.
    summary_path = Path(args.pools_json).with_name("exp1_v2_summary.json")
    if summary_path.exists():
        task_ids = list(json.loads(summary_path.read_text())["task_ids"])
    else:
        task_ids = list(pools.keys())
    missing = [t for t in task_ids if t not in pools]
    if missing:
        raise SystemExit(f"tasks missing from pools: {missing[:5]}")

    t0 = time.perf_counter()
    batch_results = _spawn(args, task_ids, out_dir)
    task_entries: dict[str, list[AblationEntry]] = {}
    for row in batch_results:
        tid = row["task_id"]
        task_entries[tid] = [AblationEntry(**e) for e in row["entries"]]

    summary = aggregate_ablation(task_entries)
    summary["elapsed_sec"] = time.perf_counter() - t0
    summary["task_ids"] = list(task_entries.keys())
    summary["grasp_only_checkpoint"] = args.grasp_only_checkpoint
    summary["pools_json"] = args.pools_json

    (out_dir / "exp1_beta_ablation_summary.json").write_text(json.dumps(summary, indent=2))
    dump_task_entries(out_dir / "exp1_beta_ablation_entries.json", task_entries)
    write_ablation_tex(summary, out_dir / "exp1_beta_ablation.tex")
    print(json.dumps(summary["methods"], indent=2))
    print(
        f"[beta_ablation] done n_tasks={summary['n_tasks']} "
        f"match_frac={summary['mean_pool_match_frac']:.3f} "
        f"elapsed={summary['elapsed_sec']:.1f}s -> {out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
