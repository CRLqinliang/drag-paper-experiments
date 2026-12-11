"""Backfill HG-DP release-action counts and connectivity-width histograms.

Replays each test task's common-pool construction (same seeds as the
original ``_test_batch*.json`` worker batches) and writes per-proposal:

  - ``n_rg_bar`` / ``n_sw_bar`` (soft expected counts)
  - ``n_rg_star`` / ``n_sw_star`` (representative path)
  - ``log_n_paths_by_k`` / ``log_n_paths_total`` (connectivity width:
    log # hard-valid paths with ``N_rg+N_sw = k``, and ``log|Z|``)

Usage:
    PYTHONPATH=. python3 -m experiment.pipelines.cli.export_exp1_hgdp_counts \\
        --out_dir experiment/results/paper/exp1_v2
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

from experiment.pipelines.cli.run_exp1_v2 import (
    _base_cfg_and_weights,
    _load_runner_and_calibration,
    _task_loader,
)
from experiment.protocol_v2.exp1_v2 import FrozenScale, build_common_pool_for_task


def _task_seeds_from_batches(out_dir: Path, base_seed: int) -> dict[str, int]:
    """Reconstruct per-task RNG seeds from completed worker batch files."""
    task_seed: dict[str, int] = {}
    seed_offset = 0
    for path in sorted(out_dir.glob("_test_batch*.json")):
        batch = json.loads(path.read_text(encoding="utf-8"))
        for i, row in enumerate(batch):
            task_seed[row["task_id"]] = base_seed + seed_offset + i
        seed_offset += len(batch)
    return task_seed


def _width_fields(e) -> dict:
    by_k = e.log_n_paths_by_k
    total = e.log_n_paths_total
    n_star = None
    log_at_star = None
    if e.n_rg_star is not None and e.n_sw_star is not None:
        n_star = int(e.n_rg_star) + int(e.n_sw_star)
        if by_k is not None and 0 <= n_star < len(by_k) and math.isfinite(by_k[n_star]):
            log_at_star = float(by_k[n_star])
    return {
        "log_n_paths_by_k": list(by_k) if by_k is not None else None,
        "log_n_paths_total": total,
        "log_t_l": getattr(e, "log_t_l", None),
        "n_star_total": n_star,
        "log_n_paths_at_star": log_at_star,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Export Exp.1 HG-DP counts + path width")
    p.add_argument("--out_dir", default="experiment/results/paper/exp1_v2")
    p.add_argument("--base_config", default="experiment/pipelines/pipeline_configs/core_exp.example.json")
    p.add_argument("--family_aware_checkpoint", default="family_aware_ebm/checkpoints/family_aware_ebm/best.pt")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_random", type=int, default=4)
    p.add_argument("--n_optimized", type=int, default=4)
    p.add_argument("--max_tasks", type=int, default=None, help="Optional smoke limit")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    summary = json.loads((out_dir / "exp1_v2_summary.json").read_text(encoding="utf-8"))
    frozen = FrozenScale(**summary["frozen_scale"]) if summary.get("frozen_scale") else None
    task_ids = list(summary["task_ids"])
    if args.max_tasks is not None:
        task_ids = task_ids[: int(args.max_tasks)]
    task_seeds = _task_seeds_from_batches(out_dir, args.seed)
    missing = [t for t in task_ids if t not in task_seeds]
    if missing:
        raise SystemExit(f"missing batch seeds for tasks: {missing}")

    class _Args:
        base_config = args.base_config
        family_aware_checkpoint = args.family_aware_checkpoint
        cache = "experiment/trajectory_cache/data/bspline_near_infeasible_smoke_bottle_57.pkl"
        device = None
        S = 8
        opt_steps = 10

    runner, h_e, t_e = _load_runner_and_calibration(_Args())
    weights, base_cfg = _base_cfg_and_weights(runner, _Args())

    enriched: list[dict] = []
    csv_rows: list[dict] = []
    t0 = time.perf_counter()
    for n, tid in enumerate(task_ids):
        grasp_by_id, grasp_ids, initial_se2, pos0, rot0 = _task_loader(runner, tid)
        seed = task_seeds[tid]
        print(f"[export_exp1_hgdp_counts] {n+1}/{len(task_ids)} {tid} seed={seed}", flush=True)
        result = build_common_pool_for_task(
            tid, runner.robot, runner.obj_cmodel, grasp_by_id, grasp_ids, initial_se2,
            pos0, rot0, runner.fa_rt, runner.gf_cpu, h_e, t_e, weights, base_cfg,
            n_random=args.n_random, n_optimized=args.n_optimized, seed=seed,
            frozen_scale=frozen,
        )
        pool_dump = []
        for rank, e in enumerate(sorted(result.pool, key=lambda x: x.j_shgdp), 1):
            width = _width_fields(e)
            row = {
                "task_id": tid,
                "initial_hard_pass": result.initial_hard_pass,
                "rank_in_task": rank if e.hard_pass else None,
                "proposal_id": e.proposal_id,
                "j_shgdp": e.j_shgdp,
                "hard_pass": e.hard_pass,
                "n_rg_bar": e.n_rg_bar,
                "n_sw_bar": e.n_sw_bar,
                "n_rg_star": e.n_rg_star,
                "n_sw_star": e.n_sw_star,
                "j_sdp": e.scores.get("ebm_softdp"),
                "full_pr": e.scores.get("full_pr"),
                "log_n_paths_total": width["log_n_paths_total"],
                "log_t_l": width["log_t_l"],
                "n_star_total": width["n_star_total"],
                "log_n_paths_at_star": width["log_n_paths_at_star"],
                "log_n_paths_by_k": json.dumps(width["log_n_paths_by_k"]),
            }
            pool_dump.append({
                "proposal_id": e.proposal_id, "scores": e.scores,
                "j_shgdp": e.j_shgdp, "hard_pass": e.hard_pass,
                "n_rg_bar": e.n_rg_bar, "n_sw_bar": e.n_sw_bar,
                "n_rg_star": e.n_rg_star, "n_sw_star": e.n_sw_star,
                **width,
            })
            if e.hard_pass:
                csv_rows.append(row)
        enriched.append({
            "task_id": tid,
            "initial_hard_pass": result.initial_hard_pass,
            "pool": pool_dump,
        })
        # Incremental checkpoint so a long run is not all-or-nothing.
        (out_dir / "exp1_v2_pools_with_counts.json").write_text(
            json.dumps(enriched, indent=2), encoding="utf-8",
        )

    pools_path = out_dir / "exp1_v2_pools_with_counts.json"
    pools_path.write_text(json.dumps(enriched, indent=2), encoding="utf-8")

    csv_path = out_dir / "exp1_j_shgdp_feasible_with_counts.csv"
    if csv_rows:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            w.writeheader()
            w.writerows(csv_rows)

    elapsed = time.perf_counter() - t0
    print(f"[export_exp1_hgdp_counts] done in {elapsed:.1f}s")
    print(f"  pools -> {pools_path}")
    print(f"  csv   -> {csv_path} ({len(csv_rows)} hard-pass rows)")


if __name__ == "__main__":
    main()
