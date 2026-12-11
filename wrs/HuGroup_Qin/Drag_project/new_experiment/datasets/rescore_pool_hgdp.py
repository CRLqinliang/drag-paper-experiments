"""Offline: recompute HG-DP fields of an existing common pool from cached masks.

Usage:
  cd Drag_project
  PYTHONPATH=. python -m new_experiment.datasets.rescore_pool_hgdp \\
    --config new_experiment/configs/experiment_e01_e03.yaml --task-start 0 --task-end 1
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from new_experiment.common.cal_hash import hard_config_hash
from new_experiment.common.config import load_config
from new_experiment.common.pool_utils import make_repair_config
from new_experiment.common.results_io import load_json, load_pool_tasks, write_json, write_json_atomic
from new_experiment.core.hgdp import hgdp_verify
from new_experiment.core.mask_cache import load_mask_entry
from new_experiment.core.mode_index import ModeIndex
from new_experiment.core.repair_v2 import _action_matrix_fn
from new_experiment.paths import NEW_EXPERIMENT_ROOT, ensure_pythonpath

FIELDS = ("hard_pass", "c_star", "j_shgdp", "log_s_h", "n_rg_star", "n_sw_star", "n_rg_bar", "n_sw_bar")


def _parse():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(NEW_EXPERIMENT_ROOT / "configs" / "experiment_e01_e03.yaml"))
    p.add_argument("--pool-dir", default=None)
    p.add_argument("--dry-run", action="store_true", help="report drift without writing")
    p.add_argument("--force", action="store_true")
    p.add_argument("--task-start", type=int, default=0)
    p.add_argument("--task-end", type=int, default=None)
    return p.parse_args()


def _same(old, v) -> bool:
    if isinstance(v, float) and isinstance(old, (int, float)):
        return abs(float(old) - v) <= 1e-9 or (old != old and v != v)
    return old == v


def main():
    ensure_pythonpath()
    args = _parse()
    cfg = load_config(args.config)
    rcfg = make_repair_config(cfg)
    want = hard_config_hash(cfg)
    pool_dir = Path(args.pool_dir) if args.pool_dir else NEW_EXPERIMENT_ROOT / "datasets" / "cache" / "common_pool"
    tasks = load_pool_tasks(pool_dir)[args.task_start: args.task_end]

    n_cand = n_changed = n_skip = 0
    drift: dict[str, int] = {f: 0 for f in FIELDS}
    for ti, task in enumerate(tasks):
        tid = task["task_id"]
        out_path = pool_dir / f"{tid}.json"
        if (not args.force) and (not args.dry_run) and out_path.is_file():
            cur = load_json(out_path)
            if cur.get("hard_config_hash") == want:
                n_skip += len(cur["candidates"])
                n_cand += len(cur["candidates"])
                print(f"[rescore-hgdp] {tid} skip hash-ok ({ti+1}/{len(tasks)})", flush=True)
                continue

        mode_index = ModeIndex(num_grasps=int(cfg.graph.num_grasps), num_families=int(cfg.graph.num_ik_families))
        a_fn = _action_matrix_fn(mode_index)
        changed = False
        for cand in task["candidates"]:
            m = load_mask_entry(cand["mask_path"])
            r = hgdp_verify(
                torch.as_tensor(m["valid"]), torch.as_tensor(m["drag_valid"]),
                mode_index, a_fn,
                mu_rg=rcfg.mu_rg, mu_sw=rcfg.mu_sw,
                lambda_rg=rcfg.lambda_rg, lambda_sw=rcfg.lambda_sw,
            )
            new = {
                "hard_pass": bool(r.hard_pass),
                "c_star": float(r.c_star),
                "j_shgdp": float(r.j_shgdp),
                "log_s_h": float(r.log_s_h),
                "n_rg_star": r.n_rg_star,
                "n_sw_star": r.n_sw_star,
                "n_rg_bar": None if r.n_rg_bar is None else float(r.n_rg_bar),
                "n_sw_bar": None if r.n_sw_bar is None else float(r.n_sw_bar),
            }
            n_cand += 1
            for f, v in new.items():
                if not _same(cand.get(f), v):
                    drift[f] += 1
            if any(not _same(cand.get(f), new[f]) for f in FIELDS) or cand.get("hard_config_hash") != want:
                cand.update(new)
                cand["hard_config_hash"] = want
                n_changed += 1
                changed = True
        task["hard_pass_rate"] = (
            sum(1 for c in task["candidates"] if c["hard_pass"]) / max(1, len(task["candidates"]))
        )
        task["n_hard_pass"] = sum(1 for c in task["candidates"] if c["hard_pass"])
        task["hard_config_hash"] = want
        task["config_hash"] = cfg.config_hash
        if changed and not args.dry_run:
            write_json_atomic(out_path, task)
        print(f"[rescore-hgdp] {tid} {'changed' if changed else 'clean'} ({ti+1}/{len(tasks)})", flush=True)

    summary = {
        "n_candidates": n_cand,
        "n_changed": n_changed,
        "n_skipped": n_skip,
        "drift": drift,
        "mu_rg": rcfg.mu_rg,
        "mu_sw": rcfg.mu_sw,
        "lambda_rg": rcfg.lambda_rg,
        "lambda_sw": rcfg.lambda_sw,
        "config_hash": cfg.config_hash,
        "hard_config_hash": want,
        "task_start": args.task_start,
        "task_end": args.task_end,
        "dry_run": bool(args.dry_run),
    }
    print(f"[rescore-hgdp] candidates={n_cand} changed={n_changed} skipped={n_skip}", flush=True)
    print(f"[rescore-hgdp] drift per field: {drift}", flush=True)
    if not args.dry_run:
        write_json(pool_dir / "rescore_hgdp_summary.json", summary)
    else:
        write_json(pool_dir / "rescore_hgdp_dry_run.json", summary)


if __name__ == "__main__":
    main()
