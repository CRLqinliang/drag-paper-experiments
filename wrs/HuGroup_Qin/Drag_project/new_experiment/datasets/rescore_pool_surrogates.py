"""Offline: recompute all surrogate scores on an existing common pool.

Usage:
  cd Drag_project
  PYTHONPATH=. python -m new_experiment.datasets.rescore_pool_surrogates \\
    --config new_experiment/configs/experiment_e01_e03.yaml --task-start 0 --task-end 1
"""
from __future__ import annotations

import argparse
import gc
from pathlib import Path

import numpy as np
import torch

from new_experiment.common.cal_hash import scores_config_hash
from new_experiment.common.config import load_config
from new_experiment.common.pool_utils import make_local_costs, score_surrogates
from new_experiment.common.results_io import load_json, load_pool_tasks, write_json, write_json_atomic
from new_experiment.common.wrs_env import load_wrs_env, task_payload
from new_experiment.core.mode_index import ModeIndex
from new_experiment.paths import NEW_EXPERIMENT_ROOT, ensure_pythonpath

SCORE_KEYS = ("j_pos", "j_esdp", "j_best", "j_esdp_without_beta")


def _parse():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(NEW_EXPERIMENT_ROOT / "configs" / "experiment_e01_e03.yaml"))
    p.add_argument("--pool-dir", default=None)
    p.add_argument("--force", action="store_true")
    p.add_argument("--task-start", type=int, default=0)
    p.add_argument("--task-end", type=int, default=None)
    return p.parse_args()


def _scores_ok(scores: dict, want_hash: str) -> bool:
    if scores.get("scores_config_hash") != want_hash:
        return False
    for k in SCORE_KEYS:
        v = scores.get(k)
        if v is None or (isinstance(v, float) and v != v):
            return False
    return True


def main():
    ensure_pythonpath()
    args = _parse()
    cfg = load_config(args.config)
    want = scores_config_hash(cfg)
    pool_dir = Path(args.pool_dir) if args.pool_dir else NEW_EXPERIMENT_ROOT / "datasets" / "cache" / "common_pool"
    tasks = load_pool_tasks(pool_dir)
    tasks = tasks[args.task_start: args.task_end]
    env = load_wrs_env(cfg, need_grasp_only=True)

    n_upd = n_skip = 0
    for ti, task in enumerate(tasks):
        tid = task["task_id"]
        out_path = pool_dir / f"{tid}.json"
        if (not args.force) and out_path.is_file():
            cur = load_json(out_path)
            if cur.get("scores_config_hash") == want and all(
                _scores_ok(dict(c.get("scores") or {}), want) for c in cur["candidates"]
            ):
                n_skip += len(cur["candidates"])
                print(f"[rescore-surr] {tid} skip hash-ok ({ti+1}/{len(tasks)})", flush=True)
                continue

        grasp_by_id, grasp_ids, _, pos0, rot0 = task_payload(env, tid)
        mode_index = ModeIndex(num_grasps=len(grasp_ids), num_families=8)
        fa_fn, go_fn = make_local_costs(env, grasp_ids, pos0, rot0, cfg)
        for cand in task["candidates"]:
            scores = dict(cand.get("scores") or {})
            if (not args.force) and _scores_ok(scores, want):
                n_skip += 1
                continue
            se2 = np.asarray(cand["se2"], dtype=np.float64)
            s_vals = np.asarray(cand["s_values"], dtype=np.float64)
            delta = torch.as_tensor(cand["delta"], dtype=torch.float64)
            ctrl0 = torch.as_tensor(cand["ctrl0"], dtype=torch.float64)
            new_scores = score_surrogates(
                se2, s_vals, delta, ctrl0,
                local_cost_fn=fa_fn, go_cost_fn=go_fn,
                mode_index=mode_index, cfg=cfg,
            )
            new_scores["scores_config_hash"] = want
            cand["scores"] = new_scores
            n_upd += 1
        task["scores_config_hash"] = want
        task["config_hash"] = cfg.config_hash
        write_json_atomic(out_path, task)
        print(f"[rescore-surr] {tid} updated ({ti+1}/{len(tasks)})", flush=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    write_json(pool_dir / "rescore_surrogates_summary.json", {
        "n_updated": n_upd,
        "n_skipped": n_skip,
        "n_tasks": len(tasks),
        "config_hash": cfg.config_hash,
        "scores_config_hash": want,
        "force": bool(args.force),
        "task_start": args.task_start,
        "task_end": args.task_end,
    })
    print(f"[rescore-surr] done updated={n_upd} skipped={n_skip} hash={want}", flush=True)


if __name__ == "__main__":
    main()
