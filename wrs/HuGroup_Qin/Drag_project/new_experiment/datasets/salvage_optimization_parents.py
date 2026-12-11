"""Keep in-domain opt parents, re-apply common-pool exclusion, top up to N."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from new_experiment.common.results_io import load_json, write_json
from new_experiment.common.workspace_bounds import bounds_meta, se2_in_bounds
from new_experiment.datasets.collect_optimization_parents import _write_pkl, main as collect_main
from new_experiment.datasets.optimization_cohort_utils import common_pool_parent_hashes
from new_experiment.paths import NEW_EXPERIMENT_ROOT, ensure_pythonpath


def _parse():
    p = argparse.ArgumentParser()
    p.add_argument("--n-parents", type=int, default=260)
    p.add_argument(
        "--parents",
        default=str(NEW_EXPERIMENT_ROOT / "datasets/cache/opt_parents/parents.json"),
    )
    p.add_argument(
        "--pickle-out",
        default=str(NEW_EXPERIMENT_ROOT / "datasets/cache/opt_parents/opt_parents.pkl"),
    )
    p.add_argument(
        "--exclude-task-ids",
        default=str(NEW_EXPERIMENT_ROOT / "datasets/cache/common_pool/task_ids.json"),
    )
    p.add_argument(
        "--exclude-cache",
        default=str(
            NEW_EXPERIMENT_ROOT / "trajectory_cache/data/bspline_near_infeasible_full_bottle_57.pkl"
        ),
    )
    p.add_argument("--seed", type=int, default=99)
    return p.parse_args()


def filter_parents(path: Path, excluded: set[str]) -> tuple[list[dict], dict]:
    blob = load_json(path) if path.is_file() else {"parents": []}
    kept = []
    n_ood = n_excl = 0
    meta = bounds_meta()
    for p in blob.get("parents") or []:
        if p.get("parent_id") in excluded:
            n_excl += 1
            continue
        if not se2_in_bounds(np.asarray(p["se2"], dtype=np.float64)):
            n_ood += 1
            continue
        clean = dict(p)
        clean["meta"] = {**(p.get("meta") or {}), **meta}
        kept.append(clean)
    stats = {
        "loaded": len(blob.get("parents") or []),
        "kept": len(kept),
        "dropped_ood": n_ood,
        "dropped_excluded": n_excl,
    }
    return kept, stats


def main() -> None:
    ensure_pythonpath()
    args = _parse()
    excluded = common_pool_parent_hashes(Path(args.exclude_task_ids), Path(args.exclude_cache))
    kept, stats = filter_parents(Path(args.parents), excluded)
    meta = bounds_meta()
    write_json(Path(args.parents), {
        "n_parents": len(kept),
        "seed": int(args.seed),
        "excluded_common_pool_parents": sorted(excluded),
        "salvage_stats": stats,
        **meta,
        "parents": kept,
    })
    _write_pkl(Path(args.pickle_out), kept, excluded, int(args.seed))
    print(f"[salvage] {stats} wrote {len(kept)} parents", flush=True)
    if len(kept) >= int(args.n_parents):
        print(f"[salvage] already at target {args.n_parents}", flush=True)
        return
    # Top up via collect_optimization_parents (resume from filtered file).
    sys.argv = [
        "collect_optimization_parents",
        "--n-parents", str(int(args.n_parents)),
        "--seed", str(int(args.seed)),
        "--exclude-task-ids", str(args.exclude_task_ids),
        "--exclude-cache", str(args.exclude_cache),
        "--output", str(args.parents),
        "--pickle-out", str(args.pickle_out),
    ]
    collect_main()


if __name__ == "__main__":
    main()
