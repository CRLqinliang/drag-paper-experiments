"""Build feasibility index + eval set from a precomputed trajectory cache."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiment.lib.core.config import load_experiment_config
from experiment.pipelines.experiments.bo_common import BORunner
from experiment.pipelines.experiments.dataset_utils import (
    DEFAULT_DATASET_DIR,
    DEFAULT_DATASET_SMOKE_DIR,
    EVAL_SET_FILENAME,
    INDEX_FILENAME,
    assert_full_cache_ready,
    build_eval_set_from_index,
    resolve_dataset_dir,
)

_DEFAULT_SMOKE_CACHE = (
    "experiment/trajectory_cache/data/bspline_near_infeasible_smoke_bottle_57.pkl"
)


def main() -> None:
    p = argparse.ArgumentParser(description="Build feasibility index + eval_set.json")
    p.add_argument("--base_config", type=str, required=True)
    p.add_argument("--precomputed", type=str, default=None,
                   help="Cache pkl path (required unless --full)")
    p.add_argument("--full", action="store_true",
                   help="Use full 100+100 cache; abort if not on disk")
    p.add_argument("--smoke", action="store_true",
                   help="Write 2+2 eval set to dataset_smoke/")
    p.add_argument("--dataset_dir", type=str, default=None,
                   help="Output dir (default dataset/ or dataset_smoke/)")
    p.add_argument("--family_aware_checkpoint", type=str, default=None)
    p.add_argument("--limit", type=int, default=0,
                   help="Optional cap on index scan (debug only)")
    args = p.parse_args()

    if args.full:
        cache_path = assert_full_cache_ready(args.precomputed)
    else:
        cache_path = Path(args.precomputed or _DEFAULT_SMOKE_CACHE).expanduser().resolve()
        if not cache_path.is_file():
            raise SystemExit(f"Cache not found: {cache_path}")

    out_dir = resolve_dataset_dir(args.dataset_dir, smoke=args.smoke)
    out_dir.mkdir(parents=True, exist_ok=True)
    index_path = out_dir / INDEX_FILENAME
    eval_path = out_dir / EVAL_SET_FILENAME

    cfg = load_experiment_config(str(Path(args.base_config).expanduser().resolve()))
    runner = BORunner(cfg, str(cache_path), family_aware_checkpoint=args.family_aware_checkpoint)
    limit = int(args.limit) if args.limit > 0 else None
    index = runner.build_feasibility_index(index_path, limit=limit)
    vset = build_eval_set_from_index(index, smoke=args.smoke)
    with open(eval_path, "w", encoding="utf-8") as f:
        json.dump(vset, f, indent=2)

    print(
        f"[build_dataset] cache={cache_path}\n"
        f"  index -> {index_path} ({len(index)} trajectories)\n"
        f"  eval_set -> {eval_path} "
        f"(feasible={len(vset['feasible'])}, infeasible={len(vset['infeasible'])})"
    )
    if args.smoke:
        print(f"[build_dataset] smoke mode: {DEFAULT_DATASET_SMOKE_DIR} (2+2)")
    elif args.full:
        print(f"[build_dataset] full mode: {DEFAULT_DATASET_DIR} (100+100 expected)")


if __name__ == "__main__":
    main()
