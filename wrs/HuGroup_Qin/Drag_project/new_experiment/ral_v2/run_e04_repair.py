"""RAL-E04: infeasible straight-line repair under stretch budget."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from new_experiment.paths import ensure_pythonpath
from new_experiment.ral_v2 import PROTOCOL_VERSION
from new_experiment.ral_v2.cohort_optimize import run_cohort, summarize_rows
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT

ensure_pythonpath()


def main() -> None:
    ap = argparse.ArgumentParser(description="RAL-E04 repair")
    ap.add_argument("--object-id", required=True)
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--s-max", type=float, default=None)
    ap.add_argument("--max-tasks", type=int, default=None)
    ap.add_argument("--n-seeds", type=int, default=None)
    ap.add_argument("--methods", nargs="+", default=["initial", "random", "proposed"])
    ap.add_argument("--split", choices=("calibration", "test", "all"), default="all")
    args = ap.parse_args()
    out = Path(args.out_dir) if args.out_dir else (
        RAL_V2_ROOT / args.object_id / "results" / "RAL_E04"
    )
    if args.split == "calibration":
        keys = ("repair_calibration",)
    elif args.split == "test":
        keys = ("repair_test",)
    else:
        keys = ("repair_calibration", "repair_test")
    rows = run_cohort(
        args.object_id,
        cohort_keys=keys,
        preference="connectivity",
        methods=tuple(args.methods),
        out_dir=out,
        s_max=args.s_max,
        max_tasks=args.max_tasks,
        n_seeds=args.n_seeds,
    )
    summary = {
        "experiment_id": "RAL_E04",
        "protocol_version": PROTOCOL_VERSION,
        "object_id": args.object_id,
        "status": "ok",
        "split": args.split,
        "rows_jsonl": str(rows),
        **summarize_rows(rows),
    }
    path = out / "e04_results.json"
    path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print("wrote", path)


if __name__ == "__main__":
    main()
