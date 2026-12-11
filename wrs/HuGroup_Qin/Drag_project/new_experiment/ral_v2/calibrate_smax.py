"""Calibration-only stretch audit; formal shared s_max is fixed to 1.3."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from new_experiment.paths import ensure_pythonpath
from new_experiment.ral_v2.cohort_optimize import run_cohort
from new_experiment.ral_v2.freeze_smax import pick_s_max
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT

ensure_pythonpath()

SHARED_S_MAX = 1.3


def main() -> None:
    ap = argparse.ArgumentParser(description="Calibrate and freeze s_max")
    ap.add_argument("--object-id", required=True)
    ap.add_argument("--grid", default="1.1,1.2,1.3,1.5,2.0")
    ap.add_argument("--max-tasks", type=int, default=None)
    ap.add_argument("--n-seeds", type=int, default=1)
    args = ap.parse_args()
    grid = [float(x) for x in args.grid.split(",") if x.strip()]
    root = RAL_V2_ROOT / args.object_id
    cal_dir = root / "results" / "smax_cal"
    all_rows = []
    for s in grid:
        out = cal_dir / f"s_{str(s).replace('.', 'p')}"
        rows_path = run_cohort(
            args.object_id,
            cohort_keys=("repair_calibration",),
            preference="connectivity",
            methods=("proposed",),
            out_dir=out,
            s_max=float(s),
            max_tasks=args.max_tasks,
            n_seeds=args.n_seeds,
        )
        for line in rows_path.read_text().splitlines():
            if line.strip():
                all_rows.append(json.loads(line))
    rows_json = root / "cal_smax_rows.json"
    rows_json.write_text(json.dumps(all_rows, indent=2, sort_keys=True) + "\n")
    artifact = pick_s_max(all_rows, grid)
    artifact["object_specific_preference"] = artifact["s_max"]
    artifact["s_max"] = SHARED_S_MAX
    artifact["selection_rule"] = "shared pre-registered compact-path budget across all objects"
    artifact["object_id"] = args.object_id
    artifact["status"] = "frozen_shared_across_objects"
    artifact["n_cal_rows"] = len(all_rows)
    out = root / "s_max.json"
    out.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
    print("wrote", out, "s_max=", artifact["s_max"])


if __name__ == "__main__":
    main()
