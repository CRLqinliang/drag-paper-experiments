"""Bottle-only n_ctrl sensitivity (primary n_ctrl=5 is fixed a priori)."""
from __future__ import annotations

import argparse
import json

from new_experiment.paths import ensure_pythonpath
from new_experiment.ral_v2.cohort_optimize import run_cohort, summarize_rows
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT

ensure_pythonpath()


def _parse_range(text: str) -> list[int]:
    if ":" in text:
        a, b = text.split(":", 1)
        return list(range(int(a), int(b) + 1))
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description="Bottle E03/E04 n_ctrl sensitivity")
    ap.add_argument("--object-id", default="bottle")
    ap.add_argument("--n-ctrl-range", default="5:10")
    ap.add_argument("--methods", nargs="+", default=["proposed", "random"])
    ap.add_argument("--n-seeds", type=int, default=3)
    ap.add_argument("--max-tasks", type=int, default=None)
    args = ap.parse_args()
    grid = _parse_range(args.n_ctrl_range)
    root = RAL_V2_ROOT / args.object_id / "results" / "nctrl_sensitivity"
    by_n: dict[int, dict] = {}
    for n in grid:
        print(f"=== n_ctrl={n} E04 repair_calibration ===", flush=True)
        e04_dir = root / f"n{n}" / "E04"
        e04_rows = run_cohort(
            args.object_id,
            cohort_keys=("repair_calibration",),
            preference="connectivity",
            methods=tuple(args.methods),
            out_dir=e04_dir,
            n_ctrl=int(n),
            n_seeds=args.n_seeds,
            max_tasks=args.max_tasks,
        )
        print(f"=== n_ctrl={n} E03 refinement_calibration ===", flush=True)
        e03_dir = root / f"n{n}" / "E03"
        e03_rows = run_cohort(
            args.object_id,
            cohort_keys=("refinement_calibration",),
            preference="preserve",
            methods=tuple(args.methods),
            out_dir=e03_dir,
            n_ctrl=int(n),
            n_seeds=args.n_seeds,
            max_tasks=args.max_tasks,
        )
        by_n[n] = {
            "n_ctrl": n,
            "e04": summarize_rows(e04_rows),
            "e03": summarize_rows(e03_rows),
            "e04_rows": str(e04_rows),
            "e03_rows": str(e03_rows),
        }
        (root / f"n{n}" / "summary.json").write_text(
            json.dumps(by_n[n], indent=2, sort_keys=True) + "\n"
        )
    out = {
        "object_id": args.object_id,
        "primary_n_ctrl": 5,
        "primary_rule": "fixed a priori as a compact-path capacity limit",
        "grid": grid,
        "methods": list(args.methods),
        "n_seeds": args.n_seeds,
        "by_n_ctrl": by_n,
        "status": "sensitivity_only_not_for_selection",
    }
    path = RAL_V2_ROOT / args.object_id / "n_ctrl_sensitivity.json"
    path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    (root / "nctrl_cal_summary.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print("wrote", path, "primary_n_ctrl=5")


if __name__ == "__main__":
    main()
