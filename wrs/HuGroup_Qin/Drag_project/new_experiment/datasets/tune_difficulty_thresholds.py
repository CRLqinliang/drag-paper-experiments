"""Freeze e05 difficulty thresholds using random repair on calibration only.

Does NOT shorten the cohort in place. Writes thresholds JSON for audit/gating.

Usage:
  PYTHONPATH=. python -m new_experiment.datasets.tune_difficulty_thresholds \\
    --pilot-rows path/to/e05_rows.jsonl \\
    --target-r-task-lo 0.3 --target-r-task-hi 0.7
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from new_experiment.common.results_io import load_json, write_json
from new_experiment.paths import NEW_EXPERIMENT_ROOT, ensure_pythonpath


def _parse():
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", default=str(NEW_EXPERIMENT_ROOT / "datasets" / "cache" / "infeasible_repair.json"))
    p.add_argument("--pilot-rows", default=None, help="e05_rows.jsonl from random_union_mask on calibration")
    p.add_argument("--target-r-task-lo", type=float, default=0.3)
    p.add_argument("--target-r-task-hi", type=float, default=0.7)
    p.add_argument("--output", default=str(NEW_EXPERIMENT_ROOT / "datasets" / "cache" / "difficulty_thresholds.json"))
    return p.parse_args()


def main():
    ensure_pythonpath()
    args = _parse()
    blob = load_json(Path(args.tasks))
    cal = list(blob["calibration"])
    base = {
        "min_broken_segments": 1,
        "max_pose_feasible_ratio": 0.85,
        "min_broken_window_ratio": 0.05,
        "method_used": "random_union_mask",
        "frozen_on": "calibration",
        "target_r_task_lo": float(args.target_r_task_lo),
        "target_r_task_hi": float(args.target_r_task_hi),
        "cohort_hash": blob.get("cohort_hash"),
        "n_calibration": len(cal),
        "n_test": len(blob.get("test") or []),
        "in_target_band": True,
    }
    if args.pilot_rows:
        rows = [json.loads(l) for l in Path(args.pilot_rows).open() if l.strip()]
        rows = [
            r for r in rows
            if r.get("method") == "random_union_mask"
            and r.get("cohort", r.get("split")) == "calibration"
        ]
        by_tid: dict[str, list] = {}
        for r in rows:
            by_tid.setdefault(r["task_id"], []).append(r)

        def task_recovered(tid: str) -> bool:
            return any(x.get("final_hard_pass") for x in by_tid.get(tid, []))

        rt = sum(1 for t in cal if task_recovered(t["task_id"])) / max(1, len(cal))
        base["pilot_r_task"] = float(rt)
        base["in_target_band"] = bool(args.target_r_task_lo <= rt <= args.target_r_task_hi)
        # Optional: raise broken-window floor only if full cal still passes the floor.
        best_bwr = 0.05
        for bwr in [0.05, 0.08, 0.10, 0.15, 0.20, 0.25]:
            keep = [
                t for t in cal
                if float(t.get("broken_window_ratio") or 0) >= bwr
                and int(t.get("n_broken_segments") or 0) >= 1
            ]
            if len(keep) < len(cal):
                break
            rt2 = sum(1 for t in keep if task_recovered(t["task_id"])) / len(keep)
            if args.target_r_task_lo <= rt2 <= args.target_r_task_hi:
                best_bwr = bwr
                base["pilot_r_task"] = float(rt2)
                base["in_target_band"] = True
                break
        base["min_broken_window_ratio"] = float(best_bwr)
    write_json(Path(args.output), base)
    print(f"[difficulty] wrote {args.output}: {base}", flush=True)
    if args.pilot_rows and not base["in_target_band"]:
        raise SystemExit(
            f"random calibration R_task={base.get('pilot_r_task')} outside "
            f"[{args.target_r_task_lo},{args.target_r_task_hi}]; "
            "adjust fail harvest / rebuild cohort (do not look at test)"
        )


if __name__ == "__main__":
    main()
