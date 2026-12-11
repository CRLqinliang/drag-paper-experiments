"""Summarize E08 breadth rows: Success@P by G×action×method with task bootstrap."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from new_experiment.common.results_io import write_json
from new_experiment.paths import ensure_pythonpath


def _load_rows(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


def _bootstrap_mean(vals: np.ndarray, *, B: int, seed: int, ci: float = 0.95):
    if len(vals) == 0:
        return {"mean": None, "lo": None, "hi": None, "n": 0}
    rng = np.random.default_rng(seed)
    means = []
    n = len(vals)
    for _ in range(B):
        idx = rng.integers(0, n, size=n)
        means.append(float(np.mean(vals[idx])))
    means = np.sort(np.asarray(means))
    a = (1.0 - ci) / 2.0
    return {
        "mean": float(np.mean(vals)),
        "lo": float(means[int(a * B)]),
        "hi": float(means[int((1.0 - a) * B)]),
        "n": int(n),
    }


def analyze(rows_csv: Path, out_dir: Path, *, B: int = 1000, seed: int = 0):
    rows = _load_rows(rows_csv)
    # group by (subset, action, method, P) then task-level success
    buckets: dict[tuple, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        key = (r["grasp_subset"], r["action_type"], r["method"], int(float(r["P"])))
        tid = r["task_id"]
        buckets[key][tid].append(r["success_at_p"] in ("True", "true", True, "1", 1))

    summary = []
    for key, by_task in sorted(buckets.items()):
        subset, action, method, p = key
        # task success = any row True (should be 1 row/task)
        task_vals = np.asarray([float(any(v)) for v in by_task.values()], dtype=np.float64)
        boot = _bootstrap_mean(task_vals, B=B, seed=seed + abs(hash(key)) % 10_000)
        summary.append({
            "grasp_subset": subset,
            "action_type": action,
            "method": method,
            "P": p,
            **boot,
        })

    # pairwise Min-J vs Random
    pairs = []
    for subset in sorted({s["grasp_subset"] for s in summary}):
        for action in sorted({s["action_type"] for s in summary}):
            for p in sorted({s["P"] for s in summary}):
                def _task_map(method):
                    m = {}
                    for r in rows:
                        if (
                            r["grasp_subset"] == subset
                            and r["action_type"] == action
                            and r["method"] == method
                            and int(float(r["P"])) == p
                        ):
                            m[r["task_id"]] = r["success_at_p"] in ("True", "true", True, "1", 1)
                    return m
                a = _task_map("Min-J-C1")
                b = _task_map("Random-C1")
                if not (set(a) & set(b)):
                    a = _task_map("Min-J-C2")
                    b = _task_map("Random-C2")
                common = sorted(set(a) & set(b))
                if not common:
                    continue
                diff = np.asarray([float(a[t]) - float(b[t]) for t in common], dtype=np.float64)
                boot = _bootstrap_mean(diff, B=B, seed=seed + 17)
                pairs.append({
                    "grasp_subset": subset,
                    "action_type": action,
                    "P": p,
                    "delta_minj_minus_random": boot,
                    "n_tasks": len(common),
                })

    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "e08_success_summary.json", {"cells": summary, "pairs": pairs})
    # also CSV
    with (out_dir / "e08_success_summary.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["grasp_subset", "action_type", "method", "P", "mean", "lo", "hi", "n"],
        )
        w.writeheader()
        for s in summary:
            w.writerow(s)
    print(f"[e08/analyze] cells={len(summary)} pairs={len(pairs)} -> {out_dir}")
    return out_dir


def main():
    ensure_pythonpath()
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    analyze(Path(args.rows), Path(args.output), B=args.bootstrap, seed=args.seed)


if __name__ == "__main__":
    main()
