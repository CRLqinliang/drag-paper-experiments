"""Summarize paired end-to-end alpha_e/Lambda sensitivity."""
from __future__ import annotations

import argparse
import json
import math

import numpy as np

from new_experiment.ral_v2.atomic_io import write_json_atomic
from new_experiment.ral_v2 import WITNESS_STRATA
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT


METRICS = ("r0", "r_pass", "r_dec", "r_le_w")


def _mean_finite(values) -> float:
    finite = [float(value) for value in values if math.isfinite(float(value))]
    return float(np.mean(finite)) if finite else float("nan")


def _metrics(rows: list[dict]) -> dict:
    return {
        "n_trials": len(rows),
        "n_tasks": len({row["task_id"] for row in rows}),
        "r0": float(np.mean([float(row["final_c_star"]) == 0.0 for row in rows])),
        "r_pass": float(np.mean([
            math.isfinite(float(row["final_c_star"])) for row in rows
        ])),
        "r_dec": float(np.mean([
            float(row["final_c_star"]) < float(row["initial_c_star"])
            for row in rows
        ])),
        "r_le_w": float(np.mean([
            float(row["final_c_star"]) <= float(row["c_w_g20"])
            for row in rows
        ])),
        "runtime_s": float(np.mean([float(row["runtime_s"]) for row in rows])),
        "final_j_shgdp_025": _mean_finite(
            row["final_j_shgdp_025"] for row in rows
        ),
    }


def _cluster_ci(rows: list[dict], seed: int, n_boot: int = 1000) -> dict:
    by_task = {}
    for row in rows:
        by_task.setdefault(row["task_id"], []).append(row)
    task_ids = sorted(by_task)
    rng = np.random.default_rng(seed)
    samples = {metric: [] for metric in METRICS}
    for _ in range(n_boot):
        chosen = rng.choice(task_ids, size=len(task_ids), replace=True)
        boot = [row for task_id in chosen for row in by_task[str(task_id)]]
        values = _metrics(boot)
        for metric in METRICS:
            samples[metric].append(values[metric])
    return {
        metric: [
            float(np.quantile(samples[metric], 0.025)),
            float(np.quantile(samples[metric], 0.975)),
        ]
        for metric in METRICS
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--object-id", required=True)
    args = ap.parse_args()

    root = RAL_V2_ROOT / args.object_id
    audit = {
        row["task_id"]: row
        for row in (
            json.loads(line)
            for line in (
                root / "paired_audit_v1" / "tasks.jsonl"
            ).read_text().splitlines()
            if line.strip()
        )
    }
    sensitivity_root = (
        root / "results" / "optimization_sensitivity_paired_v1"
    )
    result = {"object_id": args.object_id, "settings": {}}
    for setting_dir in sorted(path for path in sensitivity_root.iterdir() if path.is_dir()):
        setting_rows = []
        for kind in ("refinement", "repair"):
            path = setting_dir / kind / "trials.jsonl"
            if not path.is_file():
                continue
            for line in path.read_text().splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                task = audit[row["task_id"]]
                row["c_w_g20"] = float(
                    task["witness_scores"]["G20"]["c_star"]
                )
                row["witness_stratum"] = task["g20_witness_stratum"]
                row["input_kind"] = kind
                setting_rows.append(row)
        if not setting_rows:
            continue
        blocks = {"all": setting_rows}
        for kind in ("refinement", "repair"):
            blocks[kind] = [
                row for row in setting_rows if row["input_kind"] == kind
            ]
        for stratum in WITNESS_STRATA:
            blocks[stratum] = [
                row
                for row in setting_rows
                if row["witness_stratum"] == stratum
            ]
        result["settings"][setting_dir.name] = {
            name: {
                **_metrics(rows),
                "task_cluster_95ci": _cluster_ci(
                    rows,
                    seed=20260901 + sum(map(ord, setting_dir.name + name)),
                ),
            }
            for name, rows in blocks.items()
            if rows
        }
    out = sensitivity_root / "summary.json"
    write_json_atomic(out, result)
    print("wrote", out)


if __name__ == "__main__":
    main()
