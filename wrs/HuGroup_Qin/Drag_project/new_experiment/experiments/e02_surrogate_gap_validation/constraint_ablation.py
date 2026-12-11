"""Thresholded mode-bottleneck constraint on cached gap-pool scores."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from new_experiment.common.results_io import load_json, write_json
from new_experiment.experiments.e02_surrogate_gap_validation.metrics import (
    auroc_ap,
    bootstrap_mean_ci,
    rank_corr,
    topk_hard_pass_recall,
)
from new_experiment.paths import NEW_EXPERIMENT_ROOT

ROOT = NEW_EXPERIMENT_ROOT / "experiments" / "e02_surrogate_gap_validation"
ROWS_PATH = ROOT / "results_cost_transform" / "per_candidate.json"
OUT_PATH = ROOT / "results_cost_transform" / "constraint_summary.json"
BASES = ("odds__j_esdp", "odds__j_pr_pos")
LAMBDAS = (0.0, 0.25, 1.0, 4.0, 16.0)


def _macro(per_task: list[dict], method: str) -> dict:
    return {
        metric: bootstrap_mean_ci([
            task["methods"][method][metric]
            for task in per_task
            if math.isfinite(task["methods"][method][metric])
        ])
        for metric in ("rho", "kappa", "ap", "auroc", "S_5")
    }


def main() -> None:
    rows = load_json(ROWS_PATH)
    cal = [r for r in rows if r["split"] == "calibration"]
    test = [r for r in rows if r["split"] == "test"]
    threshold = math.log(2.0)
    cal_violation = np.maximum(
        np.array([r["j_mbtl"] for r in cal], dtype=np.float64) - threshold,
        0.0,
    )
    violation_scale = float(np.std(cal_violation) + 1e-9)

    methods: list[str] = []
    for base in BASES:
        for kind in ("linear", "square"):
            methods.extend(f"{base}__{kind}_l{lam:g}" for lam in LAMBDAS)

    task_ids = list(dict.fromkeys(r["task_id"] for r in test))
    per_task = []
    for task_id in task_ids:
        task_rows = [r for r in test if r["task_id"] == task_id]
        hard_pass = np.array([r["hard_pass"] for r in task_rows], dtype=bool)
        c_star = np.array([r["c_star"] for r in task_rows], dtype=np.float64)
        j_shgdp = np.array([r["j_shgdp"] for r in task_rows], dtype=np.float64)
        rank_mask = hard_pass & (c_star > 0.0) & np.isfinite(j_shgdp)
        violation = np.maximum(
            np.array([r["j_mbtl"] for r in task_rows], dtype=np.float64) - threshold,
            0.0,
        )
        v = violation / violation_scale
        scores: dict[str, np.ndarray] = {}
        for base in BASES:
            base_score = np.array([r[base] for r in task_rows], dtype=np.float64)
            for lam in LAMBDAS:
                scores[f"{base}__linear_l{lam:g}"] = base_score + lam * v
                scores[f"{base}__square_l{lam:g}"] = base_score + lam * np.square(v)

        entry = {"task_id": task_id, "methods": {}}
        for method, score in scores.items():
            rho, kappa = rank_corr(score[rank_mask], j_shgdp[rank_mask])
            auroc, ap = auroc_ap(score, hard_pass.astype(np.float64))
            entry["methods"][method] = {
                "rho": rho,
                "kappa": kappa,
                "ap": ap,
                "auroc": auroc,
                "S_5": topk_hard_pass_recall(score, hard_pass, 5),
            }
        per_task.append(entry)

    macro = {method: _macro(per_task, method) for method in methods}
    focus = []
    for method in methods:
        focus.append({
            "method": method,
            **{metric: macro[method][metric]["mean"] for metric in macro[method]},
        })
    summary = {
        "threshold": threshold,
        "violation_scale_calibration": violation_scale,
        "n_calibration": len(cal),
        "n_test": len(test),
        "focus": focus,
        "macro": macro,
        "per_task": per_task,
    }
    write_json(OUT_PATH, summary)
    for row in focus:
        print(
            f"{row['method']:<38} rho={row['rho']:.3f} "
            f"AP={row['ap']:.3f} AUROC={row['auroc']:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
