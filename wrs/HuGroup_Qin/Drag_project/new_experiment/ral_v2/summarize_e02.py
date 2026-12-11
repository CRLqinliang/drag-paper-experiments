"""Summarize corrected RAL-E02 test cohorts for Table II."""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, spearmanr

from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT

COHORT_TASK_LIMITS = {
    "diagnostic_calibration": 20,
    "diagnostic_test": 40,
}


def _rank(soft: np.ndarray, hard: np.ndarray) -> tuple[float, float]:
    if np.unique(hard).size < 2:
        return float("nan"), float("nan")
    return (
        float(spearmanr(soft, hard).correlation),
        float(kendalltau(soft, hard).correlation),
    )


def _ap(order: np.ndarray, labels: np.ndarray) -> float:
    ranked = labels[order]
    if not ranked.any():
        return float("nan")
    hits = np.cumsum(ranked)
    return float(np.mean((hits / np.arange(1, len(ranked) + 1))[ranked]))


def _task_values(rows: list[dict], soft: np.ndarray, *, ks: tuple[int, ...] = (5, 10)) -> dict:
    hard_c = np.asarray([
        float(r["c_star"]) if math.isfinite(float(r["c_star"])) else 1e6
        for r in rows
    ])
    hard_j = np.asarray([
        float(r["j_shgdp"]) if math.isfinite(float(r["j_shgdp"])) else 1e6
        for r in rows
    ])
    hard_pass = np.asarray([bool(r["hard_pass"]) for r in rows])
    zero_release = np.asarray([
        math.isfinite(float(r["c_star"])) and float(r["c_star"]) == 0.0
        for r in rows
    ])
    order = np.argsort(soft)
    rho_j, tau_j = _rank(soft, hard_j)
    rho_c, tau_c = _rank(soft, hard_c)
    out = {
        "rho_j": rho_j,
        "tau_j": tau_j,
        "rho_c": rho_c,
        "tau_c": tau_c,
        "ap": _ap(order, hard_pass),
    }
    for k in ks:
        top = order[: min(k, len(order))]
        finite_top = [
            float(rows[i]["j_shgdp"])
            for i in top
            if bool(rows[i]["hard_pass"])
            and math.isfinite(float(rows[i]["j_shgdp"]))
        ]
        out[f"s{k}"] = float(hard_pass[top].any())
        out[f"z{k}"] = float(zero_release[top].any())
        out[f"g{k}"] = min(finite_top) if finite_top else float("nan")
    return out


def _metric_keys(ks: tuple[int, ...] = (5, 10)) -> tuple[str, ...]:
    keys = ["rho_j", "tau_j", "rho_c", "tau_c", "ap"]
    for k in ks:
        keys.extend([f"s{k}", f"z{k}", f"g{k}"])
    return tuple(keys)


def _bootstrap_ci(values: list[float], rng: np.random.Generator) -> list[float]:
    x = np.asarray([v for v in values if math.isfinite(v)], dtype=np.float64)
    if x.size == 0:
        return [float("nan"), float("nan")]
    indices = rng.integers(0, x.size, size=(10000, x.size))
    means = x[indices].mean(axis=1)
    return [float(v) for v in np.percentile(means, [2.5, 97.5])]


def _aggregate(
    task_values: list[dict],
    rng: np.random.Generator,
    *,
    bootstrap: bool = True,
    ks: tuple[int, ...] = (5, 10),
) -> dict:
    out = {"n_tasks": len(task_values)}
    for key in _metric_keys(ks):
        values = [float(v[key]) for v in task_values if math.isfinite(float(v[key]))]
        out[key] = float(np.mean(values)) if values else float("nan")
        out[f"n_{key}"] = len(values)
        if bootstrap:
            out[f"{key}_ci95"] = _bootstrap_ci(values, rng)
    return out


def summarize(object_id: str, *, random_repeats: int = 200) -> dict:
    root = RAL_V2_ROOT / object_id
    cohorts = json.loads((root / "cohorts.json").read_text())
    calibration_ids = set(
        cohorts["diagnostic_calibration"][:COHORT_TASK_LIMITS["diagnostic_calibration"]]
    )
    test_ids = list(
        cohorts["diagnostic_test"][:COHORT_TASK_LIMITS["diagnostic_test"]]
    )
    rows = [
        json.loads(line)
        for line in (root / "results/RAL_E02/e02_candidates.jsonl").read_text().splitlines()
        if line.strip()
    ]
    by_eid: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_eid[row["endpoint_id"]].append(row)
    for eid in by_eid:
        by_eid[eid].sort(key=lambda row: int(row["candidate_i"]))
    if set(test_ids) - set(by_eid):
        raise RuntimeError(f"{object_id}: missing test tasks {set(test_ids) - set(by_eid)}")

    sample_rows = by_eid[test_ids[0]]
    hseq = all("j_esdp_hseq" in row for row in sample_rows)
    score_key = {
        "j_esdp": "j_esdp_hseq" if hseq else "j_esdp",
        "j_pos": "j_pos_hseq" if hseq else "j_pos",
        "j_best": "j_best_hseq" if hseq else "j_best",
        "j_esdp_without_beta": (
            "j_esdp_without_beta_hseq" if hseq else "j_esdp_without_beta"
        ),
    }
    sigma_esdp = float(np.std([
        float(row[score_key["j_esdp"]])
        for eid in calibration_ids
        for row in by_eid[eid]
    ]))
    sigma_pos = float(np.std([
        float(row[score_key["j_pos"]])
        for eid in calibration_ids
        for row in by_eid[eid]
    ]))
    methods = ["j_pos", "j_best", "j_esdp"]
    if all(score_key["j_esdp_without_beta"] in row for row in sample_rows):
        methods = ["j_pos", "j_esdp_without_beta", "j_best", "j_esdp"]

    bootstrap_rng = np.random.default_rng(20260809)
    random_rng = np.random.default_rng(20260809)
    result = {
        "object_id": object_id,
        "split": "diagnostic_test",
        "cohort_split_hash": cohorts.get("split_hash"),
        "n_test_tasks": len(test_ids),
        "n_calibration_tasks": len(calibration_ids),
        "sigma_esdp": sigma_esdp,
        "sigma_pos": sigma_pos,
        "hseq": hseq,
        "score_keys": score_key,
        "methods": {},
    }
    for method in methods:
        values = []
        for eid in test_ids:
            task_rows = by_eid[eid]
            soft = np.asarray([float(row[score_key[method]]) for row in task_rows])
            values.append(_task_values(task_rows, soft))
        result["methods"][method] = _aggregate(values, bootstrap_rng)

    random_aggregates = []
    for _ in range(random_repeats):
        values = [
            _task_values(by_eid[eid], random_rng.random(len(by_eid[eid])))
            for eid in test_ids
        ]
        random_aggregates.append(
            _aggregate(values, bootstrap_rng, bootstrap=False)
        )
    random_summary = {}
    for metric_name in _metric_keys():
        values = [float(v[metric_name]) for v in random_aggregates]
        random_summary[metric_name] = float(np.mean(values))
    random_summary["n_tasks"] = len(test_ids)
    random_summary["repeats"] = random_repeats
    result["methods"]["random"] = random_summary
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RAL_V2_ROOT / "e02_table_summary_hseq.json"))
    args = ap.parse_args()
    result = {
        object_id: summarize(object_id)
        for object_id in ("bottle", "bunny", "big_screwer")
    }
    out = Path(args.out)
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
