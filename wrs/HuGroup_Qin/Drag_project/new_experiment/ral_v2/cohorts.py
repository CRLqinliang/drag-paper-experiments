"""Exclusive endpoint cohorts for diagnostic / refinement / repair / sim."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from new_experiment.ral_v2.hash_utils import stable_hash


COHORT_NAMES = (
    "diagnostic_calibration",
    "diagnostic_test",
    "refinement_calibration",
    "refinement_test",
    "repair_calibration",
    "repair_test",
    "downstream_simulation",
)

REFINEMENT_PROTOCOL = "matched_cstar_v2"


def with_subset_cstar(row: dict[str, Any], grasp_subset: str) -> dict[str, Any]:
    """Return an endpoint row scored for the configured grasp subset."""
    score = row["subset_scores"][grasp_subset]
    return {
        **row,
        "c_star": float(score["c_star"]),
        "hard_pass": bool(score["hard_pass"]),
    }


def split_endpoints_by_hash(
    endpoint_ids: list[str],
    sizes: dict[str, int],
    *,
    salt: str = "ral_v2_split_v1",
) -> dict[str, list[str]]:
    """Assign each endpoint to at most one cohort; leftovers stay unassigned."""
    ordered = sorted(endpoint_ids, key=lambda e: stable_hash({"e": e, "salt": salt}))
    out = {name: [] for name in COHORT_NAMES}
    cursor = 0
    for name in COHORT_NAMES:
        n = int(sizes.get(name, 0))
        out[name] = ordered[cursor: cursor + n]
        cursor += n
    out["_unassigned"] = ordered[cursor:]
    return out


def stratified_refinement_sample(
    rows: list[dict[str, Any]],
    n: int,
    *,
    seed: int,
) -> list[dict[str, Any]]:
    """Sample 0<C*<inf straight tasks stratified by C*=1/2/>=3."""
    buckets = {"1": [], "2": [], "ge3": []}
    for r in rows:
        c = float(r["c_star"])
        if not (0.0 < c < float("inf")):
            continue
        if c == 1.0:
            buckets["1"].append(r)
        elif c == 2.0:
            buckets["2"].append(r)
        else:
            buckets["ge3"].append(r)
    rng = np.random.default_rng(seed)
    # round-robin until n filled
    keys = ["1", "2", "ge3"]
    for k in keys:
        rng.shuffle(buckets[k])
    picked = []
    idxs = {k: 0 for k in keys}
    while len(picked) < n:
        progressed = False
        for k in keys:
            i = idxs[k]
            if i < len(buckets[k]):
                picked.append(buckets[k][i])
                idxs[k] = i + 1
                progressed = True
                if len(picked) >= n:
                    break
        if not progressed:
            break
    return picked


# Shared RAL-E03 difficulty: cal 17×C*=1 + 3×C*=2; test 41×C*=1 + 9×C*=2.
MATCHED_REFINEMENT_STRATA = {
    "refinement_calibration": {1.0: 17, 2.0: 3},
    "refinement_test": {1.0: 41, 2.0: 9},
}


def matched_refinement_sample(
    rows: list[dict[str, Any]],
    counts: dict[float, int],
    *,
    seed: int,
) -> list[dict[str, Any]]:
    """Exact C* counts for cross-object matched refinement cohorts."""
    buckets: dict[float, list[dict[str, Any]]] = {1.0: [], 2.0: []}
    for r in rows:
        c = float(r["c_star"])
        if c in buckets:
            buckets[c].append(r)
    rng = np.random.default_rng(seed)
    picked: list[dict[str, Any]] = []
    for c, n in counts.items():
        pool = list(buckets.get(float(c), []))
        rng.shuffle(pool)
        if len(pool) < int(n):
            raise RuntimeError(
                f"need {n} tasks with C*={c}, have {len(pool)}"
            )
        picked.extend(pool[: int(n)])
    rng.shuffle(picked)
    return picked


def write_cohort_manifest(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # exclusivity gate
    seen = {}
    for name in COHORT_NAMES:
        for eid in payload.get(name) or []:
            if eid in seen:
                raise ValueError(f"endpoint {eid} in both {seen[eid]} and {name}")
            seen[eid] = name
    payload = dict(payload)
    payload["split_hash"] = stable_hash({k: payload.get(k) for k in COHORT_NAMES})
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")
