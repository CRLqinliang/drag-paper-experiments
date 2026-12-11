"""Paired cell-wise tables for the three connectivity policies."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from new_experiment.ral_v2 import PAIRED_PROTOCOL
from new_experiment.ral_v2.atomic_io import write_json_atomic
from new_experiment.ral_v2.connectivity_policies import CELLS, POLICIES
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT
from new_experiment.ral_v2.objects import OBJECT_IDS


def _jsonl(path: Path):
    if not path.is_file():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def _boot(vals, rng, b=1000):
    if not vals:
        return None
    arr = np.asarray(vals, dtype=np.float64)
    draws = [float(arr[rng.integers(0, len(arr), len(arr))].mean()) for _ in range(b)]
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return [float(arr.mean()), float(lo), float(hi)]


def _median_boot(vals, rng, b=1000):
    if not vals:
        return None
    arr = np.asarray(vals, dtype=np.float64)
    draws = [float(np.median(arr[rng.integers(0, len(arr), len(arr))])) for _ in range(b)]
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return [float(np.median(arr)), float(lo), float(hi)]


def _metrics(rows):
    rng = np.random.default_rng(20260902)
    ok = [r for r in rows if r.get("plan_ok")]
    return {
        "n": len(rows),
        "graph_pass": _boot([1.0 if r.get("graph_pass") else 0.0 for r in rows], rng),
        "full_plan_success": _boot([1.0 if r.get("plan_ok") else 0.0 for r in rows], rng),
        "graph_pass_but_plan_fail": _boot(
            [1.0 if r.get("status") == "graph_pass_but_plan_fail" else 0.0 for r in rows], rng,
        ),
        "zero_release_success": _boot(
            [1.0 if r.get("plan_ok") and r.get("realized_release_count") == 0 else 0.0 for r in rows], rng,
        ),
        "median_release": _median_boot(
            [float(r["realized_release_count"]) for r in ok if r.get("realized_release_count") is not None], rng,
        ),
        "median_path_deviation": _median_boot(
            [float(r["path_deviation"]) for r in ok if r.get("path_deviation") is not None], rng,
        ),
        "median_total_time": _median_boot(
            [float(r["total_planning_time"]) for r in ok if r.get("total_planning_time") is not None], rng,
        ),
    }


def summarize_object(object_id: str) -> dict:
    rows = _jsonl(
        RAL_V2_ROOT / object_id / "results" / "RAL_full_plan_policies_v1" / "full_plan_policies.jsonl"
    )
    by = {}
    for cell in CELLS:
        by[cell] = {}
        for p in POLICIES:
            by[cell][p] = _metrics([r for r in rows if r.get("cell") == cell and r.get("policy") == p])
    by["overall"] = {p: _metrics([r for r in rows if r.get("policy") == p]) for p in POLICIES}
    return {"object_id": object_id, "n": len(rows), "cells": by}


def main():
    objects = {oid: summarize_object(oid) for oid in OBJECT_IDS}
    out = {
        "protocol": PAIRED_PROTOCOL,
        "objects": objects,
        "n_total": sum(v["n"] for v in objects.values()),
    }
    path = RAL_V2_ROOT / "full_plan_policies_summary_v1.json"
    write_json_atomic(path, out)
    print("wrote", path, "n", out["n_total"])


if __name__ == "__main__":
    main()
