"""Paired G10/G20/G40 grasp-size analysis on shared endpoints."""
from __future__ import annotations

import json
import math
from collections import defaultdict

from new_experiment.ral_v2 import GRASP_SUBSETS, PAIRED_PROTOCOL
from new_experiment.ral_v2.atomic_io import write_json_atomic
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT
from new_experiment.ral_v2.objects import OBJECT_IDS
from new_experiment.ral_v2.paired_schema import input_kind


def _rows(object_id, subset, kind):
    p = RAL_V2_ROOT / object_id / "results" / f"RAL_paired_{subset}_{kind}" / "trials.jsonl"
    if not p.is_file():
        return []
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def _finite(x):
    return x is not None and math.isfinite(float(x))


def analyze(object_id: str) -> dict:
    audit = RAL_V2_ROOT / object_id / "paired_audit_v1" / "tasks.jsonl"
    meta = {}
    if audit.is_file():
        for r in (json.loads(l) for l in audit.read_text().splitlines() if l.strip()):
            meta[r["task_id"]] = r
    by = {s: _rows(object_id, s, "refinement") + _rows(object_id, s, "repair") for s in GRASP_SUBSETS}
    paired = defaultdict(dict)
    for s, rows in by.items():
        for r in rows:
            if r.get("method") != "cma_j_esdp":
                continue
            paired[r["task_id"]].setdefault(s, []).append(r)
    n = 0
    g20_win = g40_straight_zero = g20_cma_zero = 0
    for tid, blk in paired.items():
        if not all(s in blk for s in GRASP_SUBSETS):
            continue
        n += 1
        m = meta.get(tid, {})
        st = (m.get("straight_scores") or {})
        if st.get("G40", {}).get("c_star") == 0.0:
            g40_straight_zero += 1
        if any(x.get("zero_release") for x in blk["G20"]):
            g20_cma_zero += 1
        if any(x.get("zero_release") for x in blk["G20"]) and st.get("G40", {}).get("c_star") != 0.0:
            g20_win += 1
    return {
        "protocol": PAIRED_PROTOCOL,
        "object_id": object_id,
        "n_fully_paired": n,
        "g20_cma_zero": g20_cma_zero,
        "g40_straight_zero": g40_straight_zero,
        "g20_cma_beats_g40_straight_zero": g20_win,
        "actual_n": {s: len(by[s]) for s in GRASP_SUBSETS},
        "subset_kinds": {
            s: {
                tid: input_kind((meta.get(tid) or {}).get("straight_scores", {}).get(s, {}).get("c_star"))
                for tid in paired if s in paired[tid]
            }
            for s in GRASP_SUBSETS
        },
    }


def main():
    report = {oid: analyze(oid) for oid in OBJECT_IDS}
    write_json_atomic(RAL_V2_ROOT / "paired_grasp_size_summary.json", report)
    print(json.dumps({k: {a: b for a, b in v.items() if a != "subset_kinds"} for k, v in report.items()}, indent=2))


if __name__ == "__main__":
    main()
