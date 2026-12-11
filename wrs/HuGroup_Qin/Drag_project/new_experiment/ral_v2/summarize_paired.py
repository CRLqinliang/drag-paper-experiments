"""Aggregate paired_v1 results. Missing stages stay not_reported."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from new_experiment.ral_v2 import GRASP_SUBSETS, PAIRED_PROTOCOL
from new_experiment.ral_v2.atomic_io import write_json_atomic
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT
from new_experiment.ral_v2.objects import DISPLAY_NAMES, OBJECT_IDS
from new_experiment.ral_v2.paired_schema import input_kind


def _load_json(path: Path):
    return json.loads(path.read_text()) if path.is_file() else None


def _jsonl(path: Path):
    if not path.is_file():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def _boot(task_vals, rng, b=1000):
    if not task_vals:
        return None, None, None
    arr = np.asarray(task_vals, dtype=np.float64)
    mean = float(arr.mean())
    draws = []
    for _ in range(b):
        draws.append(float(arr[rng.integers(0, len(arr), len(arr))].mean()))
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return mean, float(lo), float(hi)


def _opt(object_id: str) -> dict:
    audit = {r["task_id"]: r for r in _jsonl(RAL_V2_ROOT / object_id / "paired_audit_v1" / "tasks.jsonl")}
    out = {}
    rng = np.random.default_rng(20260901)
    for sub in GRASP_SUBSETS:
        rows = []
        for kind in ("refinement", "repair"):
            rows.extend(_jsonl(RAL_V2_ROOT / object_id / "results" / f"RAL_paired_{sub}_{kind}" / "trials.jsonl"))
        rows = [r for r in rows if r.get("method") == "cma_j_esdp"]
        if not rows:
            out[sub] = {"status": "not_reported", "n_trials": 0}
            continue
        by_task = {}
        for r in rows:
            by_task.setdefault(r["task_id"], []).append(r)
        own = {"refinement": [], "repair": [], "zero": [], "overall_zero": []}
        for tid, ts in by_task.items():
            st = (audit.get(tid) or {}).get("straight_scores", {}).get(sub, {})
            kind = input_kind(st.get("c_star"))
            zeros = [1.0 if t.get("zero_release") else 0.0 for t in ts]
            own["overall_zero"].append(float(np.mean(zeros)))
            if kind is None:
                own["zero"].append(float(np.mean(zeros)))
            elif kind in own:
                own[kind].append(float(np.mean(zeros)))
        out[sub] = {
            "status": "ok",
            "n_tasks": len(by_task),
            "n_trials": len(rows),
            "R0_overall": _boot(own["overall_zero"], rng),
            "R0_refinement": _boot(own["refinement"], rng),
            "n_refinement": len(own["refinement"]),
            "n_repair": len(own["repair"]),
            "n_zero_own": len(own["zero"]),
        }
    return out


def main():
    report = {
        "protocol": PAIRED_PROTOCOL,
        "status": "partial",
        "objects": {},
    }
    complete = True
    for oid in OBJECT_IDS:
        e01 = _load_json(RAL_V2_ROOT / oid / "results" / "RAL_E01_paired_v1" / "e01_summary.json")
        e02 = {
            s: _load_json(RAL_V2_ROOT / oid / "results" / f"RAL_E02_paired_{s}" / "e02_run_meta.json")
            for s in GRASP_SUBSETS
        }
        pool = _load_json(RAL_V2_ROOT / oid / "paired_audit_v1" / "summary.json")
        ebm = _load_json(RAL_V2_ROOT / oid / "ebm_100k_paired_v1" / "ebm_100k_gate.json")
        block = {
            "display": DISPLAY_NAMES[oid],
            "ebm": ebm if ebm else {"status": "not_reported"},
            "pool": pool if pool else {"status": "not_reported"},
            "e01": e01 if e01 else {"status": "not_reported"},
            "e02": {s: ("ok" if e02[s] else "not_reported") for s in GRASP_SUBSETS},
            "opt": _opt(oid),
        }
        if not ebm or not pool or not e01:
            complete = False
        report["objects"][oid] = block
    report["status"] = "complete" if complete else "not_reported_or_partial"
    write_json_atomic(RAL_V2_ROOT / "paired_v1_summary.json", report)
    write_json_atomic(RAL_V2_ROOT / "paper_run_manifest.json", {
        "protocol": PAIRED_PROTOCOL,
        "summary": str(RAL_V2_ROOT / "paired_v1_summary.json"),
        "main_numbers": "not_reported" if report["status"] != "complete" else "paired_v1_summary.json",
        "old_pressure_test": "isolated",
    })
    print(json.dumps({"status": report["status"], "objects": list(report["objects"])}, indent=2))


if __name__ == "__main__":
    main()
