"""Audit existing full-plan IDs into Rf/Rp × P0/P1_exact cells. Freeze before jobs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from new_experiment.ral_v2 import PAIRED_PROTOCOL
from new_experiment.ral_v2.atomic_io import write_json_atomic
from new_experiment.ral_v2.connectivity_policies import (
    CELL_N,
    CELLS,
    MANIFEST_NAME,
    SUBSET,
    cell_of,
    endpoint_overlap,
    p_label,
    witness_release_cost,
)
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT
from new_experiment.ral_v2.hash_utils import stable_hash
from new_experiment.ral_v2.objects import OBJECT_IDS
from new_experiment.ral_v2.paired_schema import AUDIT_DIRNAME


def _jsonl(path: Path):
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def _ordered(ids: list[str], salt: str) -> list[str]:
    return sorted(ids, key=lambda tid: stable_hash({"id": tid, "salt": salt}))


def audit_object(object_id: str) -> dict:
    audit = {
        r["task_id"]: r
        for r in _jsonl(RAL_V2_ROOT / object_id / AUDIT_DIRNAME / "tasks.jsonl")
    }
    cohorts = json.loads((RAL_V2_ROOT / object_id / "paired_cohorts.json").read_text())
    blocked = set(cohorts.get("refinement_calibration") or []) | set(
        cohorts.get("repair_calibration") or []
    )
    existing = list(cohorts.get("full_plan_refinement") or []) + list(
        cohorts.get("full_plan_repair") or []
    )
    labeled = []
    for tid, row in audit.items():
        cell = cell_of(row)
        labeled.append({
            "task_id": tid,
            "cell": cell,
            "p_label": p_label(row),
            "straight_type": row.get("g20_input_kind"),
            "endpoint_mode_overlap": endpoint_overlap(row),
            "witness_release_cost": witness_release_cost(row),
            "in_existing_full_plan": tid in existing,
            "in_calibration": tid in blocked,
        })
    pool = {
        c: [
            r["task_id"] for r in labeled
            if r["cell"] == c and not r["in_calibration"]
        ]
        for c in CELLS
    }
    selected = {}
    shortfall = {}
    for c in CELLS:
        prefer = _ordered([t for t in pool[c] if t in existing], f"{object_id}_{c}_keep")
        rest = _ordered([t for t in pool[c] if t not in existing], f"{object_id}_{c}_fill")
        take = (prefer + rest)[:CELL_N]
        selected[c] = take
        shortfall[c] = max(0, CELL_N - len(take))
    counts = {c: sum(1 for r in labeled if r["cell"] == c) for c in CELLS}
    counts["P>=1_observed"] = sum(1 for r in labeled if r["p_label"] == "P>=1_observed")
    return {
        "protocol": PAIRED_PROTOCOL,
        "object_id": object_id,
        "subset": SUBSET,
        "cell_n_target": CELL_N,
        "counts_all": counts,
        "pool_test": {c: len(pool[c]) for c in CELLS},
        "selected": selected,
        "shortfall": shortfall,
        "n_selected": sum(len(v) for v in selected.values()),
        "rows": labeled,
    }


def freeze_object(object_id: str) -> Path:
    report = audit_object(object_id)
    tasks = []
    for cell, ids in report["selected"].items():
        for tid in ids:
            row = next(r for r in report["rows"] if r["task_id"] == tid)
            tasks.append({
                "task_id": tid,
                "cell": cell,
                "p_label": row["p_label"],
                "straight_type": row["straight_type"],
                "endpoint_mode_overlap": row["endpoint_mode_overlap"],
                "witness_release_cost": row["witness_release_cost"],
            })
    payload = {
        "protocol": PAIRED_PROTOCOL,
        "object_id": object_id,
        "subset": SUBSET,
        "optimizer_seed": 0,
        "cell_n_target": CELL_N,
        "policies": ["fixed_mode", "path_only", "hybrid"],
        "selected": report["selected"],
        "shortfall": report["shortfall"],
        "tasks": tasks,
        "forbid_witness_warmstart": True,
    }
    payload["manifest_hash"] = stable_hash(payload)
    out = RAL_V2_ROOT / object_id / MANIFEST_NAME
    write_json_atomic(out, payload)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--object-id", default="all")
    ap.add_argument("--freeze", action="store_true")
    args = ap.parse_args()
    oids = OBJECT_IDS if args.object_id == "all" else (args.object_id,)
    for oid in oids:
        report = audit_object(oid)
        print(json.dumps({
            "object_id": oid,
            "counts_all": report["counts_all"],
            "pool_test": report["pool_test"],
            "selected_n": {c: len(report["selected"][c]) for c in CELLS},
            "shortfall": report["shortfall"],
        }, sort_keys=True))
        if args.freeze:
            print("wrote", freeze_object(oid))


if __name__ == "__main__":
    main()
