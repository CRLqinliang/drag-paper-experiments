"""Freeze shared task IDs, seeds, and full-plan subsets."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from new_experiment.ral_v2 import PAIRED_PROTOCOL, WITNESS_STRATA
from new_experiment.ral_v2.atomic_io import write_json_atomic
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT
from new_experiment.ral_v2.hash_utils import stable_hash
from new_experiment.ral_v2.objects import get_object
from new_experiment.ral_v2.paired_schema import AUDIT_DIRNAME, STRAIGHT_BANK_DIRNAME


SEEDS = [0, 1, 2]
FULL_PLAN_N = 20
CALIBRATION_PER_STRATUM = 5
SENSITIVITY_PER_STRATUM = 3
STRATA = WITNESS_STRATA


def _ordered(rows: list[dict], object_id: str, kind: str, stratum: str) -> list[str]:
    ids = [
        r["task_id"]
        for r in rows
        if r["g20_input_kind"] == kind and r["g20_witness_stratum"] == stratum
    ]
    return sorted(
        ids,
        key=lambda task_id: stable_hash(
            {"id": task_id, "salt": f"{object_id}_{kind}_{stratum}"}
        ),
    )


def _balanced_take(groups: dict[str, list[str]], n: int) -> list[str]:
    selected = []
    depth = 0
    while len(selected) < n:
        added = False
        for stratum in STRATA:
            if depth < len(groups[stratum]):
                selected.append(groups[stratum][depth])
                added = True
                if len(selected) == n:
                    break
        if not added:
            break
        depth += 1
    return selected


def build(object_id: str) -> Path:
    bank = RAL_V2_ROOT / object_id / STRAIGHT_BANK_DIRNAME
    bank_rows = [
        json.loads(line)
        for line in (bank / "tasks.jsonl").read_text().splitlines()
        if line.strip()
    ]
    bank_ids = {r["task_id"] for r in bank_rows}
    audit = RAL_V2_ROOT / object_id / AUDIT_DIRNAME / "tasks.jsonl"
    rows = [
        r
        for r in (
            json.loads(line) for line in audit.read_text().splitlines() if line.strip()
        )
        if r["task_id"] in bank_ids
    ]
    if {r["task_id"] for r in rows} != bank_ids:
        raise ValueError(f"{object_id}: audit and witness-hidden bank task IDs differ")

    groups = {
        kind: {
            stratum: _ordered(rows, object_id, kind, stratum)
            for stratum in STRATA
        }
        for kind in ("refinement", "repair")
    }
    calibration = {
        kind: [
            task_id
            for stratum in STRATA
            for task_id in groups[kind][stratum][:CALIBRATION_PER_STRATUM]
        ]
        for kind in groups
    }
    test_groups = {
        kind: {
            stratum: groups[kind][stratum][CALIBRATION_PER_STRATUM:]
            for stratum in STRATA
        }
        for kind in groups
    }
    test = {
        kind: [
            task_id
            for stratum in STRATA
            for task_id in test_groups[kind][stratum]
        ]
        for kind in groups
    }
    full_plan = {
        kind: _balanced_take(test_groups[kind], FULL_PLAN_N)
        for kind in groups
    }
    sensitivity = {
        kind: [
            task_id
            for stratum in STRATA
            for task_id in test_groups[kind][stratum][:SENSITIVITY_PER_STRATUM]
        ]
        for kind in groups
    }
    payload = {
        "protocol": PAIRED_PROTOCOL,
        "object_id": object_id,
        "refinement_protocol": PAIRED_PROTOCOL,
        "repair_protocol": PAIRED_PROTOCOL,
        "optimizer_seeds": SEEDS,
        "refinement_calibration": calibration["refinement"],
        "repair_calibration": calibration["repair"],
        "refinement_test": test["refinement"],
        "repair_test": test["repair"],
        "optimization_sensitivity_refinement": sensitivity["refinement"],
        "optimization_sensitivity_repair": sensitivity["repair"],
        "full_plan_refinement": full_plan["refinement"],
        "full_plan_repair": full_plan["repair"],
        "n_refinement": sum(len(v) for v in groups["refinement"].values()),
        "n_repair": sum(len(v) for v in groups["repair"].values()),
        "split_policy": {
            "calibration_per_stratum": CALIBRATION_PER_STRATUM,
            "sensitivity_per_test_stratum": SENSITIVITY_PER_STRATUM,
            "full_plan_n_per_kind": FULL_PLAN_N,
            "calibration_test_disjoint": True,
        },
    }
    payload["split_hash"] = stable_hash({
        "protocol": PAIRED_PROTOCOL,
        "object_id": object_id,
        "splits": {
            key: value
            for key, value in payload.items()
            if isinstance(value, list)
        },
        "seeds": SEEDS,
        "object_seed": get_object(object_id).seed,
    })
    out = RAL_V2_ROOT / object_id / "paired_cohorts.json"
    write_json_atomic(out, payload)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--object-id", required=True)
    args = ap.parse_args()
    print("wrote", build(args.object_id))


if __name__ == "__main__":
    main()
