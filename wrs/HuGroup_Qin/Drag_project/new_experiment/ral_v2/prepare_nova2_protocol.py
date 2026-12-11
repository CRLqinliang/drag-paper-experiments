"""Write Nova2 manual task packs for Bottle, Bunny, Pitcher."""
from __future__ import annotations

import json
from pathlib import Path

from new_experiment.ral_v2.atomic_io import write_json_atomic
from new_experiment.ral_v2.campaign import (
    CAMPAIGN,
    LEGACY_CAMPAIGN,
    matching_rows,
    nova2_dir,
    opt_dir,
    with_prior,
)
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT

OBJECTS = ("bottle", "bunny", "pitcher")
KINDS = ("refinement", "repair")


def _frozen_ids(object_id: str) -> dict[str, list[str]]:
    prev = RAL_V2_ROOT / f"nova2_manual_{LEGACY_CAMPAIGN}" / f"{object_id}_tasks.json"
    if not prev.is_file():
        return {}
    return json.loads(prev.read_text())["tasks"]


def _ids(object_id: str, kind: str) -> list[str]:
    frozen = _frozen_ids(object_id).get(kind)
    if frozen:
        return list(frozen)
    if kind == "zero":
        e01 = RAL_V2_ROOT / object_id / "results" / "RAL_E01_paired_v1" / "e01_endpoints.json"
        if not e01.is_file():
            return []
        rows = json.loads(e01.read_text())
        return [
            r.get("endpoint_id") or r.get("task_id")
            for r in rows
            if ((r.get("subset_scores") or {}).get("G20") or {}).get("c_star") == 0.0
        ][:10]
    rows = matching_rows(opt_dir(object_id, "G20", kind) / "trials.jsonl")
    ids = []
    seen = set()
    for r in rows:
        tid = r.get("task_id")
        if tid and tid not in seen:
            seen.add(tid)
            ids.append(tid)
        if len(ids) >= 10:
            break
    if ids:
        return ids
    bank = RAL_V2_ROOT / object_id / "paired_straight_bank_v1" / "tasks.jsonl"
    if not bank.is_file():
        return []
    rows = [json.loads(l) for l in bank.read_text().splitlines() if l.strip()]
    cohorts = json.loads(
        (RAL_V2_ROOT / object_id / "paired_cohorts.json").read_text()
    )
    test_ids = set(cohorts[f"{kind}_test"])
    return [
        r["task_id"]
        for r in rows
        if r.get("g20_input_kind") == kind and r["task_id"] in test_ids
    ][:10]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", default=CAMPAIGN)
    args = ap.parse_args()
    root = nova2_dir(args.campaign)
    root.mkdir(parents=True, exist_ok=True)
    for oid in OBJECTS:
        pack = with_prior({
            "protocol": args.campaign,
            "object_id": oid,
            "subset": "G20",
            "success": {"xy_m": 0.02, "yaw_deg": 15.0},
            "pipeline": [
                "FoundationPose", "HG-DP", "ESDP-CMA", "full-plan", "manual execute", "remeasure",
            ],
            "tasks": {k: _ids(oid, k) for k in KINDS},
            "log_fields": [
                "task_id", "kind", "C0", "Cstar",
                "init_plan_ok", "init_exec_ok",
                "opt_graph_ok", "opt_plan_ok", "opt_exec_ok",
                "xy_err", "yaw_err", "notes",
            ],
        })
        write_json_atomic(root / f"{oid}_tasks.json", pack)
        lines = [
            "task_id,kind,C0,Cstar,init_plan_ok,init_exec_ok,"
            "opt_graph_ok,opt_plan_ok,opt_exec_ok,xy_err,yaw_err,notes"
        ]
        for k, ids in pack["tasks"].items():
            for tid in ids:
                lines.append(f"{tid},{k},,,,,,,,,,,")
        log = root / f"{oid}_log.csv"
        if not log.is_file():
            log.write_text("\n".join(lines) + "\n")
    print("wrote", root)


if __name__ == "__main__":
    main()
