"""Rematch refinement cohorts to shared C* strata; freeze other cohorts."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from new_experiment.common.config import load_config
from new_experiment.paths import ensure_pythonpath
from new_experiment.ral_v2.cohorts import (
    COHORT_NAMES,
    MATCHED_REFINEMENT_STRATA,
    REFINEMENT_PROTOCOL,
    matched_refinement_sample,
    with_subset_cstar,
    write_cohort_manifest,
)
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT

ensure_pythonpath()

FROZEN = (
    "diagnostic_calibration",
    "diagnostic_test",
    "repair_calibration",
    "repair_test",
    "downstream_simulation",
)


def rematch(object_id: str, *, seed: int = 0, dry_run: bool = False) -> dict:
    root = RAL_V2_ROOT / object_id
    cohorts_path = root / "cohorts.json"
    bank_path = root / "straight_bank" / "endpoints.json"
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / f"experiment_ral_v2_{object_id}.yaml"
    cfg = load_config(str(cfg_path), data_mode="full")
    old = json.loads(cohorts_path.read_text(encoding="utf-8"))
    endpoints = [
        with_subset_cstar(e, cfg.grasp_subset)
        for e in json.loads(bank_path.read_text(encoding="utf-8"))
    ]
    by_id = {e["endpoint_id"]: e for e in endpoints}

    used = set()
    for name in FROZEN:
        for eid in old.get(name) or []:
            if eid in used:
                raise RuntimeError(f"{eid} duplicated in frozen cohorts")
            used.add(eid)

    pool = [
        e for e in endpoints
        if e.get("endpoint_valid")
        and 0.0 < float(e.get("c_star", "inf")) < float("inf")
        and e["endpoint_id"] not in used
    ]
    cal = matched_refinement_sample(
        pool, MATCHED_REFINEMENT_STRATA["refinement_calibration"], seed=seed + 1,
    )
    cal_ids = [e["endpoint_id"] for e in cal]
    used_ref = set(cal_ids)
    test = matched_refinement_sample(
        [e for e in pool if e["endpoint_id"] not in used_ref],
        MATCHED_REFINEMENT_STRATA["refinement_test"],
        seed=seed + 2,
    )
    test_ids = [e["endpoint_id"] for e in test]

    payload = {k: list(old.get(k) or []) for k in COHORT_NAMES}
    payload["refinement_calibration"] = cal_ids
    payload["refinement_test"] = test_ids
    payload.update({
        "object_id": object_id,
        "bank_dir": str(root / "straight_bank"),
        "refinement_protocol": REFINEMENT_PROTOCOL,
        "refinement_grasp_subset": cfg.grasp_subset,
        "refinement_strata": {
            k: {f"C*={int(c)}": n for c, n in v.items()}
            for k, v in MATCHED_REFINEMENT_STRATA.items()
        },
        "refinement_strata_actual": {
            "refinement_calibration": dict(Counter(float(by_id[i]["c_star"]) for i in cal_ids)),
            "refinement_test": dict(Counter(float(by_id[i]["c_star"]) for i in test_ids)),
        },
        "n_eligible_positive_cost": len(pool),
        "sizes_actual": {k: len(payload[k]) for k in COHORT_NAMES},
        "frozen_non_refinement": True,
        "previous_split_hash": old.get("split_hash"),
    })

    if dry_run:
        return payload
    write_cohort_manifest(cohorts_path, payload)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--object-id", default="")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    ids = ["bottle", "bunny", "big_screwer"] if args.all else [args.object_id]
    if not ids[0]:
        raise SystemExit("pass --object-id or --all")
    for oid in ids:
        payload = rematch(oid, seed=args.seed, dry_run=args.dry_run)
        print(
            oid,
            "split_hash=", payload.get("split_hash"),
            "cal=", payload["refinement_strata_actual"]["refinement_calibration"],
            "test=", payload["refinement_strata_actual"]["refinement_test"],
            "elig=", payload["n_eligible_positive_cost"],
        )


if __name__ == "__main__":
    main()
