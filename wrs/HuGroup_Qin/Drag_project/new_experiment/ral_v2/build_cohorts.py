"""Build exclusive endpoint cohorts from an annotated straight bank."""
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
from new_experiment.ral_v2.hash_utils import stable_hash

ensure_pythonpath()


TIER_SIZES = {
    "bottle": {
        "diagnostic_calibration": 20,
        "diagnostic_test": 40,
        "refinement_calibration": 20,
        "refinement_test": 50,
        "repair_calibration": 20,
        "repair_test": 50,
        "downstream_simulation": 20,
    },
    "bunny": {
        "diagnostic_calibration": 20,
        "diagnostic_test": 40,
        "refinement_calibration": 20,
        "refinement_test": 50,
        "repair_calibration": 10,
        "repair_test": 50,
        "downstream_simulation": 0,
    },
    "big_screwer": {
        "diagnostic_calibration": 20,
        "diagnostic_test": 40,
        "refinement_calibration": 20,
        "refinement_test": 50,
        "repair_calibration": 10,
        "repair_test": 50,
        "downstream_simulation": 0,
    },
}

DIAGNOSTIC_BASE_SIZES = {
    "bottle": (20, 40),
    "bunny": (10, 20),
    "big_screwer": (10, 20),
}


def build_cohorts(object_id: str, bank_dir: Path, out_path: Path, *, seed: int = 0) -> Path:
    endpoints = json.loads((bank_dir / "endpoints.json").read_text(encoding="utf-8"))
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / f"experiment_ral_v2_{object_id}.yaml"
    cfg = load_config(str(cfg_path), data_mode="full")
    sizes = dict(TIER_SIZES[object_id])
    ordered = sorted(endpoints, key=lambda e: stable_hash({"e": e["endpoint_id"], "salt": f"ral_v2_{object_id}_{seed}"}))
    refinement_ordered = [with_subset_cstar(e, cfg.grasp_subset) for e in ordered]
    refinement_by_id = {e["endpoint_id"]: e for e in refinement_ordered}
    used: set[str] = set()

    def take(n: int, pred) -> list[str]:
        out = []
        for e in ordered:
            if len(out) >= n:
                break
            eid = e["endpoint_id"]
            if eid in used:
                continue
            if pred(e):
                out.append(eid)
                used.add(eid)
        return out

    refinement_pool = [
        e for e in refinement_ordered
        if e.get("endpoint_valid") and 0.0 < float(e.get("c_star", "inf")) < float("inf")
    ]
    repair_pool = [e for e in ordered if e.get("endpoint_valid") and not bool(e.get("hard_pass"))]

    payload = {k: [] for k in COHORT_NAMES}
    # Reserve scarce repair / refinement first so diagnostic cannot steal them.
    payload["repair_calibration"] = take(
        sizes["repair_calibration"],
        lambda e: e.get("endpoint_valid") and not bool(e.get("hard_pass")),
    )
    payload["repair_test"] = take(
        sizes["repair_test"],
        lambda e: e.get("endpoint_valid") and not bool(e.get("hard_pass")),
    )

    ref_cal = matched_refinement_sample(
        [e for e in refinement_pool if e["endpoint_id"] not in used],
        MATCHED_REFINEMENT_STRATA["refinement_calibration"],
        seed=seed + 1,
    )
    payload["refinement_calibration"] = []
    for e in ref_cal:
        if e["endpoint_id"] not in used:
            payload["refinement_calibration"].append(e["endpoint_id"])
            used.add(e["endpoint_id"])

    ref_test = matched_refinement_sample(
        [e for e in refinement_pool if e["endpoint_id"] not in used],
        MATCHED_REFINEMENT_STRATA["refinement_test"],
        seed=seed + 2,
    )
    payload["refinement_test"] = []
    for e in ref_test:
        if e["endpoint_id"] not in used:
            payload["refinement_test"].append(e["endpoint_id"])
            used.add(e["endpoint_id"])

    base_cal, base_test = DIAGNOSTIC_BASE_SIZES[object_id]
    payload["diagnostic_calibration"] = take(base_cal, lambda e: True)
    payload["diagnostic_test"] = take(base_test, lambda e: True)
    payload["diagnostic_calibration"].extend(
        take(sizes["diagnostic_calibration"] - base_cal, lambda e: True)
    )
    payload["diagnostic_test"].extend(
        take(sizes["diagnostic_test"] - base_test, lambda e: True)
    )
    payload["downstream_simulation"] = take(sizes["downstream_simulation"], lambda e: True)
    payload.update({
        "object_id": object_id,
        "bank_dir": str(bank_dir),
        "sizes_requested": sizes,
        "sizes_actual": {k: len(payload[k]) for k in COHORT_NAMES},
        "witness_policy": "hidden_from_optimizer",
        "refinement_protocol": REFINEMENT_PROTOCOL,
        "refinement_grasp_subset": cfg.grasp_subset,
        "refinement_strata": {
            k: {f"C*={int(c)}": n for c, n in v.items()}
            for k, v in MATCHED_REFINEMENT_STRATA.items()
        },
        "refinement_strata_actual": {
            "refinement_calibration": dict(Counter(
                float(refinement_by_id[i]["c_star"])
                for i in payload["refinement_calibration"]
            )),
            "refinement_test": dict(Counter(
                float(refinement_by_id[i]["c_star"])
                for i in payload["refinement_test"]
            )),
        },
        "n_refinement_pool": len(refinement_pool),
        "n_repair_pool": len(repair_pool),
    })
    write_cohort_manifest(out_path, payload)
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--object-id", required=True)
    ap.add_argument("--bank-dir", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    bank = Path(args.bank_dir) if args.bank_dir else RAL_V2_ROOT / args.object_id / "smoke_bank"
    out = Path(args.out) if args.out else RAL_V2_ROOT / args.object_id / "cohorts.json"
    print("wrote", build_cohorts(args.object_id, bank, out, seed=args.seed))


if __name__ == "__main__":
    main()
