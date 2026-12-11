"""Append unused G20 hard-fail IDs onto repair_test. Keep existing IDs and split_hash."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from new_experiment.paths import ensure_pythonpath
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT
from new_experiment.ral_v2.hash_utils import stable_hash

ensure_pythonpath()

COHORT_KEYS = (
    "diagnostic_calibration",
    "diagnostic_test",
    "refinement_calibration",
    "refinement_test",
    "repair_calibration",
    "repair_test",
    "downstream_simulation",
)


def _g20_hard_fail(ep: dict) -> bool:
    ss = (ep.get("subset_scores") or {}).get("G20") or {}
    return bool(ep.get("endpoint_valid")) and ss.get("hard_pass") is False


def expand_repair_test(object_id: str, target: int = 50, seed: int = 0) -> dict:
    root = RAL_V2_ROOT / object_id
    bank = json.loads((root / "straight_bank" / "endpoints.json").read_text())
    coh_path = root / "cohorts.json"
    coh = json.loads(coh_path.read_text())
    used = set()
    for k in COHORT_KEYS:
        used.update(coh.get(k) or [])
    cur = list(coh.get("repair_test") or [])
    if len(cur) >= target:
        return {"object_id": object_id, "n": len(cur), "added": 0, "ids": cur}
    ordered = sorted(
        bank,
        key=lambda e: stable_hash({"e": e["endpoint_id"], "salt": f"ral_v2_{object_id}_{seed}"}),
    )
    added = []
    for e in ordered:
        if len(cur) + len(added) >= target:
            break
        eid = e["endpoint_id"]
        if eid in used or eid in cur:
            continue
        if _g20_hard_fail(e):
            added.append(eid)
    if len(cur) + len(added) < target:
        raise RuntimeError(
            f"{object_id}: need {target} repair_test, have {len(cur)}+{len(added)}"
        )
    new_ids = cur + added
    old_hash = coh["split_hash"]
    coh["repair_test"] = new_ids
    sizes = dict(coh.get("sizes_requested") or {})
    sizes["repair_test"] = target
    coh["sizes_requested"] = sizes
    actual = dict(coh.get("sizes_actual") or {})
    actual["repair_test"] = len(new_ids)
    coh["sizes_actual"] = actual
    coh["split_hash"] = old_hash
    coh["repair_test_expanded_to"] = target
    coh_path.write_text(json.dumps(coh, indent=2, sort_keys=True) + "\n")
    return {"object_id": object_id, "n": len(new_ids), "added": len(added), "ids": new_ids}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--object-id", required=True)
    ap.add_argument("--target", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = expand_repair_test(args.object_id, target=args.target, seed=args.seed)
    print(json.dumps({k: out[k] for k in ("object_id", "n", "added")}, indent=2))


if __name__ == "__main__":
    main()
