"""Verify a paired audit pool and emit shortfall."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from new_experiment.ral_v2 import GRASP_SUBSETS, PAIRED_PROTOCOL
from new_experiment.ral_v2.atomic_io import write_json_atomic
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT
from new_experiment.ral_v2.paired_schema import (
    AUDIT_DIRNAME,
    INPUT_KINDS,
    assert_nested,
    quotas,
    release_stratum,
)


def verify(object_id: str, audit_dir: Path) -> dict:
    rows = [json.loads(l) for l in (audit_dir / "tasks.jsonl").read_text().splitlines() if l.strip()]
    ids = [r["task_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{object_id}: duplicate task_id")
    counts = {k: {s: 0 for s in quotas()[k]} for k in INPUT_KINDS}
    for r in rows:
        if r.get("protocol") != PAIRED_PROTOCOL:
            raise ValueError(f"{r['task_id']}: bad protocol")
        npz = np.load(audit_dir / r["npz"])
        if "witness_se2" not in npz.files or "straight_se2" not in npz.files:
            raise ValueError(f"{r['task_id']}: missing paths")
        if not np.isfinite(r["witness_scores"]["G10"]["c_star"]):
            raise ValueError(f"{r['task_id']}: G10 witness not finite")
        assert_nested(r["straight_scores"])
        assert_nested(r["witness_scores"])
        s = release_stratum(r["witness_scores"]["G20"]["c_star"])
        if s != r["g20_witness_stratum"]:
            raise ValueError(f"{r['task_id']}: stratum mismatch")
        shared = r.get("shared_endpoint_modes_by_subset")
        exact = r.get("pair_optimal_c_certified_by_subset")
        if not isinstance(shared, dict) or not isinstance(exact, dict):
            raise ValueError(f"{r['task_id']}: missing subset certificates")
        if any(subset not in shared or subset not in exact for subset in GRASP_SUBSETS):
            raise ValueError(f"{r['task_id']}: incomplete subset certificates")
        counts[r["g20_input_kind"]][s] += 1
    q = quotas()
    shortfall = {k: {s: max(0, q[k][s] - counts[k][s]) for s in q[k]} for k in INPUT_KINDS}
    report = {
        "protocol": PAIRED_PROTOCOL,
        "object_id": object_id,
        "n": len(rows),
        "counts": counts,
        "targets": q,
        "shortfall": shortfall,
        "ok": all(v == 0 for k in shortfall for v in shortfall[k].values()),
    }
    write_json_atomic(audit_dir / "verify_report.json", report)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--object-id", required=True)
    ap.add_argument("--audit-dir")
    args = ap.parse_args()
    d = Path(args.audit_dir) if args.audit_dir else RAL_V2_ROOT / args.object_id / AUDIT_DIRNAME
    print(json.dumps(verify(args.object_id, d), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
