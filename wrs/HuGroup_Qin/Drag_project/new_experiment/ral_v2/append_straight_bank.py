"""Append new straight endpoints into an existing bank (keeps annotated ones)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from new_experiment.paths import ensure_pythonpath
from new_experiment.ral_v2.objects import get_object
from new_experiment.ral_v2.straight_bank import build_straight_trajectory, sample_endpoints

ensure_pythonpath()


def append_bank(object_id: str, bank_dir: Path, n_new: int, *, seed: int) -> int:
    bank_dir = Path(bank_dir)
    endpoints_path = bank_dir / "endpoints.json"
    endpoints = json.loads(endpoints_path.read_text(encoding="utf-8")) if endpoints_path.is_file() else []
    existing = {e["endpoint_id"] for e in endpoints}
    spec = get_object(object_id)
    # oversample then dedupe
    cand = sample_endpoints(object_id, max(n_new * 3, n_new + 10), seed=seed)
    added = 0
    base_index = len(endpoints)
    for ep in cand:
        if added >= n_new:
            break
        eid = ep["endpoint_id"]
        if eid in existing:
            continue
        traj = build_straight_trajectory(
            ep["start"], ep["goal"], object_radius=spec.object_radius,
        )
        npz_path = bank_dir / f"{eid}.npz"
        np.savez(
            npz_path,
            se2=traj["se2"],
            start=np.asarray(ep["start"], dtype=np.float64),
            goal=np.asarray(ep["goal"], dtype=np.float64),
            endpoint_id=eid,
            stable_idx=np.asarray(int(ep["stable_idx"]), dtype=np.int32),
            straight_length=traj["straight_length"],
            n_waypoints=traj["n_waypoints"],
        )
        endpoints.append({
            "endpoint_id": eid,
            "object_id": object_id,
            "index": base_index + added,
            "stable_idx": int(ep["stable_idx"]),
            "start": ep["start"],
            "goal": ep["goal"],
            "straight_length": traj["straight_length"],
            "n_waypoints": traj["n_waypoints"],
            "se2_hash": traj["se2_hash"],
            "npz": npz_path.name,
            "masks_attached": False,
        })
        existing.add(eid)
        added += 1
    endpoints_path.write_text(json.dumps(endpoints, indent=2, sort_keys=True) + "\n")
    meta_path = bank_dir / "bank_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    meta.update({"n_endpoints": len(endpoints), "masks_status": "partial_or_pending"})
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    return added


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--object-id", required=True)
    ap.add_argument("--bank-dir", required=True)
    ap.add_argument("--n-new", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    args = ap.parse_args()
    n = append_bank(args.object_id, Path(args.bank_dir), args.n_new, seed=args.seed)
    print(f"appended {n} -> {args.bank_dir}")


if __name__ == "__main__":
    main()
