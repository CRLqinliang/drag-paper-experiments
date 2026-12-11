"""Append start+goal-feasible endpoints into an existing bank."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from new_experiment.paths import ensure_pythonpath
from new_experiment.ral_v2.feasible_endpoint_sample import sample_feasible_endpoints
from new_experiment.ral_v2.objects import get_object
from new_experiment.ral_v2.straight_bank import build_straight_trajectory

ensure_pythonpath()


def append_feasible(object_id: str, bank_dir: Path, n_new: int, *, seed: int) -> int:
    bank_dir = Path(bank_dir)
    endpoints_path = bank_dir / "endpoints.json"
    endpoints = json.loads(endpoints_path.read_text(encoding="utf-8")) if endpoints_path.is_file() else []
    existing = {e["endpoint_id"] for e in endpoints}
    spec = get_object(object_id)
    added = 0
    base = len(endpoints)
    last_stats = {}
    round_i = 0
    while added < n_new:
        need = n_new - added
        cand, stats = sample_feasible_endpoints(
            object_id, need + 40, seed=seed + 1000 * round_i,
        )
        last_stats = stats
        for ep in cand:
            if added >= n_new:
                break
            eid = ep["endpoint_id"]
            if eid in existing:
                continue
            traj = build_straight_trajectory(ep["start"], ep["goal"], object_radius=spec.object_radius)
            np.savez(
                bank_dir / f"{eid}.npz",
                se2=traj["se2"],
                start=np.asarray(ep["start"], dtype=np.float64),
                goal=np.asarray(ep["goal"], dtype=np.float64),
                endpoint_id=eid,
                stable_idx=np.asarray(int(ep["stable_idx"]), dtype=np.int32),
                straight_length=traj["straight_length"],
                n_waypoints=traj["n_waypoints"],
                start_goal_feasible=np.asarray(True),
            )
            endpoints.append({
                **ep,
                "index": base + added,
                "straight_length": traj["straight_length"],
                "n_waypoints": traj["n_waypoints"],
                "se2_hash": traj["se2_hash"],
                "npz": f"{eid}.npz",
                "masks_attached": False,
                "start_goal_feasible": True,
            })
            existing.add(eid)
            added += 1
        round_i += 1
        if round_i > 20:
            raise RuntimeError(f"{object_id}: could not append {n_new}, got {added}")
    endpoints_path.write_text(json.dumps(endpoints, indent=2, sort_keys=True) + "\n")
    meta_path = bank_dir / "bank_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    meta.update({
        "n_endpoints": len(endpoints),
        "masks_status": "partial_or_pending",
        "constraint": "start_and_goal_feasible",
        "last_append_stats": last_stats,
    })
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    print(f"appended {added} (bank={len(endpoints)}) accept_rate={last_stats.get('accept_rate')}")
    return added


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--object-id", required=True)
    ap.add_argument("--bank-dir", required=True)
    ap.add_argument("--n-new", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    args = ap.parse_args()
    append_feasible(args.object_id, Path(args.bank_dir), args.n_new, seed=args.seed)


if __name__ == "__main__":
    main()
