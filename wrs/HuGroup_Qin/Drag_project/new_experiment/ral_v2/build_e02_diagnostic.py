"""Independent E02 diagnostic bank, not the optimization master pool."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from new_experiment.ral_v2 import PAIRED_PROTOCOL
from new_experiment.ral_v2.atomic_io import write_json_atomic, write_npz_atomic
from new_experiment.ral_v2.attach_full40_masks import _load_robot_and_object, _pos0_rot0_for_start
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT
from new_experiment.ral_v2.hash_utils import stable_hash
from new_experiment.ral_v2.objects import get_object
from new_experiment.ral_v2.paired_schema import AUDIT_DIRNAME
from new_experiment.ral_v2.straight_bank import (
    build_straight_trajectory,
    pair_key,
    sample_disjoint_endpoints,
)


def _keys_from_pairs(rows: list[dict]) -> set:
    return {pair_key(r["start"], r["goal"], r["stable_idx"]) for r in rows}


def _forbidden(object_id: str) -> set:
    keys = set()
    paired = RAL_V2_ROOT / object_id / AUDIT_DIRNAME / "tasks.jsonl"
    if paired.is_file():
        rows = [json.loads(l) for l in paired.read_text().splitlines() if l.strip()]
        keys |= _keys_from_pairs(rows)
    for name in ("e01_paired_v1_n100", "e01_paired_v1"):
        e01 = RAL_V2_ROOT / object_id / name / "endpoints.json"
        if e01.is_file():
            keys |= _keys_from_pairs(json.loads(e01.read_text()))
    return keys


def build(object_id: str, n: int = 55) -> Path:
    spec = get_object(object_id)
    bank = RAL_V2_ROOT / object_id / "e02_diagnostic_bank_v1"
    bank.mkdir(parents=True, exist_ok=True)
    eps_path = bank / "endpoints.json"
    cohorts_path = RAL_V2_ROOT / object_id / "e02_diagnostic_cohorts.json"
    if eps_path.is_file() and cohorts_path.is_file():
        rows = json.loads(eps_path.read_text())
        if len(rows) >= n and all((bank / f"{r['endpoint_id']}.npz").is_file() for r in rows[:n]):
            return bank
    endpoints = sample_disjoint_endpoints(
        object_id, n, seed=spec.seed + 18000, forbidden=_forbidden(object_id),
    )
    _, _, _, _, fs, rm = _load_robot_and_object(object_id)
    rows = []
    for ep in endpoints:
        traj = build_straight_trajectory(ep["start"], ep["goal"], object_radius=spec.object_radius)
        pos0, rot0 = _pos0_rot0_for_start(
            ep["start"], fs[int(ep["stable_idx"])][0], fs[int(ep["stable_idx"])][1], rm,
        )
        write_npz_atomic(
            bank / f"{ep['endpoint_id']}.npz",
            se2=traj["se2"],
            pos0=np.asarray(pos0),
            rot0=np.asarray(rot0),
            start=np.asarray(ep["start"]),
            goal=np.asarray(ep["goal"]),
            straight_length=traj["straight_length"],
            n_waypoints=traj["n_waypoints"],
        )
        rows.append(ep)
    write_json_atomic(eps_path, rows)
    ids = [r["endpoint_id"] for r in rows]
    write_json_atomic(cohorts_path, {
        "protocol": PAIRED_PROTOCOL,
        "object_id": object_id,
        "diagnostic_calibration": ids[:20],
        "diagnostic_test": ids[20:],
        "split_hash": stable_hash({"protocol": PAIRED_PROTOCOL, "ids": ids}),
    })
    return bank


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--object-id", required=True)
    ap.add_argument("--n", type=int, default=55)
    args = ap.parse_args()
    print("wrote", build(args.object_id, args.n))


if __name__ == "__main__":
    main()
