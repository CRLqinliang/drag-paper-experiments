"""Build unbiased straight endpoint bank (trajectories; masks optional)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from new_experiment.paths import ensure_pythonpath
from new_experiment.ral_v2.objects import get_object
from new_experiment.ral_v2.straight_bank import (
    build_straight_trajectory,
    natural_cstar_bucket,
    sample_endpoints,
    write_endpoint_bank_meta,
)

ensure_pythonpath()

NATURAL_BUCKETS = (
    "endpoint_invalid",
    "cstar_inf",
    "cstar_0",
    "cstar_finite_pos",
)


def attach_full40_masks(npz_path: Path, *, object_id: str, se2: np.ndarray) -> None:
    """Prefer ``python -m new_experiment.ral_v2.attach_full40_masks --bank-dir ...``."""
    from new_experiment.ral_v2.attach_full40_masks import annotate_bank
    annotate_bank(Path(npz_path).parent, object_id, max_endpoints=None)
    _ = se2  # per-file API kept for callers; bank-level annotate writes all npz


def build_bank(
    object_id: str,
    n_endpoints: int,
    out_dir: Path,
    *,
    seed: int | None = None,
    step_xy: float = 0.01,
    step_theta: float = 0.05,
) -> Path:
    spec = get_object(object_id)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    endpoints = sample_endpoints(object_id, n_endpoints, seed=seed)
    endpoint_records = []
    for ep in endpoints:
        traj = build_straight_trajectory(
            ep["start"],
            ep["goal"],
            step_xy=step_xy,
            step_theta=step_theta,
            object_radius=spec.object_radius,
        )
        eid = ep["endpoint_id"]
        npz_path = out_dir / f"{eid}.npz"
        np.savez(
            npz_path,
            se2=traj["se2"],
            start=np.asarray(ep["start"], dtype=np.float64),
            goal=np.asarray(ep["goal"], dtype=np.float64),
            endpoint_id=eid,
            stable_idx=np.asarray(int(ep.get("stable_idx", 0)), dtype=np.int32),
            straight_length=traj["straight_length"],
            n_waypoints=traj["n_waypoints"],
        )
        endpoint_records.append({
            "endpoint_id": eid,
            "object_id": object_id,
            "index": ep["index"],
            "stable_idx": int(ep.get("stable_idx", 0)),
            "start": ep["start"],
            "goal": ep["goal"],
            "straight_length": traj["straight_length"],
            "n_waypoints": traj["n_waypoints"],
            "se2_hash": traj["se2_hash"],
            "npz": str(npz_path.name),
            "masks_attached": False,
        })

    endpoints_path = out_dir / "endpoints.json"
    with endpoints_path.open("w", encoding="utf-8") as f:
        json.dump(endpoint_records, f, indent=2, sort_keys=True)
        f.write("\n")

    counters = {b: 0 for b in NATURAL_BUCKETS}
    for rec in endpoint_records:
        bucket = natural_cstar_bucket(float("nan"), endpoint_valid=False)
        counters[bucket] = counters.get(bucket, 0) + 1

    dist_path = out_dir / "natural_cstar_distribution.json"
    with dist_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "object_id": object_id,
                "status": "placeholder_pending_hgdp",
                "n_endpoints": len(endpoint_records),
                "counters": counters,
            },
            f,
            indent=2,
            sort_keys=True,
        )
        f.write("\n")

    meta_path = out_dir / "bank_meta.json"
    write_endpoint_bank_meta(meta_path, {
        "object_id": object_id,
        "object_radius": spec.object_radius,
        "n_endpoints": len(endpoint_records),
        "seed": spec.seed if seed is None else int(seed),
        "step_xy": step_xy,
        "step_theta": step_theta,
        "endpoints_json": str(endpoints_path.name),
        "natural_distribution": str(dist_path.name),
        "masks_status": "pending",
    })
    return meta_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Build RAL v2 straight endpoint bank")
    ap.add_argument("--object-id", required=True)
    ap.add_argument("--n-endpoints", type=int, required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    meta = build_bank(
        args.object_id,
        args.n_endpoints,
        Path(args.out_dir),
        seed=args.seed,
    )
    print("wrote", meta)


if __name__ == "__main__":
    main()
