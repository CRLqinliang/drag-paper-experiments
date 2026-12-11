"""Unbiased straight endpoint bank with full40 masks and K-subset slicing."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from new_experiment.ral_v2.hash_utils import array_sha1, stable_hash
from new_experiment.ral_v2.objects import WORKSPACE_LHS, get_object
from new_experiment.ral_v2.stretch import se2_path_length, straight_se2


def _n_stable_poses(object_id: str) -> int:
    import wrs.modeling.collision_model as mcm
    from wrs.manipulation.placement.flatsurface import FSReferencePoses

    spec = get_object(object_id)
    fs = FSReferencePoses(
        obj_cmodel=mcm.CollisionModel(initor=str(spec.mesh_path)),
        gravity_ray_mode=spec.gravity_ray_mode,
    )
    return int(len(fs._poses))


def sample_endpoints(
    object_id: str,
    n: int,
    *,
    seed: int | None = None,
    lhs: dict | None = None,
    n_stable: int | None = None,
) -> list[dict[str, Any]]:
    """Sample start/goal SE(2). Each endpoint also draws a frozen FS ``stable_idx``
    (same face for the whole straight line), matching data-collection protocol."""
    spec = get_object(object_id)
    rng = np.random.default_rng(int(spec.seed if seed is None else seed))
    box = lhs or WORKSPACE_LHS
    xlo, xhi = box["x"]
    ylo, yhi = box["y"]
    tlo, thi = box["theta"]
    n_fs = int(n_stable) if n_stable is not None else _n_stable_poses(object_id)
    if n_fs < 1:
        raise ValueError(f"{object_id}: no FS reference poses")
    out = []
    for i in range(int(n)):
        start = np.array([
            rng.uniform(xlo, xhi), rng.uniform(ylo, yhi), rng.uniform(tlo, thi),
        ], dtype=np.float64)
        goal = np.array([
            rng.uniform(xlo, xhi), rng.uniform(ylo, yhi), rng.uniform(tlo, thi),
        ], dtype=np.float64)
        stable_idx = int(rng.integers(0, n_fs))
        eid = stable_hash({
            "object_id": object_id,
            "stable_idx": stable_idx,
            "start": np.round(start, 6).tolist(),
            "goal": np.round(goal, 6).tolist(),
        })
        out.append({
            "endpoint_id": eid,
            "object_id": object_id,
            "stable_idx": stable_idx,
            "start": start.tolist(),
            "goal": goal.tolist(),
            "index": i,
        })
    return out


def pair_key(start, goal, stable_idx) -> tuple:
    return (
        int(stable_idx),
        tuple(np.round(np.asarray(start, dtype=float), 6).tolist()),
        tuple(np.round(np.asarray(goal, dtype=float), 6).tolist()),
    )


def sample_disjoint_endpoints(
    object_id: str,
    n: int,
    *,
    seed: int,
    forbidden: set | None = None,
) -> list[dict[str, Any]]:
    blocked = set(forbidden or ())
    out = []
    batch = 0
    while len(out) < n:
        for ep in sample_endpoints(object_id, n * 3, seed=int(seed) + batch * 100003):
            key = pair_key(ep["start"], ep["goal"], ep["stable_idx"])
            if key in blocked:
                continue
            blocked.add(key)
            ep["index"] = len(out)
            out.append(ep)
            if len(out) == n:
                break
        batch += 1
        if batch > 50:
            raise RuntimeError(f"{object_id}: could not sample {n} disjoint endpoints")
    return out


def build_straight_trajectory(
    start, goal, *, step_xy=0.01, step_theta=0.05, object_radius: float,
) -> dict[str, Any]:
    se2 = straight_se2(start, goal, step_xy=step_xy, step_theta=step_theta)
    ell = se2_path_length(se2, object_radius)
    return {
        "se2": se2,
        "straight_length": float(ell),
        "n_waypoints": int(se2.shape[0]),
        "se2_hash": array_sha1(se2),
    }


def slice_mode_masks(
    valid: np.ndarray,
    drag_valid: np.ndarray,
    master_indices: list[int],
    subset_indices: list[int],
    num_families: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Slice full40 mode masks [L+1,40*8] / [L,40*8] to a nested subset."""
    master_pos = {int(g): i for i, g in enumerate(master_indices)}
    cols = []
    for g in subset_indices:
        base = master_pos[int(g)] * num_families
        cols.extend(range(base, base + num_families))
    idx = np.asarray(cols, dtype=np.int64)
    return valid[:, idx], drag_valid[:, idx]


def natural_cstar_bucket(c_star: float, endpoint_valid: bool) -> str:
    if not endpoint_valid:
        return "endpoint_invalid"
    if not np.isfinite(c_star):
        return "cstar_inf"
    if float(c_star) == 0.0:
        return "cstar_0"
    return "cstar_finite_pos"


def write_endpoint_bank_meta(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True, default=str)
        f.write("\n")
