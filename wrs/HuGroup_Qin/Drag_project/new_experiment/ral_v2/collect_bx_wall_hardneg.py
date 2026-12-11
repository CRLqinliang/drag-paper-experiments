"""Poses a few millimetres inside the wall, labeled all-negative.

A sample is kept only when the object hits the wall, and shifting its
origin 8 mm away from the wall clears that hit. No IK: a wall hit makes
every grasp label 0 in the existing collector.
"""
import pickle
import shutil
import sys
from pathlib import Path

import numpy as np

import wrs.basis.robot_math as rm
import wrs.modeling.collision_model as mcm
from data_collection.feasiblegrasp4drag_family_aware import _cd_hit, pose_to_se2
from wrs.HuGroup_Qin.robot_sim.nova2_wrsv3gripper_drag_env_with_wall import nova2_gripper_v3
from wrs.manipulation.placement.flatsurface import FSReferencePoses

ROOT = Path("/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project/ral_v2/big_box")
SRC = ROOT / "ebm_100k_g20_dense"
OUT = ROOT / "ebm_hardneg_t02"
MESH = Path("/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/objects/meshes/big_box.stl")
N = 10000
SEED = 606
CLEAR_M = 0.008


def hits_wall(obj, wall, pos, rot) -> bool:
    obj.pos = np.asarray(pos, dtype=np.float64).copy()
    obj.rotmat = np.asarray(rot, dtype=np.float64).copy()
    return bool(_cd_hit(obj, wall))


def boundary_y(obj, wall, pos, rot) -> float | None:
    lo, hi = 0.05, 0.75
    if hits_wall(obj, wall, _at_y(pos, lo), rot):
        return None
    if not hits_wall(obj, wall, _at_y(pos, hi), rot):
        return None
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        if hits_wall(obj, wall, _at_y(pos, mid), rot):
            hi = mid
        else:
            lo = mid
    y = float(np.round(hi, 3))
    if not hits_wall(obj, wall, _at_y(pos, y), rot):
        y = float(np.round(y + 0.001, 3))
    if hits_wall(obj, wall, _at_y(pos, y - CLEAR_M), rot):
        return None
    if not hits_wall(obj, wall, _at_y(pos, y), rot):
        return None
    return y


def _at_y(pos, y):
    out = np.asarray(pos, dtype=np.float64).copy()
    out[1] = float(y)
    return out


def rot6d(rot):
    return np.asarray(rot, dtype=np.float32).reshape(3, 3)[:, :2].reshape(-1)


def main():
    rng = np.random.default_rng(SEED)
    robot = nova2_gripper_v3(enable_cc=True)
    wall = None
    for lnk in robot.body.lnk_list:
        if lnk.name == "drag_wall_link":
            wall = lnk.cmodel
    if wall is None:
        raise RuntimeError("drag_wall_link missing")
    obj = mcm.CollisionModel(initor=str(MESH))
    fs = FSReferencePoses(obj_cmodel=obj, gravity_ray_mode="ray_start_to_com")
    print(f"stable={len(fs._poses)}", flush=True)

    rows = []
    seen = set()
    tries = 0
    while len(rows) < N and tries < N * 40:
        tries += 1
        stable = int(rng.integers(0, len(fs._poses)))
        x = float(np.round(rng.uniform(-0.55, 0.55), 3))
        theta = float(rng.uniform(0.0, 2.0 * np.pi))
        base = fs._poses[stable][0].copy()
        base[0] = x
        rot = rm.rotmat_from_euler(0, 0, theta) @ fs._poses[stable][1]
        y = boundary_y(obj, wall, base, rot)
        if y is None:
            continue
        key = (stable, x, y, round(theta, 2))
        if key in seen:
            continue
        seen.add(key)
        pos = _at_y(base, y)
        rows.append((pos, rot, stable, y))
        if len(rows) % 500 == 0:
            print(f"kept {len(rows)}/{N} tries={tries} y={y:.3f}", flush=True)
    if len(rows) < N:
        raise RuntimeError(f"only kept {len(rows)} after {tries} tries")

    pkl = ROOT / "collection_wall_hardneg" / "hardneg.pkl"
    pkl.parent.mkdir(parents=True, exist_ok=True)
    records = []
    for i, (pos, rot, stable, y) in enumerate(rows):
        records.append({
            "pose_id": 2_000_000 + i,
            "stable_idx": stable,
            "p0_pos": pos,
            "p0_rotmat": rot,
            "p0_se2": pose_to_se2(pos, rot),
            "grasps": {g: {"Q0_family": np.zeros((0,), dtype=np.int64)} for g in range(20)},
            "meta": {"schema": "pose_domain_v1", "hard_negative": "wall_boundary", "y": y},
        })
    with pkl.open("wb") as f:
        pickle.dump(records, f)

    write_splits(rows)
    ys = np.array([y for *_, y in rows])
    print(f"y mean={ys.mean():.3f} min={ys.min():.3f} max={ys.max():.3f}", flush=True)
    print(f"wrote {pkl}", flush=True)


def write_splits(rows):
    """Append wall negatives in the same normalized coordinates as SRC.

    SRC splits are already normalized. New poses are raw pos3+rot6d, so they
    are standardized with SRC's p_mean/p_std before concatenation.
    """
    src = np.load(SRC / "train.npz")
    if not bool(src["inputs_normalized"]):
        raise RuntimeError(f"{SRC / 'train.npz'} is not normalized")
    p_mean = np.asarray(src["p_mean"], dtype=np.float32)
    p_std = np.asarray(src["p_std"], dtype=np.float32)
    k, b = src["labels"].shape[1], src["labels"].shape[2]
    p_new = np.stack([
        np.concatenate([np.asarray(pos, dtype=np.float32).reshape(3), rot6d(rot)])
        for pos, rot, *_rest in rows
    ])
    p_new = (p_new - p_mean) / p_std
    labels_new = np.zeros((len(rows), k, b), dtype=bool)
    has_new = np.zeros(len(rows), dtype=bool)
    order = np.random.default_rng(SEED).permutation(len(rows))
    n_val, n_cal = 1000, 1000
    parts = {
        "train": order[n_val + n_cal:],
        "val": order[:n_val],
        "cal": order[n_val:n_val + n_cal],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    for name, idx in parts.items():
        base_name = "train" if name == "train" else ("val" if name == "val" else "cal")
        old = np.load(SRC / f"{base_name}.npz")
        if not np.allclose(old["p_mean"], p_mean) or not np.allclose(old["p_std"], p_std):
            raise RuntimeError(f"{base_name}.npz norm stats differ from train")
        np.savez(
            OUT / f"{name}.npz",
            p=np.concatenate([old["p"], p_new[idx]]),
            labels=np.concatenate([old["labels"], labels_new[idx]]),
            has_positive=np.concatenate([old["has_positive"], has_new[idx]]),
            grasps=old["grasps"],
            p_mean=old["p_mean"],
            p_std=old["p_std"],
            grasp_mean=old["grasp_mean"],
            grasp_std=old["grasp_std"],
            inputs_normalized=np.asarray(True),
        )
        print(name, "old", len(old["p"]), "plus", len(idx), flush=True)
    shutil.copyfile(SRC / "test.npz", OUT / "test.npz")
    print("test copied", flush=True)


def rebuild():
    pkl = ROOT / "collection_wall_hardneg" / "hardneg.pkl"
    with pkl.open("rb") as f:
        records = pickle.load(f)
    rows = [(r["p0_pos"], r["p0_rotmat"]) for r in records]
    print(f"rebuild from {pkl} n={len(rows)}", flush=True)
    write_splits(rows)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "rebuild":
        rebuild()
    else:
        main()
