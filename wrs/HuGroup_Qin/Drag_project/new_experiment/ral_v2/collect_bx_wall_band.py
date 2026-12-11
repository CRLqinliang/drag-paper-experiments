"""Wall-band poses for big_box, labeled with the original pose-domain collector.

Each sample picks a stable placement, x and yaw, finds the wall boundary y_b
along +y by bisection, and places the object at y_b + d with
d ~ U(-60 mm, +50 mm) (d > 0 is inside the wall). Labels come from
``collect_branches_at_pose`` with the fps_20 grasps, so wall hits are all-zero
and free poses get full IK-family labels. Samples are appended to the dense
train/val/cal splits; test is copied unchanged.
"""
import pickle
import shutil
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path("/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project/ral_v2/big_box")
SRC = ROOT / "ebm_100k_g20_dense"
OUT = ROOT / "ebm_wallband_v1"
PKL = ROOT / "collection_wall_band" / "wallband.pkl"
MESH = "/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/objects/meshes/big_box.stl"
GRASP = "/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Shared_grasp_project/grasps/Big_box/big_box_grasp_fps_20.pickle"
N = 40000
SEED = 909
D_RANGE = (-0.06, 0.05)
X_RANGE = (-0.65, 0.65)
Y_RANGE = (0.0, 0.9)
WORKERS = 16

_W = {}


def _init(mesh=None, grasp=None):
    sys.path.append("/home/lqin/Desktop/wrs")
    import wrs.modeling.collision_model as mcm
    from wrs.HuGroup_Qin.robot_sim.nova2_wrsv3gripper_drag_env_with_wall import nova2_gripper_v3
    from wrs.manipulation.placement.flatsurface import FSReferencePoses
    robot = nova2_gripper_v3(enable_cc=True)
    robot.goto_given_conf(jnt_values=np.array([-90, -18.1839, 136.3675, -28.1078, -90.09, -350.7043]) * np.pi / 180)
    obj = mcm.CollisionModel(initor=MESH if mesh is None else mesh)
    fs = FSReferencePoses(obj_cmodel=obj, gravity_ray_mode="ray_start_to_com")
    with open(GRASP if grasp is None else grasp, "rb") as f:
        grasps = pickle.load(f)._grasp_list[:20]
    wall = [l.cmodel for l in robot.body.lnk_list if l.name == "drag_wall_link"][0]
    _W.update(robot=robot, obj=obj, fs=fs._poses, grasps=grasps, wall=wall)


def _hits(pos, rot):
    from data_collection.feasiblegrasp4drag_family_aware import _cd_hit
    obj = _W["obj"]
    obj.pos = np.asarray(pos, dtype=np.float64).copy()
    obj.rotmat = np.asarray(rot, dtype=np.float64).copy()
    return bool(_cd_hit(obj, _W["wall"]))


def _at_y(pos, y):
    out = np.asarray(pos, dtype=np.float64).copy()
    out[1] = float(y)
    return out


def _work(args):
    import wrs.basis.robot_math as rm
    from data_collection.feasiblegrasp4drag_family_aware import branch_family_id_from_q, collect_branches_at_pose
    stable, x, theta, d = args
    base = _W["fs"][stable][0].copy()
    base[0] = x
    rot = rm.rotmat_from_euler(0, 0, theta) @ _W["fs"][stable][1]
    lo, hi = Y_RANGE
    if _hits(_at_y(base, lo), rot) or not _hits(_at_y(base, hi), rot):
        return None
    for _ in range(16):
        mid = 0.5 * (lo + hi)
        if _hits(_at_y(base, mid), rot):
            hi = mid
        else:
            lo = mid
    pos = _at_y(base, hi + d)
    labels = np.zeros((20, 8), dtype=bool)
    for k, g in enumerate(_W["grasps"]):
        q = collect_branches_at_pose(_W["robot"], g, pos, rot, _W["obj"])
        for qq in q:
            branch = branch_family_id_from_q(qq, (0, 2, 4))
            if branch < 0:
                return None  # Exclude an undefined training label rather than make it negative.
            labels[k, branch] = True
    return pos, rot, int(stable), float(d), labels


def collect():
    rng = np.random.default_rng(SEED)
    _init()
    n_stable = len(_W["fs"])
    jobs = [
        (int(rng.integers(0, n_stable)), float(rng.uniform(*X_RANGE)),
         float(rng.uniform(0.0, 2.0 * np.pi)), float(rng.uniform(*D_RANGE)))
        for _ in range(int(N * 1.2))
    ]
    rows = []
    with get_context("spawn").Pool(WORKERS, initializer=_init) as pool:
        for i, r in enumerate(pool.imap(_work, jobs, chunksize=64)):
            if r is not None:
                rows.append(r)
            if (i + 1) % 2000 == 0:
                pos_rate = np.mean([r[4].any() for r in rows]) if rows else 0.0
                print(f"done {i + 1}/{len(jobs)} kept {len(rows)} pos_pose_rate {pos_rate:.3f}", flush=True)
            if len(rows) >= N:
                pool.terminate()
                break
    if len(rows) < N:
        raise RuntimeError(f"only kept {len(rows)}")
    PKL.parent.mkdir(parents=True, exist_ok=True)
    with PKL.open("wb") as f:
        pickle.dump(rows, f)
    print(f"wrote {PKL} n={len(rows)}", flush=True)
    return rows


def write_splits(rows):
    src = np.load(SRC / "train.npz")
    from experiment.ik_branch import require_branch_convention
    require_branch_convention(src, str(SRC / "train.npz"))
    if not bool(src["inputs_normalized"]):
        raise RuntimeError("SRC train.npz is not normalized")
    p_mean = np.asarray(src["p_mean"], dtype=np.float32)
    p_std = np.asarray(src["p_std"], dtype=np.float32)
    p_new = np.stack([
        np.concatenate([np.asarray(pos, dtype=np.float32), np.asarray(rot, dtype=np.float32)[:, :2].flatten()])
        for pos, rot, *_ in rows
    ])
    p_new = (p_new - p_mean) / p_std
    labels_new = np.stack([r[4] for r in rows])
    has_new = labels_new.reshape(len(rows), -1).any(1)
    order = np.random.default_rng(SEED).permutation(len(rows))
    n10 = len(rows) // 10
    parts = {"val": order[:n10], "cal": order[n10:2 * n10], "train": order[2 * n10:]}
    OUT.mkdir(parents=True, exist_ok=True)
    for name, idx in parts.items():
        old = np.load(SRC / f"{name}.npz")
        if not np.allclose(old["p_mean"], p_mean) or not np.allclose(old["p_std"], p_std):
            raise RuntimeError(f"{name}.npz norm stats differ from train")
        np.savez(
            OUT / f"{name}.npz",
            p=np.concatenate([old["p"], p_new[idx]]),
            labels=np.concatenate([old["labels"], labels_new[idx]]),
            has_positive=np.concatenate([old["has_positive"], has_new[idx]]),
            grasps=old["grasps"], p_mean=old["p_mean"], p_std=old["p_std"],
            grasp_mean=old["grasp_mean"], grasp_std=old["grasp_std"],
            inputs_normalized=np.asarray(True),
        )
        print(name, "old", len(old["p"]), "plus", len(idx), "pos_poses", int(has_new[idx].sum()), flush=True)
    shutil.copyfile(SRC / "test.npz", OUT / "test.npz")
    shutil.copyfile(SRC / "split_manifest.json", OUT / "split_manifest.json")
    (OUT / "train.yaml").write_text((SRC / "train.yaml").read_text().replace(str(SRC), str(OUT)))
    (OUT / "checkpoints").mkdir(exist_ok=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "rebuild":
        with PKL.open("rb") as f:
            write_splits(pickle.load(f))
    else:
        write_splits(collect())
