"""只画物体 (object) 沿轨迹的 3D ghosting，不涉及 robot/grasp/IK。

所有 grasp 在单个 waypoint 上均无 IK+collision-free 解的 pose 用红色，
其余用灰色；额外画一条物体质心的 (x,y) 折线。

    cd .../Drag_project
    python experiment/trajectory_cache/visualize_object_trajectory_3d.py \
    --cache /home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project/experiment/trajectory_cache/data/bspline_near_infeasible_smoke_bottle_57.pkl \
    --trajectory_id simple_00003_a000056_s0.0100 \
    --object_mesh_path /home/lqin/Desktop/wrs/wrs/HuGroup_Qin/objects/meshes/bottle.stl
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

_drag_project = Path(__file__).resolve().parent.parent.parent
if str(_drag_project) not in sys.path:
    sys.path.insert(0, str(_drag_project))

import numpy as np

from experiment.paths import drag_project_root_containing, ensure_wrs_pythonpath_from_drag_root

_drag = drag_project_root_containing(__file__)
ensure_wrs_pythonpath_from_drag_root(_drag)

from experiment.trajectory_cache.grasp_feasibility_viz import pose_infeasible_waypoint_mask

import wrs.modeling.geometric_model as mgm
import wrs.modeling.collision_model as mcm
import wrs.visualization.panda.world as wd

_OK_RGB = (0.9, 0.9, 0.9)
_FAILED_RGB = (0.9, 0.1, 0.1)


def _find_tr(blob: dict, tid: str) -> dict:
    for tr in blob.get("trajectories", []):
        if str(tr.get("trajectory_id")) == str(tid):
            return tr
    raise KeyError(f"no trajectory_id={tid}")


def _attach_xy_path(base, pos: np.ndarray, z: float, rgb=(0.1, 0.85, 0.2), alpha=0.95, thickness=0.0035) -> None:
    n = int(pos.shape[0])
    if n < 2:
        return
    pts = pos.copy()
    pts[:, 2] = float(z)
    edges = np.array([[i, i + 1] for i in range(n - 1)], dtype=np.int64)
    wf = mgm.gen_wireframe(vertices=lambda i: pts[int(i)], edges=edges, thickness=thickness, rgb=np.asarray(rgb), alpha=float(alpha))
    wf.attach_to(base)


def visualize_object_trajectory(
    tr: dict,
    obj_cmodel,
    base,
    obj_alpha: float = 0.85,
    show_xy_path: bool = True,
    xy_path_z: float = 0.01,
) -> None:
    pos = np.asarray(tr["pos"], dtype=np.float64)
    rot = np.asarray(tr["rotmat"], dtype=np.float64)
    n_pos = int(pos.shape[0])
    infeas = pose_infeasible_waypoint_mask(tr, n_pos)

    if show_xy_path:
        _attach_xy_path(base, pos, z=xy_path_z)

    oa = float(np.clip(obj_alpha, 0.0, 1.0))
    for k in range(n_pos):
        rgb = _FAILED_RGB if infeas[k] else _OK_RGB
        obj_t = obj_cmodel.copy()
        obj_t.pos = pos[k]
        obj_t.rotmat = rot[k]
        obj_t.rgba = np.array([rgb[0], rgb[1], rgb[2], oa], dtype=np.float64)
        obj_t.attach_to(base)


def main() -> None:
    p = argparse.ArgumentParser(description="Visualize object-only trajectory (no robot/IK) in 3D")
    p.add_argument("--cache", type=str, required=True)
    p.add_argument("--trajectory_id", type=str, required=True)
    p.add_argument("--object_mesh_path", type=str, required=True)
    p.add_argument("--obj_alpha", type=float, default=0.85)
    p.add_argument("--no_xy_path", action="store_true")
    p.add_argument("--xy_path_z", type=float, default=0.01)
    p.add_argument("--win_w", type=int, default=1280)
    p.add_argument("--win_h", type=int, default=720)
    args = p.parse_args()

    with open(args.cache, "rb") as f:
        blob = pickle.load(f)
    tr = _find_tr(blob, args.trajectory_id)
    fdp = tr.get("full_dp") or {}
    n_pos = int(np.asarray(tr["pos"]).shape[0])
    infeas = pose_infeasible_waypoint_mask(tr, n_pos)
    meta = tr.get("meta") or {}
    print(
        f"case_type={tr.get('case_type')} full_dp_success={fdp.get('success')} "
        f"failed_windows={fdp.get('failed_windows')} reach_gap={fdp.get('reach_gap')} "
        f"pose_infeasible_waypoints={int(infeas.sum())}/{n_pos} "
        f"pose_feasible_ratio={meta.get('pose_feasible_ratio')} "
        f"infeasible_difficulty={meta.get('infeasible_difficulty')}"
    )

    base = wd.World(cam_pos=[2, 2, 2], lookat_pos=[0, 0.4, 0.3], w=int(args.win_w), h=int(args.win_h))
    mgm.gen_frame().attach_to(base)
    obj = mcm.CollisionModel(initor=args.object_mesh_path)

    visualize_object_trajectory(
        tr, obj, base,
        obj_alpha=float(np.clip(args.obj_alpha, 0.0, 1.0)),
        show_xy_path=not args.no_xy_path,
        xy_path_z=float(args.xy_path_z),
    )
    base.run()


if __name__ == "__main__":
    main()
