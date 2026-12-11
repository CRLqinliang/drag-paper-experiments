"""
将 trajectory_cache 输出的 v2 长轨迹在 Panda3D 中可视化（仿 data_collection/visualized_random_path + visualize_d_path）。

需与采集时相同的 object mesh、grasp pkl 与 WRS 环境。

在 Drag_project 根下执行，或用脚本绝对/相对路径直接跑（脚本会把 Drag_project 加入 ``sys.path``）：

    cd .../Drag_project
    python experiment/trajectory_cache/visualize_trajectory_cache_3d.py \
    --cache /home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project/experiment/trajectory_cache/data/eval_traj_bottle_109.pkl \
    --trajectory_id trj_00000 \
    --grasp_id 46 \
    --object_mesh_path /home/lqin/Desktop/wrs/wrs/HuGroup_Qin/objects/meshes/bottle.stl \
    --grasp_pickle /home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Shared_grasp_project/grasps/Bottle/bottle_grasp_109.pickle \
    --play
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
_DC = _drag / "data_collection"
if str(_DC) not in sys.path:
    sys.path.insert(0, str(_DC))

import wrs.modeling.geometric_model as mgm
import wrs.modeling.collision_model as mcm
import wrs.visualization.panda.world as wd
import wrs.HuGroup_Qin.Drag_project.data_collection.visualize_d_path as vdp
from wrs.HuGroup_Qin.robot_sim.nova2_wrsv3gripper_regrasp_env import nova2_gripper_v3

from experiment.lib.branch_family import family_ids_for_Qk


def wrap_pi(a: float) -> float:
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def _plan_r_rel(r_t: np.ndarray, r0: np.ndarray) -> float:
    r = np.asarray(r_t, np.float64) @ np.asarray(r0, np.float64).T
    return float(np.arctan2(r[1, 0], r[0, 0]))


def waypoints_to_eps_seq(waypoints: list) -> np.ndarray:
    """与 feasiblegrasp4drag_path_collection / visualized_random_path 一致 (H,3)。"""
    h = len(waypoints) - 1
    p0, r0 = waypoints[0]
    p0, r0 = np.asarray(p0, np.float64), np.asarray(r0, np.float64)
    eps = np.zeros((h, 3), dtype=np.float64)
    for t in range(h):
        pos_a, r_a = waypoints[t]
        pos_b, r_b = waypoints[t + 1]
        pos_a, r_a = np.asarray(pos_a, np.float64), np.asarray(r_a, np.float64)
        pos_b, r_b = np.asarray(pos_b, np.float64), np.asarray(r_b, np.float64)
        eps[t, 0] = float(pos_b[0] - pos_a[0])
        eps[t, 1] = float(pos_b[1] - pos_a[1])
        a0, a1 = _plan_r_rel(r_a, r0), _plan_r_rel(r_b, r0)
        eps[t, 2] = wrap_pi(a1 - a0)
    return eps


def v2_traj_to_dpath_record(tra: dict, grasp_id: int, fam: tuple) -> dict:
    """v2 单条轨迹 + 单 grasp -> visualize_path_segment_ik 所需 record。"""
    pos = np.asarray(tra["pos"], dtype=np.float64)
    rot = np.asarray(tra["rotmat"], dtype=np.float64)
    n = int(pos.shape[0])
    gmap = tra.get("grasps", {})
    gdata = gmap.get(int(grasp_id), gmap.get(str(int(grasp_id))))
    if gdata is None:
        raise KeyError(f"grasps 中无 grasp_id={grasp_id}")
    ql = gdata.get("Q")
    if not ql or len(ql) != n:
        raise ValueError("grasps[gid] 中 Q 与轨迹点数不一致或缺失")
    from experiment.ik_branch import BRANCH_CONVENTION
    if gdata.get("Q_family") is not None and len(gdata["Q_family"]) == n and gdata.get("branch_convention") == BRANCH_CONVENTION:
        qfam = gdata["Q_family"]
    else:
        qfam = [family_ids_for_Qk(np.asarray(ql[k], np.float64), fam) for k in range(n)]
    h = n - 1
    wpts = [(pos[k], rot[k]) for k in range(n)]
    eps_seq = waypoints_to_eps_seq(wpts)
    steps_q = [np.asarray(ql[k + 1], np.float64) for k in range(h)]
    steps_fam = [np.asarray(qfam[k + 1], np.int64) for k in range(h)]
    steps_ok = np.array([bool(st.shape[0] > 0) for st in steps_q], dtype=bool)
    q0 = np.asarray(ql[0], np.float64)
    q0_fam = np.asarray(qfam[0], np.int64)
    return {
        "pose_id": 0,
        "stable_idx": int(tra.get("stable_idx", 0)),
        "p0_pos": pos[0].copy(),
        "p0_rotmat": rot[0].copy(),
        "grasps": {
            int(grasp_id): {
                "Q0": q0,
                "Q0_family": q0_fam,
                "segments": [
                    {
                        "eps_seq": eps_seq,
                        "tag": "trajectory_cache_v2",
                        "steps_Q": steps_q,
                        "steps_Q_family": steps_fam,
                        "steps_ok": steps_ok,
                    }
                ],
            }
        },
    }


def _find_tr(blob: dict, tid: str) -> dict:
    for tr in blob.get("trajectories", []):
        if str(tr.get("trajectory_id")) == str(tid):
            return tr
    raise KeyError(f"无 trajectory_id={tid}")


def main():
    p = argparse.ArgumentParser(description="Visualize v2 trajectory cache in 3D (Panda3D)")
    p.add_argument("--cache", type=str, required=True, help="v2 .pkl")
    p.add_argument("--trajectory_id", type=str, required=True)
    p.add_argument("--grasp_id", type=int, required=True)
    p.add_argument("--object_mesh_path", type=str, required=True)
    p.add_argument("--grasp_pickle", type=str, required=True)
    p.add_argument("--family_joints", type=str, default="0,2,4")
    p.add_argument("--obj_alpha", type=float, default=0.9)
    p.add_argument("--robot_alpha", type=float, default=1.0, help="机器人/桌子不透明度 0~1")
    p.add_argument("--play", action="store_true")
    p.add_argument("--play_fps", type=float, default=1.5)
    p.add_argument("--no_xy_path", action="store_true")
    p.add_argument(
        "--xy_path_z",
        type=float,
        default=0.01,
        help="物体 (x,y) 投影折线所在世界 z (m)",
    )
    p.add_argument("--win_w", type=int, default=1280)
    p.add_argument("--win_h", type=int, default=720)
    args = p.parse_args()

    fam = tuple(int(x) for x in args.family_joints.split(","))
    with open(args.cache, "rb") as f:
        blob = pickle.load(f)
    if int(blob.get("version", -1)) != 2:
        raise SystemExit("需 version 2 的 pkl（build_trajectory_cache 输出）")
    tr = _find_tr(blob, args.trajectory_id)
    rec = v2_traj_to_dpath_record(tr, int(args.grasp_id), fam)

    base = wd.World(
        cam_pos=[2, 2, 2], lookat_pos=[0, 0.4, 0.3], w=int(args.win_w), h=int(args.win_h)
    )
    mgm.gen_frame().attach_to(base)

    obj = mcm.CollisionModel(initor=args.object_mesh_path)
    with open(args.grasp_pickle, "rb") as f:
        gc = pickle.load(f)
    robot = nova2_gripper_v3(enable_cc=True)
    init_jnv = np.array([-90, -18.1839, 136.3675, -28.1078, -90.09, -350.7043]) * np.pi / 180.0
    robot.goto_given_conf(jnt_values=init_jnv)
    grip = robot.end_effector

    vdp.visualize_path_segment_ik(
        rec,
        int(args.grasp_id),
        0,
        robot,
        grip,
        obj,
        gc,
        base,
        obj_alpha=float(np.clip(args.obj_alpha, 0.0, 1.0)),
        robot_alpha=float(np.clip(args.robot_alpha, 0.0, 1.0)),
        play=bool(args.play),
        play_fps=max(0.1, float(args.play_fps)),
        toggle_run=True,
        show_xy_path=not args.no_xy_path,
        xy_path_z=float(args.xy_path_z),
    )


if __name__ == "__main__":
    main()
