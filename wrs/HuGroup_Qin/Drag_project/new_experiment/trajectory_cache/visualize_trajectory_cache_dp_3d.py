"""
将 trajectory_cache v2 轨迹经 Global DP 优化后的关节序列在 Panda3D 中可视化。

与 visualize_GT_plan.ipynb 一致：对所有 grasp 建 Qlists，solve_global_grasp_family_dp，
再从 q_tensor 取最优 (grasp, IK family) 对应的单条关节轨迹。

在 Drag_project 根下执行：

    cd .../Drag_project
    python experiment/trajectory_cache/visualize_trajectory_cache_dp_3d.py \
    --cache /home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project/experiment/trajectory_cache/data/eval_traj_bottle_109.pkl \
    --trajectory_id trj_00000 \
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
from experiment.hard_check.branch_dp import solve_global_grasp_family_dp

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


def wrap_pi(a: float) -> float:
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def _plan_r_rel(r_t: np.ndarray, r0: np.ndarray) -> float:
    r = np.asarray(r_t, np.float64) @ np.asarray(r0, np.float64).T
    return float(np.arctan2(r[1, 0], r[0, 0]))


def waypoints_to_eps_seq(waypoints: list) -> np.ndarray:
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


def build_qlists(tra: dict) -> tuple[dict, list[int]]:
    Qlists = {}
    for gid, gdata in tra["grasps"].items():
        Qlists[int(gid)] = gdata["Q"]
    grasp_ids = sorted(Qlists.keys())
    return Qlists, grasp_ids


def dp_joint_path(global_dp: dict) -> tuple[list[np.ndarray], list[int], np.ndarray]:
    qt = np.asarray(global_dp["q_tensor"], dtype=np.float64)
    gs = np.asarray(global_dp["grasp_seq"], dtype=np.int64)
    fam = np.asarray(global_dp["family_per_pose"], dtype=np.int64)
    gid_list = [int(g) for g in global_dp["grasp_ids"]]
    gid_to_mi = {g: i for i, g in enumerate(gid_list)}
    q_path = []
    for t in range(gs.shape[0]):
        mi = gid_to_mi[int(gs[t])]
        f = int(fam[t])
        q_path.append(np.asarray(qt[t, mi, f, :], dtype=np.float64).ravel())
    return q_path, gid_list, gs


def v2_traj_to_dpath_record_dp(tra: dict, global_dp: dict) -> tuple[dict, np.ndarray]:
    if not global_dp["reachable"]:
        raise RuntimeError("DP 不可达，无法可视化")
    pos = np.asarray(tra["pos"], dtype=np.float64)
    rot = np.asarray(tra["rotmat"], dtype=np.float64)
    n = int(pos.shape[0])
    q_path, _, grasp_seq = dp_joint_path(global_dp)
    if len(q_path) != n:
        raise ValueError(f"DP 路径长度 {len(q_path)} 与轨迹点数 {n} 不一致")

    h = n - 1
    wpts = [(pos[k], rot[k]) for k in range(n)]
    eps_seq = waypoints_to_eps_seq(wpts)
    steps_q = [np.asarray(q_path[k + 1], dtype=np.float64).reshape(1, -1) for k in range(h)]
    steps_fam = [np.asarray([int(global_dp["family_per_pose"][k + 1])], dtype=np.int64) for k in range(h)]
    steps_ok = np.array([bool(np.all(np.isfinite(q_path[k + 1]))) for k in range(h)], dtype=bool)
    q0 = np.asarray(q_path[0], dtype=np.float64).reshape(1, -1)
    gid0 = int(grasp_seq[0])
    rec = {
        "pose_id": 0,
        "stable_idx": int(tra.get("stable_idx", 0)),
        "p0_pos": pos[0].copy(),
        "p0_rotmat": rot[0].copy(),
        "grasps": {
            gid0: {
                "Q0": q0,
                "Q0_family": np.asarray([int(global_dp["family_per_pose"][0])], dtype=np.int64),
                "segments": [
                    {
                        "eps_seq": eps_seq,
                        "tag": "trajectory_cache_dp",
                        "steps_Q": steps_q,
                        "steps_Q_family": steps_fam,
                        "steps_ok": steps_ok,
                    }
                ],
            }
        },
    }
    return rec, grasp_seq


def visualize_dp_segment_ik(
    record,
    grasp_seq,
    seg_idx,
    robot,
    gripper,
    obj_cmodel,
    object_feasible_grasps,
    base,
    obj_alpha=0.9,
    robot_alpha=0.9,
    play=False,
    play_fps=2.0,
    toggle_run=True,
    show_xy_path=True,
    xy_path_z=0.1,
):
    """与 visualize_path_segment_ik 相同，但每步用 DP 的 grasp_seq[t] 摆夹爪。"""
    gid0 = int(grasp_seq[0])
    gentry = record["grasps"][gid0]
    seg = gentry["segments"][seg_idx]
    p0_pos = np.asarray(record["p0_pos"], dtype=np.float64)
    p0_rotmat = np.asarray(record["p0_rotmat"], dtype=np.float64)
    eps_seq = np.asarray(seg["eps_seq"], dtype=np.float64)
    pos_seq, rot_seq = vdp._recurse_poses(p0_pos, p0_rotmat, eps_seq)

    Q0 = np.asarray(gentry["Q0"], dtype=np.float64)
    Q0_fam = np.asarray(gentry["Q0_family"], dtype=np.int64)
    steps_Q = [np.asarray(q, dtype=np.float64) for q in seg["steps_Q"]]
    steps_fam = [np.asarray(f, dtype=np.int64) for f in seg["steps_Q_family"]]
    steps_ok = np.asarray(seg["steps_ok"], dtype=bool)

    ok0 = bool(Q0.size and Q0.shape[0] > 0)
    snapshots = [(p0_pos, p0_rotmat, Q0, Q0_fam, ok0)]
    for t in range(eps_seq.shape[0]):
        snapshots.append((pos_seq[t], rot_seq[t], steps_Q[t], steps_fam[t], bool(steps_ok[t])))

    oa = float(np.clip(obj_alpha, 0.0, 1.0))
    ra = float(np.clip(robot_alpha, 0.0, 1.0))
    vdp._attach_regrasp_table_only(robot, base, ra)
    if show_xy_path:
        vdp._attach_object_xy_path_polyline(
            base, p0_pos, pos_seq, z=float(xy_path_z), alpha=min(1.0, oa + 0.1),
        )

    T = len(snapshots)
    obj_rgb = np.asarray((0.5, 0.5, 0.5), dtype=np.float64)

    if play:
        play_root = base.render.attachNewNode("traj_cache_dp_play")
        last_step = [-1]

        def _play_task(task):
            step = int(task.time * float(play_fps))
            if step == last_step[0]:
                return task.cont
            last_step[0] = step
            idx = step % T
            for ch in play_root.getChildren():
                ch.removeNode()
            grasp = object_feasible_grasps._grasp_list[int(grasp_seq[idx])]
            vdp._draw_snap_frame(
                snapshots, idx, obj_cmodel, grasp, robot, gripper, base, play_root,
                oa, ra, obj_rgb,
            )
            return task.cont

        base.taskMgr.add(_play_task, "traj_cache_dp_play")
    else:
        for idx in range(T):
            grasp = object_feasible_grasps._grasp_list[int(grasp_seq[idx])]
            vdp._draw_snap_frame(
                snapshots, idx, obj_cmodel, grasp, robot, gripper, base, base.render,
                oa, ra, obj_rgb,
            )

    if toggle_run:
        base.run()


def _find_tr(blob: dict, tid: str) -> dict:
    for tr in blob.get("trajectories", []):
        if str(tr.get("trajectory_id")) == str(tid):
            return tr
    raise KeyError(f"无 trajectory_id={tid}")


def main():
    p = argparse.ArgumentParser(description="Visualize v2 trajectory cache with Global DP in 3D")
    p.add_argument("--cache", type=str, required=True, help="v2 .pkl")
    p.add_argument("--trajectory_id", type=str, required=True)
    p.add_argument("--object_mesh_path", type=str, required=True)
    p.add_argument("--grasp_pickle", type=str, required=True)
    p.add_argument("--tau_joint", type=float, default=None, help="默认读 pkl meta['tau_joint']")
    p.add_argument("--family_joints", type=str, default=None, help="默认读 pkl meta，如 0,2,4")
    p.add_argument("--obj_alpha", type=float, default=0.9)
    p.add_argument("--robot_alpha", type=float, default=1.0)
    p.add_argument("--play", action="store_true")
    p.add_argument("--play_fps", type=float, default=1.5)
    p.add_argument("--no_xy_path", action="store_true")
    p.add_argument("--xy_path_z", type=float, default=0.01)
    p.add_argument("--win_w", type=int, default=1280)
    p.add_argument("--win_h", type=int, default=720)
    args = p.parse_args()

    with open(args.cache, "rb") as f:
        blob = pickle.load(f)
    if int(blob.get("version", -1)) != 2:
        raise SystemExit("需 version 2 的 pkl（build_trajectory_cache 输出）")

    meta = blob.get("meta") or {}
    tau_joint = float(meta["tau_joint"]) if args.tau_joint is None else float(args.tau_joint)
    if args.family_joints is None:
        family_joints = tuple(int(x) for x in meta["family_joints"])
    else:
        family_joints = tuple(int(x) for x in args.family_joints.split(","))

    tr = _find_tr(blob, args.trajectory_id)
    Qlists, grasp_ids = build_qlists(tr)
    global_dp = solve_global_grasp_family_dp(
        Qlists, grasp_ids, tau_joint=tau_joint, family_joints=family_joints,
    )
    print(f"DP reachable: {global_dp['reachable']}")
    if global_dp["reachable"]:
        print(f"regrasp_count: {global_dp['regrasp_count']}, ik_switch: {global_dp['ik_switch_total']:.1f}")
        print(f"grasp_seq[0..4]: {global_dp['grasp_seq'][:5]} ...")

    rec, grasp_seq = v2_traj_to_dpath_record_dp(tr, global_dp)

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

    visualize_dp_segment_ik(
        rec,
        grasp_seq,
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
