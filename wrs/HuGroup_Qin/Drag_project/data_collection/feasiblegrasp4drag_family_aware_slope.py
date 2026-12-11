"""
斜坡上的 pose-domain feasible-grasp 采集 (D_path).

与 feasiblegrasp4drag_family_aware.py 相同: 先按桌面生成稳定放置, 再 apply_slope_tf 左乘斜面位姿.
输出 schema 见 _make_record; --vis 画斜面上的物体和 feasible grasp.
"""
import argparse
import gc
import os
import pickle
import random
import sys

import numpy as np
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
from experiment.ik_branch import (
    BRANCH_CONVENTION, BRANCH_POLICY, branch_family_id_from_q, branch_ids_from_q,
)

from scipy.stats import qmc
from tqdm import tqdm

sys.path.append("/home/lqin/Desktop/wrs")
import wrs.basis.robot_math as rm
import wrs.modeling.collision_model as mcm
from wrs.HuGroup_Qin.robot_sim.nova2_wrsv3gripper_regrasp_env_without_wall_with_slope import (
    SLOPE_U_RANGE,
    SLOPE_V_RANGE,
    apply_slope_tf,
    nova2_gripper_v3,
)
from wrs.manipulation.placement.flatsurface import FSReferencePoses

_DEFAULT_MESH = "/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/objects/meshes/bottle.stl"
_DEFAULT_GRASP = "/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Shared_grasp_project/grasps/Bottle/bottle_grasp_57.pickle"

FAMILY_COLORS = np.array([
    [0.90, 0.10, 0.10], [0.10, 0.40, 0.90], [0.10, 0.75, 0.30], [0.95, 0.60, 0.10],
    [0.65, 0.20, 0.85], [0.10, 0.80, 0.80], [0.90, 0.85, 0.15], [0.55, 0.35, 0.15],
], dtype=np.float64)


def wrap_pi(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def pose_to_se2(pos, rotmat):
    pos = np.asarray(pos, dtype=np.float64).reshape(3)
    R = np.asarray(rotmat, dtype=np.float64).reshape(3, 3)
    theta = float(np.arctan2(R[1, 0], R[0, 0]))
    return np.array([pos[0], pos[1], theta], dtype=np.float64)



def collect_branches_at_pose(robot, grasp, obj_pos, obj_rotmat, obj_cmodel):
    goal_ac_pos = obj_pos + obj_rotmat @ grasp.ac_pos
    goal_ac_rotmat = obj_rotmat @ grasp.ac_rotmat
    ee = robot.end_effector
    ee.grip_at_by_pose(jaw_center_pos=goal_ac_pos,
                       jaw_center_rotmat=goal_ac_rotmat,
                       jaw_width=grasp.ee_values)
    if ee.is_mesh_collided(cmodel_list=[obj_cmodel]):
        return np.zeros((0, 6), dtype=np.float64)
    jnts = robot.ik(tgt_pos=goal_ac_pos, tgt_rotmat=goal_ac_rotmat, option='multiple')
    if jnts is None:
        return np.zeros((0, 6), dtype=np.float64)
    kept = []
    for jv in jnts:
        robot.goto_given_conf(jnt_values=jv)
        if not robot.is_collided(obstacle_list=[obj_cmodel]):
            kept.append(np.asarray(jv, dtype=np.float64).flatten())
    if not kept:
        return np.zeros((0, 6), dtype=np.float64)
    return np.stack(kept, axis=0)


def _make_record(pose_id, stable_idx, pos0, rotmat0, grasp_entries, meta):
    return {
        "pose_id": int(pose_id),
        "stable_idx": int(stable_idx),
        "p0_pos": np.asarray(pos0, dtype=np.float64),
        "p0_rotmat": np.asarray(rotmat0, dtype=np.float64),
        "p0_se2": pose_to_se2(pos0, rotmat0),
        "grasps": grasp_entries,
        "meta": meta,
    }


def _table_then_slope(fs_reference_poses, stable_idx, x, y, theta, robot):
    """与桌面采集相同的稳定放置, 再左乘斜面变换."""
    pos = fs_reference_poses._poses[stable_idx][0].copy()
    rot_s = fs_reference_poses._poses[stable_idx][1].copy()
    pos[0], pos[1] = x, y
    rot = rm.rotmat_from_euler(0, 0, theta) @ rot_s
    return apply_slope_tf(pos, rot, robot.slope.pos, robot.slope.rotmat)


def collect_one_pose(robot, object_feasible_grasps, obj_cmodel, pos0, rotmat0, family_joints):
    obj_cmodel.pos = pos0.copy()
    obj_cmodel.rotmat = rotmat0.copy()
    grasp_entries = {}
    q0_by_gid = {}
    pose_has_positive = False
    for gid in range(len(object_feasible_grasps._grasp_list)):
        grasp = object_feasible_grasps._grasp_list[gid]
        Q0_list = collect_branches_at_pose(robot, grasp, pos0, rotmat0, obj_cmodel)
        Q0_fam = (
            np.array([branch_family_id_from_q(q, family_joints) for q in Q0_list], dtype=np.int64)
            if Q0_list.shape[0] > 0 else np.zeros((0,), dtype=np.int64)
        )
        pose_has_positive = pose_has_positive or Q0_fam.size > 0
        grasp_entries[int(gid)] = {
                    'Q0_family': Q0_fam[Q0_fam >= 0],
                    'Q0_branch_unknown': bool(np.any(Q0_fam < 0)),
                    'Q0': Q0_list,
                }
        q0_by_gid[int(gid)] = Q0_list
    return grasp_entries, q0_by_gid, pose_has_positive


def parse_args():
    p = argparse.ArgumentParser(description='斜坡 pose-domain D_path 采集')
    p.add_argument('--total_iterations', type=int, default=int(1e3))
    p.add_argument('--pose_id_offset', type=int, default=0)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--grasp_data_path', type=str, default=_DEFAULT_GRASP)
    p.add_argument('--save_path', type=str, default='')
    p.add_argument('--object_mesh_path', type=str, default=_DEFAULT_MESH)
    p.add_argument('--lhs_x_min', type=float, default=SLOPE_U_RANGE[0] + 0.08)
    p.add_argument('--lhs_x_max', type=float, default=SLOPE_U_RANGE[1] - 0.08)
    p.add_argument('--lhs_y_min', type=float, default=SLOPE_V_RANGE[0] + 0.08)
    p.add_argument('--lhs_y_max', type=float, default=SLOPE_V_RANGE[1] - 0.08)
    p.add_argument('--lhs_theta_min', type=float, default=0.0)
    p.add_argument('--lhs_theta_max', type=float, default=2 * np.pi)
    p.add_argument('--family_joints', type=str, default='0,2,4')
    p.add_argument('--save_batch', type=int, default=0)
    p.add_argument('--vis', action='store_true', help='采集一个斜面位姿并显示 feasible grasp')
    p.add_argument('--vis_u', type=float, default=-0.30, help='可视化用斜坡局部 x')
    p.add_argument('--vis_v', type=float, default=0.0, help='可视化用斜坡局部 y')
    p.add_argument('--vis_theta', type=float, default=0.0)
    p.add_argument('--vis_stable_idx', type=int, default=0)
    p.add_argument('--vis_show_robot', action='store_true', help='同时画 IK 整臂 (默认只画夹爪)')
    return p.parse_args()


def append_save(data, path):
    mode = 'ab' if os.path.exists(path) else 'wb'
    with open(path, mode) as f:
        pickle.dump(data, f)


def _setup(args):
    family_joints = tuple(int(x) for x in args.family_joints.split(','))
    robot = nova2_gripper_v3(enable_cc=True)
    init_jnv = np.array([-90, -18.1839, 136.3675, -28.1078, -90.09, -350.7043]) * np.pi / 180
    robot.goto_given_conf(jnt_values=init_jnv)
    obj_cmodel = mcm.CollisionModel(initor=args.object_mesh_path)
    obj_cmodel.alpha = 0.3
    fs_reference_poses = FSReferencePoses(obj_cmodel=obj_cmodel)
    with open(args.grasp_data_path, 'rb') as f:
        object_feasible_grasps = pickle.load(f)
    return family_joints, robot, obj_cmodel, fs_reference_poses, object_feasible_grasps


def visualize_feasible_grasps(
    robot, obj_cmodel, grasps, pos0, rotmat0, q0_by_gid,
    ghost_poses=None, show_robot=False,
):
    import wrs.modeling.geometric_model as mgm
    import wrs.visualization.panda.world as wd

    base = wd.World(cam_pos=[0.7, -1.7, 0.9], lookat_pos=[0.55, 0.5, 0.35])
    mgm.gen_frame(ax_length=0.25).attach_to(base)
    robot.goto_given_conf(
        jnt_values=np.array([-90, -18.1839, 136.3675, -28.1078, -90.09, -350.7043]) * np.pi / 180
    )
    robot.gen_meshmodel(alpha=0.35, toggle_tcp_frame=False).attach_to(base)

    for gp, gr in (ghost_poses or []):
        ghost = obj_cmodel.copy()
        ghost.pos = gp
        ghost.rotmat = gr
        ghost.alpha = 0.35
        ghost.attach_to(base)
        mgm.gen_frame(pos=gp, rotmat=gr, ax_length=0.04).attach_to(base)

    obj = obj_cmodel.copy()
    obj.pos = pos0
    obj.rotmat = rotmat0
    obj.alpha = 0.9
    obj.show_local_frame()
    obj.attach_to(base)
    mgm.gen_frame(pos=pos0, rotmat=rotmat0, ax_length=0.06).attach_to(base)

    n_shown = 0
    gripper = robot.end_effector
    for gid, Q0 in q0_by_gid.items():
        if Q0.shape[0] == 0:
            continue
        grasp = grasps._grasp_list[gid]
        fam = branch_family_id_from_q(Q0[0])
        color = FAMILY_COLORS[int(fam) % len(FAMILY_COLORS)]
        goal_ac_pos = pos0 + rotmat0 @ grasp.ac_pos
        goal_ac_rotmat = rotmat0 @ grasp.ac_rotmat
        gripper.grip_at_by_pose(
            jaw_center_pos=goal_ac_pos, jaw_center_rotmat=goal_ac_rotmat, jaw_width=grasp.ee_values,
        )
        gripper.gen_meshmodel(rgb=color, alpha=0.45, toggle_tcp_frame=False).attach_to(base)
        if show_robot:
            robot.goto_given_conf(jnt_values=Q0[0])
            robot.gen_meshmodel(rgb=color, alpha=0.25, toggle_tcp_frame=False).attach_to(base)
        n_shown += 1
    print(f"vis: {n_shown} feasible grasps at pos={pos0}", flush=True)
    base.run()


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    family_joints, robot, obj_cmodel, fs_reference_poses, object_feasible_grasps = _setup(args)

    if args.vis:
        stable_idx = int(np.clip(args.vis_stable_idx, 0, len(fs_reference_poses) - 1))
        pos0, rotmat0 = _table_then_slope(
            fs_reference_poses, stable_idx, args.vis_u, args.vis_v, args.vis_theta, robot,
        )
        print(f"vis collecting grasps u={args.vis_u} v={args.vis_v} theta={args.vis_theta} stable={stable_idx}", flush=True)
        _, q0_by_gid, has_pos = collect_one_pose(
            robot, object_feasible_grasps, obj_cmodel, pos0, rotmat0, family_joints,
        )
        print(f"vis pose positive={has_pos} pos={pos0}", flush=True)
        ghost_poses = []
        for u_g in (-0.35, -0.1, 0.15, 0.35):
            if abs(u_g - args.vis_u) < 0.05:
                continue
            ghost_poses.append(_table_then_slope(
                fs_reference_poses, stable_idx, u_g, args.vis_v, args.vis_theta, robot,
            ))
        visualize_feasible_grasps(
            robot, obj_cmodel, object_feasible_grasps, pos0, rotmat0, q0_by_gid,
            ghost_poses=ghost_poses, show_robot=args.vis_show_robot,
        )
        return

    if not args.save_path:
        raise ValueError("采集模式需要 --save_path")

    lo = [args.lhs_x_min, args.lhs_y_min, args.lhs_theta_min]
    hi = [args.lhs_x_max, args.lhs_y_max, args.lhs_theta_max]
    sampler = qmc.LatinHypercube(d=3, seed=args.seed)
    scaled = qmc.scale(sampler.random(n=args.total_iterations), lo, hi)
    pos_u = np.round(scaled[:, 0], decimals=3)
    pos_v = np.round(scaled[:, 1], decimals=3)
    theta = np.round(scaled[:, 2], decimals=2)

    n_stable = len(fs_reference_poses)
    repeats = args.total_iterations // n_stable + 1
    stable_indices = np.tile(np.arange(n_stable), repeats)[:args.total_iterations]
    np.random.shuffle(stable_indices)

    batch = []
    written = 0
    n_pos_poses = 0
    with tqdm(total=args.total_iterations) as pbar:
        for i in range(args.total_iterations):
            stable_idx = int(stable_indices[i])
            pos0, rotmat0 = _table_then_slope(
                fs_reference_poses, stable_idx, pos_u[i], pos_v[i], theta[i], robot,
            )
            grasp_entries, _, pose_has_positive = collect_one_pose(
                robot, object_feasible_grasps, obj_cmodel, pos0, rotmat0, family_joints,
            )
            n_pos_poses += int(pose_has_positive)
            meta = {
                'schema': 'pose_domain_v1_slope',
                'family_joints': list(family_joints),
                'branch_convention': BRANCH_CONVENTION,
                'branch_policy': BRANCH_POLICY,
                'seed': int(args.seed),
                'slope_uv': [float(pos_u[i]), float(pos_v[i])],
                'slope_theta': float(theta[i]),
            }
            batch.append(_make_record(args.pose_id_offset + i, stable_idx, pos0, rotmat0, grasp_entries, meta))
            if args.save_batch and (i + 1) % args.save_batch == 0:
                append_save(batch, args.save_path)
                written += len(batch)
                batch = []
                gc.collect()
            pbar.set_postfix(pos=f"{n_pos_poses}/{i + 1}")
            pbar.update(1)

    if batch:
        append_save(batch, args.save_path)
        written += len(batch)
    print(f"D_path saved to {args.save_path}: total records = {written}, positive poses = {n_pos_poses}")


if __name__ == '__main__':
    main()
