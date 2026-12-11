"""
Pose-domain feasible-grasp data collection (D_path) for the family-aware EBM.

对每个 LHS 采样的 p_0:
  对每个 grasp g 在 p_0 做 IK + 碰撞过滤，得到 Q_0(g) 及其 IK-family id 集合 Q0_family(g).
不做 motion segment / continuation 采集：export_from_dpath.py 只用 p0_pos, p0_rotmat,
Q0_family 生成 pose-domain label，多余的逐步 IK 只会浪费算力。
输出 D_path: list[dict], schema 见 _make_record.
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
# from wrs.HuGroup_Qin.robot_sim.nova2_wrsv3gripper_regrasp_env import nova2_gripper_v3
# from wrs.HuGroup_Qin.robot_sim.nova2_wrsv3gripper_regrasp_env_without_wall import nova2_gripper_v3
from wrs.HuGroup_Qin.robot_sim.nova2_wrsv3gripper_drag_env_with_wall import nova2_gripper_v3
from wrs.grasping.reasoner import GraspReasoner
from wrs.manipulation.placement.flatsurface import FSReferencePoses


# ---------------- basic helpers ----------------
def wrap_pi(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def pose_to_se2(pos, rotmat):
    pos = np.asarray(pos, dtype=np.float64).reshape(3)
    R = np.asarray(rotmat, dtype=np.float64).reshape(3, 3)
    theta = float(np.arctan2(R[1, 0], R[0, 0]))
    return np.array([pos[0], pos[1], theta], dtype=np.float64)



def _rodrigues_batch(axes, angles):
    """Same half-angle formula as ``rm.rotmat_from_axangle``, for many axes at once."""
    axes = np.asarray(axes, dtype=np.float64)
    angles = np.asarray(angles, dtype=np.float64)
    length = np.linalg.norm(axes, axis=1)
    ax = np.divide(axes, length[:, None], out=np.zeros_like(axes), where=length[:, None] > 0)
    half = angles * 0.5
    a = np.cos(half)
    s = -np.sin(half)
    bcd = ax * s[:, None]
    b, c, d = bcd[:, 0], bcd[:, 1], bcd[:, 2]
    aa, bb, cc, dd = a * a, b * b, c * c, d * d
    bc, ad, ac, ab, bd, cd = b * c, a * d, a * c, a * b, b * d, c * d
    rot = np.empty((angles.shape[0], 3, 3), dtype=np.float64)
    rot[:, 0, 0] = aa + bb - cc - dd
    rot[:, 0, 1] = 2.0 * (bc + ad)
    rot[:, 0, 2] = 2.0 * (bd - ac)
    rot[:, 1, 0] = 2.0 * (bc - ad)
    rot[:, 1, 1] = aa + cc - bb - dd
    rot[:, 1, 2] = 2.0 * (cd + ab)
    rot[:, 2, 0] = 2.0 * (bd + ac)
    rot[:, 2, 1] = 2.0 * (cd - ab)
    rot[:, 2, 2] = aa + dd - bb - cc
    rot[length == 0] = np.eye(3)
    return rot


def _batch_arm_poses(robot, jnt_values):
    """World poses of every revolute joint for ``jnt_values`` of shape ``(S, dof)``."""
    jlc = robot.manipulator.jlc
    jnts = jlc.jnts
    if any(jnt.type != const_jnt_revolute() for jnt in jnts):
        return None
    pos = np.repeat(jlc.anchor.gl_flange_pose_list[0][0][None, :], jnt_values.shape[0], axis=0)
    rot = np.repeat(jlc.anchor.gl_flange_pose_list[0][1][None, :, :], jnt_values.shape[0], axis=0)
    jnt_pos, jnt_rot, link_pos, link_rot = [], [], [], []
    for i, jnt in enumerate(jnts):
        gl_pos_0 = pos + np.einsum("sij,j->si", rot, jnt.loc_pos)
        gl_rot_0 = np.einsum("sij,jk->sik", rot, jnt.loc_rotmat)
        axis = np.einsum("sij,j->si", gl_rot_0, jnt.loc_motion_ax)
        motion = _rodrigues_batch(axis, jnt_values[:, i])
        gl_rot_q = np.einsum("sij,sjk->sik", motion, gl_rot_0)
        jnt_pos.append(gl_pos_0)
        jnt_rot.append(gl_rot_q)
        lnk = jnt.lnk
        if lnk is None:
            link_pos.append(None)
            link_rot.append(None)
        else:
            link_pos.append(gl_pos_0 + np.einsum("sij,j->si", gl_rot_q, lnk.loc_pos))
            link_rot.append(np.einsum("sij,jk->sik", gl_rot_q, lnk.loc_rotmat))
        pos, rot = gl_pos_0, gl_rot_q
    fj = jlc.flange_jnt_id
    flange_pos = jnt_pos[fj] + np.einsum("sij,j->si", jnt_rot[fj], jlc.loc_flange_pos)
    flange_rot = np.einsum("sij,jk->sik", jnt_rot[fj], jlc.loc_flange_rotmat)
    return jnt_pos, jnt_rot, link_pos, link_rot, flange_pos, flange_rot


def const_jnt_revolute():
    import wrs.robot_sim._kinematics.constant as const
    return const.JntType.REVOLUTE


def _keep_if_arm_clear(robot, jnt_values, obj_cmodel):
    """Collision-free rows of ``jnt_values``. Arm rotations are computed in one batch."""
    jnt_values = np.asarray(jnt_values, dtype=np.float64)
    if jnt_values.ndim == 1:
        jnt_values = jnt_values.reshape(1, -1)
    packed = _batch_arm_poses(robot, jnt_values)
    if packed is None:
        kept = []
        for jv in jnt_values:
            robot.goto_given_conf(jnt_values=jv)
            if not robot.is_collided(obstacle_list=[obj_cmodel]):
                kept.append(np.asarray(jv, dtype=np.float64).flatten())
        return kept
    jnt_pos, jnt_rot, link_pos, link_rot, flange_pos, flange_rot = packed
    jlc = robot.manipulator.jlc
    arm = robot.manipulator
    kept = []
    for s, jv in enumerate(jnt_values):
        for i, jnt in enumerate(jlc.jnts):
            jnt._gl_pos_q = jnt_pos[i][s]
            jnt._gl_rotmat_q = jnt_rot[i][s]
            jnt._motion_value = jv[i]
            if jnt.lnk is not None:
                jnt.lnk.root_pose = (jnt_pos[i][s], jnt_rot[i][s])
                _ = jnt.lnk.gl_pos
        jlc._gl_flange_pos = flange_pos[s]
        jlc._gl_flange_rotmat = flange_rot[s]
        arm._gl_tcp_pos = flange_pos[s] + flange_rot[s] @ arm.loc_tcp_pos
        arm._gl_tcp_rotmat = flange_rot[s] @ arm.loc_tcp_rotmat
        robot.update_end_effector()
        if not robot.is_collided(obstacle_list=[obj_cmodel]):
            kept.append(np.asarray(jv, dtype=np.float64).flatten())
    return kept


def _cd_hit(a, b):
    _ = a.cdprim
    _ = b.cdprim
    hit = a.is_pcdwith(b)
    return hit[0] if isinstance(hit, tuple) else bool(hit)


def _mesh_min_z(obj_cmodel):
    verts = np.asarray(obj_cmodel.trm_mesh.vertices, dtype=np.float64)
    rot = np.asarray(obj_cmodel.rotmat, dtype=np.float64)
    pos = np.asarray(obj_cmodel.pos, dtype=np.float64)
    return float((verts @ rot.T + pos)[:, 2].min())


def object_hits_environment(robot, obj_cmodel):
    """物体与环境（桌体 + 相机立柱）相交则不可行。

    桌面支撑面在 z=0。稳定摆放把网格贴在这个面上，物体的包围盒却会伸到面下，
    所以桌子只用网格最低点判断，低于 -3mm 才算撞进桌面。
    """
    saved = np.asarray(obj_cmodel.pos, dtype=np.float64).copy()
    obj_cmodel.pos = saved
    for i, lnk in enumerate(robot.body.lnk_list):
        env = lnk.cmodel
        if env is None:
            continue
        if i == 0:
            if _mesh_min_z(obj_cmodel) < -0.003:
                return True
            continue
        if _cd_hit(obj_cmodel, env):
            return True
    return False


# ---------------- per-pose IK + collision filtering for one grasp ----------------
def collect_branches_at_pose(robot, grasp, obj_pos, obj_rotmat, obj_cmodel, env_free=False):
    """对单个 grasp 在 (obj_pos, obj_rotmat) 下收集所有 (collision-free) IK 分支.

    返回 np.ndarray (K_t, 6). 若夹爪 mesh 碰撞 / IK 无解 / 全部 robot collided, 返回 shape (0, 6).
    注意: 障碍物 obj_cmodel 的 pos/rotmat 调用前已被更新到 (obj_pos, obj_rotmat).
    ``env_free=True`` 表示调用方已经确认该物体位姿不与环境碰撞。
    """
    obj_cmodel.pos = np.asarray(obj_pos, dtype=np.float64).copy()
    obj_cmodel.rotmat = np.asarray(obj_rotmat, dtype=np.float64).copy()
    if not env_free and object_hits_environment(robot, obj_cmodel):
        return np.zeros((0, 6), dtype=np.float64)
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
    kept = _keep_if_arm_clear(robot, jnts, obj_cmodel)
    if not kept:
        return np.zeros((0, 6), dtype=np.float64)
    return np.stack(kept, axis=0)


# ---------------- record factory ----------------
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


# ---------------- main collection loop ----------------
def parse_args():
    p = argparse.ArgumentParser(description='Pose-domain D_path 采集 (仅 Q0/Q0_family, 无 motion segment)')
    p.add_argument('--total_iterations', type=int, default=int(1e3), help='LHS 点数 (p_0 个数)')
    p.add_argument('--pose_id_offset', type=int, default=0,
                   help="record 里 pose_id = offset + 循环下标; 多进程/分块拼接时设 offset 防重复")
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--grasp_data_path', type=str, required=True)
    p.add_argument('--save_path', type=str, required=True)
    p.add_argument('--object_mesh_path', type=str, required=True)
    p.add_argument('--max_grasps', type=int, default=0,
                   help='>0 时只保留 grasp pickle 里的前 N 个; =0 用全部')
    p.add_argument('--gravity_ray_mode', type=str, default='com_to_normal',
                   choices=('com_to_normal', 'ray_start_to_com'))
    # LHS 范围
    p.add_argument('--lhs_x_min', type=float, default=-0.45)
    p.add_argument('--lhs_x_max', type=float, default=0.45)
    p.add_argument('--lhs_y_min', type=float, default=0.1)
    p.add_argument('--lhs_y_max', type=float, default=0.6)
    p.add_argument('--lhs_theta_min', type=float, default=0.0)
    p.add_argument('--lhs_theta_max', type=float, default=2 * np.pi)
    # family 分类
    p.add_argument('--family_joints', type=str, default='0,2,4')
    # IO
    p.add_argument('--save_batch', type=int, default=0,
                   help='>0 时每 N 条 p_0 追加存盘一次; =0 则整体跑完一次性存盘')
    p.add_argument('--positive_only', action='store_true',
                   help='只保存至少一个 grasp 可行的姿态')
    p.add_argument('--target_positives', type=int, default=0,
                   help='>0 时采到这么多正样本就停; 配合 --positive_only')
    return p.parse_args()


def append_save(data, path):
    """向 path 追加一个 batch(list)。文件内为连续的多个 pickle.dump(batch)（先创建可为单个 wb dump）。"""
    mode = 'ab' if os.path.exists(path) else 'wb'
    with open(path, mode) as f:
        pickle.dump(data, f)


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    family_joints = tuple(int(x) for x in args.family_joints.split(','))

    lo = [args.lhs_x_min, args.lhs_y_min, args.lhs_theta_min]
    hi = [args.lhs_x_max, args.lhs_y_max, args.lhs_theta_max]
    sampler = qmc.LatinHypercube(d=3, seed=args.seed)
    scaled = qmc.scale(sampler.random(n=args.total_iterations), lo, hi)
    pos_x = np.round(scaled[:, 0], decimals=3)
    pos_y = np.round(scaled[:, 1], decimals=3)
    theta = np.round(scaled[:, 2], decimals=2)

    robot = nova2_gripper_v3(enable_cc=True)
    init_jnv = np.array([-90, -18.1839, 136.3675, -28.1078, -90.09, -350.7043]) * np.pi / 180
    robot.goto_given_conf(jnt_values=init_jnv)

    obj_cmodel = mcm.CollisionModel(initor=args.object_mesh_path)
    obj_cmodel.alpha = 0.3
    fs_reference_poses = FSReferencePoses(
        obj_cmodel=obj_cmodel, gravity_ray_mode=args.gravity_ray_mode)

    n_stable = len(fs_reference_poses)
    print(f"stable placements: {n_stable}  gravity_ray_mode={args.gravity_ray_mode}")
    repeats = args.total_iterations // n_stable + 1
    stable_indices = np.tile(np.arange(n_stable), repeats)[:args.total_iterations]
    np.random.shuffle(stable_indices)

    with open(args.grasp_data_path, 'rb') as f:
        object_feasible_grasps = pickle.load(f)
    if args.max_grasps > 0:
        object_feasible_grasps._grasp_list = object_feasible_grasps._grasp_list[:args.max_grasps]
    print(f"grasps used: {len(object_feasible_grasps._grasp_list)}")
    reasoner = GraspReasoner(robot, object_feasible_grasps)
    batch = []
    written = 0
    n_pos_poses = 0
    with tqdm(total=args.total_iterations) as pbar:
        for i in range(args.total_iterations):
            stable_idx = int(stable_indices[i])
            pos0 = fs_reference_poses._poses[stable_idx][0].copy()
            stable_rotmat = fs_reference_poses._poses[stable_idx][1].copy()
            pos0[0], pos0[1] = pos_x[i], pos_y[i]
            rotmat0 = rm.rotmat_from_euler(0, 0, theta[i]) @ stable_rotmat

            obj_cmodel.pos = pos0.copy()
            obj_cmodel.rotmat = rotmat0.copy()

            grasp_entries = {}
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

            n_pos_poses += int(pose_has_positive)
            if args.positive_only and not pose_has_positive:
                pbar.set_postfix(pos=f"{n_pos_poses}/{i + 1}")
                pbar.update(1)
                continue
            meta = {
                'schema': 'pose_domain_v1',
                'family_joints': list(family_joints),
                'branch_convention': BRANCH_CONVENTION,
                'branch_policy': BRANCH_POLICY,
                'seed': int(args.seed),
                'gravity_ray_mode': args.gravity_ray_mode,
                'n_grasps': len(object_feasible_grasps._grasp_list),
                'n_stable': int(n_stable),
            }
            batch.append(_make_record(args.pose_id_offset + i, stable_idx, pos0, rotmat0, grasp_entries, meta))
            if args.target_positives and n_pos_poses >= args.target_positives:
                if batch:
                    append_save(batch, args.save_path)
                    written += len(batch)
                    batch = []
                print(f"D_path saved to {args.save_path}: total records = {written}, positive poses = {n_pos_poses}")
                return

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
