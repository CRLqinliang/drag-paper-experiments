"""WRS: 单 pose 下 IK+碰撞分支（与 data_collection 中逻辑一致，供实验一预采）。"""

from __future__ import annotations

import importlib
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

# wrs 包在 .../wrs/wrs/，sys.path 需含其上一级 .../wrs
_WRSP = Path(__file__).resolve().parents[5]
if str(_WRSP) not in sys.path:
    sys.path.insert(0, str(_WRSP))

import wrs.basis.robot_math as rm
import wrs.modeling.collision_model as mcm
from wrs.grasping.reasoner import GraspReasoner
from wrs.manipulation.placement.flatsurface import FSReferencePoses

_DEFAULT_INIT_DEG = np.array([-90, -18.1839, 136.3675, -28.1078, -90.09, -350.7043])


def _robot_from_env(env: Optional[Dict[str, Any]]) -> Tuple[Any, Dict[str, Any]]:
    """env: env_module, env_class, robot_kwargs(可选), init_joint_deg 或 init_joint_rad(可选)。"""
    env = env or {}
    mod_name = str(
        env.get("env_module", "wrs.HuGroup_Qin.robot_sim.nova2_wrsv3gripper_regrasp_env")
    )
    cls_name = str(env.get("env_class", "nova2_gripper_v3"))
    mod = importlib.import_module(mod_name)
    Cls = getattr(mod, cls_name)
    rkw: Dict[str, Any] = dict(env.get("robot_kwargs", {}))
    if "enable_cc" not in rkw:
        rkw["enable_cc"] = True
    return Cls(**rkw), env


def init_wrs(
    object_mesh_path: str,
    grasp_pickle: str,
    env: Optional[Dict[str, Any]] = None,
) -> Tuple[Any, Any, Any, Any, Any]:
    """返回 (robot, obj_cmodel, object_feasible_grasps, reasoner, fs_reference_poses)。

    env: 选填。可换不同夹爪/桌面场景模块（如 nova2_roboti85_regrasp_env 的 nova2_gripper_v3），
    以及 robot 构造参数与初始关节。键见 _robot_from_env。
    """
    robot, e = _robot_from_env(env)
    if e.get("init_joint_rad") is not None:
        init_jnv = np.asarray(e["init_joint_rad"], dtype=np.float64).reshape(-1)
    elif e.get("init_joint_deg") is not None:
        init_jnv = np.asarray(e["init_joint_deg"], dtype=np.float64).reshape(-1) * (np.pi / 180.0)
    else:
        init_jnv = _DEFAULT_INIT_DEG * (np.pi / 180.0)
    robot.goto_given_conf(jnt_values=init_jnv)
    obj_cmodel = mcm.CollisionModel(initor=object_mesh_path)
    obj_cmodel.alpha = 0.3
    fs = FSReferencePoses(obj_cmodel=obj_cmodel)
    with open(grasp_pickle, "rb") as f:
        object_feasible_grasps = pickle.load(f)
    reasoner = GraspReasoner(robot, object_feasible_grasps)
    return robot, obj_cmodel, object_feasible_grasps, reasoner, fs


def sample_p0_from_fs(
    fs: FSReferencePoses,
    xyrange: Tuple[float, float, float, float, float, float],
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """(pos0(3), rotmat0(3,3), stable_idx)。"""
    n_stable = len(fs)
    sidx = int(rng.integers(0, n_stable))
    pos0 = fs._poses[sidx][0].copy()
    stable_rot = fs._poses[sidx][1].copy()
    xmin, xmax, ymin, ymax, thmin, thmax = xyrange
    pos0[0], pos0[1] = float(rng.uniform(xmin, xmax)), float(rng.uniform(ymin, ymax))
    th = float(rng.uniform(thmin, thmax))
    rot0 = rm.rotmat_from_euler(0, 0, th) @ stable_rot
    return pos0, rot0, sidx


def collect_branches_at_pose(robot, grasp, obj_pos, obj_rotmat, obj_cmodel) -> np.ndarray:
    from data_collection.feasiblegrasp4drag_family_aware import object_hits_environment

    obj_cmodel.pos = np.asarray(obj_pos, dtype=np.float64).copy()
    obj_cmodel.rotmat = np.asarray(obj_rotmat, dtype=np.float64).copy()
    if object_hits_environment(robot, obj_cmodel):
        return np.zeros((0, 6), dtype=np.float64)
    goal_ac_pos = obj_pos + obj_rotmat @ grasp.ac_pos
    goal_ac_rotmat = obj_rotmat @ grasp.ac_rotmat
    ee = robot.end_effector
    ee.grip_at_by_pose(
        jaw_center_pos=goal_ac_pos, jaw_center_rotmat=goal_ac_rotmat, jaw_width=grasp.ee_values
    )
    if ee.is_mesh_collided(cmodel_list=[obj_cmodel]):
        return np.zeros((0, 6), dtype=np.float64)
    jnts = robot.ik(tgt_pos=goal_ac_pos, tgt_rotmat=goal_ac_rotmat, option="multiple")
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
