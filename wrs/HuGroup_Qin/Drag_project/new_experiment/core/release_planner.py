"""Headless regrasp / IK-switch release motion planner for E08.

Extracted from ``0_intro_traj_visulization/regrasp_ik_switch_motion_visulization.py``.
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np

OPEN_JAW = 0.104
# Same caps as demo/drag_demo/run_drag_demo_fix_printout.py servo_path, scale=1.
MAX_JV = np.deg2rad([60.0, 60.0, 60.0, 90.0, 90.0, 120.0])
MAX_JA = np.deg2rad([120.0, 120.0, 120.0, 180.0, 180.0, 240.0])


def wrap_pi(dq) -> np.ndarray:
    a = np.asarray(dq, dtype=np.float64)
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def joint_path_length(jv_list) -> float:
    """Periodic joint-space L2 arc length along a configuration sequence."""
    if jv_list is None or len(jv_list) < 2:
        return 0.0
    total = 0.0
    prev = np.asarray(jv_list[0], dtype=np.float64).reshape(-1)
    for q in jv_list[1:]:
        cur = np.asarray(q, dtype=np.float64).reshape(-1)
        total += float(np.linalg.norm(wrap_pi(cur - prev)))
        prev = cur
    return total


def arm_time(jv_list, max_vels=None, max_accs=None) -> float:
    """TOPPRA duration (s) along a joint path. Steps are unwrapped to (-pi, pi]."""
    if jv_list is None or len(jv_list) < 2:
        return 0.0
    path = []
    prev = None
    for q in jv_list:
        cur = np.asarray(q, dtype=np.float64).reshape(-1)
        step = cur if prev is None else prev + wrap_pi(cur - prev)
        if prev is None or not np.allclose(step, prev):
            path.append(step)
        prev = path[-1]
    if len(path) < 2:
        return 0.0
    max_vels = MAX_JV if max_vels is None else np.asarray(max_vels, dtype=np.float64)
    max_accs = MAX_JA if max_accs is None else np.asarray(max_accs, dtype=np.float64)
    import toppra as ta
    import toppra.algorithm as algo
    import toppra.constraint as constraint

    knots = [0.0]
    for a, b in zip(path, path[1:]):
        knots.append(knots[-1] + max(float(np.max(np.abs(b - a) / max_vels)), 1e-4))
    traj = algo.TOPPRA(
        [constraint.JointVelocityConstraint(max_vels), constraint.JointAccelerationConstraint(max_accs)],
        ta.SplineInterpolator(knots, np.asarray(path, dtype=np.float64)),
    ).compute_trajectory()
    if traj is None:
        raise RuntimeError("TOPPRA returned no trajectory")
    return float(traj.duration)


def release_path_metrics(
    *,
    depart_jv,
    rrt_jv,
    approach_jv,
) -> dict[str, Any]:
    """Quality scalars for a successful release motion (no drag)."""
    dep = list(depart_jv or [])
    rrt = list(rrt_jv or [])
    app = list(approach_jv or [])
    # Avoid double-counting junction waypoints when concatenating.
    full = list(dep)
    if rrt:
        full += rrt[1:] if full and np.allclose(full[-1], rrt[0]) else rrt
    if app:
        full += app[1:] if full and np.allclose(full[-1], app[0]) else app
    l_dep = joint_path_length(dep)
    l_rrt = joint_path_length(rrt)
    l_app = joint_path_length(app)
    l_rel = joint_path_length(full)
    if len(rrt) >= 2:
        rrt_direct = joint_path_length([rrt[0], rrt[-1]])
    else:
        rrt_direct = 0.0
    detour = float(l_rrt / rrt_direct) if rrt_direct > 1e-12 else None
    return {
        "L_rel": float(l_rel),
        "L_depart": float(l_dep),
        "L_rrt": float(l_rrt),
        "L_approach": float(l_app),
        "n_waypoints": int(len(full)),
        "rrt_direct": float(rrt_direct),
        "rrt_detour": detour,
    }


def _set_ee_extcd(robot, on: bool) -> None:
    """Toggle only EE external CD (bitmask_ext).

    Do NOT use ``robot.toggle_on/off_eecd``: setup never enables EE ext CD, so
    ``toggle_on_eecd`` permanently ORs ``bitmask_ext`` onto the gripper and
    poisons later ``is_collided`` / IK filtering (especially on bunny).
    """
    ids = robot.cc.dynamic_ext_list
    if on:
        robot.cc.enable_extcd_by_id_list(id_list=ids, type="from")
    else:
        robot.cc.disable_extcd_by_id_list(id_list=ids, type="from")


def plan_release_motion(
    planner,
    robot,
    start_jnv,
    goal_jnv,
    obj_cmodel,
    *,
    depart_ee_values=OPEN_JAW,
    approach_ee_values=OPEN_JAW,
    depart_distance=0.07,
    approach_distance=0.07,
    max_time=30.0,
) -> dict[str, Any]:
    """linear depart → RRT → linear approach to given confs.

    Linear: object in obstacle_list with EE ext CD off (arm vs object only).
    RRT: object in obstacle_list with EE ext CD on.
    Always restores EE ext CD off before return.
    """
    t0 = time.perf_counter()
    obstacles = [obj_cmodel]
    out = {
        "success": False,
        "failure_type": None,
        "jv_list": None,
        "planning_time_s": None,
        "stage_times": {},
    }

    # Linear/RRT helpers may OR bitmask_ext onto EE; always clear before return.
    _set_ee_extcd(robot, False)
    t = time.perf_counter()
    lin_dep = planner.gen_linear_depart_from_given_conf(
        start_jnt_values=start_jnv,
        distance=depart_distance,
        ee_values=depart_ee_values,
        obstacle_list=obstacles,
    )
    _set_ee_extcd(robot, False)
    out["stage_times"]["depart"] = time.perf_counter() - t
    if lin_dep is None:
        out["failure_type"] = "depart_fail"
        out["planning_time_s"] = time.perf_counter() - t0
        return out

    t = time.perf_counter()
    lin_app = planner.gen_linear_approach_to_given_conf(
        goal_jnt_values=goal_jnv,
        distance=approach_distance,
        ee_values=approach_ee_values,
        obstacle_list=obstacles,
    )
    _set_ee_extcd(robot, False)
    out["stage_times"]["approach"] = time.perf_counter() - t
    if lin_app is None:
        out["failure_type"] = "approach_fail"
        out["planning_time_s"] = time.perf_counter() - t0
        return out

    t = time.perf_counter()
    ee_bk = robot.get_ee_values()
    robot.change_ee_values(ee_values=approach_ee_values)
    _set_ee_extcd(robot, True)
    transit = planner.rrtc_planner.plan(
        start_conf=lin_dep.jv_list[-1],
        goal_conf=lin_app.jv_list[0],
        obstacle_list=obstacles,
        ext_dist=0.1,
        max_time=float(max_time),
    )
    _set_ee_extcd(robot, False)
    robot.change_ee_values(ee_values=ee_bk)
    out["stage_times"]["rrt"] = time.perf_counter() - t
    if transit is None:
        out["failure_type"] = "rrt_fail"
        out["planning_time_s"] = time.perf_counter() - t0
        return out

    jv = list(lin_dep.jv_list) + list(transit.jv_list) + list(lin_app.jv_list)
    out["success"] = True
    out["jv_list"] = jv
    out["t_rel"] = arm_time(jv)
    out["t_rel_lb"] = (
        arm_time(lin_dep.jv_list)
        + arm_time([transit.jv_list[0], transit.jv_list[-1]])
        + arm_time(lin_app.jv_list)
    )
    out["planning_time_s"] = time.perf_counter() - t0
    out.update(
        release_path_metrics(
            depart_jv=lin_dep.jv_list,
            rrt_jv=transit.jv_list,
            approach_jv=lin_app.jv_list,
        )
    )
    return out


def _rrt(planner, robot, start, goal, obj_cmodel, ee_values, max_time):
    ee_bk = robot.get_ee_values()
    robot.change_ee_values(ee_values=ee_values)
    _set_ee_extcd(robot, True)
    transit = planner.rrtc_planner.plan(
        start_conf=np.asarray(start, dtype=np.float64),
        goal_conf=np.asarray(goal, dtype=np.float64),
        obstacle_list=[obj_cmodel],
        ext_dist=0.1,
        max_time=float(max_time),
    )
    _set_ee_extcd(robot, False)
    robot.change_ee_values(ee_values=ee_bk)
    return transit


def plan_home_bracket(
    planner,
    robot,
    obj_cmodel,
    start_jnv,
    end_jnv,
    pos0,
    rot0,
    pos_t,
    rot_t,
    *,
    distance=0.1,
    max_time=30.0,
    ee_values=OPEN_JAW,
) -> dict[str, Any]:
    """home_conf --RRT--> linear approach into the first grasp, and
    linear depart from the last grasp --RRT--> home_conf.
    """
    home = np.asarray(getattr(robot, "_drag_home", robot.home_conf), dtype=np.float64)
    obj_cmodel.pos = np.asarray(pos0, dtype=np.float64).copy()
    obj_cmodel.rotmat = np.asarray(rot0, dtype=np.float64).copy()
    _set_ee_extcd(robot, False)
    lin_app = planner.gen_linear_approach_to_given_conf(
        goal_jnt_values=start_jnv,
        distance=float(distance),
        ee_values=ee_values,
        obstacle_list=[obj_cmodel],
    )
    _set_ee_extcd(robot, False)
    if lin_app is None:
        return {"success": False, "failure_type": "home_approach_fail"}
    if _rrt(planner, robot, home, lin_app.jv_list[0], obj_cmodel, ee_values, max_time) is None:
        return {"success": False, "failure_type": "home_rrt_fail"}
    obj_cmodel.pos = np.asarray(pos_t, dtype=np.float64).copy()
    obj_cmodel.rotmat = np.asarray(rot_t, dtype=np.float64).copy()
    _set_ee_extcd(robot, False)
    lin_dep = planner.gen_linear_depart_from_given_conf(
        start_jnt_values=end_jnv,
        distance=float(distance),
        ee_values=ee_values,
        obstacle_list=[obj_cmodel],
    )
    _set_ee_extcd(robot, False)
    if lin_dep is None:
        return {"success": False, "failure_type": "home_depart_fail"}
    if _rrt(planner, robot, lin_dep.jv_list[-1], home, obj_cmodel, ee_values, max_time) is None:
        return {"success": False, "failure_type": "home_return_rrt_fail"}
    return {"success": True, "failure_type": None}


def resolve_mode_joint(
    robot,
    obj_cmodel,
    grasp,
    pos,
    rotmat,
    family_id: int,
    *,
    family_joints=(0, 2, 4),
) -> np.ndarray | None:
    """Return the IK solution for ``family_id`` at a pose, or None."""
    from experiment.hard_check.branch_dp import (
        _valid_q,
        branch_family_id_from_q,
        family_indexed_Q,
    )
    from data_collection.feasiblegrasp4drag_family_aware import collect_branches_at_pose

    if not 0 <= int(family_id) < 8:
        return None
    obj_cmodel.pos = np.asarray(pos, dtype=np.float64).copy()
    obj_cmodel.rotmat = np.asarray(rotmat, dtype=np.float64).copy()
    q = collect_branches_at_pose(robot, grasp, pos, rotmat, obj_cmodel)
    if q is None:
        return None
    q = np.asarray(q, dtype=np.float64)
    if q.size == 0:
        return None
    if q.ndim == 1:
        q = q.reshape(1, -1)
    # Prefer an exact family match from the raw multi-IK list.
    for row in q:
        if int(branch_family_id_from_q(row, family_joints)) == int(family_id):
            return np.asarray(row, dtype=np.float64)
    fam = family_indexed_Q(q, family_joints)
    row = fam[int(family_id)]
    if not _valid_q(row):
        return None
    return np.asarray(row, dtype=np.float64)


def check_dense_drag_segment(
    robot,
    obj_cmodel,
    grasp,
    pos_seq: np.ndarray,
    rot_seq: np.ndarray,
    seed_jnv: np.ndarray,
    *,
    tau_joint: float = 0.3,
    family_joints=(0, 2, 4),
) -> dict[str, Any]:
    """Seeded IK continuation along a pose sequence under one grasp/family."""
    from experiment.hard_check.branch_dp import (
        branch_family_id_from_q,
        joint_linf_dist_periodic,
    )
    from data_collection.feasiblegrasp4drag_family_aware import collect_branches_at_pose

    t0 = time.perf_counter()
    fam0 = int(branch_family_id_from_q(seed_jnv, family_joints))
    if fam0 < 0:
        return {"success": False, "failure_type": "degenerate_branch",
                "planning_time_s": time.perf_counter() - t0}
    cur = np.asarray(seed_jnv, dtype=np.float64)
    jv = [cur.copy()]
    for i in range(1, len(pos_seq)):
        obj_cmodel.pos = pos_seq[i].copy()
        obj_cmodel.rotmat = rot_seq[i].copy()
        q = collect_branches_at_pose(
            robot, grasp, pos_seq[i], rot_seq[i], obj_cmodel,
        ).astype(np.float64)
        if q.size == 0:
            return {
                "success": False,
                "failure_type": f"dense_drag_empty_ik:{i}",
                "planning_time_s": time.perf_counter() - t0,
            }
        best = None
        best_d = float("inf")
        for row in q:
            if int(branch_family_id_from_q(row, family_joints)) != fam0:
                continue
            d = float(joint_linf_dist_periodic(cur, row))
            if d < best_d:
                best_d = d
                best = row
        if best is None or best_d > float(tau_joint):
            return {
                "success": False,
                "failure_type": f"dense_drag_break:{i}",
                "planning_time_s": time.perf_counter() - t0,
            }
        cur = np.asarray(best, dtype=np.float64)
        jv.append(cur.copy())
    return {
        "success": True,
        "failure_type": None,
        "planning_time_s": time.perf_counter() - t0,
        "end_jnv": cur,
        "jv_list": jv,
        "L_drag": float(joint_path_length(jv)),
    }
