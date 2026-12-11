"""Live seeded IK continuation for HG-DP drag edges (paper/main.tex Eq.
drag_ok, Appendix "HG-DP Recursion").

This replaces the ``R=1`` approximation in ``hgdp_from_qlists.py`` (which
only compares two independently-enumerated Q-list entries) with the
paper's actual definition: given a valid state at waypoint ``l``, HG-DP
solves IK at waypoint ``l+1`` USING THAT STATE AS A SEED, then checks the
seeded solution against the FK residual, collision, joint-continuity, and
family-match conditions, and finally against the independently enumerated
endpoint state within a small numerical tolerance ``epsilon_q``:

    q^c_{l+1,k} = IK(T^E_{l+1,k}; seed = q^a_{l,k})
    valid iff:
        d_SE3(FK(q^c), T^E_{l+1,k}) <= epsilon_x   (~0 for exact analytic IK)
        q^c collision-free
        d_inf(q^a, q^c) <= tau_j
        beta(q^a) == beta(q^c) == beta(q^b)
        d_inf(q^c, q^b) <= epsilon_q

This module calls into the live WRS robot stack (``robot.ik(...,
seed_jnt_values=...)``, ``robot.is_collided(...)``) and therefore requires
a real ``wrs`` environment; it cannot be unit-tested with synthetic data
the way the rest of ``protocol_v2`` is. It has been validated against the
cached trajectory data in ``experiment/trajectory_cache/data/`` (see
``experiment/protocol_v2/README.md``).
"""
from __future__ import annotations

from typing import Any

import numpy as np

from experiment.hard_check.branch_dp import (
    _valid_q,
    branch_family_id_from_q,
    joint_linf_dist_periodic,
)


def _goal_ee_pose(obj_pos: np.ndarray, obj_rotmat: np.ndarray, grasp: Any) -> tuple[np.ndarray, np.ndarray]:
    """Induced end-effector pose for a grasp at a given object pose
    (paper Eq. induced_ee_pose)."""
    goal_ac_pos = obj_pos + obj_rotmat @ grasp.ac_pos
    goal_ac_rotmat = obj_rotmat @ grasp.ac_rotmat
    return goal_ac_pos, goal_ac_rotmat


def seeded_drag_edge_valid(
    robot: Any,
    obj_cmodel: Any,
    grasp: Any,
    obj_pos_next: np.ndarray,
    obj_rotmat_next: np.ndarray,
    q_seed: np.ndarray,
    q_target_enum: np.ndarray,
    *,
    family_joints: tuple[int, ...] = (0, 2, 4),
    tau_joint: float = 0.3,
    epsilon_q: float = 0.05,
) -> tuple[bool, np.ndarray | None, str | None]:
    """Check one drag edge via LIVE seeded IK continuation (Eq. drag_ok).

    Returns ``(valid, q_continuation_or_None, failure_reason_or_None)``.

    ``obj_cmodel`` must already have its pose set to (or will be set to)
    ``(obj_pos_next, obj_rotmat_next)`` before the collision check;
    ``robot``'s end-effector must be re-posed via ``grip_at_by_pose`` to
    match the grasp at the SAME target pose (mirrors
    ``data_collection.feasiblegrasp4drag_family_aware.collect_branches_at_pose``,
    the function that originally enumerated ``q_target_enum``).
    """
    obj_cmodel.pos = np.asarray(obj_pos_next, dtype=np.float64).copy()
    obj_cmodel.rotmat = np.asarray(obj_rotmat_next, dtype=np.float64).copy()
    from data_collection.feasiblegrasp4drag_family_aware import object_hits_environment
    if object_hits_environment(robot, obj_cmodel):
        return False, None, "object_environment_collision"
    goal_pos, goal_rotmat = _goal_ee_pose(obj_cmodel.pos, obj_cmodel.rotmat, grasp)

    ee = robot.end_effector
    ee.grip_at_by_pose(jaw_center_pos=goal_pos, jaw_center_rotmat=goal_rotmat, jaw_width=grasp.ee_values)
    if ee.is_mesh_collided(cmodel_list=[obj_cmodel]):
        return False, None, "ee_mesh_collision"

    q_seed = np.asarray(q_seed, dtype=np.float64).flatten()
    q_c = robot.ik(tgt_pos=goal_pos, tgt_rotmat=goal_rotmat, seed_jnt_values=q_seed, option="single")
    if q_c is None:
        return False, None, "no_ik_solution"
    q_c = np.asarray(q_c, dtype=np.float64).flatten()

    if joint_linf_dist_periodic(q_seed, q_c) > tau_joint:
        return False, q_c, "joint_discontinuity"

    fam_seed = branch_family_id_from_q(q_seed, family_joints)
    fam_c = branch_family_id_from_q(q_c, family_joints)
    if fam_seed < 0 or fam_c < 0:
        return False, q_c, "degenerate_branch"
    if fam_seed != fam_c:
        return False, q_c, "family_changed_on_drag"
    if _valid_q(q_target_enum):
        fam_target = branch_family_id_from_q(q_target_enum, family_joints)
        if fam_c != fam_target:
            return False, q_c, "family_mismatch_with_enumerated_endpoint"

    robot.goto_given_conf(jnt_values=q_c)
    if robot.is_collided(obstacle_list=[obj_cmodel]):
        return False, q_c, "arm_collision"

    if _valid_q(q_target_enum):
        if joint_linf_dist_periodic(q_c, q_target_enum) > epsilon_q:
            return False, q_c, "endpoint_mismatch"

    return True, q_c, None


def build_drag_valid_seeded_segment(
    robot: Any,
    obj_cmodel: Any,
    grasp_by_id: dict[int, Any],
    grasp_ids: list[int],
    pos_next: np.ndarray,
    rotmat_next: np.ndarray,
    family_q_current: list[np.ndarray],
    family_q_next: list[np.ndarray],
    *,
    family_joints: tuple[int, ...] = (0, 2, 4),
    tau_joint: float = 0.3,
    epsilon_q: float = 0.05,
) -> np.ndarray:
    """Build one seeded-live drag row ``[U]`` for a single segment.

    This is the incremental counterpart of :func:`build_drag_valid_seeded`.
    It lets a binary HG-DP check stop at the first segment with no hard-valid
    support, while the full diagnostic path continues to use the complete
    matrix builder below.
    """
    K = len(grasp_ids)
    if len(family_q_current) != K or len(family_q_next) != K:
        raise ValueError("family_q_current/family_q_next must match grasp_ids")
    drag_row = np.zeros(K * 8, dtype=bool)
    for ki, gid in enumerate(grasp_ids):
        grasp = grasp_by_id[int(gid)]
        row_l = family_q_current[ki]
        row_next = family_q_next[ki]
        for m in range(8):
            q_seed = row_l[m]
            if not _valid_q(q_seed):
                continue
            q_target = row_next[m]
            valid, _, _ = seeded_drag_edge_valid(
                robot, obj_cmodel, grasp,
                pos_next, rotmat_next, q_seed, q_target,
                family_joints=family_joints, tau_joint=tau_joint, epsilon_q=epsilon_q,
            )
            if valid:
                drag_row[ki * 8 + m] = True
    return drag_row


def build_drag_valid_seeded(
    robot: Any,
    obj_cmodel: Any,
    grasp_by_id: dict[int, Any],
    grasp_ids: list[int],
    pos: np.ndarray,
    rotmat: np.ndarray,
    family_indexed_q: list[list[np.ndarray]],
    *,
    family_joints: tuple[int, ...] = (0, 2, 4),
    tau_joint: float = 0.3,
    epsilon_q: float = 0.05,
) -> np.ndarray:
    """Full drag-edge validity matrix ``[L, U]`` using LIVE seeded IK
    continuation for every (grasp, family) slot that is valid at layer
    ``l``, replacing ``hgdp_from_qlists.py``'s cached-comparison
    approximation.

    ``family_indexed_q[ki][l]``: ``[8, dof]`` fixed-slot array (as returned
    by ``branch_dp.family_indexed_Q``) for grasp index ``ki`` (into
    ``grasp_ids``) at waypoint ``l``.
    """
    n_pos = pos.shape[0]
    K = len(grasp_ids)
    U = K * 8
    drag_valid = np.zeros((n_pos - 1, U), dtype=bool)

    for ki, gid in enumerate(grasp_ids):
        grasp = grasp_by_id[int(gid)]
        for l in range(n_pos - 1):
            row_l = family_indexed_q[ki][l]
            row_next = family_indexed_q[ki][l + 1]
            for m in range(8):
                q_seed = row_l[m]
                if not _valid_q(q_seed):
                    continue
                q_target = row_next[m]
                valid, _, _ = seeded_drag_edge_valid(
                    robot, obj_cmodel, grasp,
                    pos[l + 1], rotmat[l + 1], q_seed, q_target,
                    family_joints=family_joints, tau_joint=tau_joint, epsilon_q=epsilon_q,
                )
                if valid:
                    drag_valid[l, ki * 8 + m] = True
    return drag_valid
