"""Bridge: real per-waypoint IK Q-lists (as produced by the WRS robot stack
and stored in trajectory-cache pkl records, e.g.
``trajectory['grasps'][grasp_id]['Q'][waypoint_idx]``) -> the
``valid``/``drag_valid`` tensors consumed by
``experiment.protocol_v2.hgdp.hgdp_verify``.

This is the first live-data integration point for protocol_v2 (see
``experiment/protocol_v2/README.md``, "What still requires a live GPU + WRS
robot environment", item 1). It reuses the EXISTING, already-tested WRS-side
helpers in ``experiment.hard_check.branch_dp`` (``family_indexed_Q``,
``joint_linf_dist_periodic``, ``_valid_q``) rather than reimplementing IK
family classification or joint-distance math.

Two drag-edge validity modes are supported (``drag_edge_mode``):

    - ``"cached_r1"`` (default): approximates validity by directly
      comparing two independently-enumerated cached Q-list entries via the
      periodic joint L-infinity distance. Fast, no live robot needed, but
      not the paper's exact check.
    - ``"seeded_live"``: the paper-exact check (Eq. drag_ok / Appendix
      "HG-DP Recursion") via live seeded IK continuation -- see
      ``hgdp_seeded_continuation.py``. Requires a live WRS robot/collision
      environment (``live_ctx``).

Both were validated end-to-end on real cached trajectories; see
``experiment/protocol_v2/README.md`` for agreement rates against the
legacy verifier.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from experiment.hard_check.branch_dp import (
    _valid_q,
    family_indexed_Q,
    joint_linf_dist_periodic,
)
from new_experiment.core.mode_index import ModeIndex


@dataclass(frozen=True)
class QlistHgdpInputs:
    mode_index: ModeIndex
    valid: torch.Tensor        # [L+1, U] bool
    drag_valid: torch.Tensor   # [L, U] bool
    # Optional [L+1, U, dof] family-slotted joints (NaN = missing). Used by E08
    # release planning to avoid re-solving IK / switching families.
    family_q: np.ndarray | None = None


def build_family_q_tensor(
    grasps_by_id: dict,
    grasp_ids: list[int],
    n_pos: int,
    *,
    family_joints: tuple[int, ...] = (0, 2, 4),
    dof: int = 6,
) -> np.ndarray:
    """Stack family-indexed IK into ``[n_pos, U, dof]`` (NaN if missing)."""
    K = len(grasp_ids)
    mode_index = ModeIndex(num_grasps=K, num_families=8)
    U = mode_index.num_modes
    out = np.full((n_pos, U, dof), np.nan, dtype=np.float64)
    for ki, gid in enumerate(grasp_ids):
        q_per_pose = grasps_by_id[int(gid)]["Q"]
        for l in range(n_pos):
            row = family_indexed_Q(q_per_pose[l], family_joints)
            for m in range(8):
                if _valid_q(row[m]):
                    out[l, mode_index.mode_of(ki, m)] = row[m]
    return out


def build_hgdp_inputs_from_qlists(
    grasps_by_id: dict,
    grasp_ids: list[int],
    n_pos: int,
    *,
    family_joints: tuple[int, ...] = (0, 2, 4),
    tau_joint: float = 0.3,
    drag_edge_mode: str = "cached_r1",
    live_ctx: dict | None = None,
    epsilon_q: float = 0.05,
) -> QlistHgdpInputs:
    """Build ``valid``/``drag_valid`` for one fixed trajectory.

    Args:
        grasps_by_id: ``trajectory['grasps']`` from a trajectory-cache
            record, i.e. ``{grasp_id: {"Q": [Q_l for l in range(n_pos)], ...}}``
            with ``Q_l`` an ``[n_sols, dof]`` array of collision-free IK
            solutions at waypoint ``l`` for that grasp (``store_q=true`` in
            the cache-builder config).
        grasp_ids: ordered list of grasp ids defining the mode layout's
            grasp axis (``ModeIndex.num_grasps = len(grasp_ids)``).
        n_pos: number of waypoints (``L + 1``).
        family_joints: legacy API marker for the shared Nova2 analytic-root
            convention (shoulder, elbow, wrist root signs; matches
            ``sampling.family_joints`` in the trajectory-cache config).
        tau_joint: periodic joint L-infinity distance threshold for a
            same-family drag edge to be considered hard-valid.
        drag_edge_mode: ``"cached_r1"`` (default, fast, no live robot needed
            -- compares two independently cached Q-list entries, an
            approximation of Eq. drag_ok) or ``"seeded_live"`` (paper-exact
            Eq. drag_ok via live seeded IK continuation, see
            ``hgdp_seeded_continuation.py`` -- requires ``live_ctx``).
        live_ctx: required iff ``drag_edge_mode == "seeded_live"``:
            ``{"robot": ..., "obj_cmodel": ..., "grasp_by_id": {gid: grasp},
              "pos": [n_pos, 3], "rotmat": [n_pos, 3, 3]}``.
        epsilon_q: numerical tolerance for matching the seeded continuation
            against the independently enumerated endpoint state (only used
            when ``drag_edge_mode == "seeded_live"``).
    """
    K = len(grasp_ids)
    mode_index = ModeIndex(num_grasps=K, num_families=8)
    U = mode_index.num_modes

    # family_indexed_q[k][l] : [8, dof] fixed-slot IK array (NaN = no solution).
    family_indexed_q: list[list[np.ndarray]] = []
    for k in grasp_ids:
        g = grasps_by_id[int(k)]
        q_per_pose = g["Q"]
        family_indexed_q.append([
            family_indexed_Q(q_per_pose[l], family_joints) for l in range(n_pos)
        ])

    valid = np.zeros((n_pos, U), dtype=bool)
    for ki in range(K):
        for l in range(n_pos):
            row = family_indexed_q[ki][l]
            for m in range(8):
                if _valid_q(row[m]):
                    valid[l, mode_index.mode_of(ki, m)] = True

    if drag_edge_mode == "cached_r1":
        drag_valid = np.zeros((n_pos - 1, U), dtype=bool)
        for ki in range(K):
            for l in range(n_pos - 1):
                row_l = family_indexed_q[ki][l]
                row_next = family_indexed_q[ki][l + 1]
                for m in range(8):
                    if not (_valid_q(row_l[m]) and _valid_q(row_next[m])):
                        continue
                    if joint_linf_dist_periodic(row_l[m], row_next[m]) <= tau_joint:
                        drag_valid[l, mode_index.mode_of(ki, m)] = True
    elif drag_edge_mode == "seeded_live":
        if live_ctx is None:
            raise ValueError("drag_edge_mode='seeded_live' requires live_ctx")
        from new_experiment.core.hgdp_seeded_continuation import build_drag_valid_seeded
        drag_valid = build_drag_valid_seeded(
            live_ctx["robot"], live_ctx["obj_cmodel"], live_ctx["grasp_by_id"], grasp_ids,
            live_ctx["pos"], live_ctx["rotmat"], family_indexed_q,
            family_joints=family_joints, tau_joint=tau_joint, epsilon_q=epsilon_q,
        )
    else:
        raise ValueError(f"unknown drag_edge_mode: {drag_edge_mode!r}")

    family_q = np.full((n_pos, U, 6), np.nan, dtype=np.float64)
    for ki in range(K):
        for l in range(n_pos):
            row = family_indexed_q[ki][l]
            for m in range(8):
                if _valid_q(row[m]):
                    family_q[l, mode_index.mode_of(ki, m)] = row[m]

    return QlistHgdpInputs(
        mode_index=mode_index,
        valid=torch.as_tensor(valid),
        drag_valid=torch.as_tensor(drag_valid),
        family_q=family_q,
    )
