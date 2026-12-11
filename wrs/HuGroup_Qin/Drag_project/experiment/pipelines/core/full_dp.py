"""Full-DP verifier and diagnostics.

Normalized result contract (new):
    success, n_rg, n_sw, failed_windows, high_cost_windows, deviation, runtime,
    J_sFDP

``J_sFDP`` is the soft-Full-DP path-mass score on the hard-valid graph
(see ``experiment.hard_check.branch_dp.soft_full_dp_path_mass``):

    J_sFDP(tau) = -tau_F * log sum_{z in Z(tau)} exp(-C_mu(z;tau) / tau_F)
    C_mu(z;tau) = mu_rg * N_rg(z) + mu_sw * N_sw(z)

Verified tuple for lexicographic ranking:
    if success:  (0, J_sFDP, deviation)
    if fail:     (1, len(failed_windows), deviation)

n_rg / n_sw are retained as optional diagnostic fields but do NOT participate
in the main ranking.
"""

from __future__ import annotations

import math
import time
from copy import deepcopy
from typing import Any, Sequence

import numpy as np

from experiment.hard_check.branch_dp import (
    _valid_q,
    joint_linf_dist_periodic,
    soft_full_dp_path_mass,
    solve_global_grasp_family_dp,
)
from experiment.hard_check.sequence_check import check_sequence_from_cached_branches
from experiment.lib.core.schemas import Trajectory
from experiment.lib.models.ebm_adapter import EBMRuntime
from experiment.pipelines.core.shared import (
    full_candidates_per_pose,
    load_threshold_from_checkpoint_path,
    mask_qlists,
    traj_cache_row_to_syn_row,
    workload_from_candidates,
)


# ---------------------------------------------------------------------------
# DP helpers
# ---------------------------------------------------------------------------

def compute_J_q_from_dp_result(dp_out: dict[str, Any]) -> float:
    """Accumulated fixed-grasp joint motion cost along the backtracked DP path."""
    if not dp_out.get("reachable"):
        return float("inf")
    q_tensor = dp_out.get("q_tensor")
    z_col = dp_out.get("z_col_per_pose")
    fam_seq = dp_out.get("family_per_pose")
    if q_tensor is None or z_col is None or fam_seq is None:
        return float("nan")
    T = int(len(z_col))
    if T < 2:
        return 0.0
    total = 0.0
    for t in range(T - 1):
        mt, ft = int(z_col[t]), int(fam_seq[t])
        mt1, ft1 = int(z_col[t + 1]), int(fam_seq[t + 1])
        if mt != mt1:
            continue
        q_prev = q_tensor[t, mt, ft]
        q_next = q_tensor[t + 1, mt1, ft1]
        if not _valid_q(q_prev) or not _valid_q(q_next):
            continue
        d = joint_linf_dist_periodic(q_prev, q_next)
        total += float(d ** 2)
    return total


def forward_reach_diagnostics(dp_out: dict[str, Any]) -> tuple[int, int]:
    """Forward-reachability diagnostics from the Full-DP forward table ``Dp``.

    Returns ``(l_max_fwd, M_reach)``:
        l_max_fwd: index of the farthest waypoint layer with at least one
                   finite forward-DP state (i.e. reachable from ``l=0``).
        M_reach:   total number of finite forward-DP states across all
                   layers (a larger value means a broader reachable graph).
    """
    Dp = dp_out.get("Dp")
    if Dp is None or Dp.size == 0:
        return -1, 0
    finite = np.isfinite(Dp)
    per_layer = finite.any(axis=(1, 2))
    idx = np.nonzero(per_layer)[0]
    l_max_fwd = int(idx.max()) if idx.size else -1
    m_reach = int(finite.sum())
    return l_max_fwd, m_reach


def extract_failed_windows_h2(dp_out: dict[str, Any], hc: dict[str, Any], T: int) -> list[int]:
    """Return H=2 window indices near the DP connectivity failure (B_D).

    When the DP forward graph itself is disconnected (``reachable`` is False),
    ``grasp_seq`` is None/empty and ``hc.failure_step`` (computed against that
    empty sequence) degenerates to a meaningless 0 -- it does NOT localize the
    true break point. In that case prefer the forward-DP reachability table
    (``Dp``), whose first fully-unreachable layer is the actual failure
    location. ``hc.failure_step`` is only trustworthy when the DP graph *is*
    reachable but the extracted grasp sequence still fails hard continuity
    checks at a specific step.
    """
    num_windows = max(0, T - 2)
    if not dp_out.get("reachable"):
        Dp = dp_out.get("Dp")
        if Dp is not None:
            T_dp = int(Dp.shape[0])
            for t in range(T_dp):
                if not np.any(np.isfinite(Dp[t])):
                    lo = max(0, t - 2)
                    hi = min(max(0, T_dp - 3), t)
                    return list(range(lo, hi + 1)) if lo <= hi else [0]
        return []
    failure_step = hc.get("failure_step") if hc else None
    if failure_step is not None:
        t = int(failure_step)
        lo = max(0, t - 2)
        hi = min(num_windows - 1, t)
        return list(range(lo, hi + 1)) if lo <= hi else []
    return []


def extract_high_cost_windows_h2(hc: dict[str, Any], T: int) -> list[int]:
    """Return H=2 window indices near regrasp or IK-family switch events (B_Q).

    Called only when the trajectory is Full-DP feasible.  These windows are
    verifier-guided region hints for further cost reduction.
    """
    if not hc or not bool(hc.get("hard_success")):
        return []
    num_windows = max(0, T - 2)
    high: set[int] = set()
    for steps_key in ("regrasp_steps", "regrasp_positions"):
        for t in (hc.get(steps_key) or []):
            for offset in range(-1, 2):
                bi = int(t) + offset
                if 0 <= bi < num_windows:
                    high.add(bi)
    for steps_key in ("ik_switch_steps", "switch_positions"):
        for t in (hc.get(steps_key) or []):
            for offset in range(-1, 2):
                bi = int(t) + offset
                if 0 <= bi < num_windows:
                    high.add(bi)
    return sorted(high)


def compute_trajectory_deviation(tau_se2: Any, tau0_se2: Any) -> float:
    """Compute D_dev = ||tau - tau0||^2 in SE(2) space."""
    a = np.asarray(tau_se2, dtype=np.float64)
    b = np.asarray(tau0_se2, dtype=np.float64)
    return float(np.sum((a - b) ** 2))


def run_dp_hard_masked(
    tr_syn: dict[str, Any],
    grasp_ids_ordered: Sequence[int],
    qmap: dict[int, list[np.ndarray]],
    cand_per_t: Sequence[set[int]],
    *,
    tau_joint: float,
    family_joints: tuple[int, ...],
    mu_rg: float = 1.0,
    mu_sw: float = 1.0,
    tau_F: float = 0.5,
) -> dict[str, Any]:
    cand_sets_for_mask = [{int(g) for g in s if int(g) in qmap} for s in cand_per_t]
    t0_dp = time.perf_counter()
    Q_masked = mask_qlists(grasp_ids_ordered, qmap, cand_sets_for_mask)
    gid_sorted = sorted(int(g) for g in grasp_ids_ordered)
    dp_out = solve_global_grasp_family_dp(
        Q_masked, gid_sorted, tau_joint=float(tau_joint), family_joints=family_joints,
    )
    t_dp = float(time.perf_counter() - t0_dp)
    gs = dp_out.get("grasp_seq")
    wl = workload_from_candidates(qmap, cand_sets_for_mask)
    t0_h = time.perf_counter()
    hc = check_sequence_from_cached_branches(
        deepcopy(tr_syn),
        np.asarray(gs if gs is not None else [], dtype=np.int64),
        family_joints=family_joints,
        tau_joint=tau_joint,
    )
    t_h = float(time.perf_counter() - t0_h)
    runtime = t_dp + t_h
    reachable = bool(dp_out.get("reachable"))
    gs_ok = gs is not None
    hc_ok = bool(hc.get("hard_success")) and reachable and gs_ok
    n_rg = int(hc.get("num_regrasp_true", 10 ** 9)) if hc_ok else int(10 ** 9)
    n_sw = float(hc.get("num_ik_switch_true") or dp_out.get("ik_switch_total", 10 ** 9)) if hc_ok else float(10 ** 9)
    J_q = compute_J_q_from_dp_result(dp_out) if hc_ok else float("inf")
    J_sFDP = (
        soft_full_dp_path_mass(
            dp_out["q_tensor"], dp_out["feasible"],
            tau_joint=float(tau_joint), mu_rg=float(mu_rg), mu_sw=float(mu_sw), tau_F=float(tau_F),
        )
        if reachable
        else math.inf
    )
    T = int(next(iter(qmap.values())).__len__() if qmap else 0)
    failed_windows = extract_failed_windows_h2(dp_out, hc, T) if not hc_ok else []
    high_cost_windows = extract_high_cost_windows_h2(hc, T) if hc_ok else []
    l_max_fwd, m_reach = forward_reach_diagnostics(dp_out)
    reach_gap = int(max(T - 1, 0) - l_max_fwd)
    out = {
        **dp_out,
        "reachable": reachable,
        "hard_check": hc,
        "grasp_seq": gs,
        "workload": wl,
        "time_dp_seconds": t_dp,
        "time_hard_seconds": t_h,
        "runtime": runtime,
        "hard_success": hc_ok,
        "N_rg_hard": n_rg,
        "N_sw_hard": n_sw,
        "success": hc_ok,
        "n_rg": n_rg,
        "n_sw": n_sw,
        "J_q": J_q,
        "J_sFDP": J_sFDP,
        "failed_windows": failed_windows,
        "high_cost_windows": high_cost_windows,
        "l_max_fwd": l_max_fwd,
        "reach_gap": reach_gap,
        "M_reach": m_reach,
    }
    return out


# ---------------------------------------------------------------------------
# Verifier public API
# ---------------------------------------------------------------------------

def resolve_threshold_h(
    rt: EBMRuntime,
    checkpoint_path: str,
    threshold_cli: float | None,
    cfg_gamma: float,
) -> float:
    if threshold_cli is not None:
        return float(threshold_cli)
    return float(load_threshold_from_checkpoint_path(str(checkpoint_path), rt, float(cfg_gamma)))


def run_dp_verify(
    *,
    tau: Trajectory,
    ql_map: dict[int, Any],
    pool_sorted_li: list[int],
    cand_per_t: list[set[int]],
    tau_joint: float,
    family_joints: tuple[int, ...],
    mu_rg: float = 1.0,
    mu_sw: float = 1.0,
    tau_F: float = 0.5,
) -> dict[str, Any]:
    syn = traj_cache_row_to_syn_row(str(tau.trajectory_id), tau.pos, tau.rotmat, ql_map)
    t0 = time.perf_counter()
    out = run_dp_hard_masked(
        syn, pool_sorted_li, ql_map, cand_per_t,
        tau_joint=float(tau_joint), family_joints=family_joints,
        mu_rg=float(mu_rg), mu_sw=float(mu_sw), tau_F=float(tau_F),
    )
    out["time_verify_wall"] = float(time.perf_counter() - t0)
    return out


def hard_verify_full_dp(
    tau: Trajectory,
    ql_map: dict[int, Any],
    pool_sorted_li: list[int],
    *,
    tau_joint: float,
    family_joints: tuple[int, ...],
    mu_rg: float = 1.0,
    mu_sw: float = 1.0,
    tau_F: float = 0.5,
) -> dict[str, Any]:
    n = int(tau.pos.shape[0])
    cand = full_candidates_per_pose(n, pool_sorted_li)
    return run_dp_verify(
        tau=tau, ql_map=ql_map, pool_sorted_li=pool_sorted_li,
        cand_per_t=cand, tau_joint=tau_joint, family_joints=family_joints,
        mu_rg=mu_rg, mu_sw=mu_sw, tau_F=tau_F,
    )


def normalize_full_dp_result(dp_raw: dict[str, Any], tau0_se2: Any = None) -> dict[str, Any]:
    """Return normalized contract dict from raw run_dp_hard_masked output.

    New contract fields: success, n_rg, n_sw, failed_windows,
    high_cost_windows, deviation, runtime, J_sFDP, reach_gap, M_reach.
    n_rg / n_sw are kept as optional diagnostics but do not participate in
    the main ranking.
    """
    dev = float("nan")
    if tau0_se2 is not None:
        tau_se2 = dp_raw.get("se2") or dp_raw.get("tau_se2")
        if tau_se2 is not None:
            dev = compute_trajectory_deviation(tau_se2, tau0_se2)
    return {
        "success": bool(dp_raw.get("success", dp_raw.get("hard_success", False))),
        "n_rg": int(dp_raw.get("n_rg", dp_raw.get("N_rg_hard", 10 ** 9))),
        "n_sw": float(dp_raw.get("n_sw", dp_raw.get("N_sw_hard", float("inf")))),
        "failed_windows": list(dp_raw.get("failed_windows", [])),
        "high_cost_windows": list(dp_raw.get("high_cost_windows", [])),
        "deviation": dev,
        "runtime": float(dp_raw.get("runtime", dp_raw.get("time_verify_wall", 0.0))),
        "J_sFDP": float(dp_raw.get("J_sFDP", float("inf"))),
        # J_q kept as optional diagnostic
        "J_q": float(dp_raw.get("J_q", float("inf"))),
        "l_max_fwd": int(dp_raw.get("l_max_fwd", -1)),
        "reach_gap": int(dp_raw.get("reach_gap", 10 ** 9)),
        "M_reach": int(dp_raw.get("M_reach", 0)),
        **dp_raw,
    }


def verified_tuple(
    dp: dict[str, Any],
    deviation: float = float("nan"),
) -> tuple:
    """Lexicographic ranking tuple from a Full-DP result dict.

    success:    (0, J_sFDP, D_dev)
    infeasible: (1, L - l_max_fwd, |B_D|, -M_reach, D_dev)

    A smaller tuple is better.  J_sFDP is the soft-Full-DP path-mass score
    (see ``run_dp_hard_masked``); lower means more/cheaper verified graph
    paths.  For infeasible trajectories, ``L - l_max_fwd`` is the farthest
    forward-reachable layer gap and ``M_reach`` is the total forward-reachable
    graph-state mass (see ``forward_reach_diagnostics``); a larger reachable
    mass is preferred, hence the negative sign.
    """
    ok = bool(dp.get("success", dp.get("hard_success", False)))
    dev = float(dp.get("deviation", deviation))
    if ok:
        return (
            0,
            float(dp.get("J_sFDP", float("inf"))),
            dev,
        )
    return (
        1,
        int(dp.get("reach_gap", 10 ** 9)),
        float(len(dp.get("failed_windows", []))),
        -int(dp.get("M_reach", 0)),
        dev,
    )


def verified_tuple_better(
    candidate: tuple,
    current: tuple,
) -> bool:
    """Return True if candidate verified tuple is lexicographically better."""
    for c_i, b_i in zip(candidate, current):
        fc, fb = float(c_i), float(b_i)
        if math.isnan(fc) and math.isnan(fb):
            continue
        if math.isnan(fc):
            return False
        if math.isnan(fb):
            return True
        if fc < fb:
            return True
        if fc > fb:
            return False
    return False