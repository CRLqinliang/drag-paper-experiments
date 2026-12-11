"""Exp1 diagnostics: why does J_SDP (EBM+SoftDP) trail J_pose (EBM-only) on
J_sHGDP rank alignment? See ``.cursor/plans/exp1_softdp_diagnostics_db73ada9.plan.md``.

Every function here is read-only w.r.t. the production Exp1 pipeline: Phase E
only re-slices existing ``consistency_summary.json`` / ``consistency_progress.json``
entries; Phases A/C/B/D instrument a *separate* ``BORunner`` and never touch
the trained SoftDP objective (they call ``family_softdp_map_path``, a
diagnostic-only helper, and existing hard-verifier internals such as
``q_tensor``/``feasible``).
"""
from __future__ import annotations

import itertools
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiment.hard_check.branch_dp import N_FAMILY, edge_switch_cost
from experiment.lib.core.schemas import Trajectory
from experiment.pipelines.core.family_softdp import (
    compute_family_aware_energy_matrix,
    compute_family_q_win,
    family_softdp_fast,
    family_softdp_map_path,
)
from experiment.pipelines.core.full_dp import hard_verify_full_dp
from experiment.pipelines.experiments.bo_common import BORunner, EXP1_SOFTDP_CONVENTION, FIXED_PARAMS


def _rank_corr(x: np.ndarray, y: np.ndarray) -> tuple[float | None, float | None]:
    try:
        from scipy.stats import kendalltau, spearmanr
    except ImportError:
        return None, None
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if x.size < 2 or np.std(x) == 0 or np.std(y) == 0:
        return None, None
    rho = float(spearmanr(x, y).statistic)
    tau = float(kendalltau(x, y).statistic)
    return rho, tau


def _partial_corr(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float | None:
    """Partial Pearson correlation of x, y controlling for z (Spearman-ized:
    ranks are used so this is effectively a partial Spearman)."""
    try:
        from scipy.stats import rankdata
    except ImportError:
        return None
    x = rankdata(np.asarray(x, dtype=np.float64))
    y = rankdata(np.asarray(y, dtype=np.float64))
    z = rankdata(np.asarray(z, dtype=np.float64))
    if x.size < 4:
        return None

    def _resid(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        b1 = np.stack([np.ones_like(b), b], axis=1)
        coef, *_ = np.linalg.lstsq(b1, a, rcond=None)
        return a - b1 @ coef

    rx = _resid(x, z)
    ry = _resid(y, z)
    if np.std(rx) == 0 or np.std(ry) == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def _pairwise_win_rate(x: np.ndarray, y: np.ndarray) -> float | None:
    """P(sign(delta_x) == sign(delta_y)) over all unordered pairs, ties dropped."""
    n = x.size
    if n < 2:
        return None
    wins = 0
    total = 0
    for i, j in itertools.combinations(range(n), 2):
        dx = x[i] - x[j]
        dy = y[i] - y[j]
        if dx == 0 or dy == 0:
            continue
        total += 1
        if (dx > 0) == (dy > 0):
            wins += 1
    return float(wins) / float(total) if total else None


# ---------------------------------------------------------------------------
# Phase E -- offline metric-protocol split (no robot re-run)
# ---------------------------------------------------------------------------

def _slice_metrics(entries: list[dict[str, Any]]) -> dict[str, Any]:
    if not entries:
        return {"n": 0, "spearman_sdp": None, "spearman_pose": None, "kendall_sdp": None, "kendall_pose": None}
    j_sdp = np.array([e["J_SDP"] for e in entries], dtype=np.float64)
    j_pose = np.array([e["J_pose"] for e in entries], dtype=np.float64)
    j_ver = np.array([e["J_sHGDP"] for e in entries], dtype=np.float64)
    rho_sdp, tau_sdp = _rank_corr(j_sdp, j_ver)
    rho_pose, tau_pose = _rank_corr(j_pose, j_ver)
    return {
        "n": len(entries),
        "spearman_sdp": rho_sdp, "kendall_sdp": tau_sdp,
        "spearman_pose": rho_pose, "kendall_pose": tau_pose,
    }


def _within_tid_mean(entries: list[dict[str, Any]]) -> dict[str, Any]:
    by_tid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in entries:
        by_tid[str(e["tid"])].append(e)
    rhos_sdp, rhos_pose, taus_sdp, taus_pose, pairwise_sdp, pairwise_pose = [], [], [], [], [], []
    n_tids_ge3 = 0
    for es in by_tid.values():
        if len(es) < 3:
            continue
        n_tids_ge3 += 1
        j_sdp = np.array([e["J_SDP"] for e in es], dtype=np.float64)
        j_pose = np.array([e["J_pose"] for e in es], dtype=np.float64)
        j_ver = np.array([e["J_sHGDP"] for e in es], dtype=np.float64)
        r_sdp, k_sdp = _rank_corr(j_sdp, j_ver)
        r_pose, k_pose = _rank_corr(j_pose, j_ver)
        if r_sdp is not None:
            rhos_sdp.append(r_sdp)
            taus_sdp.append(k_sdp)
        if r_pose is not None:
            rhos_pose.append(r_pose)
            taus_pose.append(k_pose)
        w_sdp = _pairwise_win_rate(j_sdp, j_ver)
        w_pose = _pairwise_win_rate(j_pose, j_ver)
        if w_sdp is not None:
            pairwise_sdp.append(w_sdp)
        if w_pose is not None:
            pairwise_pose.append(w_pose)
    return {
        "n_tids_with_ge3_entries": n_tids_ge3,
        "spearman_within_tid_mean_sdp": float(np.mean(rhos_sdp)) if rhos_sdp else None,
        "spearman_within_tid_mean_pose": float(np.mean(rhos_pose)) if rhos_pose else None,
        "kendall_within_tid_mean_sdp": float(np.mean(taus_sdp)) if taus_sdp else None,
        "kendall_within_tid_mean_pose": float(np.mean(taus_pose)) if taus_pose else None,
        "pairwise_win_rate_within_tid_mean_sdp": float(np.mean(pairwise_sdp)) if pairwise_sdp else None,
        "pairwise_win_rate_within_tid_mean_pose": float(np.mean(pairwise_pose)) if pairwise_pose else None,
    }


def _length_confound_check(
    entries: list[dict[str, Any]],
    tid_to_num_waypoints: dict[str, int] | None,
) -> dict[str, Any] | None:
    """Extra Phase-E slice (not in the original plan table, added after the
    across-tid split turned out to be almost entirely explained by
    trajectory length): ``J_SDP`` is computed with
    ``family_softdp_fast(..., normalize=True)`` i.e. divided by the number of
    waypoints L, while ``J_pose`` (raw ``sum()``) and ``J_sHGDP``
    (un-normalized accumulated path cost) are NOT length-normalized. If L
    varies a lot across tids and drives most of the raw-score variation, that
    alone inflates ``spearman(J_pose, J_sHGDP)`` relative to
    ``spearman(J_SDP, J_sHGDP)`` without SoftDP being a worse *local* ranker.
    """
    if not tid_to_num_waypoints:
        return None
    initial = [e for e in entries if str(e.get("source")) == "initial" and str(e["tid"]) in tid_to_num_waypoints]
    if len(initial) < 4:
        return None
    L = np.array([tid_to_num_waypoints[str(e["tid"])] for e in initial], dtype=np.float64)
    j_sdp = np.array([e["J_SDP"] for e in initial], dtype=np.float64)
    j_pose = np.array([e["J_pose"] for e in initial], dtype=np.float64)
    j_ver = np.array([e["J_sHGDP"] for e in initial], dtype=np.float64)
    j_sdp_denorm = j_sdp * L  # put J_SDP back on the same raw (non-length-normalized) scale

    rho_L_pose, _ = _rank_corr(L, j_pose)
    rho_L_sdp, _ = _rank_corr(L, j_sdp)
    rho_L_ver, _ = _rank_corr(L, j_ver)
    rho_pose_ver, _ = _rank_corr(j_pose, j_ver)
    rho_sdp_ver, _ = _rank_corr(j_sdp, j_ver)
    rho_sdp_denorm_ver, _ = _rank_corr(j_sdp_denorm, j_ver)
    partial_pose_given_L = _partial_corr(j_pose, j_ver, L)
    partial_sdp_given_L = _partial_corr(j_sdp, j_ver, L)

    is_length_confound = (
        rho_L_pose is not None and rho_L_ver is not None
        and abs(rho_L_pose) > 0.8 and abs(rho_L_ver) > 0.8
        and rho_sdp_denorm_ver is not None and rho_pose_ver is not None
        and abs(rho_sdp_denorm_ver - rho_pose_ver) < 0.1
    )
    return {
        "n": int(L.size),
        "spearman_L_vs_J_pose": rho_L_pose,
        "spearman_L_vs_J_SDP": rho_L_sdp,
        "spearman_L_vs_J_sHGDP": rho_L_ver,
        "spearman_J_pose_vs_J_sHGDP": rho_pose_ver,
        "spearman_J_SDP_vs_J_sHGDP": rho_sdp_ver,
        "spearman_J_SDP_denormalized_vs_J_sHGDP": rho_sdp_denorm_ver,
        "partial_corr_J_pose_vs_J_sHGDP_given_L": partial_pose_given_L,
        "partial_corr_J_SDP_vs_J_sHGDP_given_L": partial_sdp_given_L,
        "is_length_normalization_confound": bool(is_length_confound),
        "note": (
            "J_SDP is length-normalized (family_softdp_fast normalize=True) while "
            "J_pose and J_sHGDP are raw un-normalized sums; de-normalizing J_SDP "
            "(x L) and comparing to J_sHGDP isolates how much of the across-tid "
            "gap is this scale mismatch vs a genuine local ranking difference."
        ),
    }


def phase_e_metric_split(
    entries: list[dict[str, Any]],
    proposal_pools: list[list[dict[str, Any]]] | None = None,
    *,
    tid_to_num_waypoints: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Slice D_cons rank-consistency metrics by protocol (plan Phase E)."""
    entries = [e for e in entries if not e.get("_proposal_pool_marker")]
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in entries:
        by_source[str(e.get("source", "unknown"))].append(e)

    out: dict[str, Any] = {
        "all_entries": _slice_metrics(entries),
        "source_initial_only": _slice_metrics(by_source.get("initial", [])),
        "by_source": {src: _slice_metrics(es) for src, es in by_source.items()},
        "within_tid": _within_tid_mean(entries),
    }

    length_confound = _length_confound_check(entries, tid_to_num_waypoints)
    if length_confound is not None:
        out["length_normalization_confound"] = length_confound

    if proposal_pools:
        pool_win_sdp, pool_win_pose = [], []
        for pool in proposal_pools:
            if not pool or len(pool) < 2:
                continue
            sdp = np.array([(r.get("objective_terms") or {}).get("family_softdp_loss_final", r.get("learned_score", 0.0)) for r in pool])
            pose = np.array([(r.get("objective_terms") or {}).get("j_pose_R_final", 0.0) for r in pool])
            j_ver = np.array([float(r.get("J_sFDP", float("inf"))) for r in pool])
            w_sdp = _pairwise_win_rate(sdp, j_ver)
            w_pose = _pairwise_win_rate(pose, j_ver)
            if w_sdp is not None:
                pool_win_sdp.append(w_sdp)
            if w_pose is not None:
                pool_win_pose.append(w_pose)
        out["pairwise_win_rate_proposal_pools_mean"] = {
            "sdp": float(np.mean(pool_win_sdp)) if pool_win_sdp else None,
            "pose": float(np.mean(pool_win_pose)) if pool_win_pose else None,
            "n_pools": len(pool_win_sdp),
        }

    # Pairwise win-rate across ALL D_cons pairs (not restricted to within-tid).
    j_sdp = np.array([e["J_SDP"] for e in entries], dtype=np.float64)
    j_pose = np.array([e["J_pose"] for e in entries], dtype=np.float64)
    j_ver = np.array([e["J_sHGDP"] for e in entries], dtype=np.float64)
    out["pairwise_win_rate_across_all"] = {
        "sdp": _pairwise_win_rate(j_sdp, j_ver) if j_sdp.size <= 4000 else None,
        "pose": _pairwise_win_rate(j_pose, j_ver) if j_pose.size <= 4000 else None,
        "note": "skipped (O(n^2), n>4000)" if j_sdp.size > 4000 else None,
    }

    across = out["all_entries"]
    within = out["within_tid"]
    verdict = "ambiguous"
    rho_sdp_across, rho_pose_across = across.get("spearman_sdp"), across.get("spearman_pose")
    rho_sdp_within, rho_pose_within = within.get("spearman_within_tid_mean_sdp"), within.get("spearman_within_tid_mean_pose")
    if rho_sdp_across is not None and rho_pose_across is not None and rho_sdp_within is not None and rho_pose_within is not None:
        gap_across = rho_pose_across - rho_sdp_across
        gap_within = rho_pose_within - rho_sdp_within
        if gap_within <= 0.02 and gap_across > gap_within + 0.05:
            verdict = "protocol_artifact: SoftDP ~ties/beats pose within-tid; global loss is an across-tid aggregation effect"
        elif gap_within > 0.02:
            verdict = "structural: SoftDP trails pose within-tid too -> proceed to Phase A/C"
    if length_confound is not None and length_confound.get("is_length_normalization_confound"):
        verdict = (
            "protocol_artifact(length_normalization): J_SDP is divided by trajectory length while "
            "J_pose/J_sHGDP are raw sums; de-normalized J_SDP matches J_pose's across-tid alignment "
            "(see length_normalization_confound) -> fix Exp1 scoring convention, not SoftDP math"
        )
    out["verdict"] = verdict
    return out


# ---------------------------------------------------------------------------
# Instrumented scoring (Phases A / C / B / D / F) -- needs a live BORunner
# ---------------------------------------------------------------------------

def instrumented_score_and_verify(
    runner: BORunner,
    tau: Trajectory,
    pool_sorted_li: list[int],
    *,
    ql: dict[int, Any] | None = None,
    convention: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Score + hard-verify one trajectory, returning surrogate scores, the
    SoftDP MAP-path switch/regrasp counts, hard N_rg/N_sw, and the raw hard
    ``dp`` dict (with ``q_tensor``/``feasible``/``grasp_seq``) needed by
    Phase C/D."""
    from experiment.pipelines.core.shared import recompute_qlists_wrs_timed

    conv = convention or EXP1_SOFTDP_CONVENTION
    if ql is None:
        ql, _ = recompute_qlists_wrs_timed(
            runner.robot, runner.obj_cmodel, runner.grasp_collect,
            tau.pos, tau.rotmat, pool_sorted_li,
        )
    dp = hard_verify_full_dp(
        tau, ql, pool_sorted_li,
        tau_joint=runner.tau_joint, family_joints=runner.family_joints,
        mu_rg=FIXED_PARAMS["mu_rg"], mu_sw=FIXED_PARAMS["mu_sw"], tau_F=FIXED_PARAMS["tau_F"],
    )

    se2 = torch.as_tensor(tau.se2, device=runner.fa_rt.device, dtype=torch.float64)
    all_idx = list(range(int(se2.shape[0])))
    pos0 = torch.as_tensor(tau.pos[0], device=se2.device, dtype=torch.float64)
    rot0 = torch.as_tensor(tau.rotmat[0], device=se2.device, dtype=torch.float64)
    E = compute_family_aware_energy_matrix(
        runner.fa_rt, se2, all_idx, runner.gf_cpu, pool_sorted_li, pos0, rot0,
    )
    q_pose = compute_family_q_win(E, alpha=1.0)
    j_sdp, _ = family_softdp_fast(
        E, float(conv["tau_z"]), float(conv["lambda_m"]), float(conv["lambda_sw"]),
        T_E=float(conv["T_E"]), normalize=True,
    )
    j_pose = float(q_pose.sum().detach().cpu())
    map_diag = family_softdp_map_path(
        E, float(conv["lambda_m"]), float(conv["lambda_sw"]), T_E=float(conv["T_E"]),
    )

    success = bool(dp.get("success", dp.get("hard_success", False)))
    return {
        "trajectory_id": str(tau.trajectory_id),
        "success": success,
        "J_SDP": float(j_sdp.detach().cpu()),
        "J_pose": j_pose,
        "J_sHGDP": float(dp.get("J_sFDP", float("inf"))) if success else float("inf"),
        "N_rg_hard": int(dp.get("N_rg_hard", dp.get("n_rg", -1))),
        "N_sw_hard": float(dp.get("N_sw_hard", dp.get("n_sw", float("nan")))),
        "N_rg_soft": map_diag["n_rg_soft"],
        "N_sw_soft": map_diag["n_sw_soft"],
        "map_path_k": map_diag["path_k"],
        "map_path_b": map_diag["path_b"],
        "E": E,
        "dp": dp,
    }


def _iter_traj_variants(runner: BORunner, tid: str, *, n_perturb: int, seed: int):
    """Yield (source, Trajectory, ql_or_None) for tau0 + a few control-point
    perturbations, matching consistency.py's D_cons construction (import
    locally to avoid a hard dependency loop)."""
    from experiment.pipelines.experiments.consistency import _tau_from_ctrl

    rng = np.random.default_rng(seed)
    ctx = runner.prepare(tid)
    yield "initial", ctx.tau0, ctx.ql0
    tr_raw = ctx.tr_raw
    ctrl = np.asarray(tr_raw.get("control_points"), dtype=np.float64)
    n_wp = int((tr_raw.get("meta") or {}).get("num_waypoints") or ctx.tau0.pos.shape[0])
    degree = int((tr_raw.get("meta") or {}).get("bspline_degree") or 3)
    if ctrl.ndim == 2 and ctrl.shape[0] >= 4:
        from experiment.trajectory_cache.bspline_perturbations import sample_control_point_neighbors

        neighbor_cfg = {
            "xy_std": 0.02, "theta_std": 0.08,
            "perturb_one_or_two_ctrl_points": True, "smooth_ctrl_perturb_prob": 0.3,
        }
        neighbors = sample_control_point_neighbors(ctrl, n_perturb, n_wp, degree, neighbor_cfg, rng)
        for i, (c_pert, _se2) in enumerate(neighbors):
            tau_p = _tau_from_ctrl(f"{tid}_pert{i}", c_pert, ctx.tau0, num_waypoints=n_wp, degree=degree)
            yield "perturbation", tau_p, None


def phase_a_incremental_signal(
    runner: BORunner,
    tids: list[str],
    *,
    n_perturb: int = 5,
    seed: int = 0,
    convention: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Plan Phase A: does SoftDP explain J_sHGDP beyond J_pose? Partial corr +
    soft/hard switch-count correlation + N_rg-tertile stratified corr."""
    rows: list[dict[str, Any]] = []
    for tid in tids:
        for source, tau, ql in _iter_traj_variants(runner, tid, n_perturb=n_perturb, seed=seed):
            ctx = runner.prepare(tid)
            res = instrumented_score_and_verify(
                runner, tau, ctx.pool_sorted_li, ql=ql, convention=convention,
            )
            if not res["success"]:
                continue
            rows.append({"tid": tid, "source": source, **{k: v for k, v in res.items() if k not in ("E", "dp", "map_path_k", "map_path_b")}})

    if not rows:
        return {"n_rows": 0, "rows": []}

    j_sdp = np.array([r["J_SDP"] for r in rows])
    j_pose = np.array([r["J_pose"] for r in rows])
    j_ver = np.array([r["J_sHGDP"] for r in rows])
    n_rg_soft = np.array([r["N_rg_soft"] for r in rows], dtype=np.float64)
    n_sw_soft = np.array([r["N_sw_soft"] for r in rows], dtype=np.float64)
    n_rg_hard = np.array([r["N_rg_hard"] for r in rows], dtype=np.float64)
    n_sw_hard = np.array([r["N_sw_hard"] for r in rows], dtype=np.float64)

    partial_corr_sdp_given_pose = _partial_corr(j_sdp, j_ver, j_pose)
    rho_switch_rg, _ = _rank_corr(n_rg_soft, n_rg_hard)
    rho_switch_sw, _ = _rank_corr(n_sw_soft, n_sw_hard)

    # Stratify by hard N_rg tertiles (across all rows, since N_rg_hard varies within tid too).
    strata: dict[str, Any] = {}
    finite_rg = n_rg_hard[np.isfinite(n_rg_hard) & (n_rg_hard < 1e8)]
    if finite_rg.size >= 6:
        q1, q2 = np.quantile(finite_rg, [1 / 3, 2 / 3])
        masks = {
            "low_Nrg": n_rg_hard <= q1,
            "mid_Nrg": (n_rg_hard > q1) & (n_rg_hard <= q2),
            "high_Nrg": n_rg_hard > q2,
        }
        for name, m in masks.items():
            if int(m.sum()) < 3:
                strata[name] = {"n": int(m.sum())}
                continue
            r_sdp, _ = _rank_corr(j_sdp[m], j_ver[m])
            r_pose, _ = _rank_corr(j_pose[m], j_ver[m])
            pc = _partial_corr(j_sdp[m], j_ver[m], j_pose[m])
            strata[name] = {"n": int(m.sum()), "spearman_sdp": r_sdp, "spearman_pose": r_pose, "partial_corr_sdp_given_pose": pc}

    return {
        "n_rows": len(rows),
        "partial_corr_sdp_given_pose": partial_corr_sdp_given_pose,
        "corr_Nrg_soft_hard": rho_switch_rg,
        "corr_Nsw_soft_hard": rho_switch_sw,
        "Nrg_tertile_strata": strata,
        "rows": rows,
    }


def _hard_edge_valid(dp: dict[str, Any], t: int, m: int, f: int, m2: int, f2: int, tau_joint: float) -> bool | None:
    """None if either endpoint infeasible (not a connectivity question);
    True/False if both feasible (checks q_tensor continuity via edge_switch_cost)."""
    feasible = dp.get("feasible")
    q_tensor = dp.get("q_tensor")
    if feasible is None or q_tensor is None:
        return None
    if not bool(feasible[t, m, f]) or not bool(feasible[t + 1, m2, f2]):
        return None
    q_prev = q_tensor[t, m, f]
    q_next = q_tensor[t + 1, m2, f2]
    cost = edge_switch_cost(q_prev, int(f), q_next, int(f2), float(tau_joint))
    return cost is not None


def phase_c_false_connectivity(
    runner: BORunner,
    tids: list[str],
    *,
    n_perturb: int = 2,
    seed: int = 0,
    convention: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Plan Phase C: fraction of SoftDP MAP-path "no ik-switch" edges
    (same grasp k, same family beta) that are actually hard-invalid."""
    per_traj: list[dict[str, Any]] = []
    for tid in tids:
        for source, tau, ql in _iter_traj_variants(runner, tid, n_perturb=n_perturb, seed=seed):
            ctx = runner.prepare(tid)
            res = instrumented_score_and_verify(
                runner, tau, ctx.pool_sorted_li, ql=ql, convention=convention,
            )
            if not res["success"]:
                continue
            path_k, path_b = res["map_path_k"], res["map_path_b"]
            dp = res["dp"]
            no_switch_edges = 0
            false_edges = 0
            unknown_edges = 0
            for t in range(len(path_k) - 1):
                k0, b0 = path_k[t], path_b[t]
                k1, b1 = path_k[t + 1], path_b[t + 1]
                if k0 != k1 or b0 != b1:
                    continue  # soft says "switch"; not a no-switch claim
                no_switch_edges += 1
                valid = _hard_edge_valid(dp, t, k0, b0, k1, b1, runner.tau_joint)
                if valid is None:
                    unknown_edges += 1
                elif not valid:
                    false_edges += 1
            per_traj.append({
                "tid": tid, "source": source, "trajectory_id": res["trajectory_id"],
                "n_no_switch_edges": no_switch_edges, "n_false_edges": false_edges,
                "n_unknown_edges": unknown_edges,
                "false_connectivity_rate": (false_edges / no_switch_edges) if no_switch_edges else None,
            })
    rates = [r["false_connectivity_rate"] for r in per_traj if r["false_connectivity_rate"] is not None]
    return {
        "n_trajectories": len(per_traj),
        "false_connectivity_rate_mean": float(np.mean(rates)) if rates else None,
        "false_connectivity_rate_median": float(np.median(rates)) if rates else None,
        "per_trajectory": per_traj,
    }


def phase_b_ebm_calibration(
    runner: BORunner,
    tids: list[str],
    *,
    convention: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Plan Phase B: per-waypoint x (grasp, family) energy vs hard IK
    feasibility (AUROC + precision@lowest-10%-energy) + J_pose_feasible_only
    rank alignment vs J_sHGDP."""
    try:
        from sklearn.metrics import roc_auc_score
    except ImportError:
        roc_auc_score = None

    conv = convention or EXP1_SOFTDP_CONVENTION
    energies: list[float] = []
    labels: list[int] = []
    feasible_only_rows: list[dict[str, Any]] = []
    for tid in tids:
        ctx = runner.prepare(tid)
        res = instrumented_score_and_verify(runner, ctx.tau0, ctx.pool_sorted_li, ql=ctx.ql0, convention=conv)
        if not res["success"]:
            continue
        E = res["E"].detach().cpu().numpy()  # [L, K, B]
        dp = res["dp"]
        feasible = dp.get("feasible")
        if feasible is None:
            continue
        L, K, B = E.shape
        Tf = min(L, feasible.shape[0])
        e_masked = np.where(feasible[:Tf].astype(bool), E[:Tf], np.inf)
        q_feasible_only = -np.where(np.isfinite(e_masked), -e_masked, -np.inf).max(axis=(1, 2))
        # softmin over feasible-only modes at tau_z convention (approx via logsumexp of -E/tau)
        tz = float(conv["tau_z"])
        with np.errstate(over="ignore"):
            lse = -tz * np.log(np.clip(np.exp(-e_masked / tz).sum(axis=(1, 2)), 1e-300, None))
        j_pose_feasible_only = float(np.sum(np.where(np.isfinite(lse), lse, 0.0)))
        feasible_only_rows.append({
            "tid": tid, "J_pose_feasible_only": j_pose_feasible_only,
            "J_pose": res["J_pose"], "J_SDP": res["J_SDP"], "J_sHGDP": res["J_sHGDP"],
        })
        for t in range(Tf):
            for k in range(K):
                for b in range(B):
                    energies.append(float(E[t, k, b]))
                    labels.append(1 if bool(feasible[t, k, b]) else 0)

    e_arr = np.asarray(energies)
    y_arr = np.asarray(labels)
    auroc = None
    if roc_auc_score is not None and y_arr.size and 0 < y_arr.sum() < y_arr.size:
        auroc = float(roc_auc_score(y_arr, -e_arr))  # lower energy should predict feasible=1
    precision_low10 = None
    if e_arr.size >= 10:
        thresh = np.quantile(e_arr, 0.10)
        low_mask = e_arr <= thresh
        if low_mask.sum() > 0:
            precision_low10 = float(y_arr[low_mask].mean())

    j_pfo = np.array([r["J_pose_feasible_only"] for r in feasible_only_rows])
    j_pose = np.array([r["J_pose"] for r in feasible_only_rows])
    j_sdp = np.array([r["J_SDP"] for r in feasible_only_rows])
    j_ver = np.array([r["J_sHGDP"] for r in feasible_only_rows])
    rho_pfo, _ = _rank_corr(j_pfo, j_ver)
    rho_pose, _ = _rank_corr(j_pose, j_ver)
    rho_sdp, _ = _rank_corr(j_sdp, j_ver)

    return {
        "n_energy_samples": int(e_arr.size),
        "auroc_energy_vs_feasible": auroc,
        "precision_at_lowest_10pct_energy": precision_low10,
        "n_trajectories": len(feasible_only_rows),
        "spearman_J_pose_feasible_only": rho_pfo,
        "spearman_J_pose": rho_pose,
        "spearman_J_SDP": rho_sdp,
        "feasible_only_rows": feasible_only_rows,
    }


def phase_d_soft_mass_pollution(
    runner: BORunner,
    tids: list[str],
    *,
    convention: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Plan Phase D: J_SDP_hard_masked (SoftDP restricted to hard-feasible
    modes) vs raw J_SDP vs J_pose, rank alignment against J_sHGDP."""
    conv = convention or EXP1_SOFTDP_CONVENTION
    rows: list[dict[str, Any]] = []
    for tid in tids:
        ctx = runner.prepare(tid)
        res = instrumented_score_and_verify(runner, ctx.tau0, ctx.pool_sorted_li, ql=ctx.ql0, convention=conv)
        if not res["success"]:
            continue
        E = res["E"]
        dp = res["dp"]
        feasible = dp.get("feasible")
        if feasible is None:
            continue
        L = E.shape[0]
        Tf = min(L, feasible.shape[0])
        mask = torch.as_tensor(feasible[:Tf].astype(bool), device=E.device)
        E_masked = E[:Tf].clone()
        E_masked[~mask] = float("inf")
        j_sdp_masked, _ = family_softdp_fast(
            E_masked, float(conv["tau_z"]), float(conv["lambda_m"]), float(conv["lambda_sw"]),
            T_E=float(conv["T_E"]), normalize=True,
        )
        rows.append({
            "tid": tid, "J_SDP": res["J_SDP"], "J_pose": res["J_pose"],
            "J_SDP_hard_masked": float(j_sdp_masked.detach().cpu()), "J_sHGDP": res["J_sHGDP"],
        })
    j_sdp = np.array([r["J_SDP"] for r in rows])
    j_pose = np.array([r["J_pose"] for r in rows])
    j_masked = np.array([r["J_SDP_hard_masked"] for r in rows])
    j_ver = np.array([r["J_sHGDP"] for r in rows])
    rho_sdp, _ = _rank_corr(j_sdp, j_ver)
    rho_pose, _ = _rank_corr(j_pose, j_ver)
    rho_masked, _ = _rank_corr(j_masked[np.isfinite(j_masked)], j_ver[np.isfinite(j_masked)])
    return {
        "n_trajectories": len(rows),
        "spearman_J_SDP": rho_sdp, "spearman_J_pose": rho_pose, "spearman_J_SDP_hard_masked": rho_masked,
        "rows": rows,
    }


def phase_f_weight_grid(
    runner: BORunner,
    tids: list[str],
    *,
    lambda_grid: list[float] | None = None,
    tau_z_grid: list[float] | None = None,
    n_perturb: int = 5,
    seed: int = 0,
) -> dict[str, Any]:
    """Plan Phase F: small weight grid around EXP1_SOFTDP_CONVENTION."""
    lambda_grid = lambda_grid if lambda_grid is not None else [0.0, 0.5, 1.0, 2.0]
    tau_z_grid = tau_z_grid if tau_z_grid is not None else [0.25, 0.5, 1.0]
    cells: list[dict[str, Any]] = []
    for lam in lambda_grid:
        for tz in tau_z_grid:
            conv = {"tau_z": tz, "T_E": 1.0, "lambda_m": lam, "lambda_sw": lam * 0.5}
            a = phase_a_incremental_signal(runner, tids, n_perturb=n_perturb, seed=seed, convention=conv)
            rows = a.get("rows") or []
            j_sdp = np.array([r["J_SDP"] for r in rows])
            j_pose = np.array([r["J_pose"] for r in rows])
            j_ver = np.array([r["J_sHGDP"] for r in rows])
            rho_sdp, _ = _rank_corr(j_sdp, j_ver)
            rho_pose, _ = _rank_corr(j_pose, j_ver)
            within = _within_tid_mean(
                [{"tid": r["tid"], "J_SDP": r["J_SDP"], "J_pose": r["J_pose"], "J_sHGDP": r["J_sHGDP"]} for r in rows]
            )
            cells.append({
                "lambda_m": lam, "lambda_sw": lam * 0.5, "tau_z": tz,
                "spearman_sdp": rho_sdp, "spearman_pose": rho_pose,
                "partial_corr_sdp_given_pose": a.get("partial_corr_sdp_given_pose"),
                "spearman_within_tid_mean_sdp": within.get("spearman_within_tid_mean_sdp"),
                "spearman_within_tid_mean_pose": within.get("spearman_within_tid_mean_pose"),
            })
    best_cell = max(
        (c for c in cells if c["spearman_within_tid_mean_sdp"] is not None),
        key=lambda c: c["spearman_within_tid_mean_sdp"],
        default=None,
    )
    beats_pose = (
        best_cell is not None
        and best_cell.get("spearman_within_tid_mean_pose") is not None
        and best_cell["spearman_within_tid_mean_sdp"] > best_cell["spearman_within_tid_mean_pose"]
    )
    return {"cells": cells, "best_cell": best_cell, "any_cell_beats_pose_within_tid": bool(beats_pose)}
