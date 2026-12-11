"""Exp1: which differentiable ranking scores best match hard-verified J_sHGDP.

Compares J_pose / J_SDP / J_bal and scale-matched compositions against J_sHGDP
on hard-feasible trajectories. SoftDP switch weights and temperature are fixed
to the verifier convention (mu_rg / mu_sw / tau_F). Combination scores do **not**
use BO lambdas (lambda_pose / lambda_bal / ...); terms are length-normalized,
then z-score scale-matched within the comparison set so J_bal is not drowned.
Deviation / geometry remain proposal-shaping (Exp2/Exp3).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiment.lib.core.schemas import Trajectory
from experiment.pipelines.core.family_softdp import (
    compute_balance_term,
    compute_family_aware_energy_matrix,
    compute_family_q_win,
    family_softdp_fast,
)
from experiment.pipelines.core.full_dp import hard_verify_full_dp
from experiment.pipelines.core.shared import (
    numpy_traj_row_from_se2,
    recompute_qlists_wrs_timed,
    traj_from_arrays,
)
from experiment.pipelines.experiments.bo_common import (
    BORunner,
    DEFAULT_WEIGHTS,
    EXP1_SOFTDP_CONVENTION,
    FIXED_PARAMS,
)
from experiment.pipelines.experiments.repair_common import _run_one_method
from experiment.trajectory_cache.bspline_paths import generate_bspline_trajectory
from experiment.trajectory_cache.bspline_perturbations import sample_control_point_neighbors

# Ranking method keys used in summary / LaTeX export.
RANKING_KEYS: tuple[str, ...] = (
    "random",
    "ebm_only",
    "ebm_softdp",
    "ebm_bal",
    "sdp_plus_pose",
    "sdp_plus_pose_plus_bal",
)


def _rank_corr(x: np.ndarray, y: np.ndarray) -> tuple[float | None, float | None]:
    try:
        from scipy.stats import kendalltau, spearmanr
    except ImportError:
        return None, None
    if x.size < 2:
        return None, None
    rho = float(spearmanr(x, y).statistic)
    tau = float(kendalltau(x, y).statistic)
    return rho, tau


def _enrich_at_k(scores: np.ndarray, j_shgdp: np.ndarray, k: int) -> float:
    k = min(int(k), int(scores.size))
    if k <= 0:
        return float("nan")
    idx = np.argsort(scores)[:k]
    return float(np.mean(j_shgdp[idx]))


def _zscore(x: np.ndarray) -> np.ndarray:
    """Zero-mean / unit-std; constant arrays map to zeros (no ranking signal)."""
    x = np.asarray(x, dtype=np.float64)
    s = float(np.std(x))
    if not math.isfinite(s) or s < 1e-12:
        return np.zeros_like(x, dtype=np.float64)
    return (x - float(np.mean(x))) / s


def _scale_matched_sum(*parts: np.ndarray) -> np.ndarray:
    """Sum of per-array z-scores: no BO lambdas; equalizes term scales."""
    if not parts:
        raise ValueError("need at least one array")
    out = _zscore(parts[0])
    for p in parts[1:]:
        out = out + _zscore(p)
    return out


def _within_tid_diagnostics(entries: list[dict[str, Any]]) -> dict[str, float | None]:
    """Per-tid J_sHGDP variation and local Spearman for each ranking score."""
    from collections import defaultdict

    by_tid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in entries:
        by_tid[str(e["tid"])].append(e)

    stds: list[float] = []
    buckets: dict[str, list[float]] = {
        "sdp": [], "pose": [], "bal": [], "sdp_pose": [], "sdp_pose_bal": [],
    }
    for es in by_tid.values():
        ys = np.array([e["J_sHGDP"] for e in es], dtype=np.float64)
        if ys.size >= 2:
            stds.append(float(ys.std()))
        if ys.size >= 3:
            sdp = np.array([e["J_SDP"] for e in es], dtype=np.float64)
            pose = np.array([e["J_pose"] for e in es], dtype=np.float64)
            bal = np.array([e["J_bal"] for e in es], dtype=np.float64)
            for xs, key in (
                (sdp, "sdp"),
                (pose, "pose"),
                (bal, "bal"),
                (sdp + pose, "sdp_pose"),
                (_scale_matched_sum(sdp, pose, bal), "sdp_pose_bal"),
            ):
                rho, _ = _rank_corr(xs, ys)
                if rho is not None:
                    buckets[key].append(float(rho))

    def _mean(xs: list[float]) -> float | None:
        return float(np.mean(xs)) if xs else None

    return {
        "within_tid_j_shgdp_mean_std": float(np.mean(stds)) if stds else None,
        "spearman_within_tid_mean": _mean(buckets["sdp"]),
        "spearman_within_tid_pose_mean": _mean(buckets["pose"]),
        "spearman_within_tid_bal_mean": _mean(buckets["bal"]),
        "spearman_within_tid_sdp_plus_pose_mean": _mean(buckets["sdp_pose"]),
        "spearman_within_tid_sdp_plus_pose_plus_bal_mean": _mean(buckets["sdp_pose_bal"]),
    }


def _pool_score_map(
    pool: list[dict[str, Any]],
    rng: np.random.Generator,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Build per-method ranking scores and verifier vector for one proposal pool."""
    n = len(pool)
    rnd = rng.random(n)

    if pool and all(("J_SDP" in r and "J_pose" in r and "J_bal" in r) for r in pool):
        sdp = np.array([float(r["J_SDP"]) for r in pool], dtype=np.float64)
        pose = np.array([float(r["J_pose"]) for r in pool], dtype=np.float64)
        bal = np.array([float(r["J_bal"]) for r in pool], dtype=np.float64)
        if all("J_sHGDP" in r for r in pool):
            j_ver = np.array([float(r["J_sHGDP"]) for r in pool], dtype=np.float64)
        else:
            j_ver_raw = np.array([float(r.get("J_sFDP", float("inf"))) for r in pool], dtype=np.float64)
            Ls = np.array([float(max(int(r.get("n_waypoints") or 0), 1)) for r in pool], dtype=np.float64)
            j_ver = j_ver_raw / Ls
        score_map = {
            "ebm_softdp": sdp,
            "ebm_only": pose,
            "ebm_bal": bal,
            # SDP and pose are already similar magnitude after /L; keep unweighted.
            "sdp_plus_pose": sdp + pose,
            # Bal is ~1e-3 vs ~O(1); z-score match within this pool (no lambda_bal).
            "sdp_plus_pose_plus_bal": _scale_matched_sum(sdp, pose, bal),
            "random": rnd,
        }
        return score_map, j_ver

    # Legacy fallback: BO SoftDP/pose diags; bal from objective_terms if present.
    sdp = np.array([
        (r.get("objective_terms") or {}).get("family_softdp_loss_final", r.get("learned_score", 0.0))
        for r in pool
    ], dtype=np.float64)
    pose_raw = np.array([
        (r.get("objective_terms") or {}).get("j_pose_R_final", 0.0) for r in pool
    ], dtype=np.float64)
    bal_raw = np.array([
        (r.get("objective_terms") or {}).get("j_bal_final", 0.0) for r in pool
    ], dtype=np.float64)
    j_ver_raw = np.array([float(r.get("J_sFDP", float("inf"))) for r in pool], dtype=np.float64)
    Ls = np.array([
        float(max(int(r.get("n_waypoints") or 0), 1)) for r in pool
    ], dtype=np.float64)
    pose_already_norm = any(
        bool((r.get("objective_terms") or {}).get("terms_length_normalized")) for r in pool
    )
    pose = pose_raw if pose_already_norm else (pose_raw / Ls)
    bal = bal_raw if pose_already_norm else (bal_raw / Ls)
    j_ver = j_ver_raw / Ls
    score_map = {
        "ebm_softdp": sdp,
        "ebm_only": pose,
        "ebm_bal": bal,
        "sdp_plus_pose": sdp + pose,
        "sdp_plus_pose_plus_bal": _scale_matched_sum(sdp, pose, bal),
        "random": rnd,
    }
    return score_map, j_ver


def _annotate_pool_exp1_scores(
    runner: BORunner,
    pool: list[dict[str, Any]],
    *,
    pool_sorted_li: list[int],
    ref: Trajectory,
) -> list[dict[str, Any]]:
    """Re-score each proposal under EXP1_SOFTDP_CONVENTION (same as D_cons).

    Langevin still uses BO operating-point weights to *generate* proposals;
    Enrich@K / HCP@K ranking must use verifier-aligned SoftDP weights so that
    rho and Enrich compare the same surrogate. J_bal is length-normalized only
    (no lambda_bal).
    """
    out: list[dict[str, Any]] = []
    for r in pool:
        rec = dict(r)
        se2 = r.get("se2")
        if se2 is None:
            out.append(rec)
            continue
        se2_arr = np.asarray(se2, dtype=np.float64)
        pos, rot = numpy_traj_row_from_se2(str(ref.trajectory_id), se2_arr, ref)
        tau = traj_from_arrays(str(ref.trajectory_id), pos, rot, ref.meta)
        j_sdp, j_pose, j_bal = score_trajectory_surrogate(
            runner, tau, pool_sorted_li=pool_sorted_li,
        )
        L = float(max(int(tau.pos.shape[0]), 1))
        j_raw = float(r.get("J_sFDP", float("inf")))
        rec["J_SDP"] = j_sdp
        rec["J_pose"] = j_pose
        rec["J_bal"] = j_bal
        rec["J_sHGDP"] = (j_raw / L) if math.isfinite(j_raw) else j_raw
        rec["J_sHGDP_raw"] = j_raw
        rec["exp1_rescored"] = True
        rec.pop("se2", None)
        out.append(rec)
    return out


def _hcp_at_k_from_records(records: list[dict[str, Any]], scores: np.ndarray, k: int) -> float:
    k = min(int(k), int(scores.size))
    if k <= 0:
        return float("nan")
    order = np.argsort(scores)
    passed = sum(1 for i in order[:k] if records[i].get("hard_check_passed"))
    return float(passed) / float(k)


def score_trajectory_surrogate(
    runner: BORunner,
    tau: Trajectory,
    *,
    pool_sorted_li: list[int],
) -> tuple[float, float, float]:
    """Return (J_SDP, J_pose, J_bal) under the fixed Exp1 SoftDP convention.

    All three are **per-waypoint** (divided by trajectory length L), matching
    ``family_softdp_fast(..., normalize=True)`` and opt-term ``/L_norm``.
    No BO lambdas are applied.
    """
    conv = EXP1_SOFTDP_CONVENTION
    se2 = torch.as_tensor(tau.se2, device=runner.fa_rt.device, dtype=torch.float64)
    n_pos = int(se2.shape[0])
    L = float(max(n_pos, 1))
    all_idx = list(range(n_pos))
    pos0 = torch.as_tensor(tau.pos[0], device=se2.device, dtype=torch.float64)
    rot0 = torch.as_tensor(tau.rotmat[0], device=se2.device, dtype=torch.float64)
    E = compute_family_aware_energy_matrix(
        runner.fa_rt, se2, all_idx, runner.gf_cpu, pool_sorted_li, pos0, rot0,
    )
    q_pose = compute_family_q_win(E, alpha=1.0)
    j_sdp, _ = family_softdp_fast(
        E,
        float(conv["tau_z"]),
        float(conv["lambda_m"]),
        float(conv["lambda_sw"]),
        T_E=float(conv["T_E"]),
        normalize=True,
    )
    j_pose = float(q_pose.sum().detach().cpu()) / L
    j_bal = float(compute_balance_term(q_pose).detach().cpu()) / L
    return float(j_sdp.detach().cpu()), j_pose, j_bal


def verify_trajectory(
    runner: BORunner,
    tau: Trajectory,
    pool_sorted_li: list[int],
    *,
    ql: dict[int, Any] | None = None,
) -> dict[str, Any]:
    """Hard-verify tau; recompute full WRS Q-lists unless ``ql`` is provided."""
    if ql is None:
        ql, _ = recompute_qlists_wrs_timed(
            runner.robot, runner.obj_cmodel, runner.grasp_collect,
            tau.pos, tau.rotmat, pool_sorted_li,
        )
    return hard_verify_full_dp(
        tau, ql, pool_sorted_li,
        tau_joint=runner.tau_joint, family_joints=runner.family_joints,
        mu_rg=FIXED_PARAMS["mu_rg"], mu_sw=FIXED_PARAMS["mu_sw"], tau_F=FIXED_PARAMS["tau_F"],
    )


def _tau_from_ctrl(
    tid: str,
    ctrl: np.ndarray,
    ref: Trajectory,
    *,
    num_waypoints: int,
    degree: int = 3,
) -> Trajectory:
    se2 = generate_bspline_trajectory(ctrl, num_waypoints, degree=degree)
    pos, rot = numpy_traj_row_from_se2(tid, se2, ref)
    return traj_from_arrays(tid, pos, rot, ref.meta)


def build_d_cons_for_tid(
    runner: BORunner,
    tid: str,
    *,
    n_perturb: int = 5,
    seed: int = 0,
    top_k: int = 10,
    rng: np.random.Generator | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None]:
    """Build D_cons entries for one feasible trajectory. Returns (entries, proposal_pool)."""
    if rng is None:
        rng = np.random.default_rng(seed)
    entries: list[dict[str, Any]] = []
    proposal_weights = DEFAULT_WEIGHTS
    ctx = runner.prepare(tid)
    tau0 = ctx.tau0
    tr_raw = ctx.tr_raw
    pool = ctx.pool_sorted_li
    ql0 = ctx.ql0

    def add_entry(tau: Trajectory, source: str, *, dp: dict[str, Any] | None = None) -> None:
        if dp is None:
            dp = verify_trajectory(runner, tau, pool)
        if not bool(dp.get("success", dp.get("hard_success", False))):
            return
        j_sdp, j_pose, j_bal = score_trajectory_surrogate(runner, tau, pool_sorted_li=pool)
        L = float(max(int(tau.pos.shape[0]), 1))
        j_shgdp_raw = float(dp.get("J_sFDP", float("inf")))
        j_shgdp = (j_shgdp_raw / L) if math.isfinite(j_shgdp_raw) else j_shgdp_raw
        entries.append({
            "tid": tid,
            "source": source,
            "trajectory_id": str(tau.trajectory_id),
            "n_waypoints": int(tau.pos.shape[0]),
            "J_SDP": j_sdp,
            "J_pose": j_pose,
            "J_bal": j_bal,
            "J_sHGDP": j_shgdp,
            "J_sHGDP_raw": j_shgdp_raw,
        })

    add_entry(tau0, "initial", dp=ctx.dp_ini_full)

    ctrl = np.asarray(tr_raw.get("control_points"), dtype=np.float64)
    n_wp = int((tr_raw.get("meta") or {}).get("num_waypoints") or tau0.pos.shape[0])
    degree = int((tr_raw.get("meta") or {}).get("bspline_degree") or 3)
    if ctrl.ndim == 2 and ctrl.shape[0] >= 4:
        neighbor_cfg = {
            "xy_std": 0.02,
            "theta_std": 0.08,
            "perturb_one_or_two_ctrl_points": True,
            "smooth_ctrl_perturb_prob": 0.3,
        }
        neighbors = sample_control_point_neighbors(
            ctrl, n_perturb, n_wp, degree, neighbor_cfg, rng,
        )
        for i, (c_pert, _se2) in enumerate(neighbors):
            tau_p = _tau_from_ctrl(f"{tid}_pert{i}", c_pert, tau0, num_waypoints=n_wp, degree=degree)
            add_entry(tau_p, "perturbation")

    ctx_exp = runner.make_ctx(proposal_weights)
    ctx_exp.pool_sp = set(pool)
    ctx_exp.pool_sorted_li = pool
    # Enrich@K / HCP@K need |A| > K. Exp1 hard-verifies full S proposals.
    n_props = int(getattr(ctx_exp, "num_proposals", 0) or FIXED_PARAMS["num_proposals"])
    ctx_exp.top_k_proposals = n_props
    mo = _run_one_method(
        "proposed", ctx_exp,
        tau0=tau0, ql0=ql0, tw0=0.0, dp_ini_full=ctx.dp_ini_full,
    )
    topk = list(mo.get("topk_records") or [])
    if topk:
        topk = _annotate_pool_exp1_scores(
            runner, topk, pool_sorted_li=pool, ref=tau0,
        )
    passed = [r for r in topk if r.get("hard_check_passed")]
    if passed:
        tau_out = mo.get("tau_run") or tau0
        add_entry(tau_out, "proposal_best", dp=mo.get("dp_out"))
    pool_out = topk if topk else None
    return entries, pool_out


def build_d_cons(
    runner: BORunner,
    feasible_tids: list[str],
    *,
    n_perturb: int = 5,
    seed: int = 0,
    top_k: int = 10,
) -> list[dict[str, Any]]:
    """Construct hard-feasible D_cons: τ0 + perturbations + passed proposals."""
    rng = np.random.default_rng(seed)
    entries: list[dict[str, Any]] = []
    for tid in feasible_tids:
        tid_entries, topk = build_d_cons_for_tid(
            runner, tid, n_perturb=n_perturb, seed=seed, top_k=top_k, rng=rng,
        )
        entries.extend(tid_entries)
        if topk:
            entries.append({"_proposal_pool_marker": True, "_proposal_pool": topk})
    return entries


def _load_progress(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"done_tids": [], "entries": [], "proposal_pools": []}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _save_progress(path: Path, progress: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(progress, f, indent=2, default=str)


def _extract_proposal_pools(entries: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    pools: list[list[dict[str, Any]]] = []
    kept: list[dict[str, Any]] = []
    for e in entries:
        if e.get("_proposal_pool_marker"):
            pools.append(list(e.get("_proposal_pool") or []))
        else:
            kept.append(e)
    entries[:] = kept
    return pools


def compute_consistency_metrics(
    entries: list[dict[str, Any]],
    *,
    k: int = 10,
    seed: int = 0,
    proposal_pools: list[list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    if not entries:
        return {"ranking_methods": {}, "n_entries": 0}

    # Skip legacy entries without J_bal (pre-bal protocol).
    entries = [e for e in entries if "J_bal" in e and "J_SDP" in e and "J_pose" in e]
    if not entries:
        return {"ranking_methods": {}, "n_entries": 0, "note": "no entries with J_bal"}

    j_sdp = np.array([e["J_SDP"] for e in entries], dtype=np.float64)
    j_pose = np.array([e["J_pose"] for e in entries], dtype=np.float64)
    j_bal = np.array([e["J_bal"] for e in entries], dtype=np.float64)
    j_ver = np.array([e["J_sHGDP"] for e in entries], dtype=np.float64)
    # SDP+pose: similar O(1) scales after /L → unweighted sum.
    j_sdp_pose = j_sdp + j_pose
    # +bal: z-score scale-match on D_cons (no lambda_bal / lambda_pose).
    j_triple = _scale_matched_sum(j_sdp, j_pose, j_bal)
    rng = np.random.default_rng(seed)

    rho_sdp, tau_sdp = _rank_corr(j_sdp, j_ver)
    rho_pose, tau_pose = _rank_corr(j_pose, j_ver)
    rho_bal, tau_bal = _rank_corr(j_bal, j_ver)
    rho_sum, tau_sum = _rank_corr(j_sdp_pose, j_ver)
    rho_trip, tau_trip = _rank_corr(j_triple, j_ver)
    diag = _within_tid_diagnostics(entries)

    scale_stats = {
        "J_SDP": {"mean": float(np.mean(j_sdp)), "std": float(np.std(j_sdp))},
        "J_pose": {"mean": float(np.mean(j_pose)), "std": float(np.std(j_pose))},
        "J_bal": {"mean": float(np.mean(j_bal)), "std": float(np.std(j_bal))},
        "combination_rule": {
            "sdp_plus_pose": "unweighted sum after length-normalization (similar scales)",
            "sdp_plus_pose_plus_bal": (
                "z-score each term within the comparison set, then sum "
                "(no BO lambda_pose / lambda_bal)"
            ),
        },
    }

    hcp: dict[str, float | None] = {key: None for key in RANKING_KEYS}
    enrich: dict[str, float | None] = {key: None for key in RANKING_KEYS}
    n_pools_used = 0
    n_pools_skipped_degenerate = 0
    n_pools_legacy_scores = 0
    if proposal_pools:
        hcp_vals: dict[str, list[float]] = {k_: [] for k_ in hcp}
        enrich_vals: dict[str, list[float]] = {k_: [] for k_ in enrich}
        for pool in proposal_pools:
            if not pool:
                continue
            if len(pool) <= int(k):
                n_pools_skipped_degenerate += 1
                continue
            if not all(
                bool(r.get("exp1_rescored"))
                or ("J_SDP" in r and "J_pose" in r and "J_bal" in r)
                for r in pool
            ):
                n_pools_legacy_scores += 1
            score_map, j_pool_ver = _pool_score_map(pool, rng)
            for key, scores in score_map.items():
                hcp_vals[key].append(_hcp_at_k_from_records(pool, scores, k))
                enrich_vals[key].append(_enrich_at_k(scores, j_pool_ver, k))
            n_pools_used += 1
        for key in hcp:
            if hcp_vals[key]:
                hcp[key] = float(np.mean(hcp_vals[key]))
            if enrich_vals[key]:
                enrich[key] = float(np.mean(enrich_vals[key]))
        if n_pools_skipped_degenerate:
            print(
                f"[consistency] WARNING: skipped {n_pools_skipped_degenerate} proposal "
                f"pools with len(pool)<={k} (Enrich@K/HCP@K would be degenerate); "
                f"used {n_pools_used} pools",
                flush=True,
            )
        if n_pools_legacy_scores:
            print(
                f"[consistency] WARNING: {n_pools_legacy_scores}/{n_pools_used} pools "
                f"lack Exp1-rescored J_SDP/J_pose/J_bal; re-run Exp1 for a clean table",
                flush=True,
            )

    return {
        "n_entries": len(entries),
        "k": int(k),
        "n_proposal_pools_used": n_pools_used,
        "n_proposal_pools_skipped_degenerate": n_pools_skipped_degenerate,
        "n_proposal_pools_legacy_scores": n_pools_legacy_scores,
        "softdp_convention": dict(EXP1_SOFTDP_CONVENTION),
        "verifier_params": {
            "mu_rg": float(FIXED_PARAMS["mu_rg"]),
            "mu_sw": float(FIXED_PARAMS["mu_sw"]),
            "tau_F": float(FIXED_PARAMS["tau_F"]),
        },
        "scale_stats": scale_stats,
        "claim": (
            "Compare length-normalized J_pose / J_SDP / J_bal and compositions "
            "against J_sHGDP under verifier-aligned SoftDP weights. "
            "Combinations use no BO lambdas: SDP+pose unweighted; "
            "SDP+pose+bal is z-score scale-matched. "
            "Dev/geo remain proposal-shaping (Exp2/Exp3)."
        ),
        **diag,
        "ranking_methods": {
            "random": {
                "spearman_rho": None,
                "kendall_tau": None,
                "enrich_at_k": enrich["random"],
                "hcp_at_k": hcp["random"],
            },
            "ebm_only": {
                "spearman_rho": rho_pose,
                "kendall_tau": tau_pose,
                "enrich_at_k": enrich["ebm_only"],
                "hcp_at_k": hcp["ebm_only"],
                "note": "J_pose only (local pose-domain sum; no switch penalties)",
            },
            "ebm_softdp": {
                "spearman_rho": rho_sdp,
                "kendall_tau": tau_sdp,
                "enrich_at_k": enrich["ebm_softdp"],
                "hcp_at_k": hcp["ebm_softdp"],
                "note": "J_SDP only (SoftDP path-mass with mu-aligned switch weights)",
            },
            "ebm_bal": {
                "spearman_rho": rho_bal,
                "kendall_tau": tau_bal,
                "enrich_at_k": enrich["ebm_bal"],
                "hcp_at_k": hcp["ebm_bal"],
                "note": "J_bal only (length-normalized mean squared ΔQ_pose; no lambda_bal)",
            },
            "sdp_plus_pose": {
                "spearman_rho": rho_sum,
                "kendall_tau": tau_sum,
                "enrich_at_k": enrich["sdp_plus_pose"],
                "hcp_at_k": hcp["sdp_plus_pose"],
                "note": "J_SDP + J_pose (length-normalized, unweighted; similar scales)",
            },
            "sdp_plus_pose_plus_bal": {
                "spearman_rho": rho_trip,
                "kendall_tau": tau_trip,
                "enrich_at_k": enrich["sdp_plus_pose_plus_bal"],
                "hcp_at_k": hcp["sdp_plus_pose_plus_bal"],
                "note": (
                    "zscore(J_SDP)+zscore(J_pose)+zscore(J_bal) within comparison set; "
                    "no BO lambda_pose/lambda_bal — primary proposed ranking candidate"
                ),
            },
        },
        "entries": entries,
    }


def write_scatter_plot(entries: list[dict[str, Any]], out_path: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("[consistency] matplotlib not available; skip scatter plot")
        return
    sdp = np.array([float(e["J_SDP"]) for e in entries], dtype=np.float64)
    pose = np.array([float(e["J_pose"]) for e in entries], dtype=np.float64)
    bal = np.array([float(e["J_bal"]) for e in entries], dtype=np.float64)
    xs = _scale_matched_sum(sdp, pose, bal)
    ys = [e["J_sHGDP"] for e in entries]
    plt.figure(figsize=(5, 4))
    plt.scatter(xs, ys, s=12, alpha=0.6)
    plt.xlabel(r"z($J_{\rm SDP}$)+z($J_{\rm pose}$)+z($J_{\rm bal}$)")
    plt.ylabel(r"$J_{\rm sHGDP}$")
    plt.title("Scale-matched connectivity surrogate vs verifier (D_cons)")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()


def run_consistency_experiment(
    runner: BORunner,
    feasible_tids: list[str],
    out_dir: Path,
    *,
    n_perturb: int = 5,
    k: int = 10,
    seed: int = 0,
    resume: bool = True,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    progress_path = out_dir / "consistency_progress.json"
    summary_path = out_dir / "consistency_summary.json"

    if summary_path.exists() and not resume:
        with open(summary_path, encoding="utf-8") as f:
            return json.load(f)

    t0 = time.perf_counter()
    progress = _load_progress(progress_path) if resume else {"done_tids": [], "entries": [], "proposal_pools": []}
    done = set(progress.get("done_tids") or [])
    entries: list[dict[str, Any]] = list(progress.get("entries") or [])
    pools: list[list[dict[str, Any]]] = list(progress.get("proposal_pools") or [])
    rng = np.random.default_rng(seed)

    pending = [t for t in feasible_tids if t not in done]
    n_start = len(done)
    print(f"[consistency] resume={resume} done={n_start} pending={len(pending)} total={len(feasible_tids)}")
    for i, tid in enumerate(pending):
        print(f"[consistency] tid {n_start+i+1}/{len(feasible_tids)}: {tid}", flush=True)
        tid_entries, topk = build_d_cons_for_tid(
            runner, tid, n_perturb=n_perturb, seed=seed, top_k=k, rng=rng,
        )
        entries.extend(tid_entries)
        if topk:
            pools.append(topk)
        done.add(tid)
        progress = {"done_tids": sorted(done), "entries": entries, "proposal_pools": pools}
        _save_progress(progress_path, progress)

    result = compute_consistency_metrics(entries, k=k, seed=seed, proposal_pools=pools)
    result["elapsed_sec"] = time.perf_counter() - t0
    result["feasible_tids"] = list(feasible_tids)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, default=str)
    write_scatter_plot(
        [e for e in entries if "J_bal" in e],
        out_dir / "surrogate_verifier_scatter.png",
    )
    from experiment.pipelines.experiments.paper_export import write_table_surrogate_verifier
    write_table_surrogate_verifier(out_dir, result)
    return result
