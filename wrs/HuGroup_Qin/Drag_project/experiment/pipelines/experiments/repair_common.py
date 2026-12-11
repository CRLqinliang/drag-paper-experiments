"""Shared repair / optimization pipeline for the core experiment.

The main contract is: the pose-domain family-aware EBM proposes waypoint
changes (either directly, or composed via Soft-DP over the latent
grasp/IK-family mode sequence), while Full-DP is the only source of
feasibility, the soft-Full-DP path-mass score ``J_sFDP``, and acceptance.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence, Set

import numpy as np
import torch
from tqdm import tqdm

from experiment.hard_check.wrs_exp1 import init_wrs
from experiment.lib.core.schemas import ExperimentConfig, Trajectory
from experiment.lib.io.exp1_precomputed import load_v2_cache, load_any_cache, record_to_trajectory
from experiment.lib.io.load_grasps import load_grasp_pose_table
from experiment.lib.io.pipeline_output import persist_run_bundle
from experiment.lib.io.result_paths import make_result_layout, run_tag
from experiment.pipelines.core.full_dp import hard_verify_full_dp
from experiment.pipelines.core.shared import (
    gdata_from_grasps,
    numpy_traj_row_from_se2,
    recompute_qlists_wrs_timed,
    soft_cost_numpy_full,
    traj_from_arrays,
    trajectory_row_to_trajectory,
)

from experiment.pipelines.experiments.method_registry import (
    CORE_REPAIR_METHODS,
    METHOD_REGISTRY,
)
from experiment.pipelines.experiments.trajectory_metrics import (
    delta_len_fraction,
    roughness_xy,
)


@dataclass
class Exp2SoftDPContext:
    """Runtime bundle shared by all proposal-objective methods."""
    robot: Any
    obj_cmodel: Any
    grasp_collect: Any
    gf_cpu: torch.Tensor
    verify_h: int
    phase_set: str
    tau_joint: float
    family_joints: tuple[int, ...]
    pool_sp: Set[int]
    pool_sorted_li: list[int]
    lam_e: float
    lam_s: float
    lambda_m: float   # latent grasp-switch (regrasp) penalty for family-aware SoftDP
    T_E: float        # energy scale
    lambda_dev: float # waypoint deviation weight
    lr: float
    opt_steps: int
    buffer_radius: int
    threshold_h: float
    tau_z: float
    mu_rg: float       # Full-DP soft path-mass: regrasp weight
    mu_sw: float       # Full-DP soft path-mass: IK-family-switch weight
    tau_F: float       # Full-DP soft path-mass temperature
    family_aware_runtime: Any = None   # FamilyAwareRuntime, loaded if checkpoint provided
    lambda_sw: float = 0.0             # IK-family switch penalty for family-aware SoftDP
    # Langevin sample budget S and learned Top-K filter size K (paper Algorithm 1).
    num_proposals: int = 4
    top_k_proposals: int = 1
    langevin_noise_std: float = 0.0
    init_perturb_std: float = 0.0   # per-chain initial waypoint perturbation (normalized units)
    proposal_seed: int = 0
    # GPU micro-batch for batched Langevin (0 = all num_proposals at once).
    proposal_batch_size: int = 0
    # Proposal-objective terms J_pose^R, J_bal^all, J_smooth/step/curv^{R+}, J_bd
    # (see family_softdp.run_inner_family_softdp_optimization).
    lambda_pose: float = 0.0
    lambda_bal: float = 0.0
    lambda_step: float = 0.0
    lambda_curv: float = 0.0
    lambda_bd: float = 0.0
    delta_max: float = 0.05
    sigma_step: float = 0.01
    boundary_margin: float = 0.05
    use_normalized_opt: bool = False
    opt_scale_xy: float = 0.05
    opt_scale_theta: float = 0.3
    n_ctrl: int = 12       # total B-spline control points for global ``proposed``
    n_ctrl_free: int = 4   # #free control points for ``proposed_local``
    # j_shgdp_v1 protocol_v2 calibration (see family_aware_ebm/calibrate.py);
    # required by "proposed_v2" and unused by every legacy method.
    h_e_calibrated: float | None = None
    t_e_calibrated: float | None = None


def _mesh_and_env(cfg: ExperimentConfig, meta: dict[str, Any]) -> tuple[str, Any]:
    """Resolve object mesh and WRS environment from config, then cache metadata."""
    ex = dict(cfg.extra) if cfg.extra else {}
    mesh = str(ex.get("object_mesh_path") or meta.get("object_mesh_path") or "").strip()
    if not mesh:
        raise SystemExit("exp2：须 object_mesh_path（cfg.extra 或 cache.meta）")
    env = meta.get("env") if isinstance(meta.get("env"), dict) else ex.get("env")
    return mesh, env


def _resolve_pool(num_grasps: int, tr: dict, candidate_grasps: Iterable[int] | None) -> set[int]:
    """Select valid grasp IDs for this trajectory.

    If the record was produced by the grasp-mask cache (meta contains
    ``active_grasp_ids``), use those IDs so that EBM--SoftDP and Full-DP
    operate over the same restricted grasp set.
    """
    mtab = int(num_grasps)
    active = (tr.get("meta") or {}).get("active_grasp_ids")
    if active is not None:
        pool = {int(g) for g in active if 0 <= int(g) < mtab}
    else:
        gbm = tr.get("grasps") or {}
        pool = {int(k) for k in gbm if 0 <= int(k) < mtab}
    if candidate_grasps is not None:
        pool &= {int(x) for x in candidate_grasps}
    return pool


def _gather_qlists_cache_then_wrs(
    tr_row: dict[str, Any],
    tau: Trajectory,
    pool: Set[int],
    robot: Any,
    obj_cmodel: Any,
    grasp_collect: Any,
) -> tuple[dict[int, Any], float]:
    """Reuse cached IK lists when possible; call WRS only for missing grasps."""
    n_pos = int(tau.pos.shape[0])
    out: dict[int, Any] = {}
    redo: list[int] = []
    for gid in sorted(pool):
        gd = gdata_from_grasps(tr_row.get("grasps") or {}, gid)
        if gd is None or "Q" not in gd:
            redo.append(gid)
            continue
        qi = gd["Q"]
        if len(qi) != n_pos:
            redo.append(gid)
            continue
        out[gid] = qi
    t_wrs = 0.0
    if redo:
        ql, dt = recompute_qlists_wrs_timed(robot, obj_cmodel, grasp_collect, tau.pos, tau.rotmat, sorted(redo))
        t_wrs += dt
        out.update(ql)
    return out, t_wrs


def _recompute_qlists_subset(
    robot: Any,
    obj_cmodel: Any,
    grasp_collect: Any,
    tau_p: Trajectory,
    ql0: dict[int, Any],
    update_idx: np.ndarray,
    pool_sorted_li: Sequence[int],
) -> tuple[dict[int, Any], float]:
    """IK for a Langevin proposal, reusing ``ql0`` outside the repair region.

    Only waypoints in ``update_idx`` differ from ``tau0`` (the optimizer never
    touches waypoints outside the repair region -- see
    ``run_batched_family_softdp_langevin_optimization``'s ``opt_idx`` clamp),
    so recomputing WRS IK there and copying ``ql0`` everywhere else gives the
    exact same per-waypoint Q lists as a full recompute, at a fraction of the
    cost (verified in experiment/pipelines/tools/verify_ik_subset.py).
    """
    if update_idx.size == 0:
        return {gid: list(ql0[gid]) for gid in pool_sorted_li}, 0.0
    ql_sub, t_wrs = recompute_qlists_wrs_timed(
        robot, obj_cmodel, grasp_collect, tau_p.pos[update_idx], tau_p.rotmat[update_idx], pool_sorted_li,
    )
    out: dict[int, Any] = {}
    for gid in pool_sorted_li:
        merged = list(ql0[gid])
        for j, widx in enumerate(update_idx):
            merged[int(widx)] = ql_sub[gid][j]
        out[gid] = merged
    return out, t_wrs


def _finalize_row(
    tid: str,
    tau_geom: Trajectory,
    *,
    tau0_geom: Trajectory,
    dp: dict[str, Any],
    pool_li: Sequence[int],
    H: int,
    phase_setting: str,
    lambda_E: float,
    lambda_smooth: float,
    lambda_len: float,
    t_wrs: float,
    t_ebm_opt: float,
    t_wall: float,
    extra_row: dict[str, Any],
) -> dict[str, Any]:
    """Build one per-trajectory result row with Full-DP metrics and timings."""
    gs = dp.get("grasp_seq")
    gs_np = np.asarray(gs if gs is not None else [], dtype=np.int64)
    sum_e, j_smooth, j_len, j_soft = soft_cost_numpy_full(
        tau_geom,
        None,
        gs_np if gs_np.size > 0 else None,
        H=int(H),
        phase_setting=str(phase_setting),
        pool=pool_li,
        lambda_E=float(lambda_E),
        lambda_smooth=float(lambda_smooth),
        lambda_len=float(lambda_len),
    )
    wl = dp.get("workload") or {}
    n_calls = float(wl.get("n_ik_proxy", 0))
    qwk = float(wl.get("q_workload_proxy", 0))
    base = {
        "trajectory_id": str(tid),
        "skipped": False,
        "hard_success": bool(dp.get("hard_success")),
        "N_rg": int(dp.get("N_rg_hard", 10 ** 9)),
        "N_sw": float(dp.get("N_sw_hard", 10 ** 9)),
        "regrasp_count": dp.get("regrasp_count"),
        "ik_switch_total": dp.get("ik_switch_total"),
        "J_len": float(j_len),
        "J_smooth": float(j_smooth),
        "J_soft": float(j_soft),
        "sum_E": float(sum_e),
        "time_ebm_opt": float(t_ebm_opt),
        "time_wrs_ik": float(t_wrs),
        "time_dp": float(dp.get("time_dp_seconds", 0.0)),
        "time_hard": float(dp.get("time_hard_seconds", 0.0)),
        "time_total": float(t_wall),
        "n_ik_calls": float(n_calls),
        "q_workload": float(qwk),
        "edge_se2_unchanged": bool(
            np.allclose(tau_geom.se2[0], tau0_geom.se2[0]) and np.allclose(tau_geom.se2[-1], tau0_geom.se2[-1])
        ),
    }
    base.update(extra_row)
    return base


def _aggregate_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-trajectory rows into the method-level summary."""
    active = [r for r in rows if not r.get("skipped")]
    n = len(active)
    succ = sum(1 for r in active if r.get("hard_success"))
    if not active:
        return {
            "n_trajectories": 0,
            "rate_hard_success": 0.0,
            "mean_N_rg": 0.0,
            "mean_N_sw": 0.0,
            "accepted_update_rate": 0.0,
            "mean_convergence_iter": 0.0,
            "mean_delta_N_rg_vs_initial": 0.0,
            "mean_delta_N_sw_vs_initial": 0.0,
            "mean_time_total": 0.0,
            "mean_time_wrs_ik": 0.0,
            "mean_time_ebm_opt": 0.0,
            "mean_edge_se2_hold": 0.0,
        }
    rg = [int(r["N_rg"]) for r in active if r.get("hard_success")]
    sw = [float(r["N_sw"]) for r in active if r.get("hard_success")]
    acc_rate = float(np.mean([float(r.get("accepted_update_rate", 0.0)) for r in active]))
    mean_ci = float(np.mean([float(r.get("mean_convergence_iter") or r.get("convergence_iter_final", 0.0)) for r in active]))
    md_rg = float(np.mean([float(r["N_rg"]) for r in active]))
    md_sw = float(np.mean([float(r["N_sw"]) for r in active]))
    sorted_r = np.sort(np.asarray([float(r["N_rg"]) for r in active], dtype=np.float64))
    sorted_w = np.sort(np.asarray([float(r["N_sw"]) for r in active], dtype=np.float64))
    return {
        "n_trajectories": n,
        "rate_hard_success": float(succ / max(n, 1)),
        "mean_N_rg": md_rg,
        "mean_N_sw": md_sw,
        "median_N_rg": float(np.median(sorted_r)) if len(sorted_r) else 0.0,
        "median_N_sw": float(np.median(sorted_w)) if len(sorted_w) else 0.0,
        "mean_best_N_rg": float(np.mean(rg)) if rg else md_rg,
        "mean_best_N_sw": float(np.mean(sw)) if sw else md_sw,
        "accepted_update_rate": acc_rate,
        "mean_convergence_iter": mean_ci,
        "mean_delta_N_rg_vs_initial": float(np.mean([float(r.get("delta_N_rg", 0)) for r in active])),
        "mean_delta_N_sw_vs_initial": float(np.mean([float(r.get("delta_N_sw", 0)) for r in active])),
        "mean_success_changed_vs_initial": float(np.mean([float(bool(r.get("success_changed"))) for r in active])),
        "mean_time_ratio_vs_initial": float(np.mean([float(r.get("time_ratio", 1.0)) for r in active])),
        "mean_time_total": float(np.mean([float(r["time_total"]) for r in active])),
        "mean_time_wrs_ik": float(np.mean([float(r["time_wrs_ik"]) for r in active])),
        "mean_time_ebm_opt": float(np.mean([float(r["time_ebm_opt"]) for r in active])),
        "mean_edge_se2_hold": float(np.mean([float(r.get("edge_se2_unchanged", 0.0)) for r in active])),
    }


def _dp_full_syn(ctx: Exp2SoftDPContext, tau: Trajectory, ql: dict[int, Any]) -> dict[str, Any]:
    """Run the complete Full-DP verifier used by main experiments."""
    return hard_verify_full_dp(
        tau,
        ql,
        ctx.pool_sorted_li,
        tau_joint=ctx.tau_joint,
        family_joints=ctx.family_joints,
        mu_rg=ctx.mu_rg,
        mu_sw=ctx.mu_sw,
        tau_F=ctx.tau_F,
    )


def select_region(
    mode: str,
    B_D: list[int],
    B_Q: list[int],
    n_windows: int,
    *,
    buffer_radius: int = 2,
    B_D_initial: list[int] | None = None,
    user_region: list[int] | None = None,
) -> list[int]:
    """Return repair/optimization region windows using README-aligned mode keys.

    Args:
        mode: one of global, user_specified, broken_only_B_D, high_cost_only_B_Q,
              buffered_mixed_B_D_B_Q, verifier_guided, or legacy policy names.
        B_D: current failed windows.
        B_Q: high-cost windows from backtracked feasible solution.
        n_windows: total number of H=2 windows.
        buffer_radius: expansion radius for buffering.
        B_D_initial: initial failed windows (for anchored policy).
        user_region: explicit window list for user_specified mode.
    """
    mode = mode.strip()
    if mode == "global":
        return list(range(n_windows))
    if mode == "user_specified":
        if user_region:
            return sorted(set(user_region))
        return list(range(n_windows))
    if mode == "broken_only_B_D":
        base = set(B_D)
    elif mode == "high_cost_only_B_Q":
        base = set(B_Q)
    elif mode in ("buffered_mixed_B_D_B_Q", "verifier_guided", "anchored_dynamic"):
        bd0 = set(B_D_initial or B_D)
        base = bd0 | set(B_D) | set(B_Q)
    elif mode == "dynamic":
        base = set(B_D)
    elif mode == "fixed":
        base = set(B_D_initial or B_D)
    elif mode == "cumulative":
        base = set(B_D) | set(B_Q)
    else:
        # default: verifier_guided
        base = set(B_D) | set(B_Q)

    # No diagnostics means there is no local hint; fall back to global search.
    if not base and n_windows > 0:
        base = set(range(n_windows))

    buffered: set[int] = set()
    for idx in base:
        for offset in range(-int(buffer_radius), int(buffer_radius) + 1):
            bi = idx + offset
            if 0 <= bi < n_windows:
                buffered.add(bi)
    return sorted(buffered) if buffered else list(range(n_windows))


def run_method_and_build_row(
    mname: str,
    ctx: Exp2SoftDPContext,
    *,
    tid_s: str,
    tau0: Trajectory,
    ql0: dict[int, Any],
    tw0: float,
    dp_ini_full: dict[str, Any],
    pool_sorted_li: Sequence[int],
    h_verify: int,
    phase_set: str,
    lam_e: float,
    lam_s: float,
    early_stop_after_n_passed: int | None = None,
) -> dict[str, Any]:
    """Run one method on one (already-prepared) trajectory and build its result
    row. Shared by ``run_repair_pipeline``'s main loop and the BO runner
    (``bo_common.py``) so both use exactly the same metric/row logic.

    ``early_stop_after_n_passed``: BO-search-only speedup (see
    ``bo_common.BORunner.run_on_set``). When set, ``_run_topk_proposal_method``
    stops hard-verifying further Top-K candidates once this many have passed,
    instead of always verifying the full ``top_k_proposals``. Must stay
    ``None`` (default) for baselines/four-case table/qualitative/ablation so
    their ``topk_records``/``learned_vs_hard_rank_agreement`` stay exact."""
    ini_rg = int(dp_ini_full.get("n_rg", dp_ini_full.get("N_rg_hard", 10 ** 9)))
    ini_sw = float(dp_ini_full.get("n_sw", dp_ini_full.get("N_sw_hard", float("inf"))))
    ini_hc = bool(dp_ini_full.get("success", dp_ini_full.get("hard_success", False)))

    mo = _run_one_method(
        mname, ctx, tau0=tau0, ql0=ql0, tw0=tw0, dp_ini_full=dp_ini_full,
        early_stop_after_n_passed=early_stop_after_n_passed,
    )
    tau_run: Trajectory = mo["tau_run"]
    dp_out: dict[str, Any] = mo["dp_out"]
    t_ebm_accum = float(mo["t_ebm"])
    twrs_accum = float(mo["t_wrs"])
    topk_records: list[dict[str, Any]] = list(mo.get("topk_records") or [])
    extras: dict[str, Any] = {"method": mname, **(mo.get("extras") or {})}

    passed_records = [r for r in topk_records if r.get("hard_check_passed")]
    best_passed_record = min(passed_records, key=lambda r: float(r["J_sFDP"])) if passed_records else None
    top_k_here = int(extras.get("top_k", len(topk_records)))
    num_passed = int(extras.get("num_passed", len(passed_records)))
    hcp_at_k = float(extras.get("hcp_at_k", num_passed / max(top_k_here, 1)))

    final_ok = bool(dp_out.get("success", dp_out.get("hard_success", False)))
    t_wall_fin = twrs_accum + t_ebm_accum + float(dp_out.get("time_dp_seconds", 0.0)) + float(dp_out.get("time_hard_seconds", 0.0))

    se2_before = np.asarray(tau0.se2, dtype=np.float64)
    se2_after = np.asarray(tau_run.se2, dtype=np.float64)
    d_len = delta_len_fraction(se2_after, se2_before) if num_passed > 0 else None
    rough = roughness_xy(se2_after) if num_passed > 0 else None
    rank_agree = extras.get("learned_vs_hard_rank_agreement")

    extras.update({
        "topk_records": topk_records,
        "num_proposals": int(extras.get("num_proposals", len(topk_records))),
        "top_k": top_k_here,
        "num_passed": num_passed,
        "hcp_at_k": hcp_at_k,
        # Paper Top-K protocol metrics (see core_exp._compute_summary):
        # HCP@K/Rec@K/J_sFDP_best@K/Imp@K/Delta J_sFDP_best@K/Dev.
        "initial_feasible": bool(ini_hc),
        "final_feasible": final_ok,
        "initial_B_D_count": len(dp_ini_full.get("failed_windows", [])),
        "J_sFDP_initial": float(dp_ini_full.get("J_sFDP", float("inf"))),
        "J_sFDP_best_passed": float(best_passed_record["J_sFDP"]) if best_passed_record else None,
        "D_dev_best_passed": float(best_passed_record["D_dev"]) if best_passed_record else None,
        "initial_reach_gap": int(dp_ini_full.get("reach_gap", 10 ** 9)),
        "initial_M_reach": int(dp_ini_full.get("M_reach", 0)),
        "n_rg_initial": ini_rg,
        "n_sw_initial": ini_sw,
        "n_rg_best_passed": int(best_passed_record["N_rg"]) if best_passed_record else None,
        "n_sw_best_passed": int(best_passed_record["N_sw"]) if best_passed_record else None,
        "delta_len": d_len,
        "roughness": rough,
        "learned_vs_hard_rank_agreement": rank_agree,
        "time_ratio": float(t_wall_fin)
        / max(tw0 + float(dp_ini_full.get("time_dp_seconds", 0.0)) + float(dp_ini_full.get("time_hard_seconds", 0.0)), 1e-12),
    })
    return _finalize_row(
        tid_s,
        tau_run,
        tau0_geom=tau0,
        dp=dp_out,
        pool_li=pool_sorted_li,
        H=h_verify,
        phase_setting=str(phase_set),
        lambda_E=float(lam_e),
        lambda_smooth=float(lam_s),
        lambda_len=0.0,
        t_wrs=twrs_accum,
        t_ebm_opt=t_ebm_accum,
        t_wall=t_wall_fin,
        extra_row=dict(extras),
    )


def _run_one_method(
    mname: str,
    ctx: Exp2SoftDPContext,
    *,
    tau0: Trajectory,
    ql0: dict[int, Any],
    tw0: float,
    dp_ini_full: dict[str, Any],
    early_stop_after_n_passed: int | None = None,
) -> dict[str, Any]:
    """Dispatch the no-op baseline or one of the proposal-objective ablations."""
    if mname == "initial":
        dp0 = _dp_full_syn(ctx, tau0, ql0)
        return {
            "tau_run": tau0, "ql_run": ql0, "dp_out": dp0,
            "t_ebm": 0.0, "t_wrs": float(tw0), "topk_records": [],
            "extras": {"method": mname},
        }

    if mname == "proposed_v2":
        return _run_v2_proposed_method(ctx, tau0, ql0, tw0, dp_ini_full)

    spec = METHOD_REGISTRY.get(mname)
    if spec is None or spec.switches is None:
        raise SystemExit(f"未知 method={mname}（合法 {CORE_REPAIR_METHODS}）")
    if ctx.family_aware_runtime is None:
        raise RuntimeError(
            f"{mname} requires a FamilyAwareRuntime. "
            "Pass family_aware_checkpoint in the config or run_repair_pipeline call."
        )
    return _run_topk_proposal_method(
        ctx, tau0, ql0, tw0, dp_ini_full,
        switches=spec.switches, method_name=mname, method_spec=spec,
        early_stop_after_n_passed=early_stop_after_n_passed,
    )


def _run_v2_proposed_method(
    ctx: Exp2SoftDPContext,
    tau0: Trajectory,
    ql0: dict[int, Any],
    tw0: float,
    dp_ini_full: dict[str, Any],
) -> dict[str, Any]:
    """``"proposed_v2"``: run the j_shgdp_v1 pipeline
    (``experiment.protocol_v2.repair_v2.repair_trajectory_v2``) on this
    trajectory and adapt its output into the SAME ``mo`` dict shape
    (``tau_run``, ``ql_run``, ``dp_out``, ``t_ebm``, ``t_wrs``,
    ``topk_records``, ``extras``) that every legacy method returns, so
    ``run_method_and_build_row``'s downstream row-building, CSV export, and
    ``core_exp._compute_summary`` aggregation work UNCHANGED for this method.

    This is the production integration point for
    ``experiment/protocol_v2`` (see that package's README, "Update 6" /
    migration item 1): unlike the legacy methods, hard feasibility comes
    from a live seeded-IK HG-DP call (``hgdp_from_qlists``/
    ``hgdp_seeded_continuation``) rather than the cached-Q adjacent-layer
    Full-DP, and the reported "``J_sFDP``" column actually holds
    ``J_shgdp`` (paper's all-path soft score, NOT length-normalized,
    NOT comparable in absolute scale to legacy ``J_sFDP`` values -- see
    ``experiment/protocol_v2/hgdp.py``). ``N_rg``/``N_sw`` come from the
    representative (max-contribution) path, not a cached grasp_seq DP.

    First-pass hyperparameter mapping (not yet BO-tuned/paper-calibrated
    for this specific method -- see protocol_v2 README migration item 1):
    proposal weights are fixed defaults rather than translated 1:1 from the
    legacy ``lambda_*``/``T_E``/``tau_z`` fields, which have no exact
    ``ProposalWeights`` equivalent (different two-stage recursion, no
    ``T_E`` energy scale since costs are pre-calibrated).
    """
    import time as _time

    from experiment.protocol_v2.ebm_bridge import load_grasp_features
    from experiment.protocol_v2.mode_index import ModeIndex
    from experiment.protocol_v2.proposal import ProposalWeights
    from experiment.protocol_v2.repair_v2 import RepairConfig, repair_trajectory_v2

    if ctx.family_aware_runtime is None or ctx.h_e_calibrated is None or ctx.t_e_calibrated is None:
        raise RuntimeError(
            "proposed_v2 requires a calibrated FamilyAwareRuntime checkpoint "
            "(run family_aware_ebm/calibrate.py on it first; see protocol_v2/README.md)."
        )

    t0 = _time.perf_counter()
    grasp_ids = list(ctx.pool_sorted_li)
    grasp_by_id = {int(gid): ctx.grasp_collect._grasp_list[int(gid)] for gid in grasp_ids}
    grasp_feat_cpu = ctx.gf_cpu[grasp_ids].to(dtype=torch.float32)
    pos0 = torch.as_tensor(tau0.pos[0], dtype=torch.float32)
    rot0 = torch.as_tensor(tau0.rotmat[0], dtype=torch.float32)

    weights = ProposalWeights(
        lambda_sdp=1.0, lambda_pos=float(ctx.lambda_pose) or 0.3, lambda_btl=float(ctx.lambda_bal) or 0.1,
        lambda_dev=float(ctx.lambda_dev), lambda_cmp=0.05, lambda_ctl=0.02,
        lambda_len=0.0, lambda_cur=0.0, lambda_box=0.0, t_s=0.5, t_p=0.5, t_b=0.3,
    )
    repair_cfg = RepairConfig(
        weights=weights, S=int(ctx.num_proposals), K=int(ctx.top_k_proposals),
        opt_steps=int(ctx.opt_steps), lr=float(ctx.lr), noise_std=float(ctx.langevin_noise_std),
        n_ctrl=int(ctx.n_ctrl), degree=3, mu_rg=float(ctx.mu_rg), mu_sw=float(ctx.mu_sw),
        t_h=float(ctx.tau_F), tau_joint=float(ctx.tau_joint), family_joints=ctx.family_joints,
        b_pre=0.05, optimizer="langevin",
    )
    preference = "preserve"  # legacy dispatch has no per-mname preference slot; see repair_v2/bo_v2 for the paper's per-case BO studies

    out = repair_trajectory_v2(
        ctx.robot, ctx.obj_cmodel, grasp_by_id, grasp_ids, np.asarray(tau0.se2, dtype=np.float64),
        pos0, rot0, ctx.family_aware_runtime, grasp_feat_cpu,
        float(ctx.h_e_calibrated), float(ctx.t_e_calibrated), preference, repair_cfg,
    )
    t_total = _time.perf_counter() - t0

    mode_index = ModeIndex(num_grasps=len(grasp_ids), num_families=8)
    _sentinel = 10 ** 9

    def _hgdp_to_dp_dict(res, se2: np.ndarray) -> dict[str, Any]:
        ok = bool(res.hard_pass)
        return {
            "success": ok, "hard_success": ok,
            "J_sFDP": float(res.j_shgdp),  # NOTE: actually J_shgdp, see docstring above
            "N_rg_hard": int(res.n_rg_star) if ok and res.n_rg_star is not None else _sentinel,
            "N_sw_hard": float(res.n_sw_star) if ok and res.n_sw_star is not None else float(_sentinel),
            "regrasp_count": res.n_rg_star, "ik_switch_total": res.n_sw_star,
            "time_dp_seconds": 0.0, "time_hard_seconds": 0.0,
            "reach_gap": 0 if ok else _sentinel, "M_reach": 0,
            "failed_windows": [], "high_cost_windows": [], "workload": {},
            "grasp_seq": None, "se2": se2,
        }

    topk_records: list[dict[str, Any]] = []
    for rank, (prop, res) in enumerate(zip(out.proposal_results[: repair_cfg.K], out.topk_results)):
        dev = out.topk_dev[rank] if rank < len(out.topk_dev) else float("nan")
        topk_records.append({
            "rank": rank,
            "learned_score": float(prop.j_pr),
            "hard_check_passed": bool(res.hard_pass),
            "J_sFDP": float(res.j_shgdp),  # actually J_shgdp
            "n_waypoints": int(prop.se2.shape[0]),
            "se2": prop.se2.tolist(),
            "D_dev": float(dev),
            "N_rg": int(res.n_rg_star) if res.hard_pass and res.n_rg_star is not None else _sentinel,
            "N_sw": float(res.n_sw_star) if res.hard_pass and res.n_sw_star is not None else float(_sentinel),
            "reach_gap": 0 if res.hard_pass else _sentinel,
            "M_reach": 0,
            "B_D_count": 0,
            "objective_terms": {
                "j_sdp": prop.terms.j_sdp, "j_pos": prop.terms.j_pos, "j_btl": prop.terms.j_btl,
                "j_dev": prop.terms.j_dev, "j_geo": prop.terms.j_cmp, "j_pr": prop.terms.j_pr,
            },
        })

    if out.selection.ok:
        sel = out.selection.selected
        if sel.candidate_id == "tau0":
            se2_out = np.asarray(tau0.se2, dtype=np.float64)
            dp_out = _hgdp_to_dp_dict(out.initial_result, se2_out)
        else:
            sel_idx = int(sel.candidate_id[1:])
            se2_out = out.proposal_results[sel_idx].se2
            dp_out = _hgdp_to_dp_dict(out.topk_results[sel_idx], se2_out)
    else:
        se2_out = np.asarray(tau0.se2, dtype=np.float64)
        dp_out = _hgdp_to_dp_dict(out.initial_result, se2_out)

    pos_out, rot_out = numpy_traj_row_from_se2(str(tau0.trajectory_id), se2_out, tau0)
    tau_run = traj_from_arrays(str(tau0.trajectory_id), pos_out, rot_out, tau0.meta)

    n_passed = sum(1 for r in topk_records if r["hard_check_passed"])
    return {
        "tau_run": tau_run, "ql_run": ql0, "dp_out": dp_out,
        "t_ebm": t_total, "t_wrs": 0.0, "topk_records": topk_records,
        "extras": {
            "method": "proposed_v2",
            "num_proposals": len(out.proposal_results),
            "top_k": len(topk_records),
            "num_passed": n_passed,
            "hcp_at_k": float(n_passed) / float(max(len(topk_records), 1)),
            "selection_ok": out.selection.ok,
            "selection_failure_reason": out.selection.failure_reason,
            "case": out.case,
            # IMPORTANT: the shared "J_sFDP_initial"/"initial_*" columns that
            # run_method_and_build_row fills in from dp_ini_full are the
            # LEGACY verifier's values (computed once, shared across every
            # method including this one, for cross-method comparability).
            # "J_sFDP_best_passed" for THIS method is actually J_shgdp (see
            # docstring). Do NOT compute delta_J for proposed_v2 rows as
            # J_sFDP_best_passed - J_sFDP_initial -- that mixes two
            # different scales. Use this self-consistent pair instead:
            "j_shgdp_initial": float(out.initial_result.j_shgdp),
            "initial_hard_pass_v2": bool(out.initial_hard_pass),
        },
    }


def _windows_to_waypoints(window_idx: Iterable[int], n_pos: int) -> list[int]:
    """Map H=2 window indices (Full-DP diagnostics) to covered waypoint indices."""
    wp: set[int] = set()
    for i in window_idx:
        wp.update(w for w in range(int(i), int(i) + 3) if w < n_pos)
    return sorted(wp)


def _learned_vs_hard_rank_agreement(topk_records: list[dict[str, Any]]) -> float | None:
    """Fraction of concordant pairs between the learned proposal ranking
    (``learned_score``, lower = better) and the hard-verified quality
    (``J_sFDP``, lower = better) among Top-K, restricted to hard-check-passed
    proposals. ``None`` if fewer than 2 passed proposals (no pair to compare).

    Used to diagnose whether the learned objective J_prop^R actually agrees
    with the Full-DP-verified soft-path-mass it is meant to approximate.
    """
    passed = [r for r in topk_records if r.get("hard_check_passed")]
    if len(passed) < 2:
        return None
    concordant = 0
    total = 0
    for i in range(len(passed)):
        for j in range(i + 1, len(passed)):
            a, b = passed[i], passed[j]
            d_learned = a["learned_score"] - b["learned_score"]
            d_hard = a["J_sFDP"] - b["J_sFDP"]
            if d_learned == 0 or d_hard == 0:
                continue
            total += 1
            if (d_learned > 0) == (d_hard > 0):
                concordant += 1
    return float(concordant) / float(total) if total > 0 else None


def _run_topk_proposal_method(
    ctx: Exp2SoftDPContext,
    tau0: Any,
    ql0: dict,
    tw0: float,
    dp_ini: dict,
    *,
    switches: dict[str, Any],
    method_name: str,
    method_spec: Any,
    early_stop_after_n_passed: int | None = None,
) -> dict[str, Any]:
    """Paper Algorithm 1 (Hard-Graph-Guided Local Repair with Full-Trajectory
    EBM--SoftDP): diagnose the repair region R once, generate S Langevin
    proposals ranked by the learned objective J_prop^R, keep only the top-K,
    and hard-check exactly those K to obtain the passed subset Psi_K^+.

    ``early_stop_after_n_passed`` (BO search only, see
    ``run_method_and_build_row``): stop hard-verifying further Top-K
    candidates as soon as this many have passed. ``extras["top_k"]`` is set
    to the number of candidates actually verified (not the nominal
    ``top_k_proposals``), so HCP@K stays "pass fraction over verified" even
    when truncated -- this is a no-op for the default (``None``) path since
    then every candidate is always verified and the two counts coincide.
    """
    from experiment.pipelines.core.family_softdp import run_batched_family_softdp_langevin_optimization
    from experiment.pipelines.core.full_dp import verified_tuple, verified_tuple_better

    fa_rt = ctx.family_aware_runtime
    pool_sorted_li = ctx.pool_sorted_li
    n_pos = int(tau0.pos.shape[0])

    if n_pos < 3:
        return {
            "tau_run": tau0, "ql_run": ql0, "dp_out": dp_ini,
            "t_ebm": 0.0, "t_wrs": float(tw0), "topk_records": [],
            "extras": {"method": method_name, "region_windows": [], "num_proposals": 0, "top_k": 0},
        }

    # Region selection (Eq. region_modes): B_D for infeasible tau0, B_Q for
    # feasible-but-brittle tau0. Diagnosed once from the initial Full-DP result.
    initial_ok = bool(dp_ini.get("success", dp_ini.get("hard_success", False)))
    B_D = list(dp_ini.get("failed_windows", []))
    B_Q = list(dp_ini.get("high_cost_windows", []))
    n_windows = max(0, n_pos - 2)

    if method_spec.region_mode == "global":
        region_mode = "global"
    else:
        region_mode = "broken_only_B_D" if not initial_ok else "high_cost_only_B_Q"
    region_windows = select_region(
        region_mode, B_D, B_Q, n_windows, buffer_radius=int(ctx.buffer_radius),
    )
    region_waypoints = [w for w in _windows_to_waypoints(region_windows, n_pos) if 1 <= w <= n_pos - 2]
    if not region_waypoints:
        region_waypoints = list(range(1, n_pos - 1))
    update_idx = np.asarray(sorted(set(region_waypoints)), dtype=np.int64)

    pos0_np = tau0.pos[0]
    rot0_np = tau0.rotmat[0]

    use_softdp = bool(switches["use_softdp"])
    softdp_scope = str(switches["softdp_scope"])
    lam_pose = float(ctx.lambda_pose) if switches["pose_on"] else 0.0
    lam_bal = float(ctx.lambda_bal) if switches["bal_on"] else 0.0
    lam_smooth = float(ctx.lam_s) if switches["smooth_on"] else 0.0
    lam_step = float(ctx.lambda_step) if switches["step_on"] else 0.0
    lam_curv = float(ctx.lambda_curv) if switches["curv_on"] else 0.0
    lam_bd = float(ctx.lambda_bd) if switches.get("bd_on", True) else 0.0

    lam_ebm = float(ctx.lam_e)
    lam_rg = float(ctx.lambda_m)
    lam_sw = float(ctx.lambda_sw)
    if method_spec.force_lambda_dev is not None:
        lam_dev = float(method_spec.force_lambda_dev)
    else:
        lam_dev = float(ctx.lambda_dev)

    init_perturb = float(ctx.init_perturb_std)
    if method_spec.random_proposal:
        init_perturb = max(init_perturb, 0.35)

    param_space = method_spec.param_space
    is_ctrl_local = param_space == "ctrl_local"
    is_ctrl = param_space.startswith("ctrl")

    ctrl_basis_np = None
    ctrl_free_idx_np = None
    if param_space == "ctrl_global":
        from experiment.trajectory_cache.bspline_paths import bspline_basis_matrix
        n_ctrl = max(4, min(int(ctx.n_ctrl), n_pos - 1))
        ctrl_basis_np = bspline_basis_matrix(n_pos, n_ctrl)
    elif is_ctrl_local:
        from experiment.trajectory_cache.bspline_paths import bspline_basis_matrix
        # Fine uniform basis (~1 control point / 5 waypoints), then free only the
        # K interior control points whose support-centroid is nearest the raw
        # broken windows B_D. Their combined support = the IK-recompute set.
        n_ctrl_total = max(int(ctx.n_ctrl_free) + 2, int(round(n_pos / 5)))
        n_ctrl_total = min(n_ctrl_total, n_pos - 1)
        ctrl_basis_np = bspline_basis_matrix(n_pos, n_ctrl_total)
        wp = np.arange(n_pos, dtype=np.float64)
        col_mass = ctrl_basis_np.sum(axis=0)
        centroid = (ctrl_basis_np * wp[:, None]).sum(axis=0) / np.maximum(col_mass, 1e-9)
        interior_cp = np.arange(1, n_ctrl_total - 1, dtype=np.int64)
        broken = np.asarray(
            sorted({w for w in _windows_to_waypoints(B_D, n_pos) if 1 <= w <= n_pos - 2}),
            dtype=np.int64,
        )
        if broken.size == 0:
            broken = np.arange(1, n_pos - 1, dtype=np.int64)
        dist = np.array([float(np.min(np.abs(centroid[j] - broken))) for j in interior_cp])
        k_free = max(1, min(int(ctx.n_ctrl_free), interior_cp.size))
        order = np.argsort(dist, kind="stable")[:k_free]
        ctrl_free_idx_np = np.sort(interior_cp[order])
        support = np.where((ctrl_basis_np[:, ctrl_free_idx_np] > 1e-6).any(axis=1))[0]
        support = support[(support >= 1) & (support <= n_pos - 2)]
        if support.size > 0:
            update_idx = np.asarray(sorted(set(int(s) for s in support)), dtype=np.int64)

    n_props = max(1, int(ctx.num_proposals))
    top_k = max(1, min(int(ctx.top_k_proposals), n_props))
    noise_std = float(ctx.langevin_noise_std)
    opt_steps_run = (
        int(method_spec.opt_steps_override)
        if method_spec.opt_steps_override is not None
        else int(ctx.opt_steps)
    )
    t_ebm = 0.0
    t_wrs = float(tw0)

    # Stage 1: Langevin proposal set Psi = {tau_hat^1, ..., tau_hat^S}.
    proposals: list[dict[str, Any]] = []
    t0_ebm = time.perf_counter()
    se2_hats, inner_diags = run_batched_family_softdp_langevin_optimization(
        tau0.se2.copy(),
        num_proposals=n_props,
        proposal_seed=int(ctx.proposal_seed),
        fa_rt=fa_rt,
        grasp_feat_cpu=ctx.gf_cpu,
        grasp_ids=pool_sorted_li,
        pos0_np=pos0_np,
        rot0_np=rot0_np,
        se2_ref_np=tau0.se2,
        lambda_ebm=lam_ebm,
        lambda_rg=lam_rg,
        lambda_sw=lam_sw,
        tau_z=float(ctx.tau_z),
        T_E=float(ctx.T_E),
        lambda_pose=lam_pose,
        lambda_smooth=lam_smooth,
        lambda_dev=lam_dev,
        lambda_bal=lam_bal,
        lambda_step=lam_step,
        lambda_curv=lam_curv,
        lambda_bd=lam_bd,
        delta_max=float(ctx.delta_max),
        sigma_step=float(ctx.sigma_step),
        boundary_margin=float(ctx.boundary_margin),
        lr=float(ctx.lr),
        opt_steps=opt_steps_run,
        feasible_energy_threshold=float(ctx.threshold_h),
        update_idx=update_idx,
        langevin_noise_std=noise_std,
        init_perturb_std=init_perturb,
        use_softdp=use_softdp,
        softdp_scope=softdp_scope,
        use_normalized_opt=bool(ctx.use_normalized_opt),
        opt_scale_xy=float(ctx.opt_scale_xy),
        opt_scale_theta=float(ctx.opt_scale_theta),
        ctrl_basis_np=ctrl_basis_np,
        ctrl_free_idx_np=ctrl_free_idx_np,
        max_batch_size=int(ctx.proposal_batch_size) if int(ctx.proposal_batch_size) > 0 else None,
    )
    t_ebm += time.perf_counter() - t0_ebm
    print(
        f"[repair-timing] method={method_name} proposals={n_props} "
        f"steps={ctx.opt_steps} batched_langevin={t_ebm:.2f}s",
        file=sys.stderr,
        flush=True,
    )
    for se2_hat, inner_diag in zip(se2_hats, inner_diags):
        pos_n, rot_n = numpy_traj_row_from_se2(str(tau0.trajectory_id), se2_hat, tau0)
        tau_p = traj_from_arrays(str(tau0.trajectory_id), pos_n, rot_n, tau0.meta)
        proposals.append({
            "rank_key": float(inner_diag.get("proposal_objective_final", float("inf"))),
            "tau": tau_p,
            "diag": inner_diag,
        })

    # Stage 2: learned Top-K filtering (Eq. learned_topk_proposals / exp_topk_proposals).
    proposals.sort(key=lambda p: p["rank_key"])
    topk = proposals[:top_k]

    # Stage 3: local hard-graph verification, only on Psi_K.
    # Objective-term diagnostics kept per record (see family_softdp diag keys)
    # so we can check whether the learned rank_key agrees with the hard J_sFDP
    # outcome, and which term dominates the final loss.
    _diag_keys = (
        "family_softdp_loss_initial", "family_softdp_loss_final",
        "j_pose_R_initial", "j_pose_R_final",
        "j_bal_initial", "j_bal_final",
        "j_smooth_initial", "j_smooth_final",
        "j_step_initial", "j_step_final",
        "j_curv_initial", "j_curv_final",
        "j_bd_initial", "j_bd_final",
        "j_dev_initial", "j_dev_final",
        "weighted_softdp_final", "weighted_pose_final", "weighted_bal_final",
        "weighted_smooth_final", "weighted_step_final", "weighted_curv_final",
        "weighted_bd_final", "weighted_dev_final",
        "terms_length_normalized", "n_waypoints",
    )
    topk_records: list[dict[str, Any]] = []
    best_passed: tuple | None = None  # (verified_tuple, tau, ql, dp)
    for rank, p in enumerate(topk):
        tau_p = p["tau"]
        t0_verify = time.perf_counter()
        ql_p, t_wrs_new = _recompute_qlists_subset(
            ctx.robot, ctx.obj_cmodel, ctx.grasp_collect,
            tau_p, ql0, update_idx, pool_sorted_li,
        )
        t_wrs += t_wrs_new
        dp_p = _dp_full_syn(ctx, tau_p, ql_p)
        print(
            f"[repair-timing] method={method_name} rank={rank} "
            f"wrs={t_wrs_new:.2f}s verify={time.perf_counter() - t0_verify:.2f}s",
            file=sys.stderr,
            flush=True,
        )
        passed = bool(dp_p.get("success", dp_p.get("hard_success", False)))
        v_p = verified_tuple(dp_p)
        diag_p = p.get("diag") or {}
        topk_records.append({
            "rank": rank,
            "learned_score": p["rank_key"],
            "hard_check_passed": passed,
            "J_sFDP": float(dp_p.get("J_sFDP", float("inf"))),
            "n_waypoints": int(tau_p.pos.shape[0]),
            # SE(2) waypoints so Exp1 can re-score under EXP1_SOFTDP_CONVENTION
            # (independent of BO operating-point SoftDP weights used during Langevin).
            "se2": np.asarray(tau_p.se2, dtype=np.float64).tolist(),
            "D_dev": float(np.sum((tau_p.se2 - tau0.se2) ** 2)),
            "N_rg": int(dp_p.get("n_rg", dp_p.get("N_rg_hard", 10 ** 9))),
            "N_sw": float(dp_p.get("n_sw", dp_p.get("N_sw_hard", float("inf")))),
            "reach_gap": int(dp_p.get("reach_gap", 10 ** 9)),
            "M_reach": int(dp_p.get("M_reach", 0)),
            "B_D_count": len(dp_p.get("failed_windows", [])),
            "objective_terms": {k: diag_p.get(k) for k in _diag_keys},
        })
        if passed and (best_passed is None or verified_tuple_better(v_p, best_passed[0])):
            best_passed = (v_p, tau_p, ql_p, dp_p)

        if early_stop_after_n_passed is not None:
            n_passed_so_far = sum(1 for r in topk_records if r["hard_check_passed"])
            if n_passed_so_far >= early_stop_after_n_passed:
                break

    if best_passed is not None:
        _, tau_out, ql_out, dp_out = best_passed
    else:
        tau_out, ql_out, dp_out = tau0, ql0, dp_ini

    n_verified = len(topk_records)
    n_passed = sum(1 for r in topk_records if r["hard_check_passed"])
    rank_agreement = _learned_vs_hard_rank_agreement(topk_records)
    return {
        "tau_run": tau_out,
        "ql_run": ql_out,
        "dp_out": dp_out,
        "t_ebm": t_ebm,
        "t_wrs": t_wrs,
        "topk_records": topk_records,
        "extras": {
            "method": method_name,
            "region_windows": region_windows,
            "num_proposals": n_props,
            # Number of Top-K candidates actually hard-verified (== nominal
            # top_k unless early_stop_after_n_passed truncated it), so
            # HCP@K = num_passed / top_k stays "pass fraction over verified".
            "top_k": n_verified,
            "num_passed": n_passed,
            "hcp_at_k": float(n_passed) / float(max(n_verified, 1)),
            "learned_vs_hard_rank_agreement": rank_agreement,
        },
    }


def run_repair_pipeline(
    cfg: ExperimentConfig,
    *,
    precomputed: str | None = None,
    H: int | None = None,
    verify_h: int | None = None,
    phase: str | None = None,
    max_traj: int | None = None,
    traj_ids: Iterable[str] | None = None,
    candidate_grasps: Iterable[int] | None = None,
    methods: Sequence[str] | None = None,
    opt_steps: int = 50,
    lr: float = 0.05,
    threshold_h_cli: float | None = None,
    lambda_E: float | None = None,
    lambda_smooth: float | None = None,
    lambda_pose: float | None = None,
    lambda_m: float | None = None,
    T_E: float | None = None,
    lambda_dev: float | None = None,
    tau_z: float | None = None,
    buffer_radius: int | None = None,
    seed: int = 0,
    config_path: str | None = None,
    persist: bool = True,
    family_aware_checkpoint: str | None = None,
    lambda_sw: float | None = None,
    num_proposals: int | None = None,
    top_k_proposals: int | None = None,
    langevin_noise_std: float | None = None,
    mu_rg: float | None = None,
    mu_sw: float | None = None,
    tau_F: float | None = None,
    lambda_bal: float | None = None,
    lambda_step: float | None = None,
    lambda_curv: float | None = None,
    lambda_bd: float | None = None,
    delta_max: float | None = None,
    sigma_step: float | None = None,
    boundary_margin: float | None = None,
    use_normalized_opt: bool | None = None,
    opt_scale_xy: float | None = None,
    opt_scale_theta: float | None = None,
) -> dict[str, Any]:
    """Shared public runner for the core experiment (no-op baseline plus the
    paper's proposal-objective ablations, see ``CORE_REPAIR_METHODS``)."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(int(seed))
    ex = dict(cfg.extra) if cfg.extra else {}

    # CLI/config method names are normalized once so output keys are canonical.
    if methods is not None:
        raw_m = tuple(methods)
    else:
        ms = ex.get("core_exp_methods")
        if isinstance(ms, str) and ms.strip():
            raw_m = tuple(x.strip() for x in ms.split(",") if x.strip())
        else:
            raw_m = CORE_REPAIR_METHODS
    for mth in raw_m:
        if mth not in CORE_REPAIR_METHODS:
            raise SystemExit(f"未知 method={mth}（合法 {CORE_REPAIR_METHODS}）")
    want_m = tuple(dict.fromkeys(str(m).strip() for m in raw_m))

    pre_p = (
        precomputed
        or str(getattr(cfg, "exp1_precomputed_path", "") or "").strip()
        or str(ex.get("exp1_precomputed_path") or "").strip()
    )
    # The cache may be a single pkl or a manifest pointing to multiple part files.
    blob = load_any_cache(Path(pre_p).expanduser().resolve())
    meta = dict(blob.get("meta") or {})
    trs_all: list[dict[str, Any]] = list(blob.get("trajectories") or [])
    if max_traj is not None and int(max_traj) > 0:
        trs_all = trs_all[: int(max_traj)]
    if traj_ids is not None:
        wanted_ids = {str(x) for x in traj_ids}
        trs_all = [t for t in trs_all if str(t.get("trajectory_id", "")) in wanted_ids]

    h_src = verify_h if verify_h is not None else H
    h_verify = int(h_src if h_src is not None else ex.get("verify_horizon_H", ex.get("exp_ebm_dp_h", getattr(cfg, "exp1_h", 2))))
    phase_set = (
        phase
        if phase is not None
        else str(getattr(cfg, "exp1_phase_setting", ex.get("exp_ebm_dp_phase", "single")))
    ).strip()

    lam_e = float(lambda_E if lambda_E is not None else ex.get("exp2_lambda_E", 1.0))
    lam_s = float(lambda_smooth if lambda_smooth is not None else ex.get("exp2_lambda_smooth", 1.0))
    lam_pose = float(lambda_pose if lambda_pose is not None else ex.get("lambda_pose", 1.0))
    lam_m = float(lambda_m if lambda_m is not None else ex.get("lambda_m", 0.5))
    t_e = float(T_E if T_E is not None else ex.get("T_E", 1.0))
    lam_dev = float(lambda_dev if lambda_dev is not None else ex.get("lambda_dev", 1.0))
    tz = float(tau_z if tau_z is not None else ex.get("tau_z", 0.1))
    buf_radius = int(buffer_radius if buffer_radius is not None else ex.get("buffer_radius", 2))

    # Soft-Full-DP path-mass weights (J_sFDP, the paper's main quality metric).
    mu_rg_v = float(mu_rg if mu_rg is not None else ex.get("mu_rg", 1.0))
    mu_sw_v = float(mu_sw if mu_sw is not None else ex.get("mu_sw", 0.5))
    tau_F_v = float(tau_F if tau_F is not None else ex.get("tau_F", 0.5))

    tau_joint = float(getattr(cfg, "tau_joint", ex.get("tau_joint", meta.get("tau_joint", 0.5))))
    fam = tuple(int(x) for x in (getattr(cfg, "family_joints", None) or meta.get("family_joints") or [0, 2, 4]))

    mesh, env_blob = _mesh_and_env(cfg, meta)
    gp = str(cfg.grasp_pickle)
    # WRS is initialized once and reused while per-trajectory IK lists are filled.
    robot, obj_cmodel, grasp_collect, _reasoner, _fs = init_wrs(mesh, gp, env=env_blob)

    layout = make_result_layout(cfg.exp_root)
    tag = run_tag("repair_pipeline")
    dev = torch.device(cfg.device if torch.cuda.is_available() and cfg.device == "cuda" else "cpu")

    # Feasible-energy diagnostic threshold: defaults to the family-aware EBM's
    # own calibration boundary h_E=0.0 (see family_aware_ebm training config).
    thr_resolved = float(threshold_h_cli if threshold_h_cli is not None else ex.get("feasible_energy_threshold", 0.0))

    # lambda_sw: IK-family switch penalty for family-aware SoftDP (default = lambda_m / 2)
    lam_sw = float(lambda_sw if lambda_sw is not None else ex.get("lambda_sw", lam_m * 0.5))
    n_props = int(num_proposals if num_proposals is not None else ex.get("num_proposals", 4))
    top_k = int(top_k_proposals if top_k_proposals is not None else ex.get("top_k_proposals", 1))
    lang_noise = float(langevin_noise_std if langevin_noise_std is not None else ex.get("langevin_noise_std", 0.01))
    prop_batch = int(ex.get("proposal_batch_size", 0))

    # Regional-objective regularizers (paper's J_bal / J_step / J_curv / J_bd).
    lam_bal = float(lambda_bal if lambda_bal is not None else ex.get("lambda_bal", 0.01))
    lam_step = float(lambda_step if lambda_step is not None else ex.get("lambda_step", 0.1))
    lam_curv = float(lambda_curv if lambda_curv is not None else ex.get("lambda_curv", 0.05))
    lam_bd = float(lambda_bd if lambda_bd is not None else ex.get("lambda_bd", 0.1))
    d_max = float(delta_max if delta_max is not None else ex.get("delta_max", 0.05))
    sig_step = float(sigma_step if sigma_step is not None else ex.get("sigma_step", 0.01))
    bd_margin = float(boundary_margin if boundary_margin is not None else ex.get("boundary_margin", 0.05))
    norm_opt = bool(use_normalized_opt if use_normalized_opt is not None else ex.get("use_normalized_opt", False))
    scale_xy = float(opt_scale_xy if opt_scale_xy is not None else ex.get("opt_scale_xy", 0.05))
    scale_theta = float(opt_scale_theta if opt_scale_theta is not None else ex.get("opt_scale_theta", 0.3))

    # FamilyAwareRuntime is required by every ablation method; only
    # initial_full_dp can run without it.
    fa_ckpt = (
        family_aware_checkpoint
        or str(ex.get("family_aware_checkpoint") or "").strip()
        or None
    )
    fa_rt = None
    h_e_cal: float | None = None
    t_e_cal: float | None = None
    if fa_ckpt:
        from experiment.lib.models.family_aware_adapter import FamilyAwareRuntime
        fa_rt = FamilyAwareRuntime.from_checkpoint(fa_ckpt, device=dev)
        # j_shgdp_v1 protocol_v2 methods (e.g. "proposed_v2") need the
        # checkpoint's calibrated h_e/t_e (see family_aware_ebm/calibrate.py);
        # legacy methods ignore these and keep using threshold_h/T_E above.
        try:
            from family_aware_ebm.utils.checkpoint import get_calibration, load_checkpoint
            _ckpt_for_cal = load_checkpoint(fa_ckpt, dev)
            _cal = get_calibration(_ckpt_for_cal, required=False)
            if _cal:
                h_e_cal, t_e_cal = float(_cal["h_e"]), float(_cal["t_e"])
        except Exception:
            h_e_cal, t_e_cal = None, None
    elif any(m != "initial" for m in want_m):
        raise SystemExit("family_aware_checkpoint is required for all methods except initial")

    grasp_table = load_grasp_pose_table(cfg.grasp_pickle)
    gf_cpu = torch.as_tensor(grasp_table.features, dtype=torch.float32, device=torch.device("cpu"))
    num_grasps = int(grasp_table.features.shape[0])
    buckets: dict[str, list[dict[str, Any]]] = {k: [] for k in want_m}

    for tr_raw in tqdm(
        trs_all,
        desc="core_exp",
        unit="traj",
        file=sys.stderr,
        leave=True,
        dynamic_ncols=False,
        mininterval=5.0,
    ):
        # Prepare one trajectory, then run every requested method on the same inputs.
        tid_s = str(tr_raw.get("trajectory_id", ""))
        tau0 = trajectory_row_to_trajectory(tr_raw)
        n_pos = int(tau0.pos.shape[0])
        pool_sp = _resolve_pool(num_grasps, tr_raw, candidate_grasps)
        skip_row = {"trajectory_id": tid_s, "skipped": True, "reason": ""}
        if n_pos < 3:
            skip_row["reason"] = "trajectory_too_short"
            for k in want_m:
                buckets[k].append(skip_row.copy())
            continue
        if not pool_sp:
            skip_row["reason"] = "empty_grasp_pool"
            for k in want_m:
                buckets[k].append(skip_row.copy())
            continue

        pool_sorted_li = sorted(pool_sp)
        ql0_map, tw0_gather = _gather_qlists_cache_then_wrs(tr_raw, tau0, pool_sp, robot, obj_cmodel, grasp_collect)

        ctx = Exp2SoftDPContext(
            robot=robot,
            obj_cmodel=obj_cmodel,
            grasp_collect=grasp_collect,
            gf_cpu=gf_cpu,
            verify_h=h_verify,
            phase_set=str(phase_set),
            tau_joint=float(tau_joint),
            family_joints=fam,
            pool_sp=pool_sp,
            pool_sorted_li=pool_sorted_li,
            lam_e=lam_e,
            lam_s=lam_s,
            lambda_m=lam_m,
            T_E=t_e,
            lambda_dev=lam_dev,
            lr=float(lr),
            opt_steps=int(opt_steps),
            buffer_radius=buf_radius,
            threshold_h=float(thr_resolved),
            tau_z=tz,
            mu_rg=mu_rg_v,
            mu_sw=mu_sw_v,
            tau_F=tau_F_v,
            family_aware_runtime=fa_rt,
            lambda_sw=lam_sw,
            num_proposals=n_props,
            top_k_proposals=top_k,
            langevin_noise_std=lang_noise,
            proposal_seed=int(seed),
            proposal_batch_size=prop_batch,
            lambda_pose=lam_pose,
            lambda_bal=lam_bal,
            lambda_step=lam_step,
            lambda_curv=lam_curv,
            lambda_bd=lam_bd,
            delta_max=d_max,
            sigma_step=sig_step,
            boundary_margin=bd_margin,
            use_normalized_opt=norm_opt,
            opt_scale_xy=scale_xy,
            opt_scale_theta=scale_theta,
            n_ctrl=int(ex.get("n_ctrl", 12)),
            n_ctrl_free=int(ex.get("n_ctrl_free", 4)),
            h_e_calibrated=h_e_cal,
            t_e_calibrated=t_e_cal,
        )

        dp_ini_full = _dp_full_syn(ctx, tau0, ql0_map)

        for mname in want_m:
            row = run_method_and_build_row(
                mname,
                ctx,
                tid_s=tid_s,
                tau0=tau0,
                ql0=ql0_map,
                tw0=tw0_gather,
                dp_ini_full=dp_ini_full,
                pool_sorted_li=pool_sorted_li,
                h_verify=h_verify,
                phase_set=str(phase_set),
                lam_e=lam_e,
                lam_s=lam_s,
            )
            buckets[mname].append(row)

    want_list = list(want_m)
    bundled_out: dict[str, Any] = {}
    for nm in want_list:
        bundled_out[nm] = {"per_trajectory": buckets[nm], "aggregate": _aggregate_rows(buckets[nm])}
    agg_ini_pack = bundled_out.get("initial", {}).get("aggregate") or {}
    cmp_vs_ini: dict[str, Any] = {}
    if "initial" in bundled_out:
        for nk, pk in bundled_out.items():
            if nk == "initial":
                continue
            a = pk.get("aggregate") or {}
            cmp_vs_ini[nk] = {
                "mean_delta_N_rg_vs_initial_full": float(a.get("mean_delta_N_rg_vs_initial", 0.0)),
                "mean_delta_N_sw_vs_initial_full": float(a.get("mean_delta_N_sw_vs_initial", 0.0)),
                "mean_success_flip_vs_initial": float(a.get("mean_success_changed_vs_initial", 0.0)),
                "mean_time_ratio_vs_initial_full": float(a.get("mean_time_ratio_vs_initial", 1.0)),
                "hard_success_rate": float(a.get("rate_hard_success", 0.0)),
            }

    unified_summary: dict[str, Any] = {
        "experiment": "repair_pipeline",
        "methods_run": want_list,
        "methods_requested": list(raw_m),
        "h_meta": {"H_verify": h_verify, "phase_setting": str(phase_set), "tau_joint": float(tau_joint), "family_joints": list(fam)},
        "optimization": {
            "opt_steps": int(opt_steps),
            "lr": float(lr),
            "tau_z": tz,
            "lambda_m": lam_m,
            "lambda_pose": lam_pose,
            "T_E": t_e,
            "lambda_dev": lam_dev,
            "buffer_radius": buf_radius,
            "num_proposals": n_props,
            "top_k_proposals": top_k,
            "mu_rg": mu_rg_v,
            "mu_sw": mu_sw_v,
            "tau_F": tau_F_v,
        },
        "initial_full_aggregate_snapshot": agg_ini_pack,
        "comparison": {"vs_initial": cmp_vs_ini},
        "bundled_by_method_canonical_key": bundled_out,
    }
    for mk, pack in bundled_out.items():
        unified_summary[mk] = pack
    uni_out: dict[str, Any] = {**unified_summary, "layout": layout, "tag": tag}
    if persist:
        _, persisted = persist_run_bundle(
            experiment="repair_pipeline",
            run_id=tag,
            cfg=cfg,
            config_path=config_path,
            layout=layout,
            summary={"repair_pipeline": unified_summary},
            artifacts_extra={"tag": tag, "methods": want_list},
        )
        uni_out.update(persisted)
    return uni_out
