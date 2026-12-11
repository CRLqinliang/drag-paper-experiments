"""Compact IC Union-repair protocol helpers (raw-recovery redesign).

Fixed shell: n_ctrl=13, cut_window=1, union_regions, 3 rounds, S=10, K=5.
Protocol stages:
  1) Sanity: fixed high-recovery baseline (lambda_dev=lambda_cmp=0).
  2) Surrogate: grasp-only vs family-aware, both with J_pos; fair tune
     (lambda_sdp, lambda_pos, noise); pick by R_raw.
  3) Connectivity--Preserve: search (lambda_sdp, lambda_pos, lambda_dev, noise)
     with lambda_cmp=0; R_raw-gated Pareto + utopia knee.
  4) J_cmp sweep: freeze CP knee; sweep lambda_cmp only.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Sequence

import numpy as np
import torch

from experiment.protocol_v2.bo_ic import (
    CASE_FIXED_NUISANCE_IC,
    IC_FIXED_RUNTIME,
    LAMBDA_DEV_GRID_IC,
    LAMBDA_ESDP_GRID,
    LAMBDA_POS_GRID,
    NOISE_STD_GRID,
    RECOVERY_GATE_TOLERANCE,
    bo_proxy_stage1_ic,
    evaluate_trial_stage1_ic,
    select_stage2_candidates_from_stage1,
    selection_scales_from_fixed,
)
from experiment.protocol_v2.bo_objectives import FixedScales, TaskOutcome
from experiment.protocol_v2.bo_v2 import FIXED_TEMPERATURES, _ALL_PROPOSAL_WEIGHT_FIELDS
from experiment.protocol_v2.pareto_utils import (
    ObjectivePoint,
    apply_near_best_gate,
    ideal_distances,
    knee_utopia,
    paired_common_recovered,
    pareto_front_2d,
    recovery_rate,
)
from experiment.protocol_v2.progressive_repair import ProgressiveRepairResult, progressive_repair_ic
from experiment.protocol_v2.proposal import ProposalWeights
from experiment.protocol_v2.recovery85 import (
    PRIMARY_PANEL,
    build_refined_task_context,
    override_task_context,
)
from experiment.protocol_v2.repair_v2 import SCORE_KIND, RepairConfig

PROTOCOL_TAG = "ic_repair_compact_v3_prior"

N_CTRL = 13
CUT_WINDOW = 1
MAX_PATCHES = 3
S_CHAINS = 10
K_VERIFY = 5
OPT_STEPS = 5
R_THETA = 1.0

STAGE1_UNIQUE_COMPACT = 30
STAGE2_DIVERSE_COMPACT = 6
SURROGATE_UNIQUE_COMPACT = 20
SURROGATE_VERIFY_TOP = 3
CMP_SCREEN_N_TASKS = 8

# Expanded grid for post-hoc J_cmp sweep only (not in CP Stage-1).
LAMBDA_CMP_GRID_COMPACT = (0.0, 0.025, 0.05, 0.1, 0.2, 0.25, 0.5)

# Historical high-recovery sanity baseline (dev=cmp=0).
SANITY_BASE_PARAMS: dict[str, float] = {
    "lambda_sdp": 0.25,
    "lambda_pos": 2.0,
    "lambda_dev": 0.0,
    "lambda_cmp": 0.0,
    "noise_std": 0.1,
    "lr": float(IC_FIXED_RUNTIME["lr"]),
}

# Backward-compatible alias used by older call sites / tables.
ABLATION_BASE_PARAMS = dict(SANITY_BASE_PARAMS)

SURROGATE_ARM_IDS = ("grasp_esdp_pos", "fa_esdp_pos")

SURROGATE_ARMS: dict[str, dict[str, Any]] = {
    "grasp_esdp_pos": {
        "label": r"grasp-only $J_{\mathrm{esdp}}^{-\beta}+J_{\mathrm{pos}}$",
        "uses_grasp_only": True,
        "force_lambda_pos_zero": False,
    },
    "fa_esdp_pos": {
        "label": r"family-aware $J_{\mathrm{esdp}}+J_{\mathrm{pos}}$",
        "uses_grasp_only": False,
        "force_lambda_pos_zero": False,
    },
}


def search_space_surrogate() -> dict[str, tuple[float, ...]]:
    """Surrogate arm tune: lambda_sdp / lambda_pos / noise; dev=cmp fixed at 0."""
    return {
        "lambda_sdp": LAMBDA_ESDP_GRID,
        "lambda_pos": LAMBDA_POS_GRID,
        "noise_std": NOISE_STD_GRID,
    }


def search_space_cp() -> dict[str, tuple[float, ...]]:
    """Connectivity--Preserve search: includes lambda_dev; lambda_cmp fixed at 0."""
    return {
        "lambda_sdp": LAMBDA_ESDP_GRID,
        "lambda_pos": LAMBDA_POS_GRID,
        "lambda_dev": LAMBDA_DEV_GRID_IC,
        "noise_std": NOISE_STD_GRID,
    }


def search_space_compact(*, include_lambda_pos: bool = True) -> dict[str, tuple[float, ...]]:
    """CP search space (compat). ``include_lambda_pos`` kept for API stability."""
    space = search_space_cp()
    if not include_lambda_pos:
        space = {k: v for k, v in space.items() if k != "lambda_pos"}
    return space


def _suggest_categorical(trial: Any, name: str, choices: Sequence[float]) -> float:
    idx = trial.suggest_int(f"{name}_idx", 0, len(choices) - 1)
    value = float(choices[idx])
    trial.set_user_attr(name, value)
    return value


def _weights_from_values(values: dict[str, float]) -> ProposalWeights:
    for name in _ALL_PROPOSAL_WEIGHT_FIELDS:
        values.setdefault(name, 0.0)
    # Structure weights for J_cmp when active.
    if float(values.get("lambda_cmp", 0.0)) > 0.0:
        values["lambda_len"] = 1.0
        values["lambda_cur"] = 1.0
    return ProposalWeights(
        lambda_sdp=values["lambda_sdp"],
        lambda_pos=values["lambda_pos"],
        lambda_btl=values["lambda_btl"],
        lambda_dev=values["lambda_dev"],
        lambda_cmp=values["lambda_cmp"],
        lambda_ctl=values["lambda_ctl"],
        lambda_len=values["lambda_len"],
        lambda_cur=values["lambda_cur"],
        lambda_box=values["lambda_box"],
        **FIXED_TEMPERATURES,
    )


def sample_weights_surrogate(trial: Any) -> tuple[ProposalWeights, float, float]:
    space = search_space_surrogate()
    values: dict[str, float] = dict(CASE_FIXED_NUISANCE_IC)
    values["lambda_sdp"] = _suggest_categorical(trial, "lambda_sdp", space["lambda_sdp"])
    values["lambda_pos"] = _suggest_categorical(trial, "lambda_pos", space["lambda_pos"])
    values["lambda_dev"] = 0.0
    values["lambda_cmp"] = 0.0
    for name in _ALL_PROPOSAL_WEIGHT_FIELDS:
        values.setdefault(name, 0.0)
    weights = _weights_from_values(values)
    noise_std = _suggest_categorical(trial, "noise_std", space["noise_std"])
    return weights, noise_std, float(IC_FIXED_RUNTIME["lr"])


def sample_weights_compact(
    trial: Any,
    *,
    force_lambda_pos_zero: bool = False,
    mode: str = "cp",
) -> tuple[ProposalWeights, float, float]:
    """Sample proposal weights.

    mode:
      - ``surrogate``: tune sdp/pos/noise; force lambda_dev=lambda_cmp=0
      - ``cp``: tune sdp/pos/dev/noise; force lambda_cmp=0
    """
    if mode == "surrogate":
        if force_lambda_pos_zero:
            raise ValueError("surrogate mode requires J_pos (force_lambda_pos_zero must be False)")
        return sample_weights_surrogate(trial)

    space = search_space_compact(include_lambda_pos=not force_lambda_pos_zero)
    values: dict[str, float] = dict(CASE_FIXED_NUISANCE_IC)
    for name, choices in space.items():
        if name == "noise_std":
            continue
        values[name] = _suggest_categorical(trial, name, choices)
    if force_lambda_pos_zero:
        values["lambda_pos"] = 0.0
    values["lambda_cmp"] = 0.0
    for name in _ALL_PROPOSAL_WEIGHT_FIELDS:
        values.setdefault(name, 0.0)
    weights = _weights_from_values(values)
    noise_std = _suggest_categorical(trial, "noise_std", space["noise_std"])
    return weights, noise_std, float(IC_FIXED_RUNTIME["lr"])


def params_fingerprint_compact(
    params: dict[str, float],
    *,
    force_lambda_pos_zero: bool = False,
    mode: str = "cp",
) -> tuple:
    if mode == "surrogate":
        keys = ["lambda_sdp", "lambda_pos", "noise_std"]
    else:
        keys = ["lambda_sdp", "lambda_dev", "noise_std"]
        if not force_lambda_pos_zero:
            keys.insert(1, "lambda_pos")
    return tuple(round(float(params.get(k, 0.0)), 12) for k in keys)


def weights_from_params_compact(
    params: dict[str, Any],
    *,
    force_lambda_pos_zero: bool = False,
) -> tuple[ProposalWeights, float, float]:
    values = dict(CASE_FIXED_NUISANCE_IC)
    for name in _ALL_PROPOSAL_WEIGHT_FIELDS:
        if name in params:
            values[name] = float(params[name])
    values["lambda_cmp"] = float(params.get("lambda_cmp", 0.0))
    values["lambda_dev"] = float(params.get("lambda_dev", 0.0))
    if force_lambda_pos_zero:
        values["lambda_pos"] = 0.0
    for name in _ALL_PROPOSAL_WEIGHT_FIELDS:
        values.setdefault(name, 0.0)
    weights = _weights_from_values(values)
    return weights, float(params["noise_std"]), float(params.get("lr", IC_FIXED_RUNTIME["lr"]))


def arm_params(arm_id: str, base: dict[str, float] | None = None) -> dict[str, float]:
    """Return proposal params for an arm (pos forced to 0 only if arm meta says so)."""
    if arm_id not in SURROGATE_ARMS:
        raise KeyError(f"unknown surrogate arm {arm_id!r}")
    params = dict(base or SANITY_BASE_PARAMS)
    if SURROGATE_ARMS[arm_id]["force_lambda_pos_zero"]:
        params["lambda_pos"] = 0.0
    return params


def compact_base_cfg(runner: Any, **overrides: Any) -> RepairConfig:
    cfg = RepairConfig(
        weights=ProposalWeights(
            lambda_sdp=1.0, lambda_pos=1.0, lambda_btl=0.0, lambda_dev=0.0, lambda_cmp=0.0,
        ),
        S=int(overrides.get("S", S_CHAINS)),
        K=int(overrides.get("K", K_VERIFY)),
        opt_steps=int(overrides.get("opt_steps", OPT_STEPS)),
        lr=float(IC_FIXED_RUNTIME["lr"]),
        noise_std=0.02,
        n_ctrl=int(overrides.get("n_ctrl", N_CTRL)),
        degree=3,
        mu_rg=1.0,
        mu_sw=1.0,
        t_h=0.5,
        tau_joint=runner.tau_joint,
        family_joints=runner.family_joints,
        b_pre=0.05,
        optimizer="langevin",
        r_theta=float(overrides.get("r_theta", R_THETA)),
        grad_clip_norm=float(overrides.get("grad_clip_norm", 5.0)),
        noise_anneal_final_frac=float(overrides.get("noise_anneal_final_frac", 0.3)),
        apply_fp_projection=False,
        opt_scale_xy=float(IC_FIXED_RUNTIME["opt_scale_xy"]),
        opt_scale_theta=float(IC_FIXED_RUNTIME["opt_scale_theta"]),
        init_perturb_std=float(IC_FIXED_RUNTIME["init_perturb_std"]),
        init_corr_length=float(IC_FIXED_RUNTIME["init_corr_length"]),
        verify_topk=True,
        gamma_cmp=0.0,
    )
    return cfg


def prepare_union_task(
    task: Any,
    cfg: RepairConfig,
    *,
    robot: Any,
    obj_cmodel: Any,
    fa_rt: Any,
    gf_cpu: Any,
    h_e: float,
    t_e: float,
    n_ctrl: int = N_CTRL,
) -> Any:
    """Refine task context to ``n_ctrl`` and bind ``local_cost_fn`` from ``fa_rt``."""
    cfg_n = replace(cfg, n_ctrl=int(n_ctrl))
    ctx, _diag = build_refined_task_context(
        task,
        cfg_n,
        robot=robot,
        obj_cmodel=obj_cmodel,
        fa_rt=fa_rt,
        gf_cpu=gf_cpu,
        h_e=h_e,
        t_e=t_e,
        refinement_mode="knot_insertion" if int(n_ctrl) != 8 else "uniform_refit",
        source_n_ctrl=8,
    )
    return override_task_context(task, ctx)


def pack_task_row(res: ProgressiveRepairResult) -> dict[str, Any]:
    raw = bool(res.recovered)
    clean = bool(res.clean_success)
    j_cmp = res.selected_j_cmp
    if j_cmp is None:
        j_cmp_out = float("inf")
    else:
        j_cmp_out = float(j_cmp)
    return {
        "task_id": str(res.task_id),
        "raw_recovery": raw,
        "clean_recovery": clean,
        "recovered": raw,  # alias for older aggregators
        "self_intersects": bool(res.self_intersects),
        "j_shgdp": (
            float(res.selected_j_shgdp)
            if raw and res.selected_j_shgdp is not None
            else float("inf")
        ),
        "j_dev": (
            float(res.selected_j_dev)
            if raw and res.selected_j_dev is not None
            else float("inf")
        ),
        "j_cmp": j_cmp_out,
        "n_patches_run": int(res.n_patches_run),
        "n_chains_total": int(res.n_chains_total),
        "n_verifies_total": int(res.n_verifies_total),
        "elapsed_sec": float(res.elapsed_sec),
        "final_failure_type": res.final_failure_type,
        "score_kind": SCORE_KIND,
        "empty_omega": bool(res.empty_omega),
    }


def aggregate_panel_metrics(
    per_task: Sequence[dict[str, Any]],
    *,
    bo_scales: FixedScales | None = None,
) -> dict[str, Any]:
    n = len(per_task)
    raw_flags = [bool(t.get("raw_recovery", t.get("recovered", False))) for t in per_task]
    clean_flags = [bool(t.get("clean_recovery", False)) for t in per_task]
    r_raw = recovery_rate(raw_flags) if n else 0.0
    r_clean = recovery_rate(clean_flags) if n else 0.0
    clean_rows = [t for t in per_task if t.get("clean_recovery")]
    raw_rows = [t for t in per_task if t.get("raw_recovery", t.get("recovered"))]
    si_rate = float(np.mean([bool(t.get("self_intersects")) for t in per_task])) if n else 0.0

    def _means(rows: list[dict[str, Any]]) -> tuple[float, float, float]:
        if not rows:
            return float("inf"), float("inf"), float("inf")
        j = np.asarray([float(t["j_shgdp"]) for t in rows], dtype=np.float64)
        d = np.asarray([float(t["j_dev"]) for t in rows], dtype=np.float64)
        c = np.asarray([float(t["j_cmp"]) for t in rows], dtype=np.float64)
        c = np.where(np.isfinite(c), c, np.nan)
        mean_c = float(np.nanmean(c)) if np.isfinite(c).any() else float("inf")
        return float(np.mean(j)), float(np.mean(d)), mean_c

    mean_j_c, mean_d_c, mean_c_c = _means(clean_rows)
    mean_j_r, mean_d_r, mean_c_r = _means(raw_rows)
    j_scale = 1.0 if bo_scales is None else max(float(bo_scales.j_scale), 1e-12)
    d_scale = 1.0 if bo_scales is None else max(float(bo_scales.dev_scale), 1e-12)
    return {
        "R_raw": float(r_raw),
        "R_clean": float(r_clean),
        "R_5": float(r_raw),  # gate key alias: raw hard-pass recovery
        "n_raw": int(sum(raw_flags)),
        "n_clean": int(sum(clean_flags)),
        "n_tasks": int(n),
        "self_intersect_rate": float(si_rate),
        "mean_j_shgdp_clean": mean_j_c,
        "mean_j_dev_clean": mean_d_c,
        "mean_j_cmp_clean": mean_c_c,
        "mean_j_shgdp_raw": mean_j_r,
        "mean_j_dev_raw": mean_d_r,
        "mean_j_cmp_raw": mean_c_r,
        # Primary reporting / Pareto axes use raw-recovered subset.
        "mean_j_shgdp_rec": mean_j_r,
        "mean_j_dev_rec": mean_d_r,
        "mean_j_cmp_rec": mean_c_r,
        "mean_j_shgdp_rec_n": mean_j_r / j_scale if np.isfinite(mean_j_r) else float("inf"),
        "mean_j_dev_rec_n": mean_d_r / d_scale if np.isfinite(mean_d_r) else float("inf"),
        "recovered_task_ids": [str(t["task_id"]) for t in raw_rows],
        "raw_recovered_task_ids": [str(t["task_id"]) for t in raw_rows],
        "clean_recovered_task_ids": [str(t["task_id"]) for t in clean_rows],
        "per_task": list(per_task),
        "mean_elapsed_sec": float(np.mean([float(t.get("elapsed_sec", 0.0)) for t in per_task])) if n else 0.0,
        "total_elapsed_sec": float(np.sum([float(t.get("elapsed_sec", 0.0)) for t in per_task])) if n else 0.0,
    }


def outcomes_from_per_task(per_task: Sequence[dict[str, Any]]) -> list[TaskOutcome]:
    outs: list[TaskOutcome] = []
    for t in per_task:
        ok = bool(t.get("raw_recovery", t.get("recovered", False)))
        outs.append(TaskOutcome(
            str(t["task_id"]),
            ok,
            float(t["j_shgdp"]) if ok else float("inf"),
            float(t["j_dev"]) if ok else float("inf"),
            selected_is_initial=False,
            j_cmp=float(t["j_cmp"]) if ok and np.isfinite(float(t["j_cmp"])) else float("inf"),
        ))
    return outs


def build_stage2_objective_points_raw(
    stage2_rows: Sequence[dict[str, Any]],
) -> list[ObjectivePoint]:
    points: list[ObjectivePoint] = []
    for row in stage2_rows:
        metrics = row["metrics"]
        r_raw = float(metrics.get("R_raw", metrics.get("R_5", 0.0)))
        points.append(ObjectivePoint(
            config_id=str(row["config_id"]),
            f1=float(metrics["mean_j_shgdp_rec_n"]),
            f2=float(metrics["mean_j_dev_rec_n"]),
            meta={
                "R_5": r_raw,
                "R_raw": r_raw,
                "R_clean": float(metrics.get("R_clean", 0.0)),
                "fingerprint": row.get("fingerprint"),
                "params": row.get("params"),
                "recovered_task_ids": list(metrics.get("recovered_task_ids", [])),
                "raw_j": float(metrics["mean_j_shgdp_rec"]),
                "raw_d": float(metrics["mean_j_dev_rec"]),
                "mean_j_cmp": float(metrics.get("mean_j_cmp_rec", float("inf"))),
                "self_intersect_rate": float(metrics.get("self_intersect_rate", 0.0)),
            },
        ))
    return points


# Compat aliases (old clean-gated names now point to raw).
build_stage2_objective_points_clean = build_stage2_objective_points_raw


def freeze_knee_raw(
    stage2_rows: Sequence[dict[str, Any]],
    *,
    tolerance: float = RECOVERY_GATE_TOLERANCE,
) -> dict[str, Any]:
    """Raw hard-pass recovery gate + 2D Pareto + utopia knee (J_shgdp, J_dev)."""
    points = build_stage2_objective_points_raw(stage2_rows)
    gated = apply_near_best_gate(points, r5_key="R_raw", tolerance=tolerance)
    front = pareto_front_2d(gated)
    knee = knee_utopia(front, r5_key="R_raw")
    if knee is None:
        pool = gated if gated else list(points)
        if pool:
            knee = max(
                pool,
                key=lambda p: (
                    float((p.meta or {}).get("R_raw", -1.0)),
                    str((p.meta or {}).get("fingerprint", p.config_id)),
                ),
            )
            front = [knee]

    ep_pool = front if front else gated
    conn_end = min(ep_pool, key=lambda p: (p.f1, p.f2, p.config_id)) if ep_pool else None
    preserve_end = min(ep_pool, key=lambda p: (p.f2, p.f1, p.config_id)) if ep_pool else None

    paired = []
    for i in range(len(front)):
        for j in range(i + 1, len(front)):
            a, b = front[i], front[j]
            row_a = next(r for r in stage2_rows if str(r["config_id"]) == a.config_id)
            row_b = next(r for r in stage2_rows if str(r["config_id"]) == b.config_id)
            per_a = [t for t in row_a["metrics"]["per_task"] if t.get("raw_recovery", t.get("recovered"))]
            per_b = [t for t in row_b["metrics"]["per_task"] if t.get("raw_recovery", t.get("recovered"))]
            paired.append({
                "a": a.config_id,
                "b": b.config_id,
                **paired_common_recovered(
                    [t["task_id"] for t in per_a],
                    [t["j_shgdp"] for t in per_a],
                    [t["j_dev"] for t in per_a],
                    [t["task_id"] for t in per_b],
                    [t["j_shgdp"] for t in per_b],
                    [t["j_dev"] for t in per_b],
                ),
            })

    def _row(cid: str | None) -> dict[str, Any] | None:
        if cid is None:
            return None
        return next(r for r in stage2_rows if str(r["config_id"]) == cid)

    knee_row = _row(None if knee is None else knee.config_id)
    gated_ids = [p.config_id for p in gated]
    front_ids = [p.config_id for p in front]
    all_ids = [str(r["config_id"]) for r in stage2_rows]
    return {
        "n_stage2": len(stage2_rows),
        "n_gated": len(gated),
        "n_pareto": len(front),
        "gate_tolerance": float(tolerance),
        "gate_metric": "R_raw",
        "gated_config_ids": gated_ids,
        "gate_out_config_ids": [cid for cid in all_ids if cid not in set(gated_ids)],
        "pareto_config_ids": front_ids,
        "dominated_config_ids": [cid for cid in gated_ids if cid not in set(front_ids)],
        "knee_config_id": None if knee is None else knee.config_id,
        "connectivity_endpoint_id": None if conn_end is None else conn_end.config_id,
        "preserve_endpoint_id": None if preserve_end is None else preserve_end.config_id,
        "knee": knee_row,
        "connectivity_endpoint": _row(None if conn_end is None else conn_end.config_id),
        "preserve_endpoint": _row(None if preserve_end is None else preserve_end.config_id),
        "paired_sensitivity": paired,
        "ideal_distances": {
            p.config_id: float(d)
            for p, d in zip(front, ideal_distances(front))
        },
    }


freeze_knee_clean = freeze_knee_raw


def select_ablation_winner(arm_summaries: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Pick winning surrogate under Connectivity--Preserve: max R_raw, then raw quality."""
    if not arm_summaries:
        raise ValueError("empty ablation summaries")

    def key(s: dict[str, Any]) -> tuple:
        m = s["metrics"]
        return (
            -float(m.get("R_raw", 0.0)),
            float(m.get("mean_j_shgdp_raw", m.get("mean_j_shgdp_rec", float("inf")))),
            float(m.get("mean_j_dev_raw", m.get("mean_j_dev_rec", float("inf")))),
            float(m.get("total_elapsed_sec", float("inf"))),
            str(s.get("arm_id", "")),
        )

    winner = min(arm_summaries, key=key)
    ranked = sorted(arm_summaries, key=key)
    close = False
    if len(ranked) >= 2:
        r0 = float(ranked[0]["metrics"]["R_raw"])
        r1 = float(ranked[1]["metrics"]["R_raw"])
        close = abs(r0 - r1) <= (1.0 / 13.0 + 1e-12)
    return {
        "winner_arm_id": str(winner["arm_id"]),
        "winner": winner,
        "ranked_arm_ids": [str(s["arm_id"]) for s in ranked],
        "results_close": bool(close),
        "selection_rule": "max R_raw, then min mean J_shgdp_raw, then min J_dev_raw, then runtime",
    }


def select_cmp_weight(
    sweep_rows: Sequence[dict[str, Any]],
    *,
    baseline_lambda_cmp: float = 0.0,
    recovery_tol: float = 1.0 / 13.0,
    quality_tol_frac: float = 0.05,
) -> dict[str, Any]:
    """Pick smallest lambda_cmp that does not clearly hurt R_raw / CP metrics vs baseline."""
    if not sweep_rows:
        raise ValueError("empty cmp sweep rows")
    by_l = {float(r["params"]["lambda_cmp"]): r for r in sweep_rows}
    if baseline_lambda_cmp not in by_l:
        baseline_lambda_cmp = min(by_l.keys(), key=lambda x: abs(x - baseline_lambda_cmp))
    base = by_l[baseline_lambda_cmp]
    base_m = base["metrics"]
    base_r = float(base_m["R_raw"])
    base_j = float(base_m.get("mean_j_shgdp_raw", base_m.get("mean_j_shgdp_rec", float("inf"))))
    base_d = float(base_m.get("mean_j_dev_raw", base_m.get("mean_j_dev_rec", float("inf"))))

    accepted: list[dict[str, Any]] = []
    for lam in sorted(by_l.keys()):
        row = by_l[lam]
        m = row["metrics"]
        r = float(m["R_raw"])
        j = float(m.get("mean_j_shgdp_raw", m.get("mean_j_shgdp_rec", float("inf"))))
        d = float(m.get("mean_j_dev_raw", m.get("mean_j_dev_rec", float("inf"))))
        ok_r = r + 1e-12 >= base_r - recovery_tol
        ok_j = (not np.isfinite(base_j)) or (not np.isfinite(j)) or j <= base_j * (1.0 + quality_tol_frac) + 1e-9
        ok_d = (not np.isfinite(base_d)) or (not np.isfinite(d)) or d <= base_d * (1.0 + quality_tol_frac) + 1e-9
        accepted.append({
            "lambda_cmp": lam,
            "accepted": bool(ok_r and ok_j and ok_d),
            "ok_recovery": bool(ok_r),
            "ok_j_shgdp": bool(ok_j),
            "ok_j_dev": bool(ok_d),
            "metrics": {
                "R_raw": r,
                "mean_j_shgdp_raw": j,
                "mean_j_dev_raw": d,
                "mean_j_cmp_raw": float(m.get("mean_j_cmp_raw", m.get("mean_j_cmp_rec", float("inf")))),
                "self_intersect_rate": float(m.get("self_intersect_rate", 0.0)),
            },
        })

    # Prefer smallest positive accepted; else baseline 0.
    positive_ok = [a for a in accepted if a["accepted"] and a["lambda_cmp"] > 0.0]
    if positive_ok:
        chosen = min(positive_ok, key=lambda a: a["lambda_cmp"])
    else:
        chosen = next(a for a in accepted if abs(a["lambda_cmp"] - baseline_lambda_cmp) < 1e-12)

    return {
        "chosen_lambda_cmp": float(chosen["lambda_cmp"]),
        "baseline_lambda_cmp": float(baseline_lambda_cmp),
        "selection_rule": (
            "smallest lambda_cmp>0 that keeps R_raw within tol and "
            "J_shgdp/J_dev within quality_tol_frac of baseline; else 0"
        ),
        "recovery_tol": float(recovery_tol),
        "quality_tol_frac": float(quality_tol_frac),
        "candidates": accepted,
        "chosen_row": by_l[float(chosen["lambda_cmp"])],
    }


def primary_panel_ids() -> tuple[str, ...]:
    return PRIMARY_PANEL


__all__ = [
    "PROTOCOL_TAG",
    "N_CTRL",
    "CUT_WINDOW",
    "MAX_PATCHES",
    "S_CHAINS",
    "K_VERIFY",
    "OPT_STEPS",
    "R_THETA",
    "STAGE1_UNIQUE_COMPACT",
    "STAGE2_DIVERSE_COMPACT",
    "SURROGATE_UNIQUE_COMPACT",
    "SURROGATE_VERIFY_TOP",
    "CMP_SCREEN_N_TASKS",
    "LAMBDA_CMP_GRID_COMPACT",
    "SANITY_BASE_PARAMS",
    "ABLATION_BASE_PARAMS",
    "SURROGATE_ARM_IDS",
    "SURROGATE_ARMS",
    "search_space_surrogate",
    "search_space_cp",
    "search_space_compact",
    "sample_weights_surrogate",
    "sample_weights_compact",
    "params_fingerprint_compact",
    "weights_from_params_compact",
    "arm_params",
    "compact_base_cfg",
    "prepare_union_task",
    "pack_task_row",
    "run_union_repair_one",
    "aggregate_panel_metrics",
    "outcomes_from_per_task",
    "build_stage2_objective_points_raw",
    "build_stage2_objective_points_clean",
    "freeze_knee_raw",
    "freeze_knee_clean",
    "select_ablation_winner",
    "select_cmp_weight",
    "primary_panel_ids",
    "bo_proxy_stage1_ic",
    "evaluate_trial_stage1_ic",
    "select_stage2_candidates_from_stage1",
    "selection_scales_from_fixed",
]


def run_union_repair_one(
    task: Any,
    cfg: RepairConfig,
    *,
    robot: Any,
    obj_cmodel: Any,
    fa_rt: Any,
    gf_cpu: Any,
    h_e: float,
    t_e: float,
    weights: ProposalWeights,
    noise_std: float,
    lr: float,
    seed_base: int = 0,
    n_ctrl: int = N_CTRL,
    cut_window: int = CUT_WINDOW,
    max_patches: int = MAX_PATCHES,
) -> ProgressiveRepairResult:
    work = prepare_union_task(
        task, cfg,
        robot=robot, obj_cmodel=obj_cmodel, fa_rt=fa_rt, gf_cpu=gf_cpu,
        h_e=h_e, t_e=t_e, n_ctrl=n_ctrl,
    )
    cfg_n = replace(
        cfg,
        n_ctrl=int(n_ctrl),
        weights=weights,
        noise_std=float(noise_std),
        lr=float(lr),
        verify_topk=True,
    )
    return progressive_repair_ic(
        work,
        cfg_n,
        robot=robot,
        obj_cmodel=obj_cmodel,
        fa_rt=fa_rt,
        gf_cpu=gf_cpu,
        h_e=h_e,
        t_e=t_e,
        mode="union_regions",
        max_patches=int(max_patches),
        seed_base=int(seed_base),
        cut_window=int(cut_window),
        noise_std=float(noise_std),
        lr=float(lr),
        k_verify=int(cfg_n.K),
        use_cut_btl=False,
    )
