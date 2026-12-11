"""IC-only two-stage BO for initially-infeasible trajectory repair.

Protocol ``j_shgdp_v6_ic_pareto``:
  Stage 1: Langevin only, weight-independent dual surrogate
           (mean normalized J_esdp+J_pos, mean normalized J_dev).
  Stage 2: K=5 HG-DP verification, recovery-gated Pareto + utopia knee.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Sequence

import numpy as np
import torch

from experiment.protocol_v2.bo_objectives import FixedScales, SurrogateOutcome, TaskOutcome
from experiment.protocol_v2.bo_v2 import FIXED_TEMPERATURES, CalibrationTask, _ALL_PROPOSAL_WEIGHT_FIELDS
from experiment.protocol_v2.bspline import evaluate_bspline_torch
from experiment.protocol_v2.pareto_utils import (
    ObjectivePoint,
    apply_near_best_gate,
    ideal_distances,
    knee_utopia,
    paired_common_recovered,
    pareto_front_2d,
    recovery_rate,
    select_diverse,
)
from experiment.protocol_v2.proposal import ComponentScales, ProposalWeights, compute_j_pr
from experiment.protocol_v2.repair_v2 import RepairConfig, repair_trajectory_v2
from experiment.protocol_v2.selection import SelectionScales

CASE_IC = "infeasible_connectivity"

LAMBDA_ESDP_GRID = (0.25, 0.5, 1.0, 2.0, 3.0)
LAMBDA_POS_GRID = (0.25, 0.5, 1.0, 2.0, 4.0)
LAMBDA_DEV_GRID_IC = (0.0, 0.01, 0.025, 0.05, 0.1)
NOISE_STD_GRID = (0.0, 0.01, 0.03, 0.05, 0.10)

CASE_SEARCH_SPACE_IC: dict[str, tuple[float, ...]] = {
    "lambda_sdp": LAMBDA_ESDP_GRID,
    "lambda_pos": LAMBDA_POS_GRID,
    "lambda_dev": LAMBDA_DEV_GRID_IC,
    "noise_std": NOISE_STD_GRID,
}

CASE_FIXED_NUISANCE_IC: dict[str, float] = dict(
    lambda_btl=0.0,
    lambda_cmp=0.0,
    lambda_ctl=0.0,
    lambda_len=0.0,
    lambda_cur=0.0,
    lambda_box=0.0,
)

IC_FIXED_RUNTIME = dict(
    lr=0.02,
    init_corr_length=3.0,
    init_perturb_std=0.1,
    opt_scale_xy=0.05,
    opt_scale_theta=0.3,
)

STAGE1_UNIQUE_TARGET = 80
STAGE2_DIVERSE_TOP = 12
RECOVERY_GATE_TOLERANCE = 1.0 / 30.0


def _suggest_categorical(trial: Any, name: str, choices: Sequence[float]) -> float:
    idx = trial.suggest_int(f"{name}_idx", 0, len(choices) - 1)
    value = float(choices[idx])
    trial.set_user_attr(name, value)
    return value


def sample_weights_ic(trial: Any) -> tuple[ProposalWeights, float, float]:
    values: dict[str, float] = dict(CASE_FIXED_NUISANCE_IC)
    for name, choices in CASE_SEARCH_SPACE_IC.items():
        if name == "noise_std":
            continue
        values[name] = _suggest_categorical(trial, name, choices)
    for name in _ALL_PROPOSAL_WEIGHT_FIELDS:
        values.setdefault(name, 0.0)
    weights = ProposalWeights(
        lambda_sdp=values["lambda_sdp"],
        lambda_pos=values["lambda_pos"],
        lambda_btl=values["lambda_btl"],
        lambda_dev=values["lambda_dev"],
        lambda_cmp=0.0,
        lambda_ctl=values["lambda_ctl"],
        lambda_len=values["lambda_len"],
        lambda_cur=values["lambda_cur"],
        lambda_box=values["lambda_box"],
        **FIXED_TEMPERATURES,
    )
    noise_std = _suggest_categorical(trial, "noise_std", CASE_SEARCH_SPACE_IC["noise_std"])
    return weights, noise_std, float(IC_FIXED_RUNTIME["lr"])


def params_fingerprint_ic(params: dict[str, float]) -> tuple:
    keys = ("lambda_sdp", "lambda_pos", "lambda_dev", "noise_std")
    return tuple(round(float(params.get(k, 0.0)), 12) for k in keys)


def weights_from_params_ic(params: dict[str, Any]) -> tuple[ProposalWeights, float, float]:
    values = dict(CASE_FIXED_NUISANCE_IC)
    for name in _ALL_PROPOSAL_WEIGHT_FIELDS:
        if name in params:
            values[name] = float(params[name])
    values["lambda_cmp"] = float(params.get("lambda_cmp", 0.0))
    for name in _ALL_PROPOSAL_WEIGHT_FIELDS:
        values.setdefault(name, 0.0)
    weights = ProposalWeights(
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
    return weights, float(params["noise_std"]), float(params.get("lr", IC_FIXED_RUNTIME["lr"]))


def serialize_search_space_ic() -> dict[str, Any]:
    return {
        "case": CASE_IC,
        "grids": {k: list(v) for k, v in CASE_SEARCH_SPACE_IC.items()},
        "fixed_nuisance": dict(CASE_FIXED_NUISANCE_IC),
        "fixed_runtime": dict(IC_FIXED_RUNTIME),
        "stage1_unique_target": STAGE1_UNIQUE_TARGET,
        "stage2_diverse_top": STAGE2_DIVERSE_TOP,
        "recovery_gate_tolerance": RECOVERY_GATE_TOLERANCE,
    }


def selection_scales_from_fixed(bo_scales: FixedScales, component: ComponentScales | None) -> SelectionScales:
    cmp_scale = float(component.scale_cmp) if component is not None else 1.0
    return SelectionScales(
        j_scale=float(bo_scales.j_scale),
        dev_scale=float(bo_scales.dev_scale),
        cmp_scale=cmp_scale,
    )


def _interior_delta(ctrl0: torch.Tensor, delta: torch.Tensor, mask: np.ndarray) -> torch.Tensor:
    offset = torch.zeros_like(ctrl0)
    idx = torch.as_tensor(np.flatnonzero(np.asarray(mask, dtype=bool)), dtype=torch.long)
    if idx.numel() > 0:
        offset = offset.clone()
        offset[idx] = delta.reshape(-1, 3).to(device=ctrl0.device, dtype=ctrl0.dtype)
    return offset


def _normalized_terms_from_proposal(
    task: CalibrationTask,
    cfg: RepairConfig,
    best_delta: torch.Tensor,
    best_s_values: torch.Tensor,
) -> tuple[float, float, float]:
    """Return (conn_n, dev_n, j_cmp) with unit weights / calibration scales."""
    ctx = task.context
    assert ctx is not None
    p_bar = evaluate_bspline_torch(
        ctx.ctrl0 + _interior_delta(ctx.ctrl0, best_delta, ctx.interior_mask),
        best_s_values,
        degree=cfg.degree,
    )
    scales = cfg.scales or ComponentScales(1.0, 1.0, 1.0, cfg.b_pre, 1.0)
    n_int = int(ctx.interior_mask.sum())
    delta = best_delta.reshape(n_int, 3)
    _, terms = compute_j_pr(
        p_bar, best_s_values, ctx.local_cost_fn, ctx.action_matrix,
        ctx.ctrl0, delta,
        ProposalWeights(
            lambda_sdp=1.0, lambda_pos=1.0, lambda_btl=0.0, lambda_dev=0.0, lambda_cmp=0.0,
            **FIXED_TEMPERATURES,
        ),
        scales=scales,
        r_theta=cfg.r_theta,
        interior_free_mask=ctx.interior_mask,
        dbs_ref=ctx.dbs_ref,
        mode_index=ctx.mode_index, mu_rg=cfg.mu_rg, mu_sw=cfg.mu_sw,
    )
    conn_n = float(terms.j_sdp_n) + float(terms.j_pos_n)
    return conn_n, float(terms.j_dev_n), float(terms.j_cmp)


def evaluate_trial_stage1_ic(
    robot: Any,
    obj_cmodel: Any,
    fa_rt: Any,
    grasp_feat_cpu: torch.Tensor,
    h_e: float,
    t_e: float,
    tasks: list[CalibrationTask],
    base_cfg: RepairConfig,
    weights: ProposalWeights,
    noise_std: float,
    lr: float,
) -> list[SurrogateOutcome]:
    """Langevin-only Stage-1; returns weight-independent normalized outcomes."""
    cfg = replace(
        base_cfg,
        weights=weights,
        noise_std=noise_std,
        lr=lr,
        verify_topk=False,
        init_corr_length=float(IC_FIXED_RUNTIME["init_corr_length"]),
        init_perturb_std=float(IC_FIXED_RUNTIME["init_perturb_std"]),
    )
    outcomes: list[SurrogateOutcome] = []
    for task in tasks:
        out = repair_trajectory_v2(
            robot, obj_cmodel, task.grasp_by_id, task.grasp_ids, task.initial_se2,
            task.pos0, task.rot0, fa_rt, grasp_feat_cpu, h_e, t_e, "connectivity", cfg,
            precomputed=task.context,
        )
        best = out.proposal_results[0] if out.proposal_results else None
        if best is None:
            outcomes.append(SurrogateOutcome(
                task.task_id, float("inf"), float("inf"), float("inf"), float("inf"), False,
            ))
            continue
        conn_n, dev_n, j_cmp = _normalized_terms_from_proposal(
            task, cfg, best.delta, best.s_values,
        )
        # connectivity0 unused for IC dual means; keep for SurrogateOutcome schema.
        outcomes.append(SurrogateOutcome(
            task_id=task.task_id,
            connectivity=conn_n,
            connectivity0=0.0,
            dev=dev_n,
            j_cmp=j_cmp,
            improved=False,
        ))
    return outcomes


def bo_proxy_stage1_ic(outcomes: Sequence[SurrogateOutcome]) -> tuple[float, float]:
    """Weight-independent Stage-1 dual objectives (minimize, minimize)."""
    if not outcomes:
        raise ValueError("calibration outcomes must be non-empty")
    conn = np.asarray([o.connectivity for o in outcomes], dtype=np.float64)
    dev = np.asarray([o.dev for o in outcomes], dtype=np.float64)
    # Non-finite -> large penalty so Optuna / ranking never treats them as ideal.
    conn = np.where(np.isfinite(conn), conn, 1e6)
    dev = np.where(np.isfinite(dev), dev, 1e6)
    return float(np.mean(conn)), float(np.mean(dev))


def evaluate_trial_stage2_ic(
    robot: Any,
    obj_cmodel: Any,
    fa_rt: Any,
    grasp_feat_cpu: torch.Tensor,
    h_e: float,
    t_e: float,
    tasks: list[CalibrationTask],
    base_cfg: RepairConfig,
    weights: ProposalWeights,
    noise_std: float,
    lr: float,
) -> list[TaskOutcome]:
    """Full HG-DP verification with weight-consistent IC selection.

    Releases Python references aggressively after each task. Native HG-DP /
    collision memory may still accumulate; Stage-2 CLI should evaluate each
    config in a short-lived subprocess so the OS reclaims that memory.
    """
    import gc

    cfg = replace(
        base_cfg,
        weights=weights,
        noise_std=noise_std,
        lr=lr,
        verify_topk=True,
        init_corr_length=float(IC_FIXED_RUNTIME["init_corr_length"]),
        init_perturb_std=float(IC_FIXED_RUNTIME["init_perturb_std"]),
    )
    outcomes: list[TaskOutcome] = []
    for task in tasks:
        out = repair_trajectory_v2(
            robot, obj_cmodel, task.grasp_by_id, task.grasp_ids, task.initial_se2,
            task.pos0, task.rot0, fa_rt, grasp_feat_cpu, h_e, t_e, "connectivity", cfg,
            precomputed=task.context,
        )
        if out.initial_hard_pass:
            # Calibration filter should exclude these; treat as non-recovered.
            outcomes.append(TaskOutcome(
                task.task_id, False, float("inf"), float("inf"),
                selected_is_initial=False, j_cmp=float("inf"),
            ))
        else:
            sel = out.selection
            if sel.ok and sel.selected is not None and not sel.selected.is_initial:
                outcomes.append(TaskOutcome(
                    task.task_id,
                    True,
                    float(sel.selected.j_shgdp),
                    float(sel.selected.dev),
                    selected_is_initial=False,
                    j_cmp=float(sel.selected.j_cmp),
                ))
            else:
                outcomes.append(TaskOutcome(
                    task.task_id, False, float("inf"), float("inf"),
                    selected_is_initial=False, j_cmp=float("inf"),
                ))
        # Drop large proposal / top-k tensors before the next task.
        del out
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return outcomes


def stage2_metrics(
    outcomes: Sequence[TaskOutcome],
    scales: FixedScales,
) -> dict[str, Any]:
    """Verified metrics for one IC weight configuration."""
    flags = [bool(o.recovered_or_selected) for o in outcomes]
    r5 = recovery_rate(flags)
    recovered = [o for o in outcomes if o.recovered_or_selected]
    rec_ids = [o.task_id for o in recovered]
    if recovered:
        j = np.asarray([o.j_shgdp for o in recovered], dtype=np.float64)
        d = np.asarray([o.dev for o in recovered], dtype=np.float64)
        c = np.asarray([o.j_cmp for o in recovered], dtype=np.float64)
        mean_j = float(np.mean(j))
        mean_d = float(np.mean(d))
        mean_c = float(np.mean(c))
        mean_j_n = float(np.mean(j / max(float(scales.j_scale), 1e-12)))
        mean_d_n = float(np.mean(d / max(float(scales.dev_scale), 1e-12)))
    else:
        mean_j = mean_d = mean_c = float("inf")
        mean_j_n = mean_d_n = float("inf")
    return {
        "R_5": r5,
        "n_recovered": len(recovered),
        "n_tasks": len(outcomes),
        "mean_j_shgdp_rec": mean_j,
        "mean_j_dev_rec": mean_d,
        "mean_j_cmp_rec": mean_c,
        "mean_j_shgdp_rec_n": mean_j_n,
        "mean_j_dev_rec_n": mean_d_n,
        "recovered_task_ids": rec_ids,
        "per_task": [
            {
                "task_id": o.task_id,
                "recovered": bool(o.recovered_or_selected),
                "j_shgdp": float(o.j_shgdp),
                "j_dev": float(o.dev),
                "j_cmp": float(o.j_cmp),
            }
            for o in outcomes
        ],
    }


def build_stage2_objective_points(stage2_rows: Sequence[dict[str, Any]]) -> list[ObjectivePoint]:
    points: list[ObjectivePoint] = []
    for row in stage2_rows:
        metrics = row["metrics"]
        points.append(ObjectivePoint(
            config_id=str(row["config_id"]),
            f1=float(metrics["mean_j_shgdp_rec_n"]),
            f2=float(metrics["mean_j_dev_rec_n"]),
            meta={
                "R_5": float(metrics["R_5"]),
                "fingerprint": row.get("fingerprint"),
                "params": row.get("params"),
                "recovered_task_ids": list(metrics.get("recovered_task_ids", [])),
                "raw_j": float(metrics["mean_j_shgdp_rec"]),
                "raw_d": float(metrics["mean_j_dev_rec"]),
            },
        ))
    return points


def select_stage2_candidates_from_stage1(
    stage1_rows: Sequence[dict[str, Any]],
    *,
    k: int = STAGE2_DIVERSE_TOP,
) -> list[dict[str, Any]]:
    """Pick diverse Stage-2 candidates from Stage-1 dual-objective rows."""
    points = [
        ObjectivePoint(
            config_id=str(r["config_id"]),
            f1=float(r["F_conn_surr"]),
            f2=float(r["F_pre_surr"]),
            meta={"row": r, "fingerprint": r.get("fingerprint")},
        )
        for r in stage1_rows
    ]
    chosen = select_diverse(points, k)
    out = []
    for p in chosen:
        row = dict((p.meta or {})["row"])
        row["stage2_select_reason"] = "diverse_nondominated_or_ideal_fill"
        out.append(row)
    return out


def freeze_knee_from_stage2(
    stage2_rows: Sequence[dict[str, Any]],
    *,
    tolerance: float = RECOVERY_GATE_TOLERANCE,
) -> dict[str, Any]:
    """Apply recovery gate + Pareto + utopia knee; return decision blob."""
    points = build_stage2_objective_points(stage2_rows)
    gated = apply_near_best_gate(points, tolerance=tolerance)
    front = pareto_front_2d(gated)
    # If every config fails recovery, objectives are +inf and the 2D front is
    # empty; fall back to the highest-R_5 gated (or all) configuration.
    knee = knee_utopia(front)
    if knee is None:
        pool = gated if gated else list(points)
        if pool:
            knee = max(
                pool,
                key=lambda p: (
                    float((p.meta or {}).get("R_5", -1.0)),
                    str((p.meta or {}).get("fingerprint", p.config_id)),
                ),
            )
            front = [knee]
    # Paired sensitivity on every Pareto pair.
    paired = []
    for i in range(len(front)):
        for j in range(i + 1, len(front)):
            a, b = front[i], front[j]
            a_ids = list((a.meta or {}).get("recovered_task_ids", []))
            b_ids = list((b.meta or {}).get("recovered_task_ids", []))
            # Recover per-task metrics from stage2 rows.
            row_a = next(r for r in stage2_rows if str(r["config_id"]) == a.config_id)
            row_b = next(r for r in stage2_rows if str(r["config_id"]) == b.config_id)
            per_a = row_a["metrics"]["per_task"]
            per_b = row_b["metrics"]["per_task"]
            a_rec = [t for t in per_a if t["recovered"]]
            b_rec = [t for t in per_b if t["recovered"]]
            paired.append({
                "a": a.config_id,
                "b": b.config_id,
                **paired_common_recovered(
                    [t["task_id"] for t in a_rec],
                    [t["j_shgdp"] for t in a_rec],
                    [t["j_dev"] for t in a_rec],
                    [t["task_id"] for t in b_rec],
                    [t["j_shgdp"] for t in b_rec],
                    [t["j_dev"] for t in b_rec],
                ),
            })
    knee_row = None
    if knee is not None:
        knee_row = next(r for r in stage2_rows if str(r["config_id"]) == knee.config_id)
    return {
        "n_stage2": len(stage2_rows),
        "n_gated": len(gated),
        "n_pareto": len(front),
        "gate_tolerance": float(tolerance),
        "gated_config_ids": [p.config_id for p in gated],
        "pareto_config_ids": [p.config_id for p in front],
        "knee_config_id": None if knee is None else knee.config_id,
        "knee": knee_row,
        "paired_sensitivity": paired,
        "ideal_distances": {
            p.config_id: float(d)
            for p, d in zip(front, ideal_distances(front))
        },
    }
