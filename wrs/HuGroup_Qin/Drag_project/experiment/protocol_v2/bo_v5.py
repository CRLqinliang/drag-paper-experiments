"""Two-stage BO for FP/FC with ``J_cmp`` (protocol ``j_shgdp_v5_cmp_twostage``).

OBSOLETE for the paper protocol: use ``bo_ic.py`` / ``run_bo_ic.py`` instead.
This module is retained only for diagnostic FP/FC reruns.

Stage 1: Langevin proposals only (``verify_topk=False``), weight-independent
surrogate proxy. Stage 2: HG-DP verification of the top unique Stage-1
parameter configurations on the full calibration set.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Sequence

import numpy as np
import torch

# Keep the legacy FP/FC protocol string even though repair_v2 bumped to v6.
PROTOCOL_VERSION_V5 = "j_shgdp_v5_cmp_twostage"

from experiment.protocol_v2.bo_objectives import (
    DEFAULT_GAMMA_CMP_PROXY,
    FixedScales,
    SurrogateOutcome,
    TaskOutcome,
    bo_objective_fc_verified,
    bo_objective_fixed_scale,
    default_eps_t,
)
from experiment.protocol_v2.bo_v2 import (
    FIXED_TEMPERATURES,
    CalibrationTask,
    _ALL_PROPOSAL_WEIGHT_FIELDS,
)
from experiment.protocol_v2.bspline import evaluate_bspline_torch
from experiment.protocol_v2.proposal import (
    ComponentScales,
    ProposalWeights,
    compute_j_pr,
)
from experiment.protocol_v2.repair_v2 import RepairConfig, repair_trajectory_v2

# Categorical grids from the experimental plan.
LAMBDA_ESDP_GRID = (0.25, 0.5, 1.0, 2.0, 3.0)
LAMBDA_POS_GRID = (0.25, 0.5, 1.0, 2.0, 4.0)
NOISE_STD_GRID = (0.0, 0.01, 0.03, 0.05, 0.10)
LAMBDA_DEV_GRID_FP = (0.05, 0.10, 0.25, 0.50, 1.0, 2.0)
LAMBDA_CMP_GRID_FC = (0.025, 0.05, 0.10, 0.15, 0.25)

CASE_SEARCH_SPACE_V5: dict[str, dict[str, tuple[float, ...]]] = {
    "feasible_preserve": {
        "lambda_sdp": LAMBDA_ESDP_GRID,
        "lambda_pos": LAMBDA_POS_GRID,
        "lambda_dev": LAMBDA_DEV_GRID_FP,
        "noise_std": NOISE_STD_GRID,
    },
    "feasible_connectivity": {
        "lambda_sdp": LAMBDA_ESDP_GRID,
        "lambda_pos": LAMBDA_POS_GRID,
        "lambda_cmp": LAMBDA_CMP_GRID_FC,
        "noise_std": NOISE_STD_GRID,
    },
}

CASE_FIXED_NUISANCE_V5: dict[str, dict[str, float]] = {
    "feasible_preserve": dict(
        lambda_btl=0.0, lambda_cmp=0.0, lambda_ctl=0.0,
        lambda_len=0.0, lambda_cur=0.0, lambda_box=0.0,
    ),
    "feasible_connectivity": dict(
        lambda_btl=0.0, lambda_dev=0.0, lambda_ctl=0.0,
        # Structure weights for J_cmp: unit length/turn when lambda_cmp > 0.
        lambda_len=1.0, lambda_cur=1.0, lambda_box=0.0,
    ),
}

V5_FIXED_RUNTIME = dict(
    lr=0.02,
    init_corr_length=3.0,
    init_perturb_std=0.1,
    opt_scale_xy=0.05,
    opt_scale_theta=0.3,
    gamma_cmp=DEFAULT_GAMMA_CMP_PROXY,
)


def _suggest_categorical(trial: Any, name: str, choices: Sequence[float]) -> float:
    idx = trial.suggest_int(f"{name}_idx", 0, len(choices) - 1)
    value = float(choices[idx])
    trial.set_user_attr(name, value)
    return value


def sample_weights_v5(trial: Any, case: str) -> tuple[ProposalWeights, float, float]:
    if case not in CASE_SEARCH_SPACE_V5:
        raise ValueError(f"v5 search is only defined for FP/FC, got {case!r}")
    space = CASE_SEARCH_SPACE_V5[case]
    fixed = dict(CASE_FIXED_NUISANCE_V5[case])
    values: dict[str, float] = dict(fixed)
    for name, choices in space.items():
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
        lambda_cmp=values["lambda_cmp"],
        lambda_ctl=values["lambda_ctl"],
        lambda_len=values["lambda_len"],
        lambda_cur=values["lambda_cur"],
        lambda_box=values["lambda_box"],
        **FIXED_TEMPERATURES,
    )
    noise_std = _suggest_categorical(trial, "noise_std", space["noise_std"])
    return weights, noise_std, float(V5_FIXED_RUNTIME["lr"])


def params_fingerprint(params: dict[str, float]) -> tuple:
    keys = ("lambda_sdp", "lambda_pos", "lambda_dev", "lambda_cmp", "noise_std")
    return tuple(round(float(params.get(k, 0.0)), 12) for k in keys)


def _interior_delta(ctrl0: torch.Tensor, delta: torch.Tensor, mask: np.ndarray) -> torch.Tensor:
    offset = torch.zeros_like(ctrl0)
    idx = torch.as_tensor(np.flatnonzero(np.asarray(mask, dtype=bool)), dtype=torch.long)
    if idx.numel() > 0:
        offset = offset.clone()
        offset[idx] = delta.reshape(-1, 3).to(device=ctrl0.device, dtype=ctrl0.dtype)
    return offset


def _tau0_connectivity(task: CalibrationTask, cfg: RepairConfig) -> float:
    ctx = task.context
    if ctx is None:
        raise ValueError("CalibrationTask.context is required for Stage-1 proxy")
    n_int = int(ctx.interior_mask.sum())
    delta0 = torch.zeros(n_int, 3, dtype=ctx.ctrl0.dtype)
    p_bar0 = evaluate_bspline_torch(ctx.ctrl0, ctx.resampled0.s_values, degree=cfg.degree)
    scales = cfg.scales or ComponentScales(1.0, 1.0, 1.0, cfg.b_pre, 1.0)
    _, terms = compute_j_pr(
        p_bar0, ctx.resampled0.s_values, ctx.local_cost_fn, ctx.action_matrix,
        ctx.ctrl0, delta0,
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
    return float(terms.j_sdp) + float(terms.j_pos)


def evaluate_trial_stage1(
    robot: Any,
    obj_cmodel: Any,
    fa_rt: Any,
    grasp_feat_cpu: torch.Tensor,
    h_e: float,
    t_e: float,
    tasks: list[CalibrationTask],
    preference: str,
    base_cfg: RepairConfig,
    weights: ProposalWeights,
    noise_std: float,
    lr: float,
) -> list[SurrogateOutcome]:
    """Run Langevin only; return weight-independent surrogate outcomes."""
    cfg = replace(
        base_cfg,
        weights=weights,
        noise_std=noise_std,
        lr=lr,
        verify_topk=False,
        init_corr_length=float(V5_FIXED_RUNTIME["init_corr_length"]),
        init_perturb_std=float(V5_FIXED_RUNTIME["init_perturb_std"]),
    )
    outcomes: list[SurrogateOutcome] = []
    for task in tasks:
        out = repair_trajectory_v2(
            robot, obj_cmodel, task.grasp_by_id, task.grasp_ids, task.initial_se2,
            task.pos0, task.rot0, fa_rt, grasp_feat_cpu, h_e, t_e, preference, cfg,
            precomputed=task.context,
        )
        best = out.proposal_results[0] if out.proposal_results else None
        if best is None:
            outcomes.append(SurrogateOutcome(
                task.task_id, float("inf"), float("inf"), float("inf"), float("inf"), False,
            ))
            continue
        ctx = task.context
        assert ctx is not None
        p_bar = evaluate_bspline_torch(
            ctx.ctrl0 + _interior_delta(ctx.ctrl0, best.delta, ctx.interior_mask),
            best.s_values,
            degree=cfg.degree,
        )
        scales = cfg.scales or ComponentScales(1.0, 1.0, 1.0, cfg.b_pre, 1.0)
        _, terms_fixed = compute_j_pr(
            p_bar, best.s_values, ctx.local_cost_fn, ctx.action_matrix,
            ctx.ctrl0, best.delta,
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
        conn = float(terms_fixed.j_sdp) + float(terms_fixed.j_pos)
        conn0 = _tau0_connectivity(task, cfg)
        outcomes.append(SurrogateOutcome(
            task_id=task.task_id,
            connectivity=conn,
            connectivity0=conn0,
            dev=float(best.terms.j_dev),
            j_cmp=float(best.terms.j_cmp),
            improved=bool(conn < conn0 - 1e-9),
        ))
    return outcomes


def evaluate_trial_stage2(
    robot: Any,
    obj_cmodel: Any,
    fa_rt: Any,
    grasp_feat_cpu: torch.Tensor,
    h_e: float,
    t_e: float,
    tasks: list[CalibrationTask],
    preference: str,
    base_cfg: RepairConfig,
    weights: ProposalWeights,
    noise_std: float,
    lr: float,
) -> list[TaskOutcome]:
    """Full HG-DP verification path used for Stage-2 ranking."""
    cfg = replace(
        base_cfg,
        weights=weights,
        noise_std=noise_std,
        lr=lr,
        verify_topk=True,
        init_corr_length=float(V5_FIXED_RUNTIME["init_corr_length"]),
        init_perturb_std=float(V5_FIXED_RUNTIME["init_perturb_std"]),
        gamma_cmp=float(V5_FIXED_RUNTIME["gamma_cmp"]),
    )
    outcomes: list[TaskOutcome] = []
    for task in tasks:
        out = repair_trajectory_v2(
            robot, obj_cmodel, task.grasp_by_id, task.grasp_ids, task.initial_se2,
            task.pos0, task.rot0, fa_rt, grasp_feat_cpu, h_e, t_e, preference, cfg,
            precomputed=task.context,
        )
        sel = out.selection
        if sel.ok and sel.selected is not None:
            outcomes.append(TaskOutcome(
                task.task_id,
                True,
                float(sel.selected.j_shgdp),
                float(sel.selected.dev),
                selected_is_initial=bool(sel.selected.is_initial),
                j_cmp=float(sel.selected.j_cmp),
            ))
        else:
            outcomes.append(TaskOutcome(
                task.task_id, False, float("inf"), float("inf"),
                selected_is_initial=False, j_cmp=float("inf"),
            ))
    return outcomes


def stage2_objective(
    case: str,
    outcomes: Sequence[TaskOutcome],
    scales: FixedScales,
    *,
    eps_t: float | None = None,
    eps_r: float | None = None,
) -> float:
    if case == "feasible_connectivity":
        return bo_objective_fc_verified(
            outcomes, scales,
            gamma_cmp=float(V5_FIXED_RUNTIME["gamma_cmp"]),
            eps_t=float(default_eps_t(case) if eps_t is None else eps_t),
        )
    return bo_objective_fixed_scale(case, outcomes, scales, eps_t=eps_t, eps_r=eps_r)


def weights_from_params_v5(case: str, params: dict[str, Any]) -> tuple[ProposalWeights, float, float]:
    fixed = dict(CASE_FIXED_NUISANCE_V5[case])
    values = dict(fixed)
    for name in _ALL_PROPOSAL_WEIGHT_FIELDS:
        if name in params:
            values[name] = float(params[name])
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
    return weights, float(params["noise_std"]), float(params.get("lr", V5_FIXED_RUNTIME["lr"]))


def serialize_search_space_v5(case: str) -> dict[str, Any]:
    return {
        "case": case,
        "grids": {k: list(v) for k, v in CASE_SEARCH_SPACE_V5[case].items()},
        "fixed_nuisance": dict(CASE_FIXED_NUISANCE_V5[case]),
        "fixed_runtime": dict(V5_FIXED_RUNTIME),
    }
