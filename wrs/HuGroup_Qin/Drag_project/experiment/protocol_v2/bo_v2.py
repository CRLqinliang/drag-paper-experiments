"""Four independent per-case BO studies (paper Exp. 2), built on
``repair_v2.py`` / ``bo_objectives.py``.

Each study tunes ``ProposalWeights`` (+ Langevin noise) on a calibration
set for ONE operating case. Both the Optuna search space and the scalar
loss are case-specific (see ``CASE_SEARCH_SPACE`` and
``bo_objectives.bo_objective``), so Preserve vs Connectivity are not
distinguished only by the fixed selection rule.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import torch

from experiment.protocol_v2.bo_objectives import (
    FixedScales,
    TaskOutcome,
    bo_objective,
    bo_objective_fixed_scale,
    default_eps_t,
)
from experiment.protocol_v2.proposal import ProposalWeights
from experiment.protocol_v2.repair_v2 import RepairConfig, TaskContext, repair_trajectory_v2

_CASES = (
    "feasible_preserve",
    "feasible_connectivity",
    "infeasible_preserve",
    "infeasible_connectivity",
)

# Per-case Optuna ranges for ProposalWeights + noise_std.
# Preserve: higher lambda_dev, smaller noise. Connectivity: lower/mid
# lambda_dev, larger noise, stronger pose/sequence room.
CASE_SEARCH_SPACE: dict[str, dict[str, dict[str, Any]]] = {
    "feasible_preserve": {
        "lambda_sdp": {"low": 0.1, "high": 2.0, "log": True},
        "lambda_pos": {"low": 0.1, "high": 1.5, "log": True},
        "lambda_btl": {"low": 0.2, "high": 1.0, "log": False},
        "lambda_dev": {"low": 1.0, "high": 20.0, "log": True},
        "lambda_cmp": {"low": 0.0, "high": 0.5, "log": False},
        "lambda_ctl": {"low": 0.0, "high": 0.15, "log": False},
        "noise_std": {"low": 0.005, "high": 0.025, "log": True},
    },
    "feasible_connectivity": {
        "lambda_sdp": {"low": 0.1, "high": 3.0, "log": True},
        "lambda_pos": {"low": 0.2, "high": 2.0, "log": True},
        "lambda_btl": {"low": 0.0, "high": 0.8, "log": False},
        "lambda_dev": {"low": 0.1, "high": 3.0, "log": True},
        "lambda_cmp": {"low": 0.0, "high": 0.5, "log": False},
        "lambda_ctl": {"low": 0.0, "high": 0.2, "log": False},
        "noise_std": {"low": 0.02, "high": 0.05, "log": True},
    },
    "infeasible_preserve": {
        "lambda_sdp": {"low": 0.1, "high": 2.0, "log": True},
        "lambda_pos": {"low": 0.1, "high": 1.5, "log": True},
        "lambda_btl": {"low": 0.0, "high": 1.0, "log": False},
        "lambda_dev": {"low": 1.0, "high": 40.0, "log": True},
        "lambda_cmp": {"low": 0.0, "high": 0.5, "log": False},
        "lambda_ctl": {"low": 0.0, "high": 0.15, "log": False},
        "noise_std": {"low": 0.01, "high": 0.04, "log": True},
    },
    "infeasible_connectivity": {
        "lambda_sdp": {"low": 0.1, "high": 3.0, "log": True},
        "lambda_pos": {"low": 0.2, "high": 2.0, "log": True},
        "lambda_btl": {"low": 0.0, "high": 0.8, "log": False},
        "lambda_dev": {"low": 0.2, "high": 8.0, "log": True},
        "lambda_cmp": {"low": 0.0, "high": 0.5, "log": False},
        "lambda_ctl": {"low": 0.0, "high": 0.2, "log": False},
        "noise_std": {"low": 0.015, "high": 0.05, "log": True},
    },
}


@dataclass(frozen=True)
class CalibrationTask:
    """One calibration-set task pre-loaded for BO trials.

    ``context`` (default ``None``, backward compatible): an optional
    ``repair_v2.TaskContext`` precomputed ONCE for this task (fit + resample
    + initial HG-DP verification + local-cost closure). When set,
    ``evaluate_trial_on_calibration_set``/``evaluate_trial_on_calibration_set_v3``
    pass it into ``repair_trajectory_v2`` so every BO trial reuses it
    instead of recomputing it (plan Sec. 4's caching requirement) -- the
    trial only varies ``weights``/``noise_std``/``lr``, none of which affect
    anything ``context`` stores.
    """

    task_id: str
    grasp_by_id: dict
    grasp_ids: list[int]
    initial_se2: np.ndarray
    pos0: torch.Tensor
    rot0: torch.Tensor
    context: TaskContext | None = None


def _suggest_float(trial: Any, name: str, spec: dict[str, Any]) -> float:
    return float(
        trial.suggest_float(
            name,
            float(spec["low"]),
            float(spec["high"]),
            log=bool(spec.get("log", False)),
        )
    )


def sample_weights(trial: Any, case: str) -> tuple[ProposalWeights, float]:
    """Sample ``(weights, noise_std)`` from the case-specific search space."""
    if case not in CASE_SEARCH_SPACE:
        raise ValueError(f"case must be one of {tuple(CASE_SEARCH_SPACE)}, got {case!r}")
    space = CASE_SEARCH_SPACE[case]
    weights = ProposalWeights(
        lambda_sdp=_suggest_float(trial, "lambda_sdp", space["lambda_sdp"]),
        lambda_pos=_suggest_float(trial, "lambda_pos", space["lambda_pos"]),
        lambda_btl=_suggest_float(trial, "lambda_btl", space["lambda_btl"]),
        lambda_dev=_suggest_float(trial, "lambda_dev", space["lambda_dev"]),
        lambda_cmp=_suggest_float(trial, "lambda_cmp", space["lambda_cmp"]),
        lambda_ctl=_suggest_float(trial, "lambda_ctl", space["lambda_ctl"]),
        lambda_len=0.0, lambda_cur=0.0, lambda_box=0.0,
        t_s=0.5, t_p=0.5, t_b=0.3,
    )
    noise_std = _suggest_float(trial, "noise_std", space["noise_std"])
    return weights, noise_std


def evaluate_trial_on_calibration_set(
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
) -> list[TaskOutcome]:
    """Run ``repair_trajectory_v2`` on every calibration task with trial weights."""
    cfg = replace(base_cfg, weights=weights, noise_std=noise_std)
    outcomes: list[TaskOutcome] = []
    for task in tasks:
        out = repair_trajectory_v2(
            robot, obj_cmodel, task.grasp_by_id, task.grasp_ids, task.initial_se2,
            task.pos0, task.rot0, fa_rt, grasp_feat_cpu, h_e, t_e, preference, cfg,
            precomputed=task.context,
        )
        sel = out.selection
        if sel.ok:
            outcomes.append(TaskOutcome(
                task.task_id, True, sel.selected.j_shgdp, sel.selected.dev,
                selected_is_initial=bool(sel.selected.is_initial),
            ))
        else:
            outcomes.append(TaskOutcome(
                task.task_id, False, float("inf"), float("inf"),
                selected_is_initial=False,
            ))
    return outcomes


def run_bo_study(
    case: str,
    robot: Any,
    obj_cmodel: Any,
    fa_rt: Any,
    grasp_feat_cpu: torch.Tensor,
    h_e: float,
    t_e: float,
    calibration_tasks: list[CalibrationTask],
    base_cfg: RepairConfig,
    *,
    n_trials: int = 20,
    eps_t: float | None = None,
    eps_r: float | None = None,
    seed: int = 0,
):
    """Run one of the four independent BO studies. Returns the Optuna study."""
    import optuna

    if case not in _CASES:
        raise ValueError(f"case must be one of {_CASES}, got {case!r}")
    preference = "preserve" if case.endswith("preserve") else "connectivity"
    eps = default_eps_t(case) if eps_t is None else float(eps_t)

    def objective(trial: "optuna.Trial") -> float:
        weights, noise_std = sample_weights(trial, case)
        outcomes = evaluate_trial_on_calibration_set(
            robot, obj_cmodel, fa_rt, grasp_feat_cpu, h_e, t_e,
            calibration_tasks, preference, base_cfg, weights, noise_std,
        )
        return bo_objective(case, outcomes, eps_t=eps, eps_r=eps_r)

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return study


# ---------------------------------------------------------------------------
# v3 ("j_shgdp_v2_normalized" protocol, plan "Stabilized BO Rerun" Sec. 4):
# at most 4 case-specific search dims (everything else FIXED at a pilot
# value, not searched), fixed-scale (not per-trial min-max) BO loss, and
# TaskContext-based caching so tau^0's fit/resample/verify only happens
# ONCE per calibration task, not once per (trial x task).
#
# CASE_SEARCH_SPACE (above) and sample_weights/evaluate_trial_on_calibration_set/
# run_bo_study are kept UNCHANGED for the older "j_shgdp_v1_case_aware"
# protocol (bo_v2/*, already tested); this section is what
# run_bo_v2.py now actually calls for new runs.
# ---------------------------------------------------------------------------

# Four paper-reported dimensions: (lambda_sdp, lambda_pos, lambda_dev,
# noise_std). Langevin lr is fixed at 0.02, as stated in the appendix.
# Retired btl/geo/ctl/len/cur/box terms are fixed at zero.
CASE_SEARCH_SPACE_V3: dict[str, dict[str, dict[str, Any]]] = {
    "feasible_preserve": {
        "lambda_sdp": {"low": 0.1, "high": 3.0, "log": True},
        "lambda_dev": {"low": 0.02, "high": 2.0, "log": True},
        "lambda_pos": {"low": 0.05, "high": 5.0, "log": True},
        "noise_std": {"low": 1e-2, "high": 1.5e-1, "log": True},
    },
    "feasible_connectivity": {
        "lambda_sdp": {"low": 0.1, "high": 3.0, "log": True},
        "lambda_pos": {"low": 0.05, "high": 5.0, "log": True},
        "lambda_dev": {"low": 0.01, "high": 1.0, "log": True},
        "noise_std": {"low": 3e-2, "high": 3e-1, "log": True},
    },
    "infeasible_preserve": {
        "lambda_sdp": {"low": 0.1, "high": 3.0, "log": True},
        "lambda_dev": {"low": 0.02, "high": 4.0, "log": True},
        "lambda_pos": {"low": 0.05, "high": 5.0, "log": True},
        "noise_std": {"low": 1e-2, "high": 2e-1, "log": True},
    },
    "infeasible_connectivity": {
        "lambda_sdp": {"low": 0.1, "high": 3.0, "log": True},
        "lambda_pos": {"low": 0.05, "high": 5.0, "log": True},
        "lambda_dev": {"low": 0.01, "high": 1.0, "log": True},
        "noise_std": {"low": 3e-2, "high": 3e-1, "log": True},
    },
}

# Fixed values for every ProposalWeights field NOT in that case's
# CASE_SEARCH_SPACE_V3. Paper protocol: only λ_sdp / λ_pos / λ_dev are active;
# btl/geo/ctl/len/cur/box stay at 0.
_ZERO_NUISANCE = dict(
    lambda_btl=0.0, lambda_cmp=0.0, lambda_ctl=0.0,
    lambda_len=0.0, lambda_cur=0.0, lambda_box=0.0,
)
CASE_FIXED_NUISANCE: dict[str, dict[str, float]] = {
    "feasible_preserve": dict(**_ZERO_NUISANCE),
    "feasible_connectivity": dict(**_ZERO_NUISANCE),
    "infeasible_preserve": dict(**_ZERO_NUISANCE),
    "infeasible_connectivity": dict(**_ZERO_NUISANCE),
}

# Fixed temperatures for every case (plan Sec. 0/appendix_bo: "(t_s,t_p,t_b)=(0.5,0.5,0.3)").
FIXED_TEMPERATURES = dict(t_s=0.5, t_p=0.5, t_b=0.3)

_ALL_PROPOSAL_WEIGHT_FIELDS = (
    "lambda_sdp", "lambda_pos", "lambda_btl", "lambda_dev", "lambda_cmp",
    "lambda_ctl", "lambda_len", "lambda_cur", "lambda_box",
)


def weights_for_scale_reference(case: str) -> ProposalWeights:
    """A placeholder ``ProposalWeights`` suitable for
    ``repair_v2.compute_calibration_scales`` (which only reads
    ``lambda_len``/``lambda_cur``/``lambda_box``/``t_s``/``t_p``/``t_b`` off
    it, never the ``lambda_sdp``/``lambda_pos``/``lambda_btl``/``lambda_dev``/
    ``lambda_geo`` VALUES themselves -- see that function's docstring), built
    from this case's fixed nuisance terms with 0.3 filled in for any
    searched-in-v3 field ``CASE_FIXED_NUISANCE`` does not define.
    """
    if case not in CASE_FIXED_NUISANCE:
        raise ValueError(f"case must be one of {tuple(CASE_FIXED_NUISANCE)}, got {case!r}")
    fixed = CASE_FIXED_NUISANCE[case]
    values = {name: fixed.get(name, 0.3) for name in _ALL_PROPOSAL_WEIGHT_FIELDS}
    return ProposalWeights(
        lambda_sdp=values["lambda_sdp"], lambda_pos=values["lambda_pos"], lambda_btl=values["lambda_btl"],
        lambda_dev=values["lambda_dev"], lambda_cmp=values["lambda_cmp"], lambda_ctl=values["lambda_ctl"],
        lambda_len=values["lambda_len"], lambda_cur=values["lambda_cur"], lambda_box=values["lambda_box"],
        **FIXED_TEMPERATURES,
    )


def sample_weights_v3(trial: Any, case: str) -> tuple[ProposalWeights, float, float]:
    """Sample paper weights/noise and return fixed ``lr=0.02``.

    Returning lr preserves the existing runner/loader API while keeping it
    out of Optuna's four-dimensional search.
    """
    if case not in CASE_SEARCH_SPACE_V3:
        raise ValueError(f"case must be one of {tuple(CASE_SEARCH_SPACE_V3)}, got {case!r}")
    space = CASE_SEARCH_SPACE_V3[case]
    fixed = CASE_FIXED_NUISANCE[case]

    values: dict[str, float] = dict(fixed)
    for name, spec in space.items():
        if name == "noise_std":
            continue
        values[name] = _suggest_float(trial, name, spec)

    missing = [f for f in _ALL_PROPOSAL_WEIGHT_FIELDS if f not in values]
    if missing:
        raise ValueError(f"case {case!r} search space + CASE_FIXED_NUISANCE do not cover: {missing}")

    weights = ProposalWeights(
        lambda_sdp=values["lambda_sdp"], lambda_pos=values["lambda_pos"], lambda_btl=values["lambda_btl"],
        lambda_dev=values["lambda_dev"], lambda_cmp=values["lambda_cmp"], lambda_ctl=values["lambda_ctl"],
        lambda_len=values["lambda_len"], lambda_cur=values["lambda_cur"], lambda_box=values["lambda_box"],
        **FIXED_TEMPERATURES,
    )
    lr = 0.02
    noise_std = _suggest_float(trial, "noise_std", space["noise_std"])
    return weights, noise_std, lr


def evaluate_trial_on_calibration_set_v3(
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
    """Same as ``evaluate_trial_on_calibration_set`` but also applies the
    protocol's fixed ``lr`` and always forwards ``task.context`` so the
    per-task fit/resample/verify/local-cost work is never repeated across
    trials.
    """
    cfg = replace(base_cfg, weights=weights, noise_std=noise_std, lr=lr)
    outcomes: list[TaskOutcome] = []
    for task in tasks:
        out = repair_trajectory_v2(
            robot, obj_cmodel, task.grasp_by_id, task.grasp_ids, task.initial_se2,
            task.pos0, task.rot0, fa_rt, grasp_feat_cpu, h_e, t_e, preference, cfg,
            precomputed=task.context,
        )
        sel = out.selection
        if sel.ok:
            outcomes.append(TaskOutcome(
                task.task_id, True, sel.selected.j_shgdp, sel.selected.dev,
                selected_is_initial=bool(sel.selected.is_initial),
            ))
        else:
            outcomes.append(TaskOutcome(
                task.task_id, False, float("inf"), float("inf"),
                selected_is_initial=False,
            ))
    return outcomes


def compute_bo_fixed_scales(
    contexts: list[TaskContext], cfg: RepairConfig, component_scales: ComponentScales | None = None,
) -> FixedScales:
    """Fixed BO-loss normalization scales (plan Sec. 4), computed ONCE from
    the calibration set BEFORE any trial runs:

    - ``j_scale``: median absolute ``J_shgdp`` of ``tau^0`` (the initial
      trajectory) across the calibration set, restricted to tasks where
      that value is finite. Reuses ``TaskContext.initial_result`` (already
      computed by ``precompute_task_context``) -- no extra live HG-DP calls.

      For infeasible_preserve/infeasible_connectivity, EVERY calibration
      task's initial trajectory is, by construction, hard-FAILING (that is
      what "infeasible split" means), so ``initial_result.j_shgdp`` is
      ``+inf`` for all of them and this list is always empty. Falling back
      to a degenerate ``1.0`` in that case (an earlier version of this
      function) leaves ``J_shgdp`` effectively UN-normalized (e.g. dividing
      a real ``J_shgdp`` of 200-400 by 1.0) the moment any calibration task
      recovers, which was caught by the same infeasible_preserve pilot run
      that also caught the ``lambda_dev`` range bug (plan Sec. 5): a trial
      that DID recover produced ``L=3.75`` instead of a normalized ``O(1)``
      value. When ``component_scales`` is given, its ``scale_sdp`` (the
      differentiable-surrogate SoftDP scale, well-defined even for
      hard-failing tau0's since it does not require ``hard_pass``, and
      empirically the same order of magnitude as a recovered ``J_shgdp`` --
      both are softmin-accumulated mode costs over the same trajectory) is
      used as the fallback instead of ``1.0``.
    - ``dev_scale``: ``cfg.b_pre``, the same physically meaningful deviation
      budget used everywhere else (plan Sec. 2 "use B_pre as the Preserve
      deviation scale"), reused here for the OTHER (BO-loss) normalization
      so there is a single deviation unit in the whole pipeline.
    """
    j_vals = [
        ctx.initial_result.j_shgdp for ctx in contexts
        if np.isfinite(ctx.initial_result.j_shgdp)
    ]
    if j_vals:
        j_scale = float(np.median(np.abs(np.asarray(j_vals, dtype=np.float64))))
    elif component_scales is not None:
        j_scale = float(component_scales.scale_sdp)
    else:
        j_scale = 1.0
    return FixedScales(j_scale=j_scale, dev_scale=float(cfg.b_pre))


def run_bo_study_v3(
    case: str,
    robot: Any,
    obj_cmodel: Any,
    fa_rt: Any,
    grasp_feat_cpu: torch.Tensor,
    h_e: float,
    t_e: float,
    calibration_tasks: list[CalibrationTask],
    base_cfg: RepairConfig,
    bo_scales: FixedScales,
    *,
    n_trials: int = 30,
    eps_t: float | None = None,
    eps_r: float | None = None,
    seed: int = 0,
):
    """v3 in-process study runner (mirrors ``run_bo_study``; the actual CLI
    driver, ``run_bo_v2.py``, additionally persists to SQLite and batches
    trials across worker subprocesses for memory safety -- this function is
    the single-process building block both that CLI and tests use).
    """
    import optuna

    if case not in _CASES:
        raise ValueError(f"case must be one of {_CASES}, got {case!r}")
    preference = "preserve" if case.endswith("preserve") else "connectivity"
    eps = default_eps_t(case) if eps_t is None else float(eps_t)

    def objective(trial: "optuna.Trial") -> float:
        weights, noise_std, lr = sample_weights_v3(trial, case)
        outcomes = evaluate_trial_on_calibration_set_v3(
            robot, obj_cmodel, fa_rt, grasp_feat_cpu, h_e, t_e,
            calibration_tasks, preference, base_cfg, weights, noise_std, lr,
        )
        return bo_objective_fixed_scale(case, outcomes, bo_scales, eps_t=eps, eps_r=eps_r)

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return study
