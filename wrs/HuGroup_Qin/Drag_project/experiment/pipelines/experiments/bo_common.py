"""Persistent runner + parameter space for the core-exp Bayesian optimization
(see .cursor/plans/bo_core_sweep_860460bb.plan.md).

Only ``proposed`` is evaluated. Everything (WRS/robot/EBM init, trajectory
prep, initial Full-DP) happens once per process and is cached in memory, so a
BO study only pays for the Langevin optimizer + Top-K hard-check per trial.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiment.hard_check.wrs_exp1 import init_wrs
from experiment.lib.core.schemas import ExperimentConfig, Trajectory
from experiment.lib.io.exp1_precomputed import load_any_cache
from experiment.lib.io.load_grasps import load_grasp_pose_table
from experiment.pipelines.core.full_dp import hard_verify_full_dp
from experiment.pipelines.core.shared import trajectory_row_to_trajectory
from experiment.pipelines.experiments.repair_common import (
    Exp2SoftDPContext,
    _gather_qlists_cache_then_wrs,
    _mesh_and_env,
    _resolve_pool,
    run_method_and_build_row,
)

# ---------------------------------------------------------------------------
# Parameter space (see plan "参数范围" section)
# ---------------------------------------------------------------------------

# (low, high) for float params sampled with log=True, or plain (low, high) for
# int/linear params.
FEASIBLE_SPACE: dict[str, dict[str, Any]] = {
    "buffer_radius": {"type": "int", "low": 1, "high": 6},
    "opt_scale_xy": {"type": "float", "low": 0.01, "high": 0.08, "log": True},
    "opt_scale_theta": {"type": "float", "low": 0.1, "high": 0.5, "log": True},
    "langevin_noise_std": {"type": "float", "low": 0.005, "high": 0.03, "log": True},
    "tau_z": {"type": "float", "low": 0.1, "high": 1.0, "log": True},
    "T_E": {"type": "float", "low": 0.5, "high": 2.0, "log": True},
    "lambda_m": {"type": "float", "low": 0.1, "high": 2.0, "log": True},
    "lambda_sw": {"type": "float", "low": 0.05, "high": 1.0, "log": True},
    "lambda_dev": {"type": "float", "low": 1.0, "high": 20.0, "log": True},
    "lambda_pose": {"type": "float", "low": 0.0, "high": 2.0, "log": False},
    "lambda_smooth": {"type": "float", "low": 0.01, "high": 1.0, "log": True},
    "lambda_bal": {"type": "float", "low": 0.0, "high": 0.5, "log": False},
    "lambda_step": {"type": "float", "low": 0.2, "high": 3.0, "log": True},
    "lambda_curv": {"type": "float", "low": 0.05, "high": 1.0, "log": True},
    "lambda_bd": {"type": "float", "low": 0.2, "high": 3.0, "log": True},
}

INFEASIBLE_SPACE: dict[str, dict[str, Any]] = {
    # Wide range on purpose: broken_only_B_D + buffer_radius windows around the
    # break point is the *entire* repair region for infeasible trajectories
    # (see repair_common._run_topk_proposal_method); letting BO push this up
    # tests whether a much larger local region recovers more infeasible cases.
    "buffer_radius": {"type": "int", "low": 1, "high": 15},
    "opt_scale_xy": {"type": "float", "low": 0.02, "high": 0.15, "log": True},
    "opt_scale_theta": {"type": "float", "low": 0.1, "high": 0.8, "log": True},
    "langevin_noise_std": {"type": "float", "low": 0.01, "high": 0.06, "log": True},
    "tau_z": {"type": "float", "low": 0.1, "high": 1.0, "log": True},
    "T_E": {"type": "float", "low": 0.5, "high": 2.0, "log": True},
    "lambda_m": {"type": "float", "low": 0.1, "high": 2.0, "log": True},
    "lambda_sw": {"type": "float", "low": 0.05, "high": 1.0, "log": True},
    "lambda_dev": {"type": "float", "low": 0.2, "high": 5.0, "log": True},
    "lambda_pose": {"type": "float", "low": 0.0, "high": 2.0, "log": False},
    "lambda_smooth": {"type": "float", "low": 0.01, "high": 1.0, "log": True},
    "lambda_bal": {"type": "float", "low": 0.0, "high": 0.5, "log": False},
    "lambda_step": {"type": "float", "low": 0.05, "high": 1.0, "log": True},
    "lambda_curv": {"type": "float", "low": 0.02, "high": 0.5, "log": True},
    "lambda_bd": {"type": "float", "low": 0.05, "high": 1.0, "log": True},
}

# B-spline control-point local repair (``proposed_ctrl_local``) on infeasible
# trajectories. Same lambdas as INFEASIBLE_SPACE (none of them were
# recalibrated for ctrl mode yet -- they were just inherited from the
# waypoint-space `infeasible#30` BO winner), plus:
#   - ``n_ctrl_free`` (K): number of free control points near the break,
#     manually swept to K=3 being a good trade-off; let BO refine jointly
#     with the lambdas instead of holding it fixed.
#   - ``lambda_dev`` range widened: the dev_mult sweep showed the *effective*
#     useful range (after the dev-in-physical-SE2-space fix) spans roughly
#     [0.2*1, 0.2*15] = [0.2, 3.0] up to more aggressive multipliers; give BO
#     room both below and above that.
#   - ``buffer_radius`` dropped: unused by proposed_ctrl_local (the K nearest
#     free control points around B_D fully determine the optimized region,
#     buffer_radius only affects an unused diagnostic window list), so
#     searching it would just waste trials.
INFEASIBLE_CTRL_SPACE: dict[str, dict[str, Any]] = {
    k: v for k, v in INFEASIBLE_SPACE.items() if k != "buffer_radius"
}
INFEASIBLE_CTRL_SPACE["lambda_dev"] = {"type": "float", "low": 0.2, "high": 40.0, "log": True}
INFEASIBLE_CTRL_SPACE["n_ctrl_free"] = {"type": "int", "low": 2, "high": 8}

PARAM_SPACES: dict[str, dict[str, dict[str, Any]]] = {
    "feasible": FEASIBLE_SPACE,
    "infeasible": INFEASIBLE_SPACE,
    "infeasible_ctrl": INFEASIBLE_CTRL_SPACE,
}

# Reduced BO: fix coupled lambdas; search only operating-point knobs.
#
# NOTE (paper-method-alignment / j_shgdp_v1 protocol): this module still
# implements the LEGACY raw-energy SoftDP objective (T_E/tau_z/lambda_m/
# lambda_sw/lambda_bal, one-stage adjacent-waypoint transitions) and the
# legacy weighted-sum/three-key-lex selection. It has NOT yet been migrated
# to the new calibrated-cost two-stage SoftDP + all-path J_shgdp verifier +
# binary-lex selection implemented and unit-tested in
# ``experiment/protocol_v2`` (mode_index.py, softdp.py, hgdp.py,
# selection.py, bo_objectives.py, proposal.py). Any BO study run through
# this file today produces results under the OLD protocol and must not be
# reported as j_shgdp_v1 numbers. See method_registry.py's module
# docstring and the plan's "对齐原则" section for the target protocol this
# file still needs to be rewired against (four independent studies per
# bo_objectives.bo_objective_feasible/bo_objective_infeasible).
FIXED_LAMBDAS: dict[str, float] = {
    "lambda_step": 0.09,
    "lambda_curv": 0.06,
    "lambda_bd": 0.11,
    "lambda_sw": 0.09,
    "lambda_bal": 0.25,
    "lambda_smooth": 0.04,
}

REDUCED_INFEASIBLE_CTRL_SPACE: dict[str, dict[str, Any]] = {
    "opt_scale_xy": {"type": "float", "low": 0.08, "high": 0.16, "log": True},
    "opt_scale_theta": {"type": "float", "low": 0.15, "high": 0.45, "log": True},
    "langevin_noise_std": {"type": "float", "low": 0.02, "high": 0.06, "log": True},
    "tau_z": {"type": "float", "low": 0.4, "high": 1.2, "log": True},
    "T_E": {"type": "float", "low": 0.8, "high": 1.5, "log": True},
    "lambda_m": {"type": "float", "low": 0.08, "high": 0.6, "log": True},
    "lambda_dev": {"type": "float", "low": 0.3, "high": 15.0, "log": True},
    "lambda_pose": {"type": "float", "low": 0.3, "high": 2.0, "log": False},
    "n_ctrl": {"type": "int", "low": 8, "high": 16},
}

REDUCED_FEASIBLE_CONNECTIVITY_SPACE: dict[str, dict[str, Any]] = {
    "opt_scale_xy": {"type": "float", "low": 0.03, "high": 0.10, "log": True},
    "opt_scale_theta": {"type": "float", "low": 0.15, "high": 0.5, "log": True},
    "langevin_noise_std": {"type": "float", "low": 0.02, "high": 0.05, "log": True},
    "tau_z": {"type": "float", "low": 0.3, "high": 1.0, "log": True},
    "T_E": {"type": "float", "low": 0.8, "high": 2.0, "log": True},
    "lambda_m": {"type": "float", "low": 0.2, "high": 2.0, "log": True},
    "lambda_dev": {"type": "float", "low": 0.2, "high": 3.0, "log": True},
    "lambda_pose": {"type": "float", "low": 0.2, "high": 1.5, "log": False},
    "init_perturb_std": {"type": "float", "low": 0.05, "high": 0.25, "log": False},
    "n_ctrl": {"type": "int", "low": 8, "high": 16},
}

# Feasible + preserve anchor: stay close to tau0 (small opt_scale / noise /
# init_perturb), but push lambda_dev much higher than the connectivity space
# so BO can find a genuine "minimize Dev while HCP/J don't regress" point
# rather than just inheriting the connectivity anchor's exploration budget.
REDUCED_FEASIBLE_PRESERVE_SPACE: dict[str, dict[str, Any]] = {
    "opt_scale_xy": {"type": "float", "low": 0.01, "high": 0.05, "log": True},
    "opt_scale_theta": {"type": "float", "low": 0.05, "high": 0.25, "log": True},
    "langevin_noise_std": {"type": "float", "low": 0.005, "high": 0.03, "log": True},
    "tau_z": {"type": "float", "low": 0.3, "high": 1.0, "log": True},
    "T_E": {"type": "float", "low": 0.8, "high": 2.0, "log": True},
    "lambda_m": {"type": "float", "low": 0.05, "high": 0.5, "log": True},
    "lambda_dev": {"type": "float", "low": 1.0, "high": 20.0, "log": True},
    "lambda_pose": {"type": "float", "low": 0.1, "high": 1.0, "log": False},
    "init_perturb_std": {"type": "float", "low": 0.0, "high": 0.05, "log": False},
    "n_ctrl": {"type": "int", "low": 8, "high": 16},
}

# Infeasible + preserve anchor: same repair region as infeasible_ctrl
# (n_ctrl_free / buffer window), but lambda_dev range widened upward so the
# "recover but stay close" trade-off is actually reachable (infeasible_ctrl's
# space is tuned for connectivity/Rec-first, where a high lambda_dev anchor
# would never get selected).
REDUCED_INFEASIBLE_PRESERVE_SPACE: dict[str, dict[str, Any]] = {
    "opt_scale_xy": {"type": "float", "low": 0.05, "high": 0.12, "log": True},
    "opt_scale_theta": {"type": "float", "low": 0.1, "high": 0.35, "log": True},
    "langevin_noise_std": {"type": "float", "low": 0.01, "high": 0.04, "log": True},
    "tau_z": {"type": "float", "low": 0.4, "high": 1.2, "log": True},
    "T_E": {"type": "float", "low": 0.8, "high": 1.5, "log": True},
    "lambda_m": {"type": "float", "low": 0.05, "high": 0.4, "log": True},
    "lambda_dev": {"type": "float", "low": 1.0, "high": 40.0, "log": True},
    "lambda_pose": {"type": "float", "low": 0.1, "high": 1.5, "log": False},
    "n_ctrl": {"type": "int", "low": 8, "high": 16},
}

# Four independent BO studies (feasible/infeasible x preserve/connectivity),
# one anchor weight set each -- see .cursor/plans/experiment_pipeline_redesign_e7cb327b.plan.md.
REDUCED_PARAM_SPACES: dict[str, dict[str, dict[str, Any]]] = {
    "feasible_preserve": REDUCED_FEASIBLE_PRESERVE_SPACE,
    "feasible_connectivity": REDUCED_FEASIBLE_CONNECTIVITY_SPACE,
    "infeasible_preserve": REDUCED_INFEASIBLE_PRESERVE_SPACE,
    "infeasible_ctrl": REDUCED_INFEASIBLE_CTRL_SPACE,
}

# Fixed (not searched) proposed-method params: lr is fixed because it
# degenerates with opt_scale_* under use_normalized_opt=True; mu_rg/mu_sw/tau_F
# define the J_sFDP scoring convention itself and must not drift with the
# search; delta_max/sigma_step/boundary_margin are geometry thresholds kept at
# the paper defaults for round 1.
FIXED_PARAMS: dict[str, Any] = {
    "lr": 0.01,
    "exp2_lambda_E": 1.0,
    "use_normalized_opt": True,
    "mu_rg": 1.0,
    "mu_sw": 0.5,
    "tau_F": 0.5,
    "delta_max": 0.05,
    "sigma_step": 0.01,
    "boundary_margin": 0.05,
    "num_proposals": 30,
    "opt_steps": 5,
    "top_k_proposals": 10,
    # Langevin GPU micro-batch (S proposals total, but only this many parallel on GPU).
    "proposal_batch_size": 4,
}

# BO trial search only: hard-verify fewer Top-K candidates per trajectory to
# speed up the search (verify is the dominant per-trajectory cost, see
# repair_common._run_topk_proposal_method). Used only by sample_weights()
# below (i.e. only inside run_bo.py's objective()); merge_weights() below
# keeps FIXED_PARAMS["top_k_proposals"] == 10, so the four-case table,
# qualitative figure, appendix ablation, and preset_weights.json written by
# apply_bo_to_presets all still run the paper's main K=10 protocol.
BO_SEARCH_TOP_K_PROPOSALS = 5

DEFAULT_WEIGHTS: dict[str, Any] = {
    "buffer_radius": 2,
    "opt_steps": 5, "opt_scale_xy": 0.1431, "opt_scale_theta": 0.2107,
    "langevin_noise_std": 0.0414, "num_proposals": 30, "top_k_proposals": 10,
    "tau_z": 0.9928, "T_E": 1.1651, "lambda_m": 0.1010, "lambda_sw": 0.0943,
    "lambda_dev": 1.0834, "lambda_pose": 0.7570, "lambda_smooth": 0.0819,
    "lambda_bal": 0.2451, "lambda_step": 0.0918, "lambda_curv": 0.0634, "lambda_bd": 0.1132,
    "n_ctrl": 12, "n_ctrl_free": 4, "init_perturb_std": 0.0,
}

# Operating-point presets (same ``proposed`` method, different relative
# weights). ``balanced`` is the fixed mid-point used by the coarse ablation
# (Exp3/table_c_ablation) -- it is intentionally BO-independent so ablation
# can run (and be interpreted) *before* the four BO studies below, without a
# circular dependency on their output. ``preserve``/``connectivity`` are only
# a manual fallback (used by ``apply_weight_preset`` when no
# ``preset_weights.json`` is available yet, e.g. smoke tests); the paper's
# four-case table (table_b_four_case) is driven by the four BO anchors
# written by ``apply_bo_to_presets``, not by these hand-picked offsets.
WEIGHT_PRESETS: dict[str, dict[str, Any]] = {
    "balanced": {},
    "preserve": {
        "lambda_dev": 8.0,
        "lambda_pose": 0.5,
        "lambda_m": 0.15,
        "init_perturb_std": 0.01,
        "langevin_noise_std": 0.02,
    },
    "connectivity": {
        "lambda_dev": 0.4,
        "lambda_m": 0.8,
        "lambda_pose": 1.2,
        "init_perturb_std": 0.15,
        "langevin_noise_std": 0.04,
        "T_E": 1.3,
    },
}

BASELINE_METHODS: tuple[str, ...] = (
    "initial", "random_proposal", "proposed",
)

# Fixed SoftDP convention for Exp1 ranking (J_pose / J_SDP / J_bal compositions).
# Independent of BO-searched operating-point weights. Switch penalties and
# temperature match the hard-graph verifier (mu_rg / mu_sw / tau_F); T_E scales
# EBM energies only. Geometric regularizers are not part of this ranking study.
# Do NOT back-fill BO lambda_m / lambda_sw / tau_z into Exp1 tables.
EXP1_SOFTDP_CONVENTION: dict[str, float] = {
    "tau_z": 0.5,
    "T_E": 1.0,
    "lambda_m": 1.0,
    "lambda_sw": 0.5,
}

assert float(EXP1_SOFTDP_CONVENTION["lambda_m"]) == float(FIXED_PARAMS["mu_rg"])
assert float(EXP1_SOFTDP_CONVENTION["lambda_sw"]) == float(FIXED_PARAMS["mu_sw"])
assert float(EXP1_SOFTDP_CONVENTION["tau_z"]) == float(FIXED_PARAMS["tau_F"])


def merge_weights(base: dict[str, Any] | None = None, **overrides: Any) -> dict[str, Any]:
    w = {**DEFAULT_WEIGHTS, **FIXED_LAMBDAS, **(base or {}), **overrides}
    w["num_proposals"] = int(FIXED_PARAMS["num_proposals"])
    w["opt_steps"] = int(FIXED_PARAMS["opt_steps"])
    w["top_k_proposals"] = int(FIXED_PARAMS["top_k_proposals"])
    return w


def apply_weight_preset(preset: str, *, case_type: str | None = None) -> dict[str, Any]:
    """Return merged weights for an operating point."""
    key = preset
    if case_type == "infeasible" and preset == "preserve":
        key = "preserve"
    elif case_type == "infeasible" and preset == "connectivity":
        key = "connectivity"
    elif case_type == "feasible" and preset == "preserve":
        key = "preserve"
    elif case_type == "feasible" and preset == "connectivity":
        key = "connectivity"
    overrides = WEIGHT_PRESETS.get(key, WEIGHT_PRESETS.get(preset, {}))
    return merge_weights(overrides)


def load_weights_json(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if "best_params" in data:
        return dict(data["best_params"])
    if "weights" in data:
        return dict(data["weights"])
    return dict(data)


LEGACY_WAYPOINT_WEIGHTS: dict[str, Any] = {
    "buffer_radius": 14,
    "opt_scale_xy": 0.1451419293803574,
    "opt_scale_theta": 0.3369478339141778,
    "langevin_noise_std": 0.03689315121878857,
    "tau_z": 0.7802812413753764,
    "T_E": 1.0104773997705259,
    "lambda_m": 0.4075858002303163,
    "lambda_sw": 0.5912948845314326,
    "lambda_dev": 1.8676409684523778,
    "lambda_pose": 1.5967433860240967,
    "lambda_smooth": 0.013452428458842872,
    "lambda_bal": 0.46886521705861456,
    "lambda_step": 0.24041396177299332,
    "lambda_curv": 0.04650045861155974,
    "lambda_bd": 0.9562001917913953,
}


def load_preset_weights(path: str | Path) -> dict[str, dict[str, dict[str, Any]]]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return dict(data)


def apply_bo_to_presets(
    feasible_preserve_path: str | Path,
    feasible_connectivity_path: str | Path,
    infeasible_preserve_path: str | Path,
    infeasible_connectivity_path: str | Path,
    out_path: str | Path,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Wire the four independent BO study winners directly into
    ``preset_weights.json`` -- one anchor weight set per (feasibility,
    preference) cell, no hand-picked offset on top (that was the old
    2-study + ``WEIGHT_PRESETS["preserve"]`` manual-offset shortcut).

    ``balanced`` is *not* filled from any BO study: it stays the fixed
    coarse-ablation mid-point (``DEFAULT_WEIGHTS`` + ``FIXED_LAMBDAS``),
    kept here only so ``weights_for_method`` has a value if some caller ever
    asks for ``preset="balanced"`` through a preset_weights.json lookup.
    """
    feas_pres = merge_weights(load_weights_json(feasible_preserve_path))
    feas_conn = merge_weights(load_weights_json(feasible_connectivity_path))
    inf_pres = merge_weights(load_weights_json(infeasible_preserve_path))
    inf_conn = merge_weights(load_weights_json(infeasible_connectivity_path))
    out: dict[str, dict[str, dict[str, Any]]] = {
        "infeasible": {
            "preserve": inf_pres,
            "connectivity": inf_conn,
            "balanced": merge_weights(),
        },
        "feasible": {
            "preserve": feas_pres,
            "connectivity": feas_conn,
            "balanced": merge_weights(),
        },
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, default=str)
    return out


def weights_for_method(
    mname: str,
    *,
    preset: str | None = None,
    case_type: str | None = None,
    weights_path: str | Path | None = None,
    preset_weights_path: str | Path | None = None,
) -> dict[str, Any]:
    """Resolve the weight dict for one (method, table-job) pair.

    ``preset_weights_path`` (BO-tuned ``preset_weights.json``) is only ever
    consulted when the caller supplies *both* ``preset`` and ``case_type``
    (table_b_four_case's per-case-per-preference jobs). Callers with
    ``case_type=None`` -- e.g. table_c_ablation's coarse, BO-independent
    methods -- always fall through to ``apply_weight_preset``/
    ``merge_weights`` (fixed ``DEFAULT_WEIGHTS`` + ``FIXED_LAMBDAS``), never
    touching the BO output. This is what lets the coarse ablation run before
    the four BO studies without a circular dependency.
    """
    if preset_weights_path and preset and case_type:
        pw = load_preset_weights(preset_weights_path)
        case_blob = pw.get(case_type) or {}
        entry = case_blob.get(preset)
        if entry:
            return merge_weights(entry)
    if weights_path:
        return merge_weights(load_weights_json(weights_path))
    if mname in ("waypoint_local", "waypoint_global"):
        return merge_weights(LEGACY_WAYPOINT_WEIGHTS)
    if mname == "proposed_local":
        return merge_weights({"n_ctrl_free": 4})
    if preset:
        return apply_weight_preset(preset, case_type=case_type)
    return merge_weights()


def sample_weights(
    trial: Any,
    space: dict[str, dict[str, Any]],
    *,
    fixed_lambdas: bool = True,
) -> dict[str, Any]:
    """Sample one weight dict from an Optuna ``trial`` using ``space``."""
    out: dict[str, Any] = {}
    for name, spec in space.items():
        if spec["type"] == "int":
            out[name] = trial.suggest_int(name, int(spec["low"]), int(spec["high"]))
        else:
            out[name] = trial.suggest_float(name, float(spec["low"]), float(spec["high"]), log=bool(spec.get("log")))
    if fixed_lambdas:
        out.update(FIXED_LAMBDAS)
    out["num_proposals"] = int(FIXED_PARAMS["num_proposals"])
    out["opt_steps"] = int(FIXED_PARAMS["opt_steps"])
    # BO search only -- see BO_SEARCH_TOP_K_PROPOSALS docstring above.
    out["top_k_proposals"] = int(BO_SEARCH_TOP_K_PROPOSALS)
    return out


# ---------------------------------------------------------------------------
# Feasibility index
# ---------------------------------------------------------------------------

@dataclass
class TrajCtx:
    """Everything about one trajectory that is independent of the searched
    proposed-method weights, cached once and reused across every BO trial."""
    tid: str
    tr_raw: dict[str, Any]
    tau0: Trajectory
    pool_sorted_li: list[int]
    ql0: dict[int, Any]
    dp_ini_full: dict[str, Any]
    initial_feasible: bool


class BORunner:
    """Loads WRS/robot/EBM/cache once; prepares and caches per-trajectory
    context lazily; runs ``proposed`` (or a small baseline set) with given
    weight overrides, reusing everything trajectory-specific across trials."""

    def __init__(
        self,
        cfg: ExperimentConfig,
        cache_path: str,
        *,
        family_aware_checkpoint: str | None = None,
        threshold_h: float = 0.0,
        verify_h: int = 2,
        phase_set: str = "single",
    ) -> None:
        self.cfg = cfg
        ex = dict(cfg.extra) if cfg.extra else {}
        blob = load_any_cache(Path(cache_path).expanduser().resolve())
        self.meta = dict(blob.get("meta") or {})
        self.trs_by_id: dict[str, dict[str, Any]] = {
            str(t.get("trajectory_id", "")): t for t in (blob.get("trajectories") or [])
        }

        self.tau_joint = float(getattr(cfg, "tau_joint", ex.get("tau_joint", self.meta.get("tau_joint", 0.5))))
        self.family_joints = tuple(int(x) for x in (getattr(cfg, "family_joints", None) or self.meta.get("family_joints") or [0, 2, 4]))
        self.threshold_h = float(threshold_h)
        self.verify_h = int(verify_h)
        self.phase_set = str(phase_set)

        mesh, env_blob = _mesh_and_env(cfg, self.meta)
        self.robot, self.obj_cmodel, self.grasp_collect, _reasoner, _fs = init_wrs(mesh, str(cfg.grasp_pickle), env=env_blob)

        grasp_table = load_grasp_pose_table(cfg.grasp_pickle)
        self.gf_cpu = torch.as_tensor(grasp_table.features, dtype=torch.float32, device=torch.device("cpu"))
        self.num_grasps = int(grasp_table.features.shape[0])

        dev = torch.device(cfg.device if torch.cuda.is_available() and cfg.device == "cuda" else "cpu")
        fa_ckpt = family_aware_checkpoint or str(ex.get("family_aware_checkpoint") or "").strip() or None
        if not fa_ckpt:
            raise SystemExit("family_aware_checkpoint required for BO (proposed needs it)")
        from experiment.lib.models.family_aware_adapter import FamilyAwareRuntime
        self.fa_rt = FamilyAwareRuntime.from_checkpoint(fa_ckpt, device=dev)

        self._ctx_cache: dict[str, TrajCtx] = {}

    def all_trajectory_ids(self) -> list[str]:
        return list(self.trs_by_id.keys())

    def prepare(self, tid: str) -> TrajCtx:
        cached = self._ctx_cache.get(tid)
        if cached is not None:
            return cached
        tr_raw = self.trs_by_id[tid]
        tau0 = trajectory_row_to_trajectory(tr_raw)
        pool_sp = _resolve_pool(self.num_grasps, tr_raw, None)
        pool_sorted_li = sorted(pool_sp)
        ql0, _t_wrs = _gather_qlists_cache_then_wrs(tr_raw, tau0, pool_sp, self.robot, self.obj_cmodel, self.grasp_collect)
        dp_ini_full = hard_verify_full_dp(
            tau0, ql0, pool_sorted_li,
            tau_joint=self.tau_joint, family_joints=self.family_joints,
            mu_rg=FIXED_PARAMS["mu_rg"], mu_sw=FIXED_PARAMS["mu_sw"], tau_F=FIXED_PARAMS["tau_F"],
        )
        initial_feasible = bool(dp_ini_full.get("success", dp_ini_full.get("hard_success", False)))
        ctx = TrajCtx(
            tid=tid, tr_raw=tr_raw, tau0=tau0, pool_sorted_li=pool_sorted_li,
            ql0=ql0, dp_ini_full=dp_ini_full, initial_feasible=initial_feasible,
        )
        self._ctx_cache[tid] = ctx
        return ctx

    def build_feasibility_index(self, out_path: str | Path, *, limit: int | None = None) -> dict[str, dict[str, Any]]:
        """Scan the cache once (uses cached-then-WRS IK, default weight-
        independent Full-DP params) and record initial_feasible / J_sFDP /
        reach_gap per trajectory. Written to ``out_path`` for reuse."""
        ids = self.all_trajectory_ids()
        if limit is not None:
            ids = ids[: int(limit)]
        index: dict[str, dict[str, Any]] = {}
        for tid in ids:
            ctx = self.prepare(tid)
            index[tid] = {
                "initial_feasible": ctx.initial_feasible,
                "J_sFDP_initial": float(ctx.dp_ini_full.get("J_sFDP", float("inf"))),
                "reach_gap": int(ctx.dp_ini_full.get("reach_gap", 10 ** 9)),
                "n_pos": int(ctx.tau0.pos.shape[0]),
            }
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(index, f, indent=2)
        return index

    def make_ctx(self, weights: dict[str, Any]) -> Exp2SoftDPContext:
        w = merge_weights(weights)
        lam_sw = float(w.get("lambda_sw", w.get("lambda_m", 0.5) * 0.5))
        return Exp2SoftDPContext(
            robot=self.robot, obj_cmodel=self.obj_cmodel, grasp_collect=self.grasp_collect,
            gf_cpu=self.gf_cpu, verify_h=self.verify_h, phase_set=self.phase_set,
            tau_joint=self.tau_joint, family_joints=self.family_joints,
            pool_sp=set(), pool_sorted_li=[],
            lam_e=float(FIXED_PARAMS["exp2_lambda_E"]), lam_s=float(w["lambda_smooth"]),
            lambda_m=float(w["lambda_m"]), T_E=float(w["T_E"]), lambda_dev=float(w["lambda_dev"]),
            lr=float(FIXED_PARAMS["lr"]), opt_steps=int(w["opt_steps"]),
            buffer_radius=int(w["buffer_radius"]), threshold_h=self.threshold_h, tau_z=float(w["tau_z"]),
            mu_rg=float(FIXED_PARAMS["mu_rg"]), mu_sw=float(FIXED_PARAMS["mu_sw"]), tau_F=float(FIXED_PARAMS["tau_F"]),
            family_aware_runtime=self.fa_rt, lambda_sw=lam_sw,
            num_proposals=int(w["num_proposals"]), top_k_proposals=int(min(w["top_k_proposals"], w["num_proposals"])),
            langevin_noise_std=float(w["langevin_noise_std"]),
            init_perturb_std=float(w.get("init_perturb_std", 0.0)), proposal_seed=0,
            proposal_batch_size=int(FIXED_PARAMS["proposal_batch_size"]),
            lambda_pose=float(w["lambda_pose"]), lambda_bal=float(w["lambda_bal"]),
            lambda_step=float(w["lambda_step"]), lambda_curv=float(w["lambda_curv"]), lambda_bd=float(w["lambda_bd"]),
            delta_max=float(FIXED_PARAMS["delta_max"]), sigma_step=float(FIXED_PARAMS["sigma_step"]),
            boundary_margin=float(FIXED_PARAMS["boundary_margin"]),
            use_normalized_opt=bool(FIXED_PARAMS["use_normalized_opt"]),
            opt_scale_xy=float(w["opt_scale_xy"]), opt_scale_theta=float(w["opt_scale_theta"]),
            n_ctrl=int(w.get("n_ctrl", 12)), n_ctrl_free=int(w.get("n_ctrl_free", 4)),
        )

    def run_method(
        self,
        mname: str,
        tid: str,
        weights: dict[str, Any] | None = None,
        *,
        early_stop_after_n_passed: int | None = None,
    ) -> dict[str, Any]:
        """Run ``mname`` on trajectory ``tid``, reusing cached tau0/ql0/dp_ini.
        ``weights`` only matters for methods other than ``initial``
        (ignored otherwise). ``early_stop_after_n_passed`` is a BO-search-only
        speedup (see ``repair_common.run_method_and_build_row``); leave it
        ``None`` for baselines/four-case table/qualitative/ablation."""
        traj = self.prepare(tid)
        ctx = self.make_ctx(weights or DEFAULT_WEIGHTS)
        ctx.pool_sp = set(traj.pool_sorted_li)
        ctx.pool_sorted_li = traj.pool_sorted_li
        return run_method_and_build_row(
            mname, ctx,
            tid_s=tid, tau0=traj.tau0, ql0=traj.ql0, tw0=0.0, dp_ini_full=traj.dp_ini_full,
            pool_sorted_li=traj.pool_sorted_li, h_verify=self.verify_h, phase_set=self.phase_set,
            lam_e=float(FIXED_PARAMS["exp2_lambda_E"]), lam_s=float((weights or DEFAULT_WEIGHTS)["lambda_smooth"]),
            early_stop_after_n_passed=early_stop_after_n_passed,
        )

    def run_proposed_on_set(self, tids: list[str], weights: dict[str, Any]) -> list[dict[str, Any]]:
        return [self.run_method("proposed", tid, weights) for tid in tids]

    def run_on_set(
        self,
        mname: str,
        tids: list[str],
        weights: dict[str, Any],
        *,
        early_stop_after_n_passed: int | None = None,
    ) -> list[dict[str, Any]]:
        return [
            self.run_method(mname, tid, weights, early_stop_after_n_passed=early_stop_after_n_passed)
            for tid in tids
        ]

    def run_conditional_proposed(
        self, tids: list[str], feasible_weights: dict[str, Any], infeasible_weights: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Run ``proposed`` on each trajectory in ``tids``, picking
        ``feasible_weights`` or ``infeasible_weights`` by that trajectory's
        ``initial_feasible`` flag (the conditional policy)."""
        rows = []
        for tid in tids:
            traj = self.prepare(tid)
            w = feasible_weights if traj.initial_feasible else infeasible_weights
            rows.append(self.run_method("proposed", tid, w))
        return rows

    def run_baselines(self, tids: list[str]) -> dict[str, list[dict[str, Any]]]:
        """Run the fixed reference methods (see BASELINE_METHODS) on
        ``tids`` once, with default weights. Not part of the BO search."""
        out: dict[str, list[dict[str, Any]]] = {}
        for mname in BASELINE_METHODS:
            out[mname] = [self.run_method(mname, tid, DEFAULT_WEIGHTS) for tid in tids]
        return out


# ---------------------------------------------------------------------------
# Objective scoring (see plan "Objective 设计")
# ---------------------------------------------------------------------------

def summarize_rows(rows: list[dict[str, Any]], mname: str, case_type: str, *, seed: int = 0) -> dict[str, Any] | None:
    """Wrap ``rows`` (as produced by ``run_method_and_build_row``) into the
    same per-(case_type, method) summary dict core_exp.py's CLI reports
    (HCP@K, Rec@K, J_sFDP_best@K, Imp@K, delta_J_sFDP_best@K, Dev., ...)."""
    from experiment.pipelines.experiments.core_exp import _build_result_rows, _compute_summary
    bundled = {mname: {"per_trajectory": rows}}
    built = _build_result_rows(bundled, seed, [mname])
    summary = _compute_summary(built, [mname])
    return summary.get(f"{case_type}/{mname}")


def score_feasible_connectivity(
    summary_entry: dict[str, Any] | None,
    *,
    hcp_floor: float = 0.9,
    dev_weight: float = 0.3,
) -> float:
    """Feasible connectivity-improving objective: Imp@K + lower delta J - Dev."""
    if not summary_entry:
        return -1e6
    hcp = summary_entry.get("HCP@K")
    imp = summary_entry.get("Imp@K") or 0.0
    dj = summary_entry.get("delta_J_sFDP_best@K") or 0.0
    dev = summary_entry.get("Dev.") or 0.0
    penalty = 100.0 * max(0.0, hcp_floor - hcp) if hcp is not None else 100.0 * hcp_floor
    return float(imp - 0.15 * dj - float(dev_weight) * dev - penalty)


def score_feasible(summary_entry: dict[str, Any] | None, *, hcp_floor: float = 0.95) -> float:
    """Reward Imp@K and lower J_sFDP, penalize dropping below the hard-check floor."""
    if not summary_entry:
        return -1e6
    hcp = summary_entry.get("HCP@K")
    imp = summary_entry.get("Imp@K") or 0.0
    dj = summary_entry.get("delta_J_sFDP_best@K") or 0.0
    dev = summary_entry.get("Dev.") or 0.0
    penalty = 100.0 * max(0.0, hcp_floor - hcp) if hcp is not None else 100.0 * hcp_floor
    return float(imp - 0.1 * dj - 0.001 * dev - penalty)


def score_infeasible(summary_entry: dict[str, Any] | None) -> float:
    """Reward Rec@K primarily, lower J_sFDP_best@K secondarily, lightly
    penalize large deviation. See plan Objective 设计."""
    if not summary_entry:
        return -1e6
    rec = summary_entry.get("Rec@K") or 0.0
    j_best = summary_entry.get("J_sFDP_best@K")
    dev = summary_entry.get("Dev.") or 0.0
    j_term = -0.01 * j_best if j_best is not None else 0.0
    return float(rec + j_term - 0.0005 * dev)


def score_infeasible_ctrl(
    summary_entry: dict[str, Any] | None,
    *,
    j_weight: float = 0.01,
    dev_weight: float = 0.5,
) -> float:
    """Same three ingredients as ``score_infeasible`` (Rec@K, J_sFDP_best@K,
    Dev.), but with a much larger ``dev_weight``.

    ``score_infeasible``'s ``-0.0005 * dev`` is calibrated for waypoint-space
    ``proposed``, where the optimized region is tightly localized and ``Dev.``
    (mean squared SE(2) waypoint deviation over recovered trajectories) is
    typically O(1e-3..1e-2) -- with that weight it is essentially inert.  The
    ctrl_local dev_mult sweep showed ``Dev.``-like shape deviation for
    ``proposed_ctrl_local`` is O(1e-2..1e-1), an order of magnitude larger and
    directly steerable via ``lambda_dev``, so it needs a weight strong enough
    to actually trade off against Rec@K/J_sFDP in the search instead of being
    a no-op. ``dev_weight=0.5`` puts a swing from best (~0.01) to worst
    (~0.15) shape deviation on par with losing/gaining ~1-2 recovered
    trajectories out of 20 (Rec@K step = 0.05), which matches the user's
    request to jointly optimize recovery, J_sFDP, and shape fidelity rather
    than letting recovery alone dictate the winner.
    """
    if not summary_entry:
        return -1e6
    rec = summary_entry.get("Rec@K") or 0.0
    j_best = summary_entry.get("J_sFDP_best@K")
    dev = summary_entry.get("Dev.") or 0.0
    j_term = -float(j_weight) * j_best if j_best is not None else 0.0
    return float(rec + j_term - float(dev_weight) * dev)


def score_feasible_preserve(
    summary_entry: dict[str, Any] | None,
    *,
    hcp_floor: float = 0.95,
    dev_weight: float = 1.0,
    worsen_weight: float = 0.2,
) -> float:
    """Feasible + preserve anchor: minimize Dev (stay close to tau0), don't
    let HCP@K drop below the floor, and don't let J_sFDP get worse
    (penalize ``delta_J_sFDP_best@K > 0`` -- getting *better* is a free
    bonus, not required). This is deliberately not symmetric with
    ``score_feasible_connectivity`` (which rewards Imp@K): preserve only
    needs "did not break it while barely moving", not "improved it"."""
    if not summary_entry:
        return -1e6
    hcp = summary_entry.get("HCP@K")
    dj = summary_entry.get("delta_J_sFDP_best@K") or 0.0
    dev = summary_entry.get("Dev.") or 0.0
    penalty = 100.0 * max(0.0, hcp_floor - hcp) if hcp is not None else 100.0 * hcp_floor
    worsen_penalty = float(worsen_weight) * max(0.0, dj)
    return float(-float(dev_weight) * dev - worsen_penalty - penalty)


def score_infeasible_preserve(
    summary_entry: dict[str, Any] | None,
    *,
    j_weight: float = 0.005,
    dev_weight: float = 2.0,
) -> float:
    """Infeasible + preserve anchor: Rec@K still dominates (an unrecovered
    trajectory can't be "preserved"), but with a much stronger Dev penalty
    than ``score_infeasible``/``score_infeasible_ctrl`` so the winner is the
    point that recovers *and* stays close, not just whichever recovers most
    regardless of how far it strays from tau0."""
    if not summary_entry:
        return -1e6
    rec = summary_entry.get("Rec@K") or 0.0
    j_best = summary_entry.get("J_sFDP_best@K")
    dev = summary_entry.get("Dev.") or 0.0
    j_term = -float(j_weight) * j_best if j_best is not None else 0.0
    return float(rec + j_term - float(dev_weight) * dev)


# ---------------------------------------------------------------------------
# Validation-set sampling
# ---------------------------------------------------------------------------

def build_validation_set(
    index: dict[str, dict[str, Any]],
    *,
    n_feasible: int,
    n_infeasible: int,
    seed: int,
    exclude: dict[str, list[str]] | None = None,
) -> dict[str, list[str]]:
    feasible_ids = sorted(tid for tid, v in index.items() if v["initial_feasible"])
    infeasible_ids = sorted(tid for tid, v in index.items() if not v["initial_feasible"])
    if exclude:
        feasible_ids = [t for t in feasible_ids if t not in set(exclude.get("feasible", []))]
        infeasible_ids = [t for t in infeasible_ids if t not in set(exclude.get("infeasible", []))]
    rng = np.random.default_rng(seed)
    fsel = list(rng.choice(feasible_ids, size=min(n_feasible, len(feasible_ids)), replace=False))
    isel = list(rng.choice(infeasible_ids, size=min(n_infeasible, len(infeasible_ids)), replace=False))
    return {"feasible": sorted(fsel), "infeasible": sorted(isel)}


def load_or_build_feasibility_index(runner: BORunner, path: str | Path, *, limit: int | None = None) -> dict[str, Any]:
    p = Path(path)
    if p.exists():
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return runner.build_feasibility_index(p, limit=limit)


def load_or_build_validation_set(
    index: dict[str, Any], path: str | Path, *, n_feasible: int, n_infeasible: int, seed: int,
) -> dict[str, list[str]]:
    p = Path(path)
    if p.exists():
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    vset = build_validation_set(index, n_feasible=n_feasible, n_infeasible=n_infeasible, seed=seed)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(vset, f, indent=2)
    return vset
