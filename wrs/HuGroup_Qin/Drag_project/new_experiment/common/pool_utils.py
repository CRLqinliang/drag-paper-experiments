"""Shared candidate generation and SoftDP scoring helpers."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from new_experiment.common.config import ExperimentConfig
from new_experiment.core.bspline import fit_initial_spline, resample_once
from new_experiment.core.ebm_bridge import make_local_cost_fn
from new_experiment.core.mode_index import ModeIndex, action_matrix
from new_experiment.core.proposal import ProposalWeights, compute_j_pr
from new_experiment.core.repair_v2 import RepairConfig


def se2_hash(se2: np.ndarray) -> str:
    return hashlib.sha1(np.round(np.asarray(se2), decimals=4).tobytes()).hexdigest()[:16]


def task_ctrl(spec: dict) -> np.ndarray | None:
    """Exact control polygon of a dataset task, or None if unavailable.

    Pool-harvested tasks carry the candidate's own ``ctrl0``/``delta``, which
    reproduce its ``se2`` to machine precision. Refitting ``se2`` instead moves
    the control points by up to 8cm, which changes the discrete ``C*`` and
    invalidates the dataset's cohort labels. Tasks from the ``linearize_cache``
    fallback have no exact representation and return None.
    """
    if spec.get("ctrl0") is None or spec.get("delta") is None:
        return None
    ctrl = np.asarray(spec["ctrl0"], dtype=np.float64).copy()
    ctrl[1:-1] += np.asarray(spec["delta"], dtype=np.float64)
    return ctrl


def make_repair_config(cfg: ExperimentConfig, *, lambda_gen: float | None = None) -> RepairConfig:
    lam_rg, lam_sw = cfg.lambda_pair(lambda_gen)
    # RAL v2 proposed: J_pr = J_esdp only (stretch is a hard budget, not a weight).
    proposed = str(getattr(cfg, "protocol_version", "")).startswith("ral_v2")
    weights = ProposalWeights(
        lambda_sdp=1.0,
        lambda_pos=0.0 if proposed else 1.0,
        lambda_btl=0.0,
        lambda_dev=0.0,
        lambda_cmp=0.0,
        lambda_ctl=0.0,
        lambda_best=0.0,
        t_s=1.0,
        t_p=1.0,
        t_b=0.3,
    )
    return RepairConfig(
        weights=weights,
        S=int(cfg.proposal.num_chains),
        K=int(cfg.proposal.shortlist_k),
        opt_steps=int(cfg.proposal.num_gradient_steps),
        lr=float(cfg.proposal.step_size),
        noise_std=float(getattr(cfg.proposal, "noise_std", 0.0)),
        n_ctrl=int(cfg.proposal.n_ctrl),
        degree=int(cfg.proposal.degree),
        resample_kwargs=dict(cfg.proposal.resample),
        mu_rg=float(cfg.graph.mu_regrasp),
        mu_sw=float(cfg.graph.mu_switch),
        lambda_rg=float(lam_rg),
        lambda_sw=float(lam_sw),
        tau_joint=float(cfg.graph.tau_joint),
        family_joints=(0, 2, 4),
        optimizer="cma" if proposed else "langevin",
        opt_scale_xy=float(cfg.proposal.opt_scale_xy),
        opt_scale_theta=float(cfg.proposal.opt_scale_theta),
        init_perturb_std=float(cfg.proposal.init_scale),
        # stretch_max/se2_line must be set together by the straight-line runner.
        stretch_max=None,
        object_radius=float(cfg.object_radius) if proposed else None,
        reject_self_intersection=proposed,
        require_exact_n_ctrl=proposed,
        gamma_e=float(cfg.surrogate.gamma_e) if proposed else 1.0,
    )


@dataclass
class CandidateBundle:
    se2_list: list[np.ndarray]
    s_values: list[np.ndarray]
    deltas: list[torch.Tensor]
    meta: list[dict[str, Any]]
    ctrl0: torch.Tensor


def generate_multiscale_candidates(
    initial_se2: np.ndarray,
    cfg: ExperimentConfig,
    *,
    seed: int,
) -> CandidateBundle:
    """Reference + fixed-magnitude interior B-spline perturbations (no EBM/BO)."""
    rcfg = make_repair_config(cfg)
    c0 = fit_initial_spline(initial_se2, rcfg.n_ctrl, degree=rcfg.degree)
    ctrl0 = torch.as_tensor(c0, dtype=torch.float64)
    # Short paths may clamp n_ctrl below the config request.
    n_ctrl = int(ctrl0.shape[0])
    n_int = n_ctrl - 2
    interior_mask = np.zeros(n_ctrl, dtype=bool)
    interior_mask[1:-1] = True
    tau0 = resample_once(c0, **rcfg.resample_kwargs, degree=rcfg.degree)

    se2_list = [tau0.se2]
    s_list = [tau0.s_values]
    deltas = [torch.zeros(n_int, 3, dtype=torch.float64)]
    meta = [{"source": "reference", "scale": "none", "perturb_std": 0.0}]

    from new_experiment.common.workspace_bounds import EBM_HARD_BOUNDS, project_control_xy

    rng = np.random.default_rng(seed)
    n_per = int(cfg.data.perturbations_per_scale)
    for name, std in cfg.data.perturb_scales.items():
        for _ in range(n_per):
            delta = torch.as_tensor(
                rng.normal(0.0, float(std), size=(n_int, 3)), dtype=torch.float64,
            )
            ctrl = ctrl0.clone()
            ctrl[interior_mask] = ctrl0[interior_mask] + delta
            ctrl_np = project_control_xy(
                ctrl.numpy(), free_mask=interior_mask, bounds=EBM_HARD_BOUNDS,
            )
            # Keep delta consistent with projected free controls.
            delta = torch.as_tensor(ctrl_np[1:-1] - c0[1:-1], dtype=torch.float64)
            r = resample_once(ctrl_np, **rcfg.resample_kwargs, degree=rcfg.degree)
            se2_list.append(r.se2)
            s_list.append(r.s_values)
            deltas.append(delta)
            meta.append({"source": "random", "scale": str(name), "perturb_std": float(std)})

    seen: set[str] = set()
    keep: list[int] = []
    for i, se2 in enumerate(se2_list):
        h = se2_hash(se2)
        if h not in seen:
            seen.add(h)
            keep.append(i)
    return CandidateBundle(
        se2_list=[se2_list[i] for i in keep],
        s_values=[s_list[i] for i in keep],
        deltas=[deltas[i] for i in keep],
        meta=[meta[i] for i in keep],
        ctrl0=ctrl0,
    )


def score_surrogates(
    se2: np.ndarray,
    s_values: np.ndarray,
    delta: torch.Tensor,
    ctrl0: torch.Tensor,
    *,
    local_cost_fn,
    go_cost_fn,
    mode_index: ModeIndex,
    cfg: ExperimentConfig,
) -> dict[str, float]:
    rcfg = make_repair_config(cfg)
    A = action_matrix(mode_index, rcfg.mu_rg, rcfg.mu_sw, dtype=torch.float64)
    p_bar = torch.as_tensor(se2, dtype=torch.float64)
    weights = rcfg.weights
    _, terms = compute_j_pr(
        p_bar, s_values, local_cost_fn, A, ctrl0, delta, weights,
        mode_index=mode_index,
        lambda_rg=rcfg.lambda_rg,
        lambda_sw=rcfg.lambda_sw,
    )
    out = {
        "j_pos": float(terms.j_pos),
        "j_esdp": float(terms.j_sdp),
        "j_best": float(terms.j_best),
        "j_esdp_without_beta": float("nan"),
    }
    if go_cost_fn is not None:
        _, go_terms = compute_j_pr(
            p_bar, s_values, go_cost_fn, A, ctrl0, delta, weights,
            mode_index=mode_index,
            lambda_rg=rcfg.lambda_rg,
            lambda_sw=rcfg.lambda_sw,
        )
        out["j_esdp_without_beta"] = float(go_terms.j_sdp)
    return out


def make_local_costs(env, grasp_ids, pos0, rot0, cfg: ExperimentConfig):
    gamma_e = float(getattr(cfg.surrogate, "gamma_e", 1.0))
    if not str(getattr(cfg, "protocol_version", "")).startswith("ral_v2"):
        gamma_e = 1.0
    fa_fn = make_local_cost_fn(
        env.fa_rt, env.grasp_feat_cpu, grasp_ids, pos0, rot0, env.h_e, env.t_e,
        gamma_e=gamma_e,
    )
    go_fn = None
    if env.go_rt is not None and env.go_h_e is not None and env.go_t_e is not None:
        go_fn = make_local_cost_fn(
            env.go_rt, env.grasp_feat_cpu, grasp_ids, pos0, rot0, env.go_h_e, env.go_t_e,
            gamma_e=gamma_e,
        )
    return fa_fn, go_fn
