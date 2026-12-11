"""Read-only tracing helpers for Langevin proposal visualization.

The production optimizer intentionally remains untouched.  This module
replays the same updates while retaining selected intermediate states.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

import numpy as np
import torch

from experiment.protocol_v2.bspline import evaluate_bspline_torch, resample_once
from experiment.protocol_v2.proposal import (
    ComponentScales,
    LocalCostFn,
    ProposalTerms,
    ProposalWeights,
    _sample_initial_u,
    compute_j_pr,
)


@dataclass(frozen=True)
class ProposalSnapshot:
    """One proposal-chain state after ``step`` Langevin updates."""

    step: int
    se2: np.ndarray
    s_values: np.ndarray
    terms: ProposalTerms

    def serializable_terms(self) -> dict[str, float]:
        return {key: float(value) for key, value in asdict(self.terms).items()}


def _evaluate_delta(
    control_points0: torch.Tensor,
    interior_free_mask: np.ndarray,
    delta: torch.Tensor,
    local_cost_fn: LocalCostFn,
    action_matrix: torch.Tensor,
    weights: ProposalWeights,
    resample_kwargs: dict,
    degree: int,
    tabletop_bounds: dict | None,
    scales: ComponentScales | None,
    r_theta: float,
    fixed_s_values: np.ndarray | None = None,
) -> tuple[torch.Tensor, ProposalTerms, np.ndarray, np.ndarray]:
    ctrl = control_points0.clone()
    ctrl[interior_free_mask] = control_points0[interior_free_mask] + delta
    if fixed_s_values is None:
        resampled = resample_once(
            ctrl.detach().cpu().numpy(),
            **resample_kwargs,
            degree=degree,
        )
        s_values = np.asarray(resampled.s_values, dtype=np.float64)
    else:
        s_values = np.asarray(fixed_s_values, dtype=np.float64)
    p_bar = evaluate_bspline_torch(ctrl, s_values, degree=degree)
    j_pr, terms = compute_j_pr(
        p_bar,
        s_values,
        local_cost_fn,
        action_matrix,
        control_points0,
        delta,
        weights,
        tabletop_bounds=tabletop_bounds,
        scales=scales,
        r_theta=r_theta,
        interior_free_mask=interior_free_mask,
    )
    return (
        j_pr,
        terms,
        p_bar.detach().cpu().numpy().astype(np.float64),
        s_values,
    )


def trace_langevin_search(
    control_points0: torch.Tensor,
    interior_free_mask: np.ndarray,
    local_cost_fn: LocalCostFn,
    action_matrix: torch.Tensor,
    weights: ProposalWeights,
    *,
    num_steps: int,
    lr: float,
    noise_std: float,
    resample_kwargs: dict,
    snapshot_steps: Iterable[int],
    degree: int = 3,
    tabletop_bounds: dict | None = None,
    seed: int | None = None,
    scales: ComponentScales | None = None,
    r_theta: float = 1.0,
    opt_scale_xy: float = 1.0,
    opt_scale_theta: float = 1.0,
    init_perturb_std: float = 0.0,
    init_corr_length: float = 0.0,
    freeze_resample_after_init: bool = False,
    grad_clip_norm: float | None = None,
    noise_anneal_final_frac: float = 1.0,
) -> list[ProposalSnapshot]:
    """Replay one Langevin chain and retain requested update states.

    State 0 is the independently perturbed chain initialization (or the
    fitted spline when ``init_perturb_std=0``). State ``k`` is after ``k``
    gradient/noise updates. Evaluating state ``num_steps`` adds one
    score-only forward pass but no gradient evaluation. When
    ``freeze_resample_after_init=True``, state 0 chooses the chain's
    resolution-controlled ``s_values`` once and every later state evaluates
    the changing control points on that same parameter grid. This diagnostic
    isolates optimizer behavior from piecewise-discrete resampling changes.
    """
    requested = tuple(sorted(set(int(step) for step in snapshot_steps)))
    if not requested:
        raise ValueError("snapshot_steps must not be empty")
    if requested[0] < 0 or requested[-1] > num_steps:
        raise ValueError(
            f"snapshot steps must lie in [0, {num_steps}], got {requested}"
        )

    n_int = int(interior_free_mask.sum())
    generator = torch.Generator().manual_seed(seed) if seed is not None else None
    scale = torch.tensor(
        [float(opt_scale_xy), float(opt_scale_xy), float(opt_scale_theta)],
        dtype=control_points0.dtype, device=control_points0.device,
    )
    if torch.any(scale <= 0):
        raise ValueError("opt_scale_xy and opt_scale_theta must be positive")
    if not 0.0 <= float(noise_anneal_final_frac) <= 1.0:
        raise ValueError("noise_anneal_final_frac must lie in [0, 1]")
    u = torch.zeros(
        n_int, 3, dtype=control_points0.dtype, device=control_points0.device,
    )
    if float(init_perturb_std) > 0.0:
        u = _sample_initial_u(
            tuple(u.shape),
            generator=generator,
            dtype=u.dtype,
            device=u.device,
            std=float(init_perturb_std),
            corr_length=float(init_corr_length),
        )
    snapshots: list[ProposalSnapshot] = []
    requested_set = set(requested)
    fixed_s_values: np.ndarray | None = None

    for step in range(num_steps + 1):
        needs_gradient = step < num_steps
        u = u.detach().requires_grad_(needs_gradient)
        delta = u * scale
        j_pr, terms, se2, s_values = _evaluate_delta(
            control_points0,
            interior_free_mask,
            delta,
            local_cost_fn,
            action_matrix,
            weights,
            resample_kwargs,
            degree,
            tabletop_bounds,
            scales,
            r_theta,
            fixed_s_values=fixed_s_values,
        )
        if freeze_resample_after_init and fixed_s_values is None:
            fixed_s_values = np.asarray(s_values, dtype=np.float64).copy()
        if step in requested_set:
            snapshots.append(
                ProposalSnapshot(
                    step=step,
                    se2=se2,
                    s_values=s_values,
                    terms=terms,
                )
            )
        if not needs_gradient:
            break

        j_pr.backward()
        with torch.no_grad():
            gradient = u.grad
            if grad_clip_norm is not None and float(grad_clip_norm) > 0.0:
                grad_norm = torch.linalg.vector_norm(gradient)
                if grad_norm > float(grad_clip_norm):
                    gradient = gradient * (float(grad_clip_norm) / grad_norm)
            if num_steps <= 1:
                anneal_frac = 1.0
            else:
                progress = float(step) / float(num_steps - 1)
                anneal_frac = 1.0 + (
                    float(noise_anneal_final_frac) - 1.0
                ) * progress
            step_noise_std = float(noise_std) * anneal_frac
            noise = (
                torch.randn(
                    u.shape,
                    generator=generator,
                    dtype=u.dtype,
                    device=u.device,
                )
                if step_noise_std > 0
                else 0.0
            )
            u = (
                u
                - float(lr) * gradient
                + step_noise_std * (2.0 * float(lr)) ** 0.5 * noise
            )

    return snapshots
