"""Flat stay/release path prior for HG-DP / EBM-SoftDP.

Canonical layer prior (paper stay/release):

    p_st  = exp(-Lambda / M)
    p_rel = 1 - p_st
    P(v|u) = p_st                 if v == u
           = p_rel / (U - 1)      if v != u

``p_st ** M == exp(-Lambda)`` is independent of waypoint count. Regrasp vs
IK-switch remain diagnostic labels only; every release edge has the same
weight. ``lambda_rg``/``lambda_sw`` are compatibility inputs; only their
sum is used as ``Lambda``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from new_experiment.core.mode_index import ModeIndex

_NEG_INF = float("-inf")

DEFAULT_LAMBDA = 0.25
DEFAULT_LAMBDA_RG = 0.125
DEFAULT_LAMBDA_SW = 0.125
PRIOR_KIND = "flat_stay_release"
PRIOR_VERSION = "v1"


def prior_spec(lam: float = DEFAULT_LAMBDA) -> dict:
    if float(lam) < 0.0:
        raise ValueError("Lambda must be nonnegative")
    return {
        "kind": PRIOR_KIND,
        "version": PRIOR_VERSION,
        "Lambda": float(lam),
    }


def prior_lambda(lambda_rg: float, lambda_sw: float = 0.0) -> float:
    """Canonical ``Lambda`` from the legacy split, or a single rate."""
    total = float(lambda_rg) + float(lambda_sw)
    if total < 0.0:
        raise ValueError("Lambda must be nonnegative")
    return total


def prior_lambdas(lam: float) -> tuple[float, float]:
    """Compatibility split. Callers must only use the sum as ``Lambda``."""
    if float(lam) < 0.0:
        raise ValueError("Lambda must be nonnegative")
    half = 0.5 * float(lam)
    return half, half


@dataclass(frozen=True)
class ReleaseLayerPrior:
    """Per-layer stay/release probabilities. ``p_rg``/``p_sw`` are diagnostics."""

    Lambda: float
    lambda_rg: float
    lambda_sw: float
    num_release_layers: int
    p_stay: float
    p_rel: float
    p_rg: float
    p_sw: float
    n_rg: int
    n_sw: int
    n_rel: int


def num_release_layers(num_waypoints: int) -> int:
    """``M = L - 1`` interior release-decision layers for ``L + 1`` waypoints."""
    l_val = int(num_waypoints) - 1
    return max(l_val - 1, 0)


def _template_counts(mode_index: ModeIndex) -> tuple[int, int, int, int]:
    k_num = int(mode_index.num_grasps)
    b_num = int(mode_index.num_families)
    n_rg = max(0, (k_num - 1) * b_num)
    n_sw = max(0, b_num - 1)
    n_rel = n_rg + n_sw
    u_num = int(mode_index.num_modes)
    if n_rel != max(u_num - 1, 0):
        raise ValueError(f"n_rg+n_sw={n_rel} != U-1={u_num - 1}")
    return n_rg, n_sw, n_rel, u_num


def layer_prior(
    lam: float,
    mode_index: ModeIndex,
    num_release_layers_m: int,
) -> ReleaseLayerPrior:
    """Flat stay/release prior for one release-decision layer."""
    n_rg, n_sw, n_rel, u_num = _template_counts(mode_index)
    m_val = int(num_release_layers_m)
    lam_v = float(lam)
    if lam_v < 0.0:
        raise ValueError("Lambda must be nonnegative")
    if u_num <= 1 or lam_v <= 0.0 or m_val <= 0:
        p_stay, p_rel = 1.0, 0.0
    else:
        p_stay = math.exp(-lam_v / float(m_val))
        p_rel = 1.0 - p_stay
    if n_rel <= 0 or p_rel <= 0.0:
        p_rg, p_sw = 0.0, 0.0
    else:
        p_rg = p_rel * (n_rg / float(n_rel))
        p_sw = p_rel * (n_sw / float(n_rel))
    return ReleaseLayerPrior(
        Lambda=lam_v,
        lambda_rg=lam_v,
        lambda_sw=0.0,
        num_release_layers=m_val,
        p_stay=p_stay,
        p_rel=p_rel,
        p_rg=p_rg,
        p_sw=p_sw,
        n_rg=n_rg,
        n_sw=n_sw,
        n_rel=n_rel,
    )


def layer_probabilities(
    lambda_rg: float,
    lambda_sw: float,
    mode_index: ModeIndex,
    num_release_layers_m: int,
) -> ReleaseLayerPrior:
    """Compatibility entry: ``Lambda = lambda_rg + lambda_sw``."""
    prior = layer_prior(prior_lambda(lambda_rg, lambda_sw), mode_index, num_release_layers_m)
    return ReleaseLayerPrior(
        Lambda=prior.Lambda,
        lambda_rg=float(lambda_rg),
        lambda_sw=float(lambda_sw),
        num_release_layers=prior.num_release_layers,
        p_stay=prior.p_stay,
        p_rel=prior.p_rel,
        p_rg=prior.p_rg,
        p_sw=prior.p_sw,
        n_rg=prior.n_rg,
        n_sw=prior.n_sw,
        n_rel=prior.n_rel,
    )


def log_init_prior(num_modes: int) -> float:
    """``log P_init(u) = -log U``."""
    if num_modes <= 0:
        raise ValueError("num_modes must be positive")
    return -math.log(float(num_modes))


def log_release_edge(prior: ReleaseLayerPrior) -> float:
    """``log(p_rel / (U-1))``, or ``-inf`` when no release edge exists."""
    if prior.p_rel <= 0.0 or prior.n_rel <= 0:
        return _NEG_INF
    return math.log(prior.p_rel / float(prior.n_rel))


def log_transition_matrix(
    mode_index: ModeIndex,
    prior: ReleaseLayerPrior,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Dense ``[U, U]`` log stay/release prior. Rows sum to 1."""
    u_num = int(mode_index.num_modes)
    log_stay = math.log(prior.p_stay) if prior.p_stay > 0.0 else _NEG_INF
    log_rel = log_release_edge(prior)
    out = torch.full((u_num, u_num), log_rel, dtype=dtype, device=device)
    out.fill_diagonal_(log_stay)
    return out


def check_row_normalized(log_transition: torch.Tensor, *, atol: float = 1e-9) -> bool:
    row_sums = torch.logsumexp(log_transition, dim=-1)
    return bool(torch.allclose(row_sums, torch.zeros_like(row_sums), atol=atol))


def release_count_zero_probability(prior: ReleaseLayerPrior) -> float:
    """``Pr(N=0) = p_stay ** M``; equals ``exp(-Lambda)`` when ``M > 0``."""
    if prior.num_release_layers <= 0:
        return 1.0
    return float(prior.p_stay) ** int(prior.num_release_layers)


def prior_mass_by_release_count(prior: ReleaseLayerPrior, max_k: int | None = None) -> tuple[float, ...]:
    """``π_M(k) = C(M,k) p_rel^k p_stay^{M-k}``."""
    m_val = int(prior.num_release_layers)
    if m_val <= 0:
        return (1.0,)
    k_hi = m_val if max_k is None else min(int(max_k), m_val)
    p_stay = float(prior.p_stay)
    p_rel = float(prior.p_rel)
    return tuple(
        float(math.comb(m_val, k) * (p_rel ** k) * (p_stay ** (m_val - k)))
        for k in range(k_hi + 1)
    )


def k_max_for_mass_coverage(
    prior: ReleaseLayerPrior,
    *,
    mass_threshold: float = 0.999,
) -> int:
    if not (0.0 < float(mass_threshold) <= 1.0):
        raise ValueError("mass_threshold must be in (0, 1]")
    cum = 0.0
    for k, mass in enumerate(prior_mass_by_release_count(prior)):
        cum += float(mass)
        if cum + 1e-15 >= float(mass_threshold):
            return int(k)
    return max(0, prior.num_release_layers)
