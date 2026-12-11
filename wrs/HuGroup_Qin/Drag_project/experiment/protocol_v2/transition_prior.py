"""Template-normalized path prior for HG-DP / EBM-SoftDP (paper/new_method.md).

Defines a total-probability-one prior ``P_0(z)`` over template
waypoint--grasp--IK paths, independent of any trajectory's hard/soft
validity. This replaces the old exponential-weight-per-path measure
``exp(-C(z)/t_h)`` (``hgdp.py``'s previous ``log_z_h``), under which a
release level's combinatorially many template paths could dominate the
all-path score regardless of temperature, and whose total mass scaled with
``U**L`` (see ``new_method.md`` Sec. 1, 8).

Design (``new_method.md`` Sec. 2-5):

    - the initial mode is uniform: ``P_init(u) = 1/U``;
    - each internal release-decision layer either stays (probability
      ``p_stay``), IK-switches to one of ``n_sw = B - 1`` same-grasp targets
      (each getting ``p_sw / n_sw``), or regrasps to one of
      ``n_rg = (K - 1) * B`` targets (each getting ``p_rg / n_rg``);
    - ``p_stay = exp(-Lambda / M)`` where ``Lambda = lambda_rg + lambda_sw``
      and ``M`` is the number of release-decision layers, so the
      zero-release probability ``p_stay ** M == exp(-Lambda)`` is INDEPENDENT
      of ``M`` (hence of the trajectory's waypoint count ``L``).

``lambda_rg``/``lambda_sw`` are the new "release rate" hyperparameters that
take over the role the old ``mu_rg``/``mu_sw`` played for the all-path score;
``mu_rg``/``mu_sw`` (and ``mode_index.action_matrix``) remain unchanged and
are used ONLY for the minimum-release representative path / discrete
``N_rg*``/``N_sw*`` diagnostics (``hgdp.viterbi_best_path``), which are a
separate, still-valid part of the method (paper Sec. III-A, "Hard-Graph").
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from experiment.protocol_v2.mode_index import ModeIndex

_NEG_INF = float("-inf")

# Paper-default release-rate prior (new_method.md Sec. 9.1): symmetric split
# of Lambda=1 between regrasp and IK switch, matching the paper's existing
# mu_rg = mu_sw = 1 convention.
DEFAULT_LAMBDA_RG = 0.5
DEFAULT_LAMBDA_SW = 0.5


@dataclass(frozen=True)
class ReleaseLayerPrior:
    """Per-layer stay/switch/regrasp probabilities and template target counts."""

    lambda_rg: float
    lambda_sw: float
    num_release_layers: int  # M = L - 1 (interior release-decision layers)
    p_stay: float
    p_rg: float
    p_sw: float
    n_rg: int  # template regrasp targets per source mode: (K - 1) * B
    n_sw: int  # template IK-switch targets per source mode: B - 1


def num_release_layers(num_waypoints: int) -> int:
    """``M = L - 1`` interior release-decision layers for ``L + 1``
    waypoints (release only happens at layers ``l = 1, ..., L-1``; see
    ``hgdp.py`` module docstring).
    """
    l_val = int(num_waypoints) - 1
    return max(l_val - 1, 0)


def layer_probabilities(
    lambda_rg: float,
    lambda_sw: float,
    mode_index: ModeIndex,
    num_release_layers_m: int,
) -> ReleaseLayerPrior:
    """Compute ``(p_stay, p_rg, p_sw)`` such that the total no-release
    probability over ``M`` layers is ``exp(-Lambda)``, independent of ``M``
    (``new_method.md`` Sec. 3.1), where
    ``Lambda = lambda_rg + lambda_sw`` restricted to action categories that
    actually exist in the mode catalog (``K == 1`` disables regrasp,
    ``B == 1`` disables IK switch).
    """
    k_num = int(mode_index.num_grasps)
    b_num = int(mode_index.num_families)
    n_rg = max(0, (k_num - 1) * b_num)
    n_sw = max(0, b_num - 1)
    active_rg = n_rg > 0
    active_sw = n_sw > 0
    lam_rg = float(lambda_rg) if active_rg else 0.0
    lam_sw = float(lambda_sw) if active_sw else 0.0
    lam_total = lam_rg + lam_sw
    m_val = int(num_release_layers_m)

    if lam_total <= 0.0 or m_val <= 0:
        return ReleaseLayerPrior(
            lambda_rg=float(lambda_rg), lambda_sw=float(lambda_sw),
            num_release_layers=m_val, p_stay=1.0, p_rg=0.0, p_sw=0.0,
            n_rg=n_rg, n_sw=n_sw,
        )

    p_stay = math.exp(-lam_total / float(m_val))
    q = 1.0 - p_stay
    p_rg = q * (lam_rg / lam_total) if active_rg else 0.0
    p_sw = q * (lam_sw / lam_total) if active_sw else 0.0
    return ReleaseLayerPrior(
        lambda_rg=float(lambda_rg), lambda_sw=float(lambda_sw),
        num_release_layers=m_val, p_stay=p_stay, p_rg=p_rg, p_sw=p_sw,
        n_rg=n_rg, n_sw=n_sw,
    )


def log_init_prior(num_modes: int) -> float:
    """``log P_init(u) = -log U`` (uniform initial mode prior)."""
    if num_modes <= 0:
        raise ValueError("num_modes must be positive")
    return -math.log(float(num_modes))


def log_transition_matrix(
    mode_index: ModeIndex,
    prior: ReleaseLayerPrior,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Dense ``[U, U]`` log release-transition prior ``log P(v|u)``.

    Row-stochastic: for every source mode ``u``, ``sum_v P(v|u) == 1``
    (see :func:`check_row_normalized`). The diagonal is ``log(p_stay)``,
    same-grasp/different-family entries are ``log(p_sw / n_sw)``, and
    different-grasp entries are ``log(p_rg / n_rg)``. Categories with zero
    template targets (``K == 1`` or ``B == 1``) get ``-inf`` (their prior
    mass is already folded into ``p_stay``/the other category by
    :func:`layer_probabilities`, so this never breaks row normalization).
    """
    k = torch.as_tensor(mode_index.grasp_ids(), device=device, dtype=torch.int64)
    m = torch.as_tensor(mode_index.family_ids(), device=device, dtype=torch.int64)
    same_grasp = k[:, None] == k[None, :]
    same_family = m[:, None] == m[None, :]
    u_num = mode_index.num_modes

    log_stay = math.log(prior.p_stay) if prior.p_stay > 0.0 else _NEG_INF
    log_sw = (
        math.log(prior.p_sw / prior.n_sw)
        if prior.p_sw > 0.0 and prior.n_sw > 0 else _NEG_INF
    )
    log_rg = (
        math.log(prior.p_rg / prior.n_rg)
        if prior.p_rg > 0.0 and prior.n_rg > 0 else _NEG_INF
    )

    out = torch.full((u_num, u_num), _NEG_INF, dtype=dtype, device=device)
    diag = torch.eye(u_num, dtype=torch.bool, device=device)
    ik_switch = same_grasp & (~same_family)
    regrasp = ~same_grasp
    out = torch.where(diag, torch.full_like(out, log_stay), out)
    out = torch.where(ik_switch, torch.full_like(out, log_sw), out)
    out = torch.where(regrasp, torch.full_like(out, log_rg), out)
    return out


def check_row_normalized(log_transition: torch.Tensor, *, atol: float = 1e-9) -> bool:
    """Return ``True`` iff every row of ``exp(log_transition)`` sums to 1."""
    row_sums = torch.logsumexp(log_transition, dim=-1)
    return bool(torch.allclose(row_sums, torch.zeros_like(row_sums), atol=atol))


def release_count_zero_probability(prior: ReleaseLayerPrior) -> float:
    """``Pr(N_rg + N_sw = 0) = p_stay ** M``, which equals ``exp(-Lambda)``
    independent of ``M`` by construction (``new_method.md`` Sec. 3.1).
    """
    if prior.num_release_layers <= 0:
        return 1.0
    return float(prior.p_stay) ** int(prior.num_release_layers)


def prior_mass_by_release_count(prior: ReleaseLayerPrior, max_k: int | None = None) -> tuple[float, ...]:
    """Template prior mass ``π_M(k) = sum_{z: N(z)=k} P_0(z)`` at each
    release level ``k = N_rg + N_sw``.

    Because every release-transition row of ``P(v|u)`` sums to
    ``1 - p_stay`` (independent of the rg/sw split), this collapses to the
    binomial
    ``π_M(k) = C(M, k) (1-p_stay)^k p_stay^{M-k}`` for ``k = 0..M``.
    """
    import math as _math

    m_val = int(prior.num_release_layers)
    if m_val <= 0:
        return (1.0,)
    k_hi = m_val if max_k is None else min(int(max_k), m_val)
    p_stay = float(prior.p_stay)
    p_rel = 1.0 - p_stay
    out: list[float] = []
    for k in range(k_hi + 1):
        out.append(
            float(_math.comb(m_val, k) * (p_rel ** k) * (p_stay ** (m_val - k)))
        )
    return tuple(out)


def k_max_for_mass_coverage(
    prior: ReleaseLayerPrior,
    *,
    mass_threshold: float = 0.999,
) -> int:
    """Smallest ``K`` such that ``sum_{k=0..K} π_M(k) >= mass_threshold``.

    Paper Exp.1 default: cover 99.9% of the template prior mass; for the
    ``Lambda=1`` baseline this is typically ``K_max = 5``.
    """
    if not (0.0 < float(mass_threshold) <= 1.0):
        raise ValueError("mass_threshold must be in (0, 1]")
    pi = prior_mass_by_release_count(prior)
    cum = 0.0
    for k, mass in enumerate(pi):
        cum += float(mass)
        if cum + 1e-15 >= float(mass_threshold):
            return int(k)
    return max(0, len(pi) - 1)
