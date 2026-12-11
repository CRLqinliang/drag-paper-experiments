"""BO calibration objectives for the four operating cases.

Aligned with paper Table ``four_case_design`` lex priorities (scalarized
for Optuna ``direction='minimize'``):

    FP  feasible_preserve:
        L = (1 - ρ_imp) + eps_r * mean_{improved}(D_tilde + eps_t * J_tilde)
        Maximize effective improve rate, then D-first among improved tasks.

    FC  feasible_connectivity:
        L = mean(J_tilde + eps_t * D_tilde)
        J-first over the calibration set.

    IP  infeasible_preserve:
        L = (1 - R_K) + eps_r * mean_{recovered}(D_tilde + eps_t * J_tilde)
        Recovery first, then D-first among recovered tasks.

    IC  infeasible_connectivity:
        L = (1 - R_K) + eps_r * mean_{recovered}(J_tilde + eps_t * D_tilde)
        Recovery first, then J-first among recovered tasks.

The conditional quality is bounded in ``[0, 1]``. ``eps_r`` is strictly
smaller than ``1 / N_cal`` (default ``0.5 / N_cal``), so one additional
improvement/recovery always dominates every possible conditional-quality
change. This is the scalar encoding of the paper's first lexicographic key.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

_CASES = (
    "feasible_preserve",
    "feasible_connectivity",
    "infeasible_preserve",
    "infeasible_connectivity",
)

# Secondary-term defaults for the soft lex tie-break (overridable via ``eps_t``).
CASE_EPS_T: dict[str, float] = {
    "feasible_preserve": 0.1,
    "feasible_connectivity": 0.1,
    "infeasible_preserve": 0.1,
    "infeasible_connectivity": 0.1,
}


@dataclass(frozen=True)
class TaskOutcome:
    """Per-task outcome on the calibration set for one BO trial."""

    task_id: str
    recovered_or_selected: bool  # for infeasible: recovered; for feasible: hard-pass selected
    j_shgdp: float                # +inf if not hard-pass / not recovered
    dev: float
    selected_is_initial: bool = False  # True iff selection kept tau^0 (FP improve gate)
    j_cmp: float = 0.0            # reference-relative XY complexity of selected traj


def default_eps_t(case: str) -> float:
    if case not in CASE_EPS_T:
        raise ValueError(f"unknown case: {case!r}")
    return float(CASE_EPS_T[case])


def _minmax_normalize(values: np.ndarray) -> np.ndarray:
    """Min-max normalize finite values to [0, 1]; +inf -> 1.0 (worst)."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.ones_like(values)
    lo, hi = float(finite.min()), float(finite.max())
    span = hi - lo
    out = np.where(
        np.isfinite(values),
        (values - lo) / span if span > 1e-12 else np.zeros_like(values),
        1.0,
    )
    return out


def q_c_j_first(j_shgdp: np.ndarray, dev: np.ndarray, eps_t: float) -> np.ndarray:
    """Bounded ``Q = (J_tilde + eps_t D_tilde)/(1+eps_t)``."""
    j_tilde = _minmax_normalize(np.asarray(j_shgdp, dtype=np.float64))
    d_tilde = _minmax_normalize(np.asarray(dev, dtype=np.float64))
    eps = float(eps_t)
    return (j_tilde + eps * d_tilde) / (1.0 + eps)


def q_c_d_first(j_shgdp: np.ndarray, dev: np.ndarray, eps_t: float) -> np.ndarray:
    """Bounded ``Q = (D_tilde + eps_t J_tilde)/(1+eps_t)``."""
    j_tilde = _minmax_normalize(np.asarray(j_shgdp, dtype=np.float64))
    d_tilde = _minmax_normalize(np.asarray(dev, dtype=np.float64))
    eps = float(eps_t)
    return (d_tilde + eps * j_tilde) / (1.0 + eps)


# Back-compat aliases used by older tests / docs.
q_c_feasible = q_c_j_first
q_c_infeasible_preserve = q_c_d_first


def _mean_q_c(
    outcomes: Sequence[TaskOutcome],
    eps_t: float,
    *,
    primary: str,
) -> float:
    if not outcomes:
        raise ValueError("calibration outcomes must be non-empty")
    j = np.array([o.j_shgdp for o in outcomes], dtype=np.float64)
    d = np.array([o.dev for o in outcomes], dtype=np.float64)
    if primary == "j":
        q_c = q_c_j_first(j, d, eps_t)
    elif primary == "d":
        q_c = q_c_d_first(j, d, eps_t)
    else:
        raise ValueError(f"primary must be 'j' or 'd', got {primary!r}")
    return float(np.mean(q_c))


def _resolve_eps_r(n_cal: int, eps_r: float | None) -> float:
    if n_cal == 0:
        raise ValueError("calibration outcomes must be non-empty")
    if eps_r is None:
        return 0.5 / float(n_cal)
    if eps_r >= 1.0 / float(n_cal):
        raise ValueError(f"eps_r ({eps_r}) must be < 1/N_cal ({1.0 / n_cal})")
    return float(eps_r)


def _rate_then_conditional(
    outcomes: Sequence[TaskOutcome],
    gated: Sequence[TaskOutcome],
    eps_t: float,
    eps_r: float | None,
    *,
    primary: str,
    worst_fallback: float = 1.0,
) -> float:
    """``L = (1 - rate) + eps_r * mean_{gated}(Q_c)`` with case-specific Q_c."""
    n_cal = len(outcomes)
    eps_r_val = _resolve_eps_r(n_cal, eps_r)
    rate = len(gated) / float(n_cal)
    if not gated:
        cond_q_c = float(worst_fallback)
    else:
        cond_q_c = _mean_q_c(gated, eps_t, primary=primary)
    return float((1.0 - rate) + eps_r_val * cond_q_c)


def bo_objective_feasible_preserve(
    outcomes: Sequence[TaskOutcome],
    eps_t: float,
    eps_r: float | None = None,
) -> float:
    """FP: improve-rate first, then D-first among improved selections."""
    improved = [
        o for o in outcomes
        if o.recovered_or_selected and (not o.selected_is_initial) and np.isfinite(o.j_shgdp)
    ]
    return _rate_then_conditional(outcomes, improved, eps_t, eps_r, primary="d")


def bo_objective_feasible_connectivity(outcomes: Sequence[TaskOutcome], eps_t: float) -> float:
    """FC: mean(J_tilde + eps_t * D_tilde)."""
    return _mean_q_c(outcomes, eps_t, primary="j")


def bo_objective_feasible(outcomes: Sequence[TaskOutcome], eps_t: float) -> float:
    """Back-compat: same form as FC / shared J-first mean Q_c."""
    return bo_objective_feasible_connectivity(outcomes, eps_t)


def bo_objective_infeasible_preserve(
    outcomes: Sequence[TaskOutcome],
    eps_t: float,
    eps_r: float | None = None,
) -> float:
    """IP: recovery-first, then Dev-first conditional quality."""
    recovered = [o for o in outcomes if o.recovered_or_selected]
    return _rate_then_conditional(outcomes, recovered, eps_t, eps_r, primary="d")


def bo_objective_infeasible_connectivity(
    outcomes: Sequence[TaskOutcome],
    eps_t: float,
    eps_r: float | None = None,
) -> float:
    """IC: recovery-first, then J-first conditional quality."""
    recovered = [o for o in outcomes if o.recovered_or_selected]
    return _rate_then_conditional(outcomes, recovered, eps_t, eps_r, primary="j")


def bo_objective_infeasible(
    outcomes: Sequence[TaskOutcome],
    eps_t: float,
    eps_r: float | None = None,
    *,
    primary: str = "d",
) -> float:
    """Back-compat wrapper; default primary='d' matches legacy IP-only behavior."""
    recovered = [o for o in outcomes if o.recovered_or_selected]
    return _rate_then_conditional(outcomes, recovered, eps_t, eps_r, primary=primary)


def bo_objective(
    case: str,
    outcomes: Sequence[TaskOutcome],
    eps_t: float | None = None,
    eps_r: float | None = None,
) -> float:
    """Dispatch the case-specific BO loss (Optuna ``direction='minimize'``)."""
    if case not in _CASES:
        raise ValueError(f"unknown case: {case!r}")
    eps = float(default_eps_t(case) if eps_t is None else eps_t)
    if case == "feasible_preserve":
        return bo_objective_feasible_preserve(outcomes, eps, eps_r)
    if case == "feasible_connectivity":
        return bo_objective_feasible_connectivity(outcomes, eps)
    if case == "infeasible_preserve":
        return bo_objective_infeasible_preserve(outcomes, eps, eps_r)
    if case == "infeasible_connectivity":
        return bo_objective_infeasible_connectivity(outcomes, eps, eps_r)
    raise ValueError(f"unknown case: {case!r}")


# ---------------------------------------------------------------------------
# v3: FIXED-scale calibration losses (same lex structure as above).
# ---------------------------------------------------------------------------

DEFAULT_WORST_Q = 3.0


@dataclass(frozen=True)
class FixedScales:
    """Calibration-set-fixed normalization scales for the BO loss (NOT the
    same object as ``proposal.ComponentScales``, which normalizes the
    Langevin *search* objective's terms -- this normalizes ``J_shgdp`` and
    ``Dev`` compared by ``bo_objectives`` itself).
    """

    j_scale: float
    dev_scale: float

    def __post_init__(self) -> None:
        floor = 1e-6
        if float(self.j_scale) < floor:
            object.__setattr__(self, "j_scale", floor)
        if float(self.dev_scale) < floor:
            object.__setattr__(self, "dev_scale", floor)


def _fixed_normalize(values: np.ndarray, scale: float, worst_q: float) -> np.ndarray:
    """Fixed-scale map to ``[0, 1]``; non-finite values map to 1.

    ``worst_q`` is the finite saturation multiple: a value equal to
    ``worst_q * scale`` is already maximally bad. Bounding is required for
    the improve/recovery-rate term to be provably lexicographically primary.
    """
    if float(worst_q) <= 0.0:
        raise ValueError("worst_q must be positive")
    values = np.asarray(values, dtype=np.float64)
    with np.errstate(invalid="ignore", over="ignore"):
        out = values / (float(scale) * float(worst_q))
    return np.where(np.isfinite(values), np.clip(out, 0.0, 1.0), 1.0)


def q_c_j_first_fixed(
    j_shgdp: np.ndarray, dev: np.ndarray, eps_t: float, scales: FixedScales, worst_q: float = DEFAULT_WORST_Q,
) -> np.ndarray:
    """Bounded fixed-scale quality-primary conditional score."""
    j_tilde = _fixed_normalize(np.asarray(j_shgdp, dtype=np.float64), scales.j_scale, worst_q)
    d_tilde = _fixed_normalize(np.asarray(dev, dtype=np.float64), scales.dev_scale, worst_q)
    eps = float(eps_t)
    return (j_tilde + eps * d_tilde) / (1.0 + eps)


def q_c_d_first_fixed(
    j_shgdp: np.ndarray, dev: np.ndarray, eps_t: float, scales: FixedScales, worst_q: float = DEFAULT_WORST_Q,
) -> np.ndarray:
    """Bounded fixed-scale deviation-primary conditional score."""
    j_tilde = _fixed_normalize(np.asarray(j_shgdp, dtype=np.float64), scales.j_scale, worst_q)
    d_tilde = _fixed_normalize(np.asarray(dev, dtype=np.float64), scales.dev_scale, worst_q)
    eps = float(eps_t)
    return (d_tilde + eps * j_tilde) / (1.0 + eps)


def _mean_q_c_fixed(
    outcomes: Sequence[TaskOutcome], eps_t: float, scales: FixedScales, *, primary: str, worst_q: float,
) -> float:
    if not outcomes:
        raise ValueError("calibration outcomes must be non-empty")
    j = np.array([o.j_shgdp for o in outcomes], dtype=np.float64)
    d = np.array([o.dev for o in outcomes], dtype=np.float64)
    if primary == "j":
        q_c = q_c_j_first_fixed(j, d, eps_t, scales, worst_q)
    elif primary == "d":
        q_c = q_c_d_first_fixed(j, d, eps_t, scales, worst_q)
    else:
        raise ValueError(f"primary must be 'j' or 'd', got {primary!r}")
    return float(np.mean(q_c))


def _rate_then_conditional_fixed(
    outcomes: Sequence[TaskOutcome],
    gated: Sequence[TaskOutcome],
    eps_t: float,
    eps_r: float | None,
    scales: FixedScales,
    *,
    primary: str,
    worst_q: float,
) -> float:
    n_cal = len(outcomes)
    eps_r_val = _resolve_eps_r(n_cal, eps_r)
    rate = len(gated) / float(n_cal)
    if not gated:
        cond_q_c = 1.0
    else:
        cond_q_c = _mean_q_c_fixed(gated, eps_t, scales, primary=primary, worst_q=worst_q)
    return float((1.0 - rate) + eps_r_val * cond_q_c)


def bo_objective_fixed_scale(
    case: str,
    outcomes: Sequence[TaskOutcome],
    scales: FixedScales,
    eps_t: float | None = None,
    eps_r: float | None = None,
    worst_q: float = DEFAULT_WORST_Q,
) -> float:
    """v3 dispatch: lex priorities with fixed calibration ``scales``."""
    if case not in _CASES:
        raise ValueError(f"unknown case: {case!r}")
    eps = float(default_eps_t(case) if eps_t is None else eps_t)
    if case == "feasible_preserve":
        improved = [
            o for o in outcomes
            if o.recovered_or_selected and (not o.selected_is_initial) and np.isfinite(o.j_shgdp)
        ]
        return _rate_then_conditional_fixed(
            outcomes, improved, eps, eps_r, scales, primary="d", worst_q=worst_q,
        )
    if case == "feasible_connectivity":
        return _mean_q_c_fixed(outcomes, eps, scales, primary="j", worst_q=worst_q)
    if case == "infeasible_preserve":
        recovered = [o for o in outcomes if o.recovered_or_selected]
        return _rate_then_conditional_fixed(
            outcomes, recovered, eps, eps_r, scales, primary="d", worst_q=worst_q,
        )
    if case == "infeasible_connectivity":
        recovered = [o for o in outcomes if o.recovered_or_selected]
        return _rate_then_conditional_fixed(
            outcomes, recovered, eps, eps_r, scales, primary="j", worst_q=worst_q,
        )
    raise ValueError(f"unknown case: {case!r}")


# ---------------------------------------------------------------------------
# v5 Stage-1 weight-independent surrogate proxies (no HG-DP).
# ---------------------------------------------------------------------------

DEFAULT_GAMMA_CMP_PROXY = 0.1


@dataclass(frozen=True)
class SurrogateOutcome:
    """Per-task Stage-1 outcome built from proposal terms only."""

    task_id: str
    connectivity: float          # J_esdp + J_pos of the selected proposal
    connectivity0: float         # J_esdp + J_pos of tau^0
    dev: float
    j_cmp: float
    improved: bool               # connectivity < connectivity0


def bo_proxy_stage1_fp(
    outcomes: Sequence[SurrogateOutcome],
    *,
    eps_r: float | None = None,
    eps_t: float = 0.1,
) -> float:
    """FP Stage-1: improve-rate first, then deviation among improved."""
    n_cal = len(outcomes)
    if n_cal == 0:
        raise ValueError("calibration outcomes must be non-empty")
    eps_r_val = _resolve_eps_r(n_cal, eps_r)
    improved = [o for o in outcomes if o.improved]
    rate = len(improved) / float(n_cal)
    if not improved:
        return float(1.0 - rate + eps_r_val * 1.0)
    d = np.asarray([o.dev for o in improved], dtype=np.float64)
    c = np.asarray([o.connectivity for o in improved], dtype=np.float64)
    d_tilde = _minmax_normalize(d)
    c_tilde = _minmax_normalize(c)
    q = (d_tilde + float(eps_t) * c_tilde) / (1.0 + float(eps_t))
    return float((1.0 - rate) + eps_r_val * float(np.mean(q)))


def bo_proxy_stage1_fc(
    outcomes: Sequence[SurrogateOutcome],
    *,
    gamma_cmp: float = DEFAULT_GAMMA_CMP_PROXY,
    scales: FixedScales | None = None,
) -> float:
    """FC Stage-1: fixed ``Q = C_tilde + gamma_cmp * J_cmp`` (weight-independent)."""
    if not outcomes:
        raise ValueError("calibration outcomes must be non-empty")
    c = np.asarray([o.connectivity for o in outcomes], dtype=np.float64)
    cmp = np.asarray([o.j_cmp for o in outcomes], dtype=np.float64)
    if scales is None:
        c_tilde = _minmax_normalize(c)
    else:
        c_tilde = _fixed_normalize(c, scales.j_scale, DEFAULT_WORST_Q)
    cmp_clip = np.clip(cmp, 0.0, 10.0)
    q = c_tilde + float(gamma_cmp) * cmp_clip
    return float(np.mean(q))


def bo_proxy_stage1(case: str, outcomes: Sequence[SurrogateOutcome], **kwargs: Any) -> float:
    if case == "feasible_preserve":
        return bo_proxy_stage1_fp(outcomes, **{k: v for k, v in kwargs.items() if k in ("eps_r", "eps_t")})
    if case == "feasible_connectivity":
        return bo_proxy_stage1_fc(
            outcomes,
            **{k: v for k, v in kwargs.items() if k in ("gamma_cmp", "scales")},
        )
    raise ValueError(f"Stage-1 proxy is only defined for FP/FC, got {case!r}")


def bo_objective_fc_verified(
    outcomes: Sequence[TaskOutcome],
    scales: FixedScales,
    *,
    gamma_cmp: float = DEFAULT_GAMMA_CMP_PROXY,
    eps_t: float = 0.1,
    worst_q: float = DEFAULT_WORST_Q,
) -> float:
    """FC Stage-2 verified loss: mean ``Q_FC`` with a soft deviation term."""
    if not outcomes:
        raise ValueError("calibration outcomes must be non-empty")
    j = np.asarray([o.j_shgdp for o in outcomes], dtype=np.float64)
    d = np.asarray([o.dev for o in outcomes], dtype=np.float64)
    cmp = np.asarray([o.j_cmp for o in outcomes], dtype=np.float64)
    j_tilde = _fixed_normalize(j, scales.j_scale, worst_q)
    d_tilde = _fixed_normalize(d, scales.dev_scale, worst_q)
    cmp_clip = np.clip(np.where(np.isfinite(cmp), cmp, 10.0), 0.0, 10.0)
    q = j_tilde + float(gamma_cmp) * cmp_clip + float(eps_t) * d_tilde
    return float(np.mean(q / (1.0 + float(eps_t))))
