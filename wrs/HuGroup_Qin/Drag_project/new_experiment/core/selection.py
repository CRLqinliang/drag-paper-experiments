"""Final trajectory selection for protocol_v2.

IC (canonical repair setting) uses a weight-consistent verified score over
the hard-pass set ``Omega``:

    tau* = argmin_{tau in Omega} (J_tilde_shgdp + lambda_dev * J_tilde_dev
                                  [+ lambda_cmp * J_tilde_cmp])

Legacy FP / FC / IP helpers remain for compatibility with older tests and
ablations, but the paper protocol is IC-only.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


DEFAULT_GAMMA_CMP = 0.1
DEFAULT_WORST_Q = 5.0


@dataclass(frozen=True)
class Candidate:
    """One member of the final candidate set ``Omega``."""

    candidate_id: str
    j_shgdp: float          # +inf if this candidate did not hard-pass
    dev: float               # Dev(tau, tau0), >= 0
    hard_pass: bool
    is_initial: bool = False
    j_cmp: float = 0.0       # reference-relative XY complexity
    c_star: float = float("inf")  # weighted min action cost; +inf if hard-fail

    def q_fc(self, gamma_cmp: float = DEFAULT_GAMMA_CMP) -> float:
        return float(self.j_shgdp) + float(gamma_cmp) * float(self.j_cmp)

    @property
    def is_zero_release(self) -> bool:
        return bool(self.hard_pass) and float(self.c_star) == 0.0


@dataclass(frozen=True)
class SelectionResult:
    selected: Candidate | None
    failure_reason: str | None

    @property
    def ok(self) -> bool:
        return self.selected is not None


@dataclass(frozen=True)
class SelectionScales:
    """Frozen scales for weight-consistent IC verified selection."""

    j_scale: float
    dev_scale: float
    cmp_scale: float = 1.0
    worst_q: float = DEFAULT_WORST_Q

    def __post_init__(self) -> None:
        floor = 1e-12
        if float(self.j_scale) < floor:
            object.__setattr__(self, "j_scale", floor)
        if float(self.dev_scale) < floor:
            object.__setattr__(self, "dev_scale", floor)
        if float(self.cmp_scale) < floor:
            object.__setattr__(self, "cmp_scale", floor)
        if float(self.worst_q) <= 0.0:
            raise ValueError("worst_q must be positive")


def build_omega(
    hard_passed: Sequence[Candidate],
    initial: Candidate | None,
) -> list[Candidate]:
    """``Omega = Psi_K^+ union {tau0}`` if ``tau0`` hard-passes, else ``Psi_K^+``."""
    omega = [c for c in hard_passed if c.hard_pass]
    if initial is not None and initial.hard_pass:
        omega = omega + [initial]
    return omega


def _pick_min(candidates: Sequence[Candidate], keys: tuple[str, ...]) -> Candidate:
    def key_fn(c: Candidate):
        return tuple(getattr(c, k) for k in keys)

    return min(candidates, key=key_fn)


def _fixed_unit(value: float, scale: float, worst_q: float) -> float:
    if not (value == value) or value == float("inf") or value == float("-inf"):
        return 1.0
    return float(min(max(float(value) / (float(scale) * float(worst_q)), 0.0), 1.0))


def verified_score_ic(
    candidate: Candidate,
    *,
    lambda_dev: float,
    lambda_cmp: float = 0.0,
    scales: SelectionScales,
) -> float:
    """Normalized weight-consistent verified score for one hard-pass candidate."""
    j_t = _fixed_unit(candidate.j_shgdp, scales.j_scale, scales.worst_q)
    d_t = _fixed_unit(candidate.dev, scales.dev_scale, scales.worst_q)
    c_t = _fixed_unit(candidate.j_cmp, scales.cmp_scale, scales.worst_q)
    return float(j_t + float(lambda_dev) * d_t + float(lambda_cmp) * c_t)


def select_ic_verified(
    omega: Sequence[Candidate],
    *,
    lambda_dev: float,
    lambda_cmp: float = 0.0,
    scales: SelectionScales,
) -> SelectionResult:
    """IC verified selection: one trajectory from ``Omega`` via trial weights."""
    if not omega:
        return SelectionResult(None, "no_hard_valid_proposal")
    best = min(
        omega,
        key=lambda c: (
            verified_score_ic(
                c, lambda_dev=lambda_dev, lambda_cmp=lambda_cmp, scales=scales,
            ),
            c.candidate_id,
        ),
    )
    return SelectionResult(best, None)


def select_hard_output(
    omega: Sequence[Candidate],
    tau0: Candidate | None = None,
) -> SelectionResult:
    """Hard-output policy used by e04/e05.

    1. If ``tau0`` is zero-release, return it unchanged.
    2. Else lexicographic ``(C*, J_shgdp)`` over hard-pass candidates.

    ``J_dev`` is not an objective or tie-breaker in Tables III/IV.
    """
    hat: list[Candidate] = [c for c in omega if c.hard_pass]
    if tau0 is not None and tau0.hard_pass:
        if not any(c.candidate_id == tau0.candidate_id for c in hat):
            hat = hat + [tau0]
    if tau0 is not None and tau0.is_zero_release:
        return SelectionResult(tau0, None)
    if not hat:
        return SelectionResult(None, "no_hard_valid_proposal")
    return SelectionResult(_pick_min(hat, ("c_star", "j_shgdp", "candidate_id")), None)


def select_preserve_feasible(
    omega: Sequence[Candidate],
    *,
    eps_j: float = 0.0,
) -> SelectionResult:
    """Legacy FP helper: improving-set, then minimum deviation and score."""
    initials = [c for c in omega if c.is_initial and c.hard_pass]
    if not initials:
        return SelectionResult(None, "missing_initial")
    tau0 = initials[0]
    improved = [
        c for c in omega
        if (not c.is_initial) and c.hard_pass and c.j_shgdp < float(tau0.j_shgdp) - float(eps_j)
    ]
    if not improved:
        return SelectionResult(tau0, None)
    return SelectionResult(_pick_min(improved, ("dev", "j_shgdp")), None)


def select_preserve_infeasible(omega: Sequence[Candidate]) -> SelectionResult:
    """Legacy IP helper: minimum deviation and score over hard-pass ``Omega``."""
    if not omega:
        return SelectionResult(None, "no_hard_valid_proposal")
    return SelectionResult(_pick_min(omega, ("dev", "j_shgdp")), None)


def select_connectivity(
    omega: Sequence[Candidate],
    *,
    use_q_fc: bool = False,
    gamma_cmp: float = DEFAULT_GAMMA_CMP,
) -> SelectionResult:
    """Legacy connectivity helper.

    FC with complexity: minimize ``(Q_FC, Dev)``.
    Without ``use_q_fc``: minimize ``(J_shgdp, Dev)`` (legacy only).
    """
    if not omega:
        return SelectionResult(None, "no_hard_valid_proposal")
    if use_q_fc:
        return SelectionResult(
            min(omega, key=lambda c: (c.q_fc(gamma_cmp), c.dev)),
            None,
        )
    return SelectionResult(_pick_min(omega, ("j_shgdp", "dev")), None)


def select(
    case: str,
    hard_passed: Sequence[Candidate],
    initial: Candidate | None,
    *,
    initial_hard_pass: bool,
    b_pre: float = 0.05,
    gamma_cmp: float = DEFAULT_GAMMA_CMP,
    lambda_dev: float = 0.0,
    lambda_cmp: float = 0.0,
    selection_scales: SelectionScales | None = None,
) -> SelectionResult:
    """Dispatch selection.

    Canonical paper path is ``infeasible_connectivity`` with weight-consistent
    verified selection. Other cases remain for legacy tests/ablations.
    """
    del b_pre  # unused; kept in signature for compatibility
    omega = build_omega(hard_passed, initial)
    if not omega:
        return SelectionResult(None, "empty_omega")

    if case == "feasible_preserve":
        if not initial_hard_pass:
            raise ValueError("feasible_preserve requires an initially hard-pass trajectory")
        return select_preserve_feasible(omega)
    if case == "feasible_connectivity":
        if not initial_hard_pass:
            raise ValueError("feasible_connectivity requires an initially hard-pass trajectory")
        return select_connectivity(omega, use_q_fc=True, gamma_cmp=gamma_cmp)
    if case == "infeasible_preserve":
        if initial_hard_pass:
            raise ValueError("infeasible_preserve requires an initially hard-fail trajectory")
        return select_preserve_infeasible(omega)
    if case == "infeasible_connectivity":
        if initial_hard_pass:
            raise ValueError("infeasible_connectivity requires an initially hard-fail trajectory")
        if selection_scales is None:
            # Fallback keeps old tests runnable; repair_v2 always passes scales.
            selection_scales = SelectionScales(j_scale=1.0, dev_scale=1.0, cmp_scale=1.0)
        return select_ic_verified(
            omega,
            lambda_dev=lambda_dev,
            lambda_cmp=lambda_cmp,
            scales=selection_scales,
        )
    raise ValueError(f"unknown case: {case!r}")
