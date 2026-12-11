"""B-spline proposal objective ``J_pr`` and equal-gradient-budget Adam /
Langevin optimizers (paper/main.tex Eqs. proposal_objective_compact,
langevin_delta_compact; plan Sec. 3.3, "等预算 Adam/Langevin").

This module ties together (but does not reimplement) the pieces built
elsewhere in ``experiment/protocol_v2``:

    - ``bspline.py``            : single resample-once + differentiable
                                   B-spline evaluation, J_dev, J_geo.
    - ``softdp.py``             : two-stage EBM-SoftDP, J_pos, J_btl.
    - ``ebm_cost.py``           : calibrated softplus mode cost.

The local mode-cost tensor ``c[l, u]`` is supplied by the caller via
``local_cost_fn(p_bar) -> c`` rather than being computed here, so this
module has no dependency on the live EBM/WRS robot stack and can be fully
unit-tested with a synthetic cost function (see ``test_proposal_v2.py``).
In production, ``local_cost_fn`` wraps
``FamilyAwareEBM.forward_dense`` + ``ebm_cost.mode_cost`` with the
checkpoint's calibrated ``h_e``/``t_e``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable

import numpy as np
import torch

from new_experiment.common.workspace_bounds import (
    EBM_HARD_BOUNDS,
    assert_se2_in_ebm_domain,
    project_delta_to_bounds,
    se2_in_bounds,
)
from new_experiment.core import transition_prior
from new_experiment.core.bspline import (
    DBSReference,
    ResampledProposal,
    d_bs,
    evaluate_bspline_torch,
    j_cmp,
    j_dev,
    resample_once,
    _apply_interior_delta,
)
from new_experiment.core.softdp import (
    align_btl_layer_mask,
    balance_term,
    bottleneck_term,
    layer_mask_from_s_window,
    local_cost_normalized,
    pointwise_term,
    pose_score,
    two_stage_bestdp_fast,
    two_stage_softdp,
    two_stage_softdp_fast,
)

if TYPE_CHECKING:
    from new_experiment.core.mode_index import ModeIndex

LocalCostFn = Callable[[torch.Tensor], torch.Tensor]  # p_bar [L+1, 3] -> c [L+1, U]


@dataclass(frozen=True)
class ProposalWeights:
    lambda_sdp: float
    lambda_pos: float
    lambda_btl: float
    lambda_dev: float
    lambda_cmp: float = 0.0
    lambda_ctl: float = 0.0
    lambda_len: float = 0.0
    lambda_cur: float = 0.0
    lambda_box: float = 0.0
    lambda_best: float = 0.0
    t_s: float = 1.0
    t_p: float = 1.0
    t_b: float = 0.5

    @property
    def lambda_geo(self) -> float:
        """Legacy alias for ``lambda_cmp``."""
        return float(self.lambda_cmp)


def make_proposal_weights(
    *,
    lambda_sdp: float,
    lambda_pos: float,
    lambda_btl: float,
    lambda_dev: float,
    lambda_cmp: float | None = None,
    lambda_geo: float | None = None,
    lambda_ctl: float = 0.0,
    lambda_len: float = 0.0,
    lambda_cur: float = 0.0,
    lambda_box: float = 0.0,
    lambda_best: float = 0.0,
    t_s: float = 1.0,
    t_p: float = 1.0,
    t_b: float = 0.5,
) -> ProposalWeights:
    """Construct weights accepting either ``lambda_cmp`` or legacy ``lambda_geo``."""
    if lambda_cmp is None and lambda_geo is None:
        cmp_val = 0.0
    elif lambda_cmp is None:
        cmp_val = float(lambda_geo)
    elif lambda_geo is None:
        cmp_val = float(lambda_cmp)
    else:
        if abs(float(lambda_cmp) - float(lambda_geo)) > 1e-12:
            raise ValueError("lambda_cmp and lambda_geo disagree")
        cmp_val = float(lambda_cmp)
    return ProposalWeights(
        lambda_sdp=float(lambda_sdp),
        lambda_pos=float(lambda_pos),
        lambda_btl=float(lambda_btl),
        lambda_dev=float(lambda_dev),
        lambda_cmp=cmp_val,
        lambda_ctl=float(lambda_ctl),
        lambda_len=float(lambda_len),
        lambda_cur=float(lambda_cur),
        lambda_box=float(lambda_box),
        lambda_best=float(lambda_best),
        t_s=float(t_s),
        t_p=float(t_p),
        t_b=float(t_b),
    )


@dataclass(frozen=True)
class ComponentScales:
    """Fixed, per-calibration-set standard deviations for every ``J_*`` term.

    Rescaled as ``J / scale`` before ``lambda_*`` weights, with ``scale``
    storing the calibration standard deviation. Means are unused for scoring
    (subtracting a constant does not change rankings or gradients) but may
    still be stored for diagnostics. Computed ONCE from a calibration set
    (see ``repair_v2.compute_calibration_scales``) and then reused, frozen,
    for every BO trial and every held-out evaluation.

    ``scale_dev`` uses ``B_pre`` because ``J_dev`` is identically 0 on
    ``tau^0``. ``scale_cmp`` stays 1.0 because ``J_cmp`` is already a
    dimensionless relative excess.
    """

    scale_sdp: float = 1.0
    scale_pos: float = 1.0
    scale_btl: float = 1.0
    scale_dev: float = 1.0
    scale_cmp: float = 1.0
    scale_best: float = 1.0
    mean_sdp: float = 0.0
    mean_pos: float = 0.0
    mean_btl: float = 0.0
    mean_dev: float = 0.0
    mean_cmp: float = 0.0
    mean_best: float = 0.0

    def __post_init__(self) -> None:
        floor = 1e-6
        for name in ("scale_sdp", "scale_pos", "scale_btl", "scale_dev", "scale_cmp", "scale_best"):
            if float(getattr(self, name)) < floor:
                object.__setattr__(self, name, floor)

    @property
    def scale_geo(self) -> float:
        """Legacy alias for ``scale_cmp``."""
        return float(self.scale_cmp)


def make_component_scales(
    *,
    scale_sdp: float = 1.0,
    scale_pos: float = 1.0,
    scale_btl: float = 1.0,
    scale_dev: float = 1.0,
    scale_cmp: float | None = None,
    scale_geo: float | None = None,
    scale_best: float = 1.0,
    mean_sdp: float = 0.0,
    mean_pos: float = 0.0,
    mean_btl: float = 0.0,
    mean_dev: float = 0.0,
    mean_cmp: float = 0.0,
    mean_best: float = 0.0,
) -> ComponentScales:
    """Construct scales accepting either ``scale_cmp`` or legacy ``scale_geo``."""
    if scale_cmp is None and scale_geo is None:
        cmp_val = 1.0
    elif scale_cmp is None:
        cmp_val = float(scale_geo)
    elif scale_geo is None:
        cmp_val = float(scale_cmp)
    else:
        if abs(float(scale_cmp) - float(scale_geo)) > 1e-12:
            raise ValueError("scale_cmp and scale_geo disagree")
        cmp_val = float(scale_cmp)
    return ComponentScales(
        scale_sdp=float(scale_sdp),
        scale_pos=float(scale_pos),
        scale_btl=float(scale_btl),
        scale_dev=float(scale_dev),
        scale_cmp=float(cmp_val),
        scale_best=float(scale_best),
        mean_sdp=float(mean_sdp),
        mean_pos=float(mean_pos),
        mean_btl=float(mean_btl),
        mean_dev=float(mean_dev),
        mean_cmp=float(mean_cmp),
        mean_best=float(mean_best),
    )


DEFAULT_SCALES = ComponentScales()


@dataclass(frozen=True)
class ProposalTerms:
    """Every unweighted AND weighted component, so nothing is silently lost
    behind the scalar total (plan / exp_detail spirit: "Keep every term
    separately in logs. Never save only the weighted total.").

    ``j_sdp``/``j_pos``/``j_btl``/``j_dev``/``j_cmp`` remain the RAW
    unweighted terms. ``j_*_n`` are the same terms divided by their fixed
    calibration standard deviation; ``weighted_*`` is ``lambda_* * j_*_n``.
    ``j_bal`` is an unweighted diagnostic (adjacent-``Q`` balance); it is
    not part of ``j_pr``. Legacy ``j_geo`` / ``weighted_geo`` accessors
    remain available for older diagnostics.
    """

    j_sdp: float
    j_pos: float
    j_btl: float
    j_dev: float
    j_cmp: float
    j_pr: float
    weighted_sdp: float
    weighted_pos: float
    weighted_btl: float
    weighted_dev: float
    weighted_cmp: float
    j_sdp_n: float = 0.0
    j_pos_n: float = 0.0
    j_btl_n: float = 0.0
    j_dev_n: float = 0.0
    j_cmp_n: float = 0.0
    j_bal: float = 0.0
    j_best: float = float("nan")
    weighted_best: float = 0.0

    @property
    def j_geo(self) -> float:
        return float(self.j_cmp)

    @property
    def weighted_geo(self) -> float:
        return float(self.weighted_cmp)

    @property
    def j_geo_n(self) -> float:
        return float(self.j_cmp_n)


def _materialize_terms(
    j_sdp: torch.Tensor,
    j_pos: torch.Tensor,
    j_btl: torch.Tensor,
    j_dev_val: torch.Tensor,
    j_cmp_val: torch.Tensor,
    j_sdp_n: torch.Tensor,
    j_pos_n: torch.Tensor,
    j_btl_n: torch.Tensor,
    j_dev_n: torch.Tensor,
    j_cmp_n: torch.Tensor,
    w_sdp: torch.Tensor,
    w_pos: torch.Tensor,
    w_btl: torch.Tensor,
    w_dev: torch.Tensor,
    w_cmp: torch.Tensor,
    j_pr: torch.Tensor,
    j_bal: torch.Tensor | float = 0.0,
    j_best: torch.Tensor | float = float("nan"),
    w_best: torch.Tensor | float = 0.0,
) -> ProposalTerms:
    j_bal_f = float(j_bal.item()) if torch.is_tensor(j_bal) else float(j_bal)
    j_best_f = float(j_best.item()) if torch.is_tensor(j_best) else float(j_best)
    w_best_f = float(w_best.item()) if torch.is_tensor(w_best) else float(w_best)
    return ProposalTerms(
        j_sdp=float(j_sdp.item()), j_pos=float(j_pos.item()), j_btl=float(j_btl.item()),
        j_dev=float(j_dev_val.item()), j_cmp=float(j_cmp_val.item()), j_pr=float(j_pr.item()),
        weighted_sdp=float(w_sdp.item()), weighted_pos=float(w_pos.item()),
        weighted_btl=float(w_btl.item()), weighted_dev=float(w_dev.item()),
        weighted_cmp=float(w_cmp.item()),
        j_sdp_n=float(j_sdp_n.item()), j_pos_n=float(j_pos_n.item()), j_btl_n=float(j_btl_n.item()),
        j_dev_n=float(j_dev_n.item()) if torch.is_tensor(j_dev_n) else float(j_dev_n),
        j_cmp_n=float(j_cmp_n.item()) if torch.is_tensor(j_cmp_n) else float(j_cmp_n),
        j_bal=j_bal_f,
        j_best=j_best_f,
        weighted_best=w_best_f,
    )


def compute_j_pr(
    p_bar: torch.Tensor,
    s_values: np.ndarray,
    local_cost_fn: LocalCostFn,
    action_matrix: torch.Tensor,
    initial_control_points: torch.Tensor,
    delta: torch.Tensor,
    weights: ProposalWeights,
    *,
    tabletop_bounds: dict | None = None,
    scales: ComponentScales | None = None,
    r_theta: float = 1.0,
    interior_free_mask: np.ndarray | None = None,
    dbs_ref: DBSReference | None = None,
    materialize_terms: bool = True,
    mode_index: "ModeIndex | None" = None,
    mu_rg: float = 1.0,
    mu_sw: float = 1.0,
    lambda_rg: float = transition_prior.DEFAULT_LAMBDA_RG,
    lambda_sw: float = transition_prior.DEFAULT_LAMBDA_SW,
    btl_layer_mask: np.ndarray | None = None,
    btl_s_window: tuple[float, float] | None = None,
    stay_only: bool = False,
) -> tuple[torch.Tensor, ProposalTerms]:
    """Compute ``J_pr`` and every component term for one proposal.

    ``p_bar`` must be the output of evaluating the CURRENT proposal's
    B-spline at ``s_values`` (see ``bspline.evaluate_bspline_torch``);
    ``local_cost_fn(p_bar)`` returns the local mode-cost tensor
    ``c[L+1, U]`` (already ``softplus((E-h_e)/t_e)``-calibrated, NOT yet
    length-normalized -- ``c_bar`` normalization happens inside this
    function so ``local_cost_fn`` stays agnostic to trajectory length).

    ``scales`` (default: identity, i.e. no-op) divides every unweighted
    term by a fixed calibration standard deviation BEFORE the case-specific
    ``lambda_*`` is applied (no mean subtraction). ``r_theta`` scales
    ``J_dev``'s yaw component into length units. When ``interior_free_mask``
    is given, ``J_dev`` is the continuous arc-length ``D_BS`` on control
    points (paper Eq. j_dev); otherwise a waypoint-aligned fallback is used.
    Geometry / bottleneck / ctl terms remain in the API but are zeroed in
    the paper BO protocol.

    When ``materialize_terms=False``, only ``terms.j_pr`` is synchronized
    to a Python float (for best-state comparisons); other term fields are
    left as NaN. Callers that need the full diagnostic bag must pass
    ``materialize_terms=True`` (the default, preserving prior behavior).

    When ``mode_index`` is given (the production/default path), SoftDP uses
    the structured, prior-weighted ``two_stage_softdp_fast`` path
    (``O(K^2 + U*B)`` per layer) with ``lambda_rg``/``lambda_sw`` (the
    release-count PRIOR rate; ``paper/new_method.md``) -- ``mu_rg``/
    ``mu_sw`` are NOT used in this path. Otherwise (``mode_index=None``,
    a legacy/diagnostic fallback with no grasp/family structure to build a
    prior from) the dense ``two_stage_softdp`` path on the OLD cost-based
    ``action_matrix``/``mu_rg``/``mu_sw`` is used unchanged.
    """
    scales = scales or DEFAULT_SCALES
    c = local_cost_fn(p_bar)
    L_plus_1 = c.shape[0]
    c_bar = local_cost_normalized(c, L_plus_1)

    if mode_index is not None:
        j_sdp, _ = two_stage_softdp_fast(
            c_bar, mode_index, lambda_rg, lambda_sw, weights.t_s,
            stay_only=stay_only,
        )
        j_best, _ = two_stage_bestdp_fast(
            c_bar, mode_index, lambda_rg, lambda_sw, weights.t_s,
            stay_only=stay_only,
        )
    else:
        j_sdp, _ = two_stage_softdp(c_bar, action_matrix, weights.t_s)
        j_best = j_sdp.new_tensor(float("nan"))
    q = pose_score(c, weights.t_p)
    j_pos = pointwise_term(q)
    btl_mask_t = None
    if btl_s_window is not None:
        btl_mask_t = torch.as_tensor(
            layer_mask_from_s_window(s_values, float(btl_s_window[0]), float(btl_s_window[1])),
            dtype=torch.bool, device=q.device,
        )
    elif btl_layer_mask is not None:
        # Arc-length resample changes L+1; map the cut mask in s-space.
        aligned = align_btl_layer_mask(
            btl_layer_mask, n_new=int(q.shape[-1]), s_new=s_values,
        )
        btl_mask_t = torch.as_tensor(aligned, dtype=torch.bool, device=q.device)
    j_btl = bottleneck_term(q, weights.t_b, layer_mask=btl_mask_t)
    j_bal = balance_term(q)
    j_dev_val = j_dev(
        p_bar, s_values, initial_control_points, delta,
        lambda_ctl=weights.lambda_ctl, r_theta=r_theta,
        interior_free_mask=interior_free_mask, dbs_ref=dbs_ref,
    )
    reference_p_bar = evaluate_bspline_torch(
        initial_control_points, s_values,
    )
    # When the outer complexity weight is active, use unit length/turn
    # structure weights unless the caller explicitly overrides them.
    cmp_len = float(weights.lambda_len)
    cmp_cur = float(weights.lambda_cur)
    if float(weights.lambda_cmp) != 0.0 and cmp_len == 0.0 and cmp_cur == 0.0:
        cmp_len, cmp_cur = 1.0, 1.0
    j_cmp_val = j_cmp(
        p_bar, reference_p_bar,
        lambda_len=cmp_len, lambda_cur=cmp_cur,
        lambda_box=weights.lambda_box, tabletop_bounds=tabletop_bounds,
    )

    j_sdp_n = j_sdp / scales.scale_sdp
    j_pos_n = j_pos / scales.scale_pos
    j_btl_n = j_btl / scales.scale_btl
    j_dev_n = j_dev_val / scales.scale_dev
    j_cmp_n = j_cmp_val / scales.scale_cmp
    j_best_n = j_best / scales.scale_best

    # Zero weights must not propagate NaNs from unused terms (0 * nan == nan).
    def _w(coeff: float, term: torch.Tensor) -> torch.Tensor:
        c = float(coeff)
        if c == 0.0:
            return torch.zeros((), dtype=term.dtype, device=term.device)
        return c * term

    w_sdp = _w(weights.lambda_sdp, j_sdp_n)
    w_pos = _w(weights.lambda_pos, j_pos_n)
    w_btl = _w(weights.lambda_btl, j_btl_n)
    w_dev = _w(weights.lambda_dev, j_dev_n)
    w_cmp = _w(weights.lambda_cmp, j_cmp_n)
    w_best = _w(weights.lambda_best, j_best_n)
    j_pr = w_sdp + w_pos + w_btl + w_dev + w_cmp + w_best

    if materialize_terms:
        terms = _materialize_terms(
            j_sdp, j_pos, j_btl, j_dev_val, j_cmp_val,
            j_sdp_n, j_pos_n, j_btl_n, j_dev_n, j_cmp_n,
            w_sdp, w_pos, w_btl, w_dev, w_cmp, j_pr,
            j_bal=j_bal, j_best=j_best, w_best=w_best,
        )
    else:
        # Only sync the scalar used for best-state tracking. Tensor parts are
        # stashed so a later best-state update can materialize without a
        # second EBM forward.
        nan = float("nan")
        terms = ProposalTerms(
            j_sdp=nan, j_pos=nan, j_btl=nan, j_dev=nan, j_cmp=nan,
            j_pr=float(j_pr.detach()),
            weighted_sdp=nan, weighted_pos=nan, weighted_btl=nan,
            weighted_dev=nan, weighted_cmp=nan,
            j_sdp_n=nan, j_pos_n=nan, j_btl_n=nan, j_dev_n=nan, j_cmp_n=nan,
            j_bal=nan, j_best=nan, weighted_best=nan,
        )
        object.__setattr__(terms, "_tensor_parts", {
            "j_sdp": j_sdp, "j_pos": j_pos, "j_btl": j_btl,
            "j_dev_val": j_dev_val, "j_cmp_val": j_cmp_val,
            "j_sdp_n": j_sdp_n, "j_pos_n": j_pos_n, "j_btl_n": j_btl_n,
            "j_dev_n": j_dev_n, "j_cmp_n": j_cmp_n,
            "w_sdp": w_sdp, "w_pos": w_pos, "w_btl": w_btl,
            "w_dev": w_dev, "w_cmp": w_cmp, "j_pr": j_pr,
            "j_bal": j_bal, "j_best": j_best, "w_best": w_best,
        })
    return j_pr, terms


def compute_j_pr_batch(
    p_bars: list[torch.Tensor],
    s_values_list: list[np.ndarray],
    local_cost_fn: LocalCostFn,
    action_matrix: torch.Tensor,
    initial_control_points: torch.Tensor,
    deltas: list[torch.Tensor],
    weights: ProposalWeights,
    **kwargs,
) -> list[tuple[torch.Tensor, ProposalTerms]]:
    """``compute_j_pr`` for many proposals; one EBM forward when available.

    Uses ``local_cost_fn.cost_batch`` (variable-L concat) if present; SoftDP
    and geometry terms remain per-trajectory.
    """
    n = len(p_bars)
    if n != len(s_values_list) or n != len(deltas):
        raise ValueError("p_bars, s_values_list, deltas length mismatch")
    if n == 0:
        return []
    cost_batch = getattr(local_cost_fn, "cost_batch", None)
    if cost_batch is not None:
        costs = cost_batch(p_bars)
    else:
        costs = [local_cost_fn(p) for p in p_bars]
    out: list[tuple[torch.Tensor, ProposalTerms]] = []
    for p_bar, s_values, c, delta in zip(p_bars, s_values_list, costs, deltas):
        j_pr, terms = compute_j_pr(
            p_bar, s_values, (lambda _p, _c=c: _c), action_matrix,
            initial_control_points, delta, weights, **kwargs,
        )
        out.append((j_pr, terms))
    return out


def ensure_materialized_terms(terms: ProposalTerms) -> ProposalTerms:
    """If ``terms`` was built with ``materialize_terms=False``, finish it."""
    parts = getattr(terms, "_tensor_parts", None)
    if parts is None:
        return terms
    return _materialize_terms(**parts)


@dataclass(frozen=True)
class LangevinState:
    """One auditable soft-evaluated state on a Langevin chain."""

    candidate_id: str
    step: int
    is_final_forward: bool
    delta: torch.Tensor
    j_pr: float
    j_dev: float
    se2: np.ndarray
    s_values: np.ndarray
    terms: ProposalTerms
    grad_norm: float | None = None


@dataclass
class ProposalResult:
    delta: torch.Tensor
    j_pr: float
    terms: ProposalTerms
    num_gradient_evaluations: int
    se2: np.ndarray
    s_values: np.ndarray
    diagnostics: dict | None = None
    states: list[LangevinState] = field(default_factory=list)


def _build_p_bar(
    control_points0: torch.Tensor,
    interior_free_mask: np.ndarray,
    delta: torch.Tensor,
    resample_kwargs: dict,
    degree: int,
) -> tuple[torch.Tensor, ResampledProposal]:
    """Apply interior control-point offsets, resample once (non-differentiable
    decision on the CURRENT control points), then re-evaluate the spline
    differentiably at the resulting fixed ``s_values`` -- the "single
    resample, piecewise-differentiable" pattern required by plan Sec. 3.2.
    """
    ctrl = control_points0.clone()
    ctrl[interior_free_mask] = control_points0[interior_free_mask] + delta
    ctrl_np = ctrl.detach().cpu().numpy()
    resampled = resample_once(ctrl_np, **resample_kwargs, degree=degree)
    p_bar = evaluate_bspline_torch(ctrl, resampled.s_values, degree=degree)
    return p_bar, resampled


def _noise_scale(step: int, num_steps: int, noise_std: float, anneal_final_frac: float) -> float:
    """Fixed linear noise-annealing schedule: ``noise_std`` at ``step=0``,
    decaying to ``noise_std * anneal_final_frac`` at the last update
    (``step == num_steps - 1``). ``anneal_final_frac=1.0`` (default)
    disables annealing exactly (constant ``noise_std``, matching the
    previous behavior byte-for-byte).
    """
    if num_steps <= 1 or anneal_final_frac >= 1.0:
        return float(noise_std)
    frac_left = 1.0 - float(step) / float(num_steps - 1)
    scale = float(anneal_final_frac) + (1.0 - float(anneal_final_frac)) * frac_left
    return float(noise_std) * scale


def _clip_grad_(grad: torch.Tensor, max_norm: float | None) -> torch.Tensor:
    """Clip ``grad``'s total L2 norm to ``max_norm`` in place-equivalent
    fashion (returns a new tensor; does not mutate ``grad``). ``None``
    disables clipping exactly (identity), matching the previous
    unclipped behavior.
    """
    if max_norm is None:
        return grad
    norm = torch.linalg.norm(grad)
    if float(norm) <= float(max_norm) or float(norm) < 1e-12:
        return grad
    return grad * (float(max_norm) / float(norm))


def _project_dev_budget(
    delta: torch.Tensor,
    control_points0: torch.Tensor,
    interior_free_mask: np.ndarray,
    resample_kwargs: dict,
    degree: int,
    r_theta: float,
    dev_budget: float,
    dbs_ref: DBSReference | None = None,
) -> tuple[torch.Tensor, float, bool]:
    """Post-update L2-ball projection of ``delta`` so the resulting
    ``Dev(tau, tau^0)`` (the SAME metric used for Preserve's ``B_pre``
    budget and the BO deviation term, ``bspline.j_dev`` with
    ``lambda_ctl=0``) does not exceed ``dev_budget``. Used ONLY for the
    feasible_preserve case's Langevin chains (plan Sec. 3: "apply an
    FP-only post-update projection to Dev <= B_pre"); infeasible_preserve
    stays unconstrained since recovery may genuinely require a large move.

    Returns ``(possibly-rescaled delta, dev_after_projection, projected)``.
    Rescaling ``delta`` by a scalar is a reasonable (if approximate, since
    ``Dev`` is not exactly quadratic in ``delta`` once resampling/topology
    can change) projection onto an L2 ball in control-point space: it always
    moves the candidate strictly toward ``tau^0`` (``delta=0``, which has
    ``Dev=0``), so iterating this after every update step keeps the chain
    inside budget without ever reversing the gradient step's direction.
    """
    with torch.no_grad():
        ctrl = _apply_interior_delta(control_points0, delta, interior_free_mask)
        dev_now = float(d_bs(
            ctrl, control_points0, degree=degree, r_theta=r_theta, ref=dbs_ref,
        ).item())
        if dev_now <= float(dev_budget) or dev_now < 1e-12:
            return delta, dev_now, False
        scale = (float(dev_budget) / dev_now) ** 0.5
        projected_delta = delta * scale
    return projected_delta, dev_now, True


def _sample_initial_u(
    shape: tuple[int, int],
    *,
    generator: torch.Generator | None,
    dtype: torch.dtype,
    device: torch.device,
    std: float,
    corr_length: float = 0.0,
) -> torch.Tensor:
    """Sample normalized initial control offsets.

    ``corr_length=0`` preserves the original independent Gaussian draw
    exactly. Positive values use an RBF covariance along the ordered
    interior-control-point axis, giving low-frequency multistarts without
    correlating x/y/yaw with one another.
    """
    z = torch.randn(shape, generator=generator, dtype=dtype, device=device)
    if float(std) <= 0.0:
        return torch.zeros_like(z)
    if float(corr_length) <= 0.0 or shape[0] <= 1:
        return z * float(std)
    indices = torch.arange(shape[0], dtype=dtype, device=device)
    distance = indices[:, None] - indices[None, :]
    covariance = torch.exp(
        -0.5 * (distance / float(corr_length)) ** 2
    )
    covariance = covariance + torch.eye(
        shape[0], dtype=dtype, device=device,
    ) * 1e-6
    correlated = torch.linalg.cholesky(covariance) @ z
    return correlated * float(std)


def _assert_fixed_endpoints_in_domain(
    control_points0: torch.Tensor,
    bounds: dict | None = None,
) -> None:
    c0 = control_points0.detach().cpu().numpy()
    ends = np.asarray(c0[[0, -1], :3], dtype=np.float64)
    if not se2_in_bounds(ends, bounds):
        raise AssertionError(
            f"fixed endpoints outside EBM domain: "
            f"start=({ends[0, 0]:.6f},{ends[0, 1]:.6f}) "
            f"goal=({ends[1, 0]:.6f},{ends[1, 1]:.6f})"
        )


def _project_u_to_domain(
    u: torch.Tensor,
    scale: torch.Tensor,
    control_points0: torch.Tensor,
    interior_free_mask: np.ndarray,
    bounds: dict | None = None,
) -> torch.Tensor:
    """Project free-control XY into the EBM hard domain via delta adjustment."""
    b = EBM_HARD_BOUNDS if bounds is None else bounds
    d_np = (u.detach() * scale).cpu().numpy()
    c0_np = control_points0.detach().cpu().numpy()
    d_p = project_delta_to_bounds(c0_np, d_np, interior_free_mask, b)
    return torch.as_tensor(d_p, dtype=u.dtype, device=u.device) / scale


def langevin_search(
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
    degree: int = 3,
    tabletop_bounds: dict | None = None,
    seed: int | None = None,
    scales: ComponentScales | None = None,
    r_theta: float = 1.0,
    grad_clip_norm: float | None = None,
    anneal_final_frac: float = 1.0,
    dev_budget: float | None = None,
    record_diagnostics: bool = False,
    return_all_states: bool = False,
    chain_id: int = 0,
    opt_scale_xy: float = 1.0,
    opt_scale_theta: float = 1.0,
    init_perturb_std: float = 0.0,
    init_corr_length: float = 0.0,
    dbs_ref: DBSReference | None = None,
    mode_index: "ModeIndex | None" = None,
    mu_rg: float = 1.0,
    mu_sw: float = 1.0,
    lambda_rg: float = transition_prior.DEFAULT_LAMBDA_RG,
    lambda_sw: float = transition_prior.DEFAULT_LAMBDA_SW,
    btl_layer_mask: np.ndarray | None = None,
    btl_s_window: tuple[float, float] | None = None,
    domain_bounds: dict | None = None,
) -> ProposalResult:
    """``S=1`` projected Langevin chain (paper Eq. langevin_delta_compact);
    the caller runs this once per proposal (``S`` proposals => call this
    ``S`` times with different seeds). One gradient evaluation per step.

    Stabilized relative to the original version (plan Sec. 3):

    - **Off-by-one fix**: the state returned used to be evaluated BEFORE
      the final gradient/noise update was applied (so the returned
      ``delta`` and the returned ``terms``/``se2`` silently disagreed by
      one update). This now evaluates the state ONE more time (a
      forward-only pass, not counted in ``num_gradient_evaluations``, the
      same convention already used by ``proposal_trace.trace_langevin_search``)
      after the loop, so the returned ``delta``/``terms``/``se2`` are always
      mutually consistent.
    - **Best-state return**: every evaluated state (including step 0 and
      the final post-update state) is compared by ``j_pr``, and the BEST
      one seen by this chain is returned, not just the last -- a single
      unlucky final noise draw can no longer discard an already-good
      earlier state.
    - **Normalized control coordinates**: optimization runs on dimensionless
      ``u`` with physical offsets
      ``delta = u * (opt_scale_xy, opt_scale_xy, opt_scale_theta)``.
    - **Independent initial perturbations**: each chain starts from
      ``u^0 ~ N(0, init_perturb_std^2 I)``; endpoints remain fixed.
    - **Gradient clipping** (``grad_clip_norm``, default ``None`` = off):
      clips the per-step gradient's L2 norm in normalized control space
      before it scales the update, bounding how far one step can move.
    - **Noise annealing** (``anneal_final_frac``, default ``1.0`` = off):
      linearly decays the effective ``noise_std`` from its full value at
      step 0 to ``noise_std * anneal_final_frac`` at the last step, so late
      steps refine rather than re-explore.
    - **FP deviation projection** (``dev_budget``, default ``None`` = off):
      after every update, rescale ``delta`` toward ``tau^0`` if needed so
      ``Dev(tau, tau^0) <= dev_budget`` (see ``_project_dev_budget``).

    Every new keyword defaults to a no-op, so any existing caller that does
    not pass them gets the EXACT previous update rule -- except for the
    off-by-one/best-state fix, which always applies (it was a correctness
    bug, not a tunable behavior).
    """
    n_int = int(interior_free_mask.sum())
    gen = torch.Generator().manual_seed(seed) if seed is not None else None
    scale = torch.tensor(
        [float(opt_scale_xy), float(opt_scale_xy), float(opt_scale_theta)],
        dtype=control_points0.dtype, device=control_points0.device,
    )
    if torch.any(scale <= 0):
        raise ValueError("opt_scale_xy and opt_scale_theta must be positive")
    dom = EBM_HARD_BOUNDS if domain_bounds is None else domain_bounds
    _assert_fixed_endpoints_in_domain(control_points0, dom)
    u = torch.zeros(n_int, 3, dtype=control_points0.dtype, device=control_points0.device)
    if float(init_perturb_std) > 0.0:
        u = _sample_initial_u(
            tuple(u.shape), generator=gen, dtype=u.dtype, device=u.device,
            std=float(init_perturb_std), corr_length=float(init_corr_length),
        )
    u = _project_u_to_domain(u, scale, control_points0, interior_free_mask, dom)

    def _evaluate(
        v: torch.Tensor, *, materialize_terms: bool,
    ) -> tuple[torch.Tensor, ProposalTerms, ResampledProposal, torch.Tensor]:
        """``v`` must already have the desired ``requires_grad`` state; this
        helper must NOT re-wrap it (a fresh ``detach().requires_grad_()``
        would silently create a second leaf tensor disconnected from the
        caller's variable, so its gradient would stay ``None`` after
        ``backward()`` -- exactly the bug this helper avoids).
        """
        d = v * scale
        p_bar, resampled = _build_p_bar(control_points0, interior_free_mask, d, resample_kwargs, degree)
        assert_se2_in_ebm_domain(
            resampled.se2, bounds=dom, name="langevin_intermediate_se2",
        )
        j_pr, terms = compute_j_pr(
            p_bar, resampled.s_values, local_cost_fn, action_matrix,
            control_points0, d, weights, tabletop_bounds=tabletop_bounds,
            scales=scales, r_theta=r_theta, interior_free_mask=interior_free_mask,
            dbs_ref=dbs_ref, materialize_terms=materialize_terms,
            mode_index=mode_index, mu_rg=mu_rg, mu_sw=mu_sw,
            lambda_rg=lambda_rg, lambda_sw=lambda_sw,
            btl_layer_mask=btl_layer_mask, btl_s_window=btl_s_window,
        )
        return j_pr, terms, resampled, d

    n_grad_evals = 0
    best_j_pr = float("inf")
    best_delta = (u * scale).detach()
    best_terms: ProposalTerms | None = None
    best_resampled: ResampledProposal | None = None
    states: list[LangevinState] = []
    diag: dict[str, list] | None = (
        {"grad_norm": [], "dev": [], "projected": [], "j_pr": []} if record_diagnostics else None
    )

    def _append_state(
        *,
        step: int,
        is_final: bool,
        delta_t: torch.Tensor,
        terms_m: ProposalTerms,
        resampled_m: ResampledProposal,
        grad_norm: float | None,
    ) -> None:
        if not return_all_states:
            return
        states.append(LangevinState(
            candidate_id=f"c{int(chain_id)}_s{int(step)}{'_f' if is_final else ''}",
            step=int(step),
            is_final_forward=bool(is_final),
            delta=delta_t.detach().clone(),
            j_pr=float(terms_m.j_pr),
            j_dev=float(terms_m.j_dev),
            se2=np.asarray(resampled_m.se2, dtype=np.float64).copy(),
            s_values=np.asarray(resampled_m.s_values, dtype=np.float64).copy(),
            terms=terms_m,
            grad_norm=None if grad_norm is None else float(grad_norm),
        ))

    for step in range(num_steps):
        u = u.detach().requires_grad_(True)
        j_pr, terms, resampled, physical_delta = _evaluate(
            u, materialize_terms=bool(return_all_states),
        )
        terms_m = ensure_materialized_terms(terms) if return_all_states else terms
        cur_j = float(terms.j_pr)
        if best_terms is None or (np.isfinite(cur_j) and cur_j < best_j_pr):
            best_j_pr = cur_j if np.isfinite(cur_j) else best_j_pr
            best_delta = physical_delta.detach()
            best_terms = ensure_materialized_terms(terms)
            best_resampled = resampled

        j_pr.backward()
        n_grad_evals += 1
        with torch.no_grad():
            grad = _clip_grad_(u.grad, grad_clip_norm)
            grad_norm = float(torch.linalg.norm(u.grad))
            step_noise_std = _noise_scale(step, num_steps, noise_std, anneal_final_frac)
            noise = (
                torch.randn(u.shape, generator=gen, dtype=u.dtype, device=u.device)
                if step_noise_std > 0 else 0.0
            )
            u = u - float(lr) * grad + float(step_noise_std) * (2.0 * float(lr)) ** 0.5 * noise

        projected = False
        dev_now = float("nan")
        if dev_budget is not None:
            physical_delta, dev_now, projected = _project_dev_budget(
                u * scale, control_points0, interior_free_mask,
                resample_kwargs, degree, r_theta, dev_budget, dbs_ref=dbs_ref,
            )
            u = physical_delta / scale
        u = _project_u_to_domain(u, scale, control_points0, interior_free_mask, dom)
        if return_all_states:
            _append_state(
                step=step, is_final=False, delta_t=physical_delta.detach(),
                terms_m=terms_m, resampled_m=resampled, grad_norm=grad_norm,
            )
        if diag is not None:
            diag["grad_norm"].append(grad_norm)
            diag["dev"].append(dev_now)
            diag["projected"].append(projected)
            diag["j_pr"].append(terms.j_pr)

    # Off-by-one fix: evaluate the FINAL post-update delta (forward-only,
    # not a gradient evaluation) so the returned se2/terms always match the
    # returned delta, then fold it into the best-state comparison.
    with torch.no_grad():
        _, final_terms, final_resampled, final_delta = _evaluate(
            u.detach(), materialize_terms=True,
        )
    final_j = float(final_terms.j_pr)
    if best_terms is None or (np.isfinite(final_j) and final_j < best_j_pr):
        best_j_pr = final_j if np.isfinite(final_j) else best_j_pr
        best_delta = final_delta.detach()
        best_terms = final_terms
        best_resampled = final_resampled
    _append_state(
        step=num_steps, is_final=True, delta_t=final_delta.detach(),
        terms_m=final_terms, resampled_m=final_resampled, grad_norm=None,
    )
    if diag is not None:
        diag["j_pr"].append(final_terms.j_pr)

    assert best_terms is not None and best_resampled is not None
    assert_se2_in_ebm_domain(best_resampled.se2, bounds=dom, name="langevin_se2")
    if return_all_states:
        assert len(states) == int(num_steps) + 1
        assert n_grad_evals == int(num_steps)
    return ProposalResult(
        delta=best_delta, j_pr=best_terms.j_pr, terms=best_terms,
        num_gradient_evaluations=n_grad_evals, se2=best_resampled.se2, s_values=best_resampled.s_values,
        diagnostics=diag, states=states,
    )


def adam_search(
    control_points0: torch.Tensor,
    interior_free_mask: np.ndarray,
    local_cost_fn: LocalCostFn,
    action_matrix: torch.Tensor,
    weights: ProposalWeights,
    *,
    num_steps: int,
    lr: float,
    resample_kwargs: dict,
    degree: int = 3,
    tabletop_bounds: dict | None = None,
    seed: int | None = None,
    scales: ComponentScales | None = None,
    r_theta: float = 1.0,
    opt_scale_xy: float = 1.0,
    opt_scale_theta: float = 1.0,
    dbs_ref: DBSReference | None = None,
    mode_index: "ModeIndex | None" = None,
    mu_rg: float = 1.0,
    mu_sw: float = 1.0,
    lambda_rg: float = transition_prior.DEFAULT_LAMBDA_RG,
    lambda_sw: float = transition_prior.DEFAULT_LAMBDA_SW,
    btl_layer_mask: np.ndarray | None = None,
    btl_s_window: tuple[float, float] | None = None,
    domain_bounds: dict | None = None,
) -> ProposalResult:
    """Deterministic multi-start Adam baseline with the SAME number of
    gradient evaluations as ``langevin_search(num_steps=num_steps, ...)``
    (plan Sec. 3.3: "Adam vs Langevin 等梯度评估次数") -- this function
    performs exactly ``num_steps`` forward/backward passes, one per Adam
    step, matching Langevin's one-step-one-gradient-eval budget exactly.

    ``scales``/``r_theta`` are forwarded to ``compute_j_pr`` for parity with
    ``langevin_search`` (identity defaults => unchanged behavior).
    """
    n_int = int(interior_free_mask.sum())
    if seed is not None:
        torch.manual_seed(seed)
    scale = torch.tensor(
        [float(opt_scale_xy), float(opt_scale_xy), float(opt_scale_theta)],
        dtype=control_points0.dtype, device=control_points0.device,
    )
    if torch.any(scale <= 0):
        raise ValueError("opt_scale_xy and opt_scale_theta must be positive")
    dom = EBM_HARD_BOUNDS if domain_bounds is None else domain_bounds
    _assert_fixed_endpoints_in_domain(control_points0, dom)
    u = torch.zeros(
        n_int, 3, dtype=control_points0.dtype,
        device=control_points0.device, requires_grad=True,
    )
    optimizer = torch.optim.Adam([u], lr=lr)
    n_grad_evals = 0
    terms = None
    resampled = None

    for step in range(num_steps):
        optimizer.zero_grad()
        delta = u * scale
        p_bar, resampled = _build_p_bar(control_points0, interior_free_mask, delta, resample_kwargs, degree)
        assert_se2_in_ebm_domain(
            resampled.se2, bounds=dom, name="adam_intermediate_se2",
        )
        j_pr, terms = compute_j_pr(
            p_bar, resampled.s_values, local_cost_fn, action_matrix,
            control_points0, delta, weights, tabletop_bounds=tabletop_bounds,
            scales=scales, r_theta=r_theta, interior_free_mask=interior_free_mask,
            dbs_ref=dbs_ref, mode_index=mode_index, mu_rg=mu_rg, mu_sw=mu_sw,
            lambda_rg=lambda_rg, lambda_sw=lambda_sw,
            btl_layer_mask=btl_layer_mask, btl_s_window=btl_s_window,
        )
        j_pr.backward()
        n_grad_evals += 1
        optimizer.step()
        with torch.no_grad():
            u.copy_(_project_u_to_domain(u, scale, control_points0, interior_free_mask, dom))

    with torch.no_grad():
        delta = u * scale
        p_bar, resampled = _build_p_bar(
            control_points0, interior_free_mask, delta, resample_kwargs, degree,
        )
        assert_se2_in_ebm_domain(
            resampled.se2, bounds=dom, name="adam_final_se2",
        )
        _, terms = compute_j_pr(
            p_bar, resampled.s_values, local_cost_fn, action_matrix,
            control_points0, delta, weights, tabletop_bounds=tabletop_bounds,
            scales=scales, r_theta=r_theta, interior_free_mask=interior_free_mask,
            dbs_ref=dbs_ref, mode_index=mode_index, mu_rg=mu_rg, mu_sw=mu_sw,
            lambda_rg=lambda_rg, lambda_sw=lambda_sw,
            btl_layer_mask=btl_layer_mask, btl_s_window=btl_s_window,
        )
    assert_se2_in_ebm_domain(resampled.se2, bounds=dom, name="adam_se2")
    return ProposalResult(
        delta=delta.detach(), j_pr=terms.j_pr, terms=terms,
        num_gradient_evaluations=n_grad_evals, se2=resampled.se2, s_values=resampled.s_values,
    )
