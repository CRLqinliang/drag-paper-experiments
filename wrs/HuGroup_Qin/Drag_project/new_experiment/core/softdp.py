"""Two-stage EBM-SoftDP (paper/main.tex Eqs. sdp_action, sdp_drag,
sdp_score_compact, pose_score_compact, pose_term_all, btl_term).

Key departures from the legacy ``experiment/pipelines/core/family_softdp.py``
(see plan "相对旧 plan / 旧代码的关键变更"):

    - local costs are length-normalized: ``c_bar_l(u) = c_l(u) / (L + 1)``
      before entering the recursion (release-action costs mu_rg/mu_sw are
      NOT divided by L+1 -- only the calibrated local mode cost is);
    - ``F_0 = c_bar_0``; ``F_1 = F_0 + c_bar_1`` (the very first drag,
      layer 0 -> 1, has no release phase);
    - release actions only happen at interior layers ``l = 1, ..., L-1``;
    - ``nmin`` is a *normalized* soft-minimum (divides by the candidate-set
      size) so that trajectory-independent constants do not leak into
      gradients or rankings (see ``test_protocol_v2.py::test_nmin_invariance``).

This module operates on already-calibrated, already length-normalized-ready
local costs ``c[..., l, u] = softplus((E_phi(p_l, u) - h_e) / t_e)`` (see
``experiment/protocol_v2/calibration.py``). It does not call the EBM itself.
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Sequence

import numpy as np
import torch

from new_experiment.core import transition_prior

if TYPE_CHECKING:
    from new_experiment.core.mode_index import ModeIndex


def align_btl_layer_mask(
    mask: Sequence[bool] | np.ndarray,
    *,
    n_new: int,
    s_new: np.ndarray | None = None,
    s_ref: np.ndarray | None = None,
) -> np.ndarray:
    """Map a cut-conditioned waypoint mask onto a (possibly different) length.

    Arc-length resampling intentionally changes ``L+1`` across Langevin
    iterates, so a mask built on the probe trajectory cannot be applied
    by raw index. Selected layers are treated as an interval in normalized
    progress ``s ∈ [0, 1]`` and re-evaluated on the new waypoint grid.
    """
    m = np.asarray(mask, dtype=bool).reshape(-1)
    n_old = int(m.shape[0])
    n_new = int(n_new)
    if n_new <= 0:
        raise ValueError("n_new must be positive")
    if n_old == 0:
        raise ValueError("btl_layer_mask is empty")
    if n_old == n_new and s_new is None and s_ref is None:
        return m
    if not bool(m.any()):
        raise ValueError("btl_layer_mask selects no layers")

    if s_ref is not None and int(np.asarray(s_ref).shape[0]) == n_old:
        s_old = np.asarray(s_ref, dtype=np.float64).reshape(-1)
    else:
        s_old = np.linspace(0.0, 1.0, n_old)

    if s_new is not None and int(np.asarray(s_new).shape[0]) == n_new:
        s_tgt = np.asarray(s_new, dtype=np.float64).reshape(-1)
    else:
        s_tgt = np.linspace(0.0, 1.0, n_new)

    s_lo = float(s_old[m].min())
    s_hi = float(s_old[m].max())
    out = (s_tgt >= s_lo - 1e-12) & (s_tgt <= s_hi + 1e-12)
    if not bool(out.any()):
        mid = 0.5 * (s_lo + s_hi)
        out[int(np.argmin(np.abs(s_tgt - mid)))] = True
    return out


def layer_mask_from_s_window(
    s_values: np.ndarray,
    s_lo: float,
    s_hi: float,
) -> np.ndarray:
    """Bool mask of waypoints whose spline parameter falls in ``[s_lo, s_hi]``."""
    s = np.asarray(s_values, dtype=np.float64).reshape(-1)
    if s.size == 0:
        raise ValueError("s_values is empty")
    lo, hi = (float(s_lo), float(s_hi)) if s_lo <= s_hi else (float(s_hi), float(s_lo))
    out = (s >= lo - 1e-12) & (s <= hi + 1e-12)
    if not bool(out.any()):
        mid = 0.5 * (lo + hi)
        out[int(np.argmin(np.abs(s - mid)))] = True
    return out

# Structural eye masks for leave-one-out logsumexp; keyed by (n, device).
_EYE_BOOL_CACHE: dict[tuple[int, torch.device], torch.Tensor] = {}


def _eye_bool(n: int, device: torch.device) -> torch.Tensor:
    """Cached ``torch.eye(n, dtype=bool)`` on ``device``."""
    key = (int(n), device)
    cached = _EYE_BOOL_CACHE.get(key)
    if cached is not None:
        return cached
    eye = torch.eye(int(n), dtype=torch.bool, device=device)
    if len(_EYE_BOOL_CACHE) > 64:
        _EYE_BOOL_CACHE.clear()
    _EYE_BOOL_CACHE[key] = eye
    return eye


def _leave_one_out_logsumexp(values: torch.Tensor, dim: int) -> torch.Tensor:
    """Leave-one-out ``logsumexp`` along ``dim`` via an eye mask (no subtraction).

    ``values`` has shape ``[..., N]`` along ``dim``. Returns a tensor of the
    same shape where entry ``i`` is ``logsumexp(values`` with index ``i``
    replaced by ``-inf``). Empty leave-one-out sets (``N == 1``) yield ``-inf``.
    """
    if dim < 0:
        dim = values.ndim + dim
    n = int(values.shape[dim])
    # Move the reduced axis to the end: [..., N]
    v = values.transpose(dim, -1) if dim != values.ndim - 1 else values
    # candidates[..., src, tgt] = values[..., src]; mask diagonal to -inf
    src = v.unsqueeze(-1).expand(*v.shape, n)  # [..., N_src, N_tgt]
    eye = _eye_bool(n, values.device)
    neg_inf = torch.tensor(float("-inf"), dtype=values.dtype, device=values.device)
    masked = torch.where(eye, neg_inf, src)
    out = torch.logsumexp(masked, dim=-2)  # [..., N_tgt]
    if dim != values.ndim - 1:
        out = out.transpose(dim, -1)
    return out


def nmin(x: torch.Tensor, temperature: float, dim: int = -1) -> torch.Tensor:
    """Normalized soft-minimum over a *fixed-size* set on ``dim``.

        nmin_t(A) = -t * log( (1/|A|) * sum_a exp(-a/t) )

    Approaches the hard minimum as ``t -> 0``. Because the candidate-set
    size along ``dim`` is fixed across every call site in this module (it is
    always exactly ``U``, the number of modes), the ``-t*log|A|`` correction
    only adds a trajectory-independent additive constant relative to plain
    log-sum-exp: it never changes proposal ranking or gradients w.r.t. ``x``.
    """
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    t = float(temperature)
    n = x.shape[dim]
    lse = torch.logsumexp(-x / t, dim=dim)
    return -t * (lse - math.log(float(n)))


def local_cost_normalized(c: torch.Tensor, num_waypoints: int) -> torch.Tensor:
    """``c_bar_l(u) = c_l(u) / (L + 1)``.

    ``c`` has shape ``[..., L+1, U]``; ``num_waypoints`` is ``L + 1``
    (the number of waypoints, matching ``p_0, ..., p_L``).
    """
    if num_waypoints <= 0:
        raise ValueError("num_waypoints must be positive")
    return c / float(num_waypoints)


def two_stage_softdp(
    c_bar: torch.Tensor,
    action_matrix: torch.Tensor,
    t_s: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Two-stage EBM-SoftDP recursion.

    Args:
        c_bar: ``[..., L+1, U]`` length-normalized local mode costs
            (``c_bar_l(u)``, already divided by ``L+1``).
        action_matrix: ``[U, U]`` same-layer release-action cost
            ``a(u, v)`` (see ``mode_index.action_matrix``); the diagonal is
            unused (the "stay" branch is handled explicitly).
        t_s: SoftDP temperature (``> 0``).

    Returns:
        (J_sdp, F_all): ``J_sdp`` has shape ``[...]``; ``F_all`` has shape
        ``[..., L+1, U]`` with ``F_all[..., l, :] = F_l`` for diagnostics
        (``F_all[..., 0, :]`` is a placeholder equal to ``F_0``, and there
        is no ``R_l`` stored for the last layer).
    """
    if t_s <= 0.0:
        raise ValueError("t_s must be positive")
    L_plus_1 = c_bar.shape[-2]
    if L_plus_1 < 2:
        raise ValueError("two_stage_softdp requires at least 2 waypoints (L >= 1)")
    U = c_bar.shape[-1]
    if action_matrix.shape != (U, U):
        raise ValueError(f"action_matrix must be [{U},{U}], got {tuple(action_matrix.shape)}")

    F_hist = [c_bar[..., 0, :]]                      # F_0
    F = F_hist[0] + c_bar[..., 1, :]                  # F_1 (no release before first drag)
    F_hist.append(F)

    for l in range(1, L_plus_1 - 1):
        # R_l(v) = nmin({F_l(v)} U {F_l(u) + a(u,v) + c_bar_l(v) : u != v})
        #        = nmin over U candidates: index v itself is the "stay" term,
        #          every u != v is a release-to-v term.
        F_l = F                                        # [..., U], this is F_l
        c_l = c_bar[..., l, :]                          # [..., U], c_bar_l(*)
        # release_candidates[..., u, v] = F_l(u) + a(u,v) + c_bar_l(v), u != v
        release = F_l[..., :, None] + action_matrix[None, ...] if F_l.dim() > 1 else (
            F_l[:, None] + action_matrix
        )
        release = release + c_l[..., None, :]
        # stay[..., v] = F_l(v); build the size-U candidate set per target v by
        # taking column v of `release` for u != v, and F_l(v) for u == v.
        eye = torch.eye(U, dtype=torch.bool, device=F_l.device)
        stay_term = F_l[..., None, :].expand(*F_l.shape[:-1], U, U)  # [..., u, v] = F_l(v) broadcast
        candidates = torch.where(eye[None, ...] if F_l.dim() > 1 else eye, stay_term, release)
        # candidates[..., u, v]: u indexes the "which of the U alternatives", v is target.
        R_l = nmin(candidates, t_s, dim=-2)             # softmin over u -> [..., v]

        c_next = c_bar[..., l + 1, :]
        F = R_l + c_next                                # F_{l+1}
        F_hist.append(F)

    J_sdp = nmin(F, t_s, dim=-1)
    F_all = torch.stack(F_hist, dim=-2)
    return J_sdp, F_all


def _release_softmin_structured_prior(
    F_l: torch.Tensor,
    c_l: torch.Tensor,
    *,
    num_grasps: int,
    num_families: int,
    prior: "transition_prior.ReleaseLayerPrior",
    t_s: float,
) -> torch.Tensor:
    """``R_l`` for one layer using the grasp/family action structure and the
    prior-weighted transition (``paper/new_method.md`` Sec. 7).

    Mathematically identical to the dense ``U x U`` prior-weighted
    log-sum-exp in ``two_stage_softdp_prior``, but with per-layer cost
    ``O(K^2 + U*B)`` instead of ``O(U^2)``. Uses only eye-masked
    leave-one-out ``logsumexp`` (no subtraction / ``log1p``).

    Retain (``u == v``) does NOT add ``c_l(v)`` again (already included via
    the incoming ``F_l(v)``); IK-switch/regrasp DO add the target mode's
    local cost, matching ``paper/main.tex`` Eq. sdp_action's
    ``I[(k',m')!=(k,m)] * c_bar_l(k,m)`` indicator.
    """
    t = float(t_s)
    K = int(num_grasps)
    B = int(num_families)
    U = K * B
    batch_shape = F_l.shape[:-1]
    F_kb = F_l.reshape(*batch_shape, K, B)
    c_kb = c_l.reshape(*batch_shape, K, B)

    neg_F = -F_kb / t
    # Same-grasp leave-one-out over families: [..., K, B]
    loo_switch = _leave_one_out_logsumexp(neg_F, dim=-1)
    # Per-grasp aggregate, then leave-one-out over grasps -> broadcast to B
    grasp_lse = torch.logsumexp(neg_F, dim=-1)  # [..., K]
    loo_regrasp = _leave_one_out_logsumexp(grasp_lse, dim=-1).unsqueeze(-1).expand_as(F_kb)

    log_stay = math.log(prior.p_stay) if prior.p_stay > 0.0 else float("-inf")
    log_rel = transition_prior.log_release_edge(prior)
    log_sw = log_rel if prior.n_sw > 0 else float("-inf")
    log_rg = log_rel if prior.n_rg > 0 else float("-inf")

    neg_c = -c_kb / t
    term_stay = log_stay + neg_F
    term_switch = log_sw + neg_c + loo_switch
    term_regrasp = log_rg + neg_c + loo_regrasp
    log_S = torch.logaddexp(term_stay, torch.logaddexp(term_switch, term_regrasp))
    R_kb = -t * log_S
    return R_kb.reshape(*batch_shape, U)


def _leave_one_out_min(values: torch.Tensor, dim: int) -> torch.Tensor:
    """Leave-one-out hard ``min`` along ``dim`` (eye-masked, no subtraction)."""
    if dim < 0:
        dim = values.ndim + dim
    n = int(values.shape[dim])
    v = values.transpose(dim, -1) if dim != values.ndim - 1 else values
    src = v.unsqueeze(-1).expand(*v.shape, n)
    eye = _eye_bool(n, values.device)
    pos_inf = torch.tensor(float("inf"), dtype=values.dtype, device=values.device)
    masked = torch.where(eye, pos_inf, src)
    out = masked.amin(dim=-2)
    if dim != values.ndim - 1:
        out = out.transpose(dim, -1)
    return out


def _release_hardmin_structured_prior(
    F_l: torch.Tensor,
    c_l: torch.Tensor,
    *,
    num_grasps: int,
    num_families: int,
    prior: "transition_prior.ReleaseLayerPrior",
    t_s: float,
) -> torch.Tensor:
    """Hard-min release step: ``R(v) = min_u [F(u)+I[u!=v]c(v) - t log P(v|u)]``.

    Same stay / IK-switch / regrasp structure as
    ``_release_softmin_structured_prior``, but with ``min`` instead of
    ``logsumexp`` (paper Eq. ebm_best_path / ``J_best``).
    """
    t = float(t_s)
    K = int(num_grasps)
    B = int(num_families)
    U = K * B
    batch_shape = F_l.shape[:-1]
    F_kb = F_l.reshape(*batch_shape, K, B)
    c_kb = c_l.reshape(*batch_shape, K, B)

    loo_switch = _leave_one_out_min(F_kb, dim=-1)
    grasp_min = F_kb.amin(dim=-1)
    loo_regrasp = _leave_one_out_min(grasp_min, dim=-1).unsqueeze(-1).expand_as(F_kb)

    pen_stay = -t * math.log(prior.p_stay) if prior.p_stay > 0.0 else float("inf")
    pen_rel = -t * transition_prior.log_release_edge(prior)
    if not math.isfinite(pen_rel):
        pen_rel = float("inf")
    pen_sw = pen_rel if prior.n_sw > 0 else float("inf")
    pen_rg = pen_rel if prior.n_rg > 0 else float("inf")

    term_stay = F_kb + pen_stay
    term_switch = loo_switch + c_kb + pen_sw
    term_regrasp = loo_regrasp + c_kb + pen_rg
    R_kb = torch.minimum(term_stay, torch.minimum(term_switch, term_regrasp))
    return R_kb.reshape(*batch_shape, U)


def two_stage_softdp_prior(
    c_bar: torch.Tensor,
    mode_index: "ModeIndex",
    lambda_rg: float | torch.Tensor,
    lambda_sw: float | torch.Tensor,
    t_s: float,
    stay_only: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dense ``U x U`` prior SoftDP. Equivalent to ``two_stage_softdp_fast``."""
    if t_s <= 0.0:
        raise ValueError("t_s must be positive")
    L_plus_1 = c_bar.shape[-2]
    if L_plus_1 < 2:
        raise ValueError("two_stage_softdp_prior requires at least 2 waypoints")
    U = int(mode_index.num_modes)
    if c_bar.shape[-1] != U:
        raise ValueError(f"c_bar last dim must be U={U}, got {c_bar.shape[-1]}")
    t = float(t_s)
    m_layers = transition_prior.num_release_layers(L_plus_1)
    prior = transition_prior.layer_probabilities(
        float(lambda_rg), float(lambda_sw), mode_index, m_layers,
    )
    log_p = transition_prior.log_transition_matrix(
        mode_index, prior, device=c_bar.device, dtype=c_bar.dtype,
    )
    if stay_only:
        eye = torch.eye(U, dtype=torch.bool, device=c_bar.device)
        log_p = torch.where(eye, log_p, torch.full_like(log_p, float("-inf")))
    F_hist = [c_bar[..., 0, :] + t * math.log(float(U))]
    F = F_hist[0] + c_bar[..., 1, :]
    F_hist.append(F)
    eye = torch.eye(U, dtype=torch.bool, device=c_bar.device)
    for l in range(1, L_plus_1 - 1):
        c_l = c_bar[..., l, :]
        rel_c = c_l.unsqueeze(-2).expand(*c_l.shape[:-1], U, U)
        extra = torch.where(eye, torch.zeros_like(rel_c), rel_c)
        cand = F.unsqueeze(-1) + extra - t * log_p
        R_l = -t * torch.logsumexp(-cand / t, dim=-2)
        F = R_l + c_bar[..., l + 1, :]
        F_hist.append(F)
    J_sdp = -t * torch.logsumexp(-F / t, dim=-1)
    return J_sdp, torch.stack(F_hist, dim=-2)


def two_stage_bestdp_fast(
    c_bar: torch.Tensor,
    mode_index: "ModeIndex",
    lambda_rg: float | torch.Tensor,
    lambda_sw: float | torch.Tensor,
    t_s: float,
    stay_only: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Best-path (Viterbi) counterpart of ``two_stage_softdp_fast``.

    Computes ``J_best = min_z [C_bar(z) - t_s log P_0(z)]`` with the same
    length-normalized local costs and release prior as SoftDP, but hard-min
    aggregation instead of log-sum-exp.
    """
    if t_s <= 0.0:
        raise ValueError("t_s must be positive")
    L_plus_1 = c_bar.shape[-2]
    if L_plus_1 < 2:
        raise ValueError("two_stage_bestdp_fast requires at least 2 waypoints (L >= 1)")
    K = int(mode_index.num_grasps)
    B = int(mode_index.num_families)
    U = K * B
    if c_bar.shape[-1] != U:
        raise ValueError(
            f"c_bar last dim must be U={U} (K={K}*B={B}), got {c_bar.shape[-1]}"
        )

    m_layers = transition_prior.num_release_layers(L_plus_1)
    prior = transition_prior.layer_probabilities(
        float(lambda_rg), float(lambda_sw), mode_index, m_layers,
    )

    F_hist = [c_bar[..., 0, :] + float(t_s) * math.log(float(U))]
    F = F_hist[0] + c_bar[..., 1, :]
    F_hist.append(F)

    if stay_only:
        pen_stay = -float(t_s) * math.log(prior.p_stay) if prior.p_stay > 0.0 else float("inf")
        for l in range(1, L_plus_1 - 1):
            F = F + pen_stay + c_bar[..., l + 1, :]
            F_hist.append(F)
    else:
        for l in range(1, L_plus_1 - 1):
            R_l = _release_hardmin_structured_prior(
                F, c_bar[..., l, :],
                num_grasps=K, num_families=B,
                prior=prior, t_s=t_s,
            )
            F = R_l + c_bar[..., l + 1, :]
            F_hist.append(F)

    J_best = F.amin(dim=-1)
    F_all = torch.stack(F_hist, dim=-2)
    return J_best, F_all


def two_stage_softdp_fast(
    c_bar: torch.Tensor,
    mode_index: "ModeIndex",
    lambda_rg: float | torch.Tensor,
    lambda_sw: float | torch.Tensor,
    t_s: float,
    stay_only: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Structured two-stage EBM-SoftDP with a prior-weighted release step
    (``paper/new_method.md`` Sec. 7; renamed args from ``mu_rg``/``mu_sw``
    to ``lambda_rg``/``lambda_sw`` -- the release-count PRIOR rate, not a
    per-action cost; see ``transition_prior.py``).

    Exploits the three-way action structure (stay / IK-switch / regrasp) so
    each release layer is ``O(K^2 + U*B)`` rather than ``O(U^2)``. Returns
    the same ``(J_sdp, F_all)`` shapes as ``two_stage_softdp``.

    ``F_0`` includes the ``+t_s * log U`` correction for the uniform
    initial-mode prior (``P_init(u) = 1/U``); the terminal aggregation is a
    plain (non-normalized) ``nmin`` because that ``1/U`` is already paid at
    ``F_0`` -- see ``new_method.md`` Sec. 7.1.

    Args:
        c_bar: ``[..., L+1, U]`` length-normalized local mode costs.
        mode_index: flat ``(grasp, family)`` layout with ``U = K * B``.
        lambda_rg/lambda_sw: compatibility split; only ``Lambda = sum`` is used.
        t_s: SoftDP temperature (``> 0``).
    """
    if t_s <= 0.0:
        raise ValueError("t_s must be positive")
    L_plus_1 = c_bar.shape[-2]
    if L_plus_1 < 2:
        raise ValueError("two_stage_softdp_fast requires at least 2 waypoints (L >= 1)")
    K = int(mode_index.num_grasps)
    B = int(mode_index.num_families)
    U = K * B
    if c_bar.shape[-1] != U:
        raise ValueError(
            f"c_bar last dim must be U={U} (K={K}*B={B}), got {c_bar.shape[-1]}"
        )

    m_layers = transition_prior.num_release_layers(L_plus_1)
    prior = transition_prior.layer_probabilities(
        float(lambda_rg), float(lambda_sw), mode_index, m_layers,
    )

    F_hist = [c_bar[..., 0, :] + float(t_s) * math.log(float(U))]
    F = F_hist[0] + c_bar[..., 1, :]
    F_hist.append(F)

    if stay_only:
        pen_stay = -float(t_s) * math.log(prior.p_stay) if prior.p_stay > 0.0 else float("inf")
        for l in range(1, L_plus_1 - 1):
            F = F + pen_stay + c_bar[..., l + 1, :]
            F_hist.append(F)
    else:
        for l in range(1, L_plus_1 - 1):
            R_l = _release_softmin_structured_prior(
                F, c_bar[..., l, :],
                num_grasps=K, num_families=B,
                prior=prior, t_s=t_s,
            )
            F = R_l + c_bar[..., l + 1, :]
            F_hist.append(F)

    J_sdp = -float(t_s) * torch.logsumexp(-F / float(t_s), dim=-1)
    F_all = torch.stack(F_hist, dim=-2)
    return J_sdp, F_all


def two_stage_softdp_fast_hard_masked(
    c_bar: torch.Tensor,
    mode_index: "ModeIndex",
    lambda_rg: float | torch.Tensor,
    lambda_sw: float | torch.Tensor,
    t_s: float,
    *,
    valid: torch.Tensor | None = None,
    drag_valid: torch.Tensor | None = None,
    edge_fail_only: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Diagnostic prior SoftDP with optional hard HG-DP masks.

    Production proposal generation must keep using :func:`two_stage_softdp_fast`.
    This helper exists only for oracle ablations that quantify how much of the
    SoftDP / HG-DP gap is due to missing drag-edge information.

    Mask modes
    ----------
    - ``edge_fail_only=True`` (Exp2 drag-edge ablation): keep learned EBM node
      costs unchanged and hard-block only modes whose drag edge fails despite
      both endpoints being hard-valid::

          mask_fail[l, u] = valid[l, u] & valid[l+1, u] & ~drag_valid[l, u]

      This injects drag-edge oracle information without also giving SoftDP the
      node-feasibility oracle.
    - ``edge_fail_only=False`` with ``valid`` / ``drag_valid``: apply the same
      hard node and drag masks as HG-DP (invalid modes / edges get ``+inf``
      cost). With zero local costs this recovers ``J = -t_s log S_h``.
    - both masks ``None``: identical to :func:`two_stage_softdp_fast`.
    """
    if t_s <= 0.0:
        raise ValueError("t_s must be positive")
    L_plus_1 = c_bar.shape[-2]
    if L_plus_1 < 2:
        raise ValueError("two_stage_softdp_fast_hard_masked requires at least 2 waypoints")
    K = int(mode_index.num_grasps)
    B = int(mode_index.num_families)
    U = K * B
    if c_bar.shape[-1] != U:
        raise ValueError(
            f"c_bar last dim must be U={U} (K={K}*B={B}), got {c_bar.shape[-1]}"
        )

    valid_t = None if valid is None else valid.to(dtype=torch.bool, device=c_bar.device)
    drag_t = None if drag_valid is None else drag_valid.to(dtype=torch.bool, device=c_bar.device)
    if edge_fail_only:
        if valid_t is None or drag_t is None:
            raise ValueError("edge_fail_only requires both valid and drag_valid")
    if valid_t is not None and tuple(valid_t.shape[-2:]) != (L_plus_1, U):
        raise ValueError(f"valid must be [..., {L_plus_1}, {U}], got {tuple(valid_t.shape)}")
    if drag_t is not None and tuple(drag_t.shape[-2:]) != (L_plus_1 - 1, U):
        raise ValueError(f"drag_valid must be [..., {L_plus_1 - 1}, {U}], got {tuple(drag_t.shape)}")

    m_layers = transition_prior.num_release_layers(L_plus_1)
    prior = transition_prior.layer_probabilities(
        float(lambda_rg), float(lambda_sw), mode_index, m_layers,
    )
    pos_inf = torch.tensor(float("inf"), dtype=c_bar.dtype, device=c_bar.device)

    def _apply_node_mask(f_layer: torch.Tensor, layer: int) -> torch.Tensor:
        if edge_fail_only or valid_t is None:
            return f_layer
        return torch.where(valid_t[..., layer, :], f_layer, pos_inf)

    def _apply_drag_mask(f_next: torch.Tensor, layer: int) -> torch.Tensor:
        """Mask after the drag update into ``layer + 1``."""
        if drag_t is None and valid_t is None:
            return f_next
        if edge_fail_only:
            fail = valid_t[..., layer, :] & valid_t[..., layer + 1, :] & (~drag_t[..., layer, :])
            return torch.where(fail, pos_inf, f_next)
        # Full HG-DP-style drag mask: require valid next and drag edge.
        ok = torch.ones_like(f_next, dtype=torch.bool)
        if valid_t is not None:
            ok = ok & valid_t[..., layer + 1, :]
        if drag_t is not None:
            ok = ok & drag_t[..., layer, :]
        return torch.where(ok, f_next, pos_inf)

    F0 = _apply_node_mask(c_bar[..., 0, :] + float(t_s) * math.log(float(U)), 0)
    F = _apply_drag_mask(F0 + c_bar[..., 1, :], 0)
    F = _apply_node_mask(F, 1)
    F_hist = [F0, F]

    for l in range(1, L_plus_1 - 1):
        R_l = _release_softmin_structured_prior(
            F, c_bar[..., l, :],
            num_grasps=K, num_families=B,
            prior=prior, t_s=t_s,
        )
        R_l = _apply_node_mask(R_l, l)
        F = _apply_drag_mask(R_l + c_bar[..., l + 1, :], l)
        F = _apply_node_mask(F, l + 1)
        F_hist.append(F)

    # Terminal aggregation: drop hard-blocked (+inf) modes.
    finite = torch.isfinite(F)
    if bool(finite.any()):
        F_agg = torch.where(finite, F, pos_inf)
        J_sdp = -float(t_s) * torch.logsumexp(-F_agg / float(t_s), dim=-1)
        # If an entire batch entry has no finite modes, return +inf.
        J_sdp = torch.where(finite.any(dim=-1), J_sdp, pos_inf)
    else:
        J_sdp = pos_inf.expand(F.shape[:-1]).clone()
    F_all = torch.stack(F_hist, dim=-2)
    return J_sdp, F_all


def pose_score(c: torch.Tensor, t_p: float) -> torch.Tensor:
    """``Q_l = -t_p * log( (1/|U|) * sum_u exp(-c_l(u)/t_p) )`` for every layer.

    Args:
        c: ``[..., L+1, U]`` local mode costs (unnormalized ``c_l``, NOT the
            ``c_bar`` used by the two-stage recursion -- ``J_pos`` is defined
            directly on ``c_l``, see paper Eq. pose_score_compact).
        t_p: temperature (``> 0``).

    Returns:
        ``Q``: ``[..., L+1]``.
    """
    return nmin(c, t_p, dim=-1)


def pointwise_term(q: torch.Tensor) -> torch.Tensor:
    """``J_pos = mean_l Q_l`` over the last (waypoint) dim."""
    return q.mean(dim=-1)


def bottleneck_term(
    q: torch.Tensor,
    t_b: float,
    layer_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """``J_btl = t_b * log( (1/N) * sum_l exp(Q_l / t_b) )``.

    This is a soft *maximum* over waypoints (note the sign inside the
    exponent), emphasizing the weakest (highest-cost) waypoint.

    When ``layer_mask`` is given (bool tensor broadcastable to ``q``'s last
    dim), the soft-max is restricted to the True layers and ``N`` is the
    number of selected layers (cut-conditioned ``J_cut``).
    """
    if t_b <= 0.0:
        raise ValueError("t_b must be positive")
    if layer_mask is None:
        L_plus_1 = q.shape[-1]
        lse = torch.logsumexp(q / t_b, dim=-1)
        return t_b * (lse - math.log(float(L_plus_1)))
    mask = layer_mask.to(dtype=torch.bool, device=q.device)
    if mask.ndim != 1:
        raise ValueError(f"layer_mask must be 1-D, got shape {tuple(mask.shape)}")
    if int(mask.shape[0]) != int(q.shape[-1]):
        # Variable waypoint counts are expected under arc-length resample;
        # callers should align via ``align_btl_layer_mask`` / s-window first.
        aligned = align_btl_layer_mask(mask.detach().cpu().numpy(), n_new=int(q.shape[-1]))
        mask = torch.as_tensor(aligned, dtype=torch.bool, device=q.device)
    n_sel = int(mask.sum().item())
    if n_sel <= 0:
        raise ValueError("layer_mask must select at least one layer")
    q_sel = q[..., mask]
    lse = torch.logsumexp(q_sel / t_b, dim=-1)
    return t_b * (lse - math.log(float(n_sel)))


def balance_term(q: torch.Tensor) -> torch.Tensor:
    """``J_bal = (1/(L+1)) * sum_l (Q_{l+1} - Q_l)^2``.

    Legacy adjacent-waypoint balance penalty (``family_softdp.compute_balance_term``
    divided by waypoint count). Penalizes abrupt jumps in the pointwise
    softmin score along the trajectory; distinct from ``bottleneck_term``,
    which is a soft maximum over ``Q_l``.
    """
    n = int(q.shape[-1])
    if n < 2:
        return q.new_zeros(q.shape[:-1])
    diffs = q[..., 1:] - q[..., :-1]
    return (diffs ** 2).sum(dim=-1) / float(n)


def one_stage_softdp_diagnostic(
    c: torch.Tensor,
    action_matrix: torch.Tensor,
    t_s: float,
) -> torch.Tensor:
    """Independent one-stage baseline ``J_1dp`` (paper Eq. C_1dp), kept ONLY
    as an internal diagnostic. It is NOT part of any Exp.1/Exp.2/appendix
    main table under the current paper draft (the paper explicitly compares
    Random / J_pos / J_sdp / J_sdp+J_pos / (+J_btl) / J_pr, with no J_1dp
    row -- see plan "相对旧 plan / 旧代码的关键变更").

    Places a mode change only between adjacent waypoints (no post-action
    same-layer relaxation), using UNNORMALIZED local costs ``c`` (not
    ``c_bar``), by direct forward log-sum-exp recursion:

        C_1dp = sum_l c_l(u_l) + sum_l 1[u_l != u_{l-1}] * a(u_{l-1}, u_l)
        J_1dp = nmin_{t_s} over mode sequences of C_1dp.
    """
    if t_s <= 0.0:
        raise ValueError("t_s must be positive")
    L_plus_1 = c.shape[-2]
    U = c.shape[-1]

    F = c[..., 0, :]
    for l in range(1, L_plus_1):
        c_l = c[..., l, :]
        # trans[..., u, v] = F(u) + a(u,v) [+0 if u==v] + c_l(v)
        eye = torch.eye(U, dtype=torch.bool, device=F.device)
        a_bcast = action_matrix[None, ...] if F.dim() > 1 else action_matrix
        trans = F[..., :, None] + torch.where(eye, torch.zeros_like(a_bcast), a_bcast)
        trans = trans + c_l[..., None, :]
        F = nmin(trans, t_s, dim=-2)
    return nmin(F, t_s, dim=-1)
