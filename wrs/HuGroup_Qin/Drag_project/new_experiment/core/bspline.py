"""Single-resample, piecewise-differentiable B-spline proposal parametrization
(paper/main.tex Sec. "B-Spline Proposal Objective"; plan Sec. 3.2/3.3).

Builds directly on the existing geometry utilities in
``experiment/trajectory_cache/bspline_paths.py`` (fitting, dense evaluation,
composite arc-length resampling) rather than reimplementing B-spline math,
but adds the two pieces those utilities do not provide:

    1. A basis matrix evaluated at an *arbitrary* (non-uniform) parameter
       array, so the initial-fit spline ``p_bar^0`` can be evaluated at the
       exact same spline parameters ``s_l`` used by a (possibly
       different-length) proposal -- needed for ``J_dev`` on variable-length
       trajectories (plan 3.3).
    2. A resample step that also returns the spline parameter ``s_l`` of
       every output waypoint (not just its (x, y, theta)), and a clean
       separation between the (intentionally non-differentiable) "which
       waypoints do we sample" decision and the (differentiable) "evaluate
       the spline at those waypoints" step -- giving the "piecewise
       differentiable" objective demanded by the plan: within one gradient
       evaluation, resampling happens exactly once, ``L`` and the sampling
       parameters ``s_l`` are held fixed, and gradients only flow through
       the position values at those fixed parameters.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.interpolate import BSpline

from experiment.trajectory_cache.bspline_paths import (
    _clamped_knots,
    fit_control_points_clamped,
    resample_se2_by_arclength,
)


def internal_knots(n_ctrl: int, degree: int = 3) -> np.ndarray:
    """Interior knots of the clamped-uniform open knot vector."""
    knots = _clamped_knots(int(n_ctrl), int(degree))
    deg = min(int(degree), int(n_ctrl) - 1)
    return np.asarray(knots[deg + 1: -(deg + 1)], dtype=np.float64)


def refine_control_points_by_knot_insertion(
    ctrl_low: np.ndarray,
    *,
    target_n_ctrl: int,
    degree: int = 3,
) -> np.ndarray:
    """Curve-preserving refinement from ``n_ctrl`` to ``target_n_ctrl``.

    Inserts the additional interior knots of the clamped-uniform knot vector
    at ``target_n_ctrl`` into the existing spline (Böhm / SciPy
    ``BSpline.insert_knot``).  For cubic B-splines, ``n=8`` internals
    ``{0.2,0.4,0.6,0.8}`` nest into ``n=13`` by inserting
    ``{0.1,0.3,0.5,0.7,0.9}``.

    Returns control points of shape ``[target_n_ctrl, 3]`` with wrapped yaw.
    Endpoints are forced exact to the low-resolution endpoints.
    """
    ctrl = np.asarray(ctrl_low, dtype=np.float64)
    if ctrl.ndim != 2 or ctrl.shape[1] != 3:
        raise ValueError(f"ctrl_low must be [n_ctrl, 3], got {ctrl.shape}")
    n_low = int(ctrl.shape[0])
    n_hi = int(target_n_ctrl)
    deg = min(int(degree), n_low - 1)
    if n_hi < n_low:
        raise ValueError(f"target_n_ctrl={n_hi} must be >= n_ctrl={n_low}")
    if n_hi == n_low:
        out = ctrl.copy()
        out[0] = ctrl[0]
        out[-1] = ctrl[-1]
        return out

    knots_low = _clamped_knots(n_low, deg)
    knots_hi = _clamped_knots(n_hi, deg)
    low_int = set(np.round(internal_knots(n_low, deg), decimals=12).tolist())
    hi_int = np.round(internal_knots(n_hi, deg), decimals=12)
    to_insert = [float(t) for t in hi_int if float(t) not in low_int]
    if len(to_insert) != (n_hi - n_low):
        raise ValueError(
            f"expected {n_hi - n_low} knot insertions for {n_low}->{n_hi}, "
            f"got {to_insert}"
        )

    # Insert on the raw control coefficients (including possibly unwrapped
    # yaw values from the least-squares fit).  Do NOT ``np.unwrap`` the
    # control row before insertion: fit thetas need not be a sequentially
    # continuous polyline in index order, and unwrapping them changes the
    # B-spline.  Do NOT wrap-to-π after insertion either — that likewise
    # breaks the linear combination when coefficients leave ``(-π, π]``.
    c = ctrl.copy()
    bs = BSpline(knots_low, c, deg, extrapolate=False)
    for t in to_insert:
        bs = bs.insert_knot(float(t), m=1)
    c_new = np.asarray(bs.c, dtype=np.float64)
    if c_new.shape[0] != n_hi:
        raise RuntimeError(
            f"knot insertion produced {c_new.shape[0]} controls, expected {n_hi}"
        )
    # SciPy may leave trailing unused coefficients when multiplicity grows;
    # for open clamped insertion of simple knots, c has length n_hi.
    c_new = c_new[:n_hi].copy()
    c_new[0] = ctrl[0]
    c_new[-1] = ctrl[-1]
    # Sanity: resulting knots must match the target clamped-uniform vector.
    if not np.allclose(bs.t, knots_hi, atol=1e-12):
        raise RuntimeError(
            f"refined knots {bs.t} != target clamped knots {knots_hi}"
        )
    return c_new


def bspline_basis_matrix_at(s_values: np.ndarray, n_ctrl: int, degree: int = 3) -> np.ndarray:
    """Clamped-uniform B-spline basis matrix evaluated at an arbitrary
    parameter array ``s_values`` (not necessarily uniform), generalizing
    ``bspline_paths.bspline_basis_matrix`` (which is hardcoded to
    ``linspace(0, 1, n_pos)``).

    ``waypoints = B @ control_points`` remains linear (hence differentiable)
    in the control points.
    """
    deg = min(int(degree), n_ctrl - 1)
    knots = _clamped_knots(n_ctrl, deg)
    s = np.clip(np.asarray(s_values, dtype=np.float64), 0.0, 1.0)
    B = np.zeros((s.shape[0], n_ctrl), dtype=np.float64)
    eye = np.eye(n_ctrl)
    for j in range(n_ctrl):
        B[:, j] = BSpline(knots, eye[j], deg, extrapolate=False)(s)
    B[~np.isfinite(B)] = 0.0
    # Exact endpoints wherever s hits 0 / 1 (mirrors bspline_basis_matrix).
    at_zero = np.isclose(s, 0.0)
    at_one = np.isclose(s, 1.0)
    if at_zero.any():
        B[at_zero, :] = 0.0
        B[at_zero, 0] = 1.0
    if at_one.any():
        B[at_one, :] = 0.0
        B[at_one, -1] = 1.0
    return B


def max_se2_curve_error(
    ctrl_a: np.ndarray,
    ctrl_b: np.ndarray,
    *,
    degree: int = 3,
    n_samples: int = 512,
    r_theta: float = 1.0,
) -> dict[str, float]:
    """Dense-curve discrepancy between two B-splines (possibly different n_ctrl)."""
    s = np.linspace(0.0, 1.0, int(n_samples))
    pa = bspline_basis_matrix_at(s, int(ctrl_a.shape[0]), degree) @ np.asarray(
        ctrl_a, dtype=np.float64
    )
    pb = bspline_basis_matrix_at(s, int(ctrl_b.shape[0]), degree) @ np.asarray(
        ctrl_b, dtype=np.float64
    )
    dxy = np.linalg.norm(pa[:, :2] - pb[:, :2], axis=1)
    dth = np.abs(
        (pa[:, 2] - pb[:, 2] + np.pi) % (2.0 * np.pi) - np.pi
    ) * float(r_theta)
    return {
        "max_xy": float(dxy.max()),
        "mean_xy": float(dxy.mean()),
        "max_theta": float(dth.max()),
        "mean_theta": float(dth.mean()),
        "max_se2": float(np.sqrt(dxy * dxy + dth * dth).max()),
    }


def waypoint_rms_scale_factor(
    *,
    n_ctrl: int,
    degree: int,
    free_ctrl_mask: np.ndarray | None,
    s_values: np.ndarray,
    opt_scale_xy: float,
    opt_scale_theta: float,
    r_theta: float = 1.0,
    reference_n_ctrl: int = 8,
) -> float:
    """Scale factor so unit Gaussian control noise matches reference waypoint RMS.

    Uses the free-mask columns of the B-spline basis at ``s_values`` and the
    physical opt scales.  Returned factor multiplies ``init_perturb_std`` /
    Langevin ``noise_std`` in normalized ``u``-space so that ``n_ctrl`` and
    ``reference_n_ctrl`` induce the same waypoint SE(2) RMS under isotropic
    unit ``u``.
    """
    def _rms(n: int, mask: np.ndarray | None) -> float:
        m = np.asarray(mask, dtype=bool) if mask is not None else None
        if m is None or m.shape[0] != int(n):
            m = np.zeros(int(n), dtype=bool)
            m[1:-1] = True
        B = bspline_basis_matrix_at(s_values, int(n), int(degree))
        Bf = B[:, m]
        if Bf.size == 0:
            return 1.0
        sx = float(opt_scale_xy)
        st = float(opt_scale_theta) * float(r_theta)
        var_xy = (Bf ** 2).sum(axis=1) * (sx ** 2)
        var_th = (Bf ** 2).sum(axis=1) * (st ** 2)
        mean_var = float(np.mean(2.0 * var_xy + var_th))
        return float(np.sqrt(max(mean_var, 1e-18)))

    rms_ref = _rms(int(reference_n_ctrl), None)
    rms_cur = _rms(int(n_ctrl), free_ctrl_mask)
    if rms_cur <= 1e-18:
        return 1.0
    return float(rms_ref / rms_cur)


@dataclass(frozen=True)
class ResampledProposal:
    """Output of a single resample-once step."""

    se2: np.ndarray        # [M, 3] resampled (x, y, theta) waypoints (numpy, detached)
    s_values: np.ndarray   # [M] spline parameter (in [0, 1]) of every waypoint


_DENSE_BASIS_CACHE: dict[tuple[int, int, int], np.ndarray] = {}
_BASIS_AT_S_CACHE: dict[tuple[int, int, int, bytes], np.ndarray] = {}


def _dense_basis_matrix(n_ctrl: int, degree: int, dense_waypoints: int) -> np.ndarray:
    """Cached uniform-parameter B-spline basis for dense evaluation.

    The basis depends only on ``(n_ctrl, degree, dense_waypoints)``, not on
    the control-point values, so it is safe to reuse across every
    ``resample_once`` call with the same structural settings.
    """
    key = (int(n_ctrl), int(degree), int(dense_waypoints))
    cached = _DENSE_BASIS_CACHE.get(key)
    if cached is not None:
        return cached
    t_dense = np.linspace(0.0, 1.0, dense_waypoints)
    B = bspline_basis_matrix_at(t_dense, n_ctrl, degree)
    _DENSE_BASIS_CACHE[key] = B
    return B


def _basis_matrix_cached(s_values: np.ndarray, n_ctrl: int, degree: int) -> np.ndarray:
    """Cache ``bspline_basis_matrix_at`` keyed by exact float64 bytes of ``s``."""
    s = np.asarray(s_values, dtype=np.float64)
    key = (int(n_ctrl), int(degree), int(s.shape[0]), s.tobytes())
    cached = _BASIS_AT_S_CACHE.get(key)
    if cached is not None:
        return cached
    B = bspline_basis_matrix_at(s, n_ctrl, degree)
    # Bound the cache: drop oldest-ish entries if it grows without bound.
    if len(_BASIS_AT_S_CACHE) > 256:
        _BASIS_AT_S_CACHE.clear()
    _BASIS_AT_S_CACHE[key] = B
    return B


def _dense_eval_uniform_knot_basis(
    control_points: np.ndarray,
    dense_waypoints: int,
    degree: int,
    tabletop_bounds: dict | None,
) -> np.ndarray:
    """Dense evaluation using the SAME uniform-clamped-knot B-spline basis
    construction as ``bspline_basis_matrix_at``/``evaluate_bspline_torch``
    (i.e. ``waypoints = B @ control_points``, matching the paper's
    ``tau(delta) = wrap(B(c^0 + P_int delta))``).

    Deliberately does NOT use ``bspline_paths.generate_bspline_trajectory``:
    that function's scipy path re-parametrizes control points by CHORD
    LENGTH and treats them as interpolation points (a different curve
    family, appropriate for *sampling random dataset trajectories* but
    inconsistent with the paper's ``Bc`` formulation, where control points
    are B-spline coefficients under a fixed uniform-knot basis). Mixing the
    two would silently evaluate two different curves through the same
    control points -- see ``test_bspline_v2.py`` for the regression this
    guards against.
    """
    ctrl = np.asarray(control_points, dtype=np.float64)
    ctrl_fit = ctrl.copy()
    ctrl_fit[:, 2] = np.unwrap(ctrl[:, 2])
    B = _dense_basis_matrix(ctrl.shape[0], degree, dense_waypoints)
    dense = B @ ctrl_fit
    dense[:, 2] = (dense[:, 2] + np.pi) % (2.0 * np.pi) - np.pi
    if tabletop_bounds is not None:
        dense[:, 0] = np.clip(dense[:, 0], tabletop_bounds["x_min"], tabletop_bounds["x_max"])
        dense[:, 1] = np.clip(dense[:, 1], tabletop_bounds["y_min"], tabletop_bounds["y_max"])
    return dense


def resample_once(
    control_points: np.ndarray,
    *,
    target_step_xy: float,
    target_step_theta: float | None = None,
    min_waypoints: int = 20,
    max_waypoints: int = 300,
    dense_waypoints: int = 300,
    degree: int = 3,
    tabletop_bounds: dict | None = None,
) -> ResampledProposal:
    """Resolution-controlled resample of a B-spline defined by
    ``control_points`` (numpy; this function is intentionally NOT
    differentiable -- see module docstring). Returns both the resampled
    waypoints and the spline parameter ``s_l`` of each one, obtained by
    interpolating the underlying dense uniform parameter grid at the same
    composite-arc-length positions used to resample (x, y, theta).
    """
    ctrl = np.asarray(control_points, dtype=np.float64)
    dense = _dense_eval_uniform_knot_basis(ctrl, dense_waypoints, degree, tabletop_bounds)
    se2 = resample_se2_by_arclength(
        dense, target_step_xy, min_waypoints, max_waypoints,
        target_step_theta=target_step_theta,
    )

    # Re-derive the composite arc-length coordinate exactly as
    # resample_se2_by_arclength does, so we can map each resampled waypoint
    # back to its underlying dense-grid parameter t (== s_l).
    diff_xy = np.diff(dense[:, :2], axis=0)
    step_xy = np.sqrt((diff_xy ** 2).sum(axis=1))
    theta_unwrapped = np.unwrap(dense[:, 2])
    step_theta = np.abs(np.diff(theta_unwrapped))
    use_theta = target_step_theta is not None and target_step_theta > 0.0
    if use_theta:
        composite_step = np.sqrt((step_xy / target_step_xy) ** 2 + (step_theta / target_step_theta) ** 2)
    else:
        composite_step = step_xy / target_step_xy
    carc = np.concatenate([[0.0], np.cumsum(composite_step)])
    total_units = float(carc[-1]) if carc[-1] > 1e-9 else 1.0
    del total_units
    n_out = se2.shape[0]
    s_out_composite = np.linspace(0.0, carc[-1], n_out)

    t_dense = np.linspace(0.0, 1.0, dense.shape[0])
    s_values = np.interp(s_out_composite, carc, t_dense)
    s_values[0], s_values[-1] = 0.0, 1.0
    return ResampledProposal(se2=se2, s_values=s_values)


def evaluate_bspline_torch(
    control_points: torch.Tensor,
    s_values: np.ndarray,
    degree: int = 3,
    *,
    basis_np: np.ndarray | None = None,
) -> torch.Tensor:
    """Differentiably evaluate a B-spline (given by ``control_points``,
    shape ``[n_ctrl, 3]``) at fixed parameter values ``s_values`` (numpy,
    ``[M]``). ``waypoints = B(s_values) @ control_points`` -- linear in
    ``control_points``, so gradients flow straight through.

    ``basis_np`` (optional) reuses a precomputed ``B`` matrix for the same
    ``(s_values, n_ctrl, degree)`` -- used by the D_BS reference cache.
    """
    n_ctrl = control_points.shape[0]
    B_np = basis_np if basis_np is not None else _basis_matrix_cached(s_values, n_ctrl, degree)
    B = torch.as_tensor(B_np, dtype=control_points.dtype, device=control_points.device)
    return B @ control_points


def fit_initial_spline(se2_raw: np.ndarray, n_ctrl: int, *, degree: int = 3, lambda_fit: float = 0.01) -> np.ndarray:
    """Fit ``c^0`` (paper Eq. bspline_fit) -- thin re-export for callers that
    only need ``experiment.protocol_v2.bspline``.
    """
    return fit_control_points_clamped(se2_raw, n_ctrl, degree=degree, lambda_fit=lambda_fit)


# ---------------------------------------------------------------------------
# J_dev = D_BS (paper Eq. j_dev): continuous arc-length-weighted B-spline deviation
# ---------------------------------------------------------------------------

def wrap_to_pi(theta: torch.Tensor) -> torch.Tensor:
    """Wrap an angle (or angle difference) into ``(-pi, pi]``, differentiably.

    ``torch.remainder`` is used (not ``%``, which on tensors is equivalent
    but less explicit) so this stays correct and gradient-safe for both
    positive and negative inputs.
    """
    two_pi = 2.0 * float(np.pi)
    return torch.remainder(theta + float(np.pi), two_pi) - float(np.pi)


def _apply_interior_delta(
    initial_control_points: torch.Tensor,
    delta: torch.Tensor,
    interior_free_mask: np.ndarray,
) -> torch.Tensor:
    """Differentiable ``c = c^0 + P_int delta`` with fixed endpoints."""
    idx = torch.as_tensor(
        np.flatnonzero(np.asarray(interior_free_mask, dtype=bool)),
        device=delta.device,
        dtype=torch.long,
    )
    offset = torch.zeros_like(initial_control_points)
    if idx.numel() > 0:
        offset = offset.clone()
        offset[idx] = delta.reshape(-1, 3)
    return initial_control_points.detach() + offset


@dataclass(frozen=True)
class DBSReference:
    """Per-task cached pieces of ``d_bs`` that depend only on ``tau^0``.

    Reusing these avoids rebuilding the quadrature basis / reference curve /
    arc-length weights on every Langevin step while preserving the original
    arithmetic order for the proposal-dependent terms.
    """

    s: np.ndarray
    basis_np: np.ndarray
    p0: torch.Tensor
    w: torch.Tensor
    ell0: torch.Tensor
    r_theta: float
    degree: int
    n_quad: int


def build_dbs_reference(
    initial_control_points: torch.Tensor,
    *,
    degree: int = 3,
    r_theta: float = 1.0,
    n_quad: int = 128,
) -> DBSReference:
    """Precompute the reference-side quantities used by ``d_bs``."""
    n_quad = max(int(n_quad), 2)
    s = np.linspace(0.0, 1.0, n_quad)
    basis_np = _basis_matrix_cached(s, int(initial_control_points.shape[0]), degree)
    p0 = evaluate_bspline_torch(
        initial_control_points.detach(), s, degree, basis_np=basis_np,
    )
    dxy = p0[1:, :2] - p0[:-1, :2]
    step_xy = torch.linalg.norm(dxy, dim=-1)
    dth = (p0[1:, 2] - p0[:-1, 2]) * float(r_theta)
    step = torch.sqrt(step_xy * step_xy + dth * dth)
    w = torch.zeros(n_quad, dtype=p0.dtype, device=p0.device)
    w[0] = 0.5 * step[0]
    w[-1] = 0.5 * step[-1]
    if n_quad > 2:
        w[1:-1] = 0.5 * (step[:-1] + step[1:])
    ell0 = w.sum().clamp_min(1e-12)
    return DBSReference(
        s=s, basis_np=basis_np, p0=p0.detach(), w=w.detach(), ell0=ell0.detach(),
        r_theta=float(r_theta), degree=int(degree), n_quad=n_quad,
    )


def d_bs(
    control_points: torch.Tensor,
    initial_control_points: torch.Tensor,
    *,
    degree: int = 3,
    r_theta: float = 1.0,
    n_quad: int = 128,
    ref: DBSReference | None = None,
) -> torch.Tensor:
    """Arc-length-weighted continuous B-spline deviation ``D_BS`` (paper Eq. j_dev).

    Both curves share the same basis; quadrature uses the reference composite
    arc-length element so the score is independent of proposal waypoint count.
    When ``ref`` is given it must have been built from the same
    ``initial_control_points`` / ``degree`` / ``r_theta`` / ``n_quad``.
    """
    if ref is not None:
        p = evaluate_bspline_torch(control_points, ref.s, ref.degree, basis_np=ref.basis_np)
        p0 = ref.p0.to(device=p.device, dtype=p.dtype)
        w = ref.w.to(device=p.device, dtype=p.dtype)
        ell0 = ref.ell0.to(device=p.device, dtype=p.dtype)
        e_xy = p[:, :2] - p0[:, :2]
        e_th = (p[:, 2] - p0[:, 2]) * float(ref.r_theta)
        e2 = (e_xy * e_xy).sum(dim=-1) + e_th * e_th
        return (e2 * w).sum() / ell0

    n_quad = max(int(n_quad), 2)
    s = np.linspace(0.0, 1.0, n_quad)
    p0 = evaluate_bspline_torch(initial_control_points.detach(), s, degree)
    p = evaluate_bspline_torch(control_points, s, degree)

    dxy = p0[1:, :2] - p0[:-1, :2]
    step_xy = torch.linalg.norm(dxy, dim=-1)
    # Yaw is continuously lifted before spline fitting (paper
    # Appendix, Eq. dev_metric), so use ordinary differences here. Wrapping
    # would destroy the claimed quadratic form in the control-point offsets.
    dth = (p0[1:, 2] - p0[:-1, 2]) * float(r_theta)
    step = torch.sqrt(step_xy * step_xy + dth * dth)
    w = torch.zeros(n_quad, dtype=p0.dtype, device=p0.device)
    w[0] = 0.5 * step[0]
    w[-1] = 0.5 * step[-1]
    if n_quad > 2:
        w[1:-1] = 0.5 * (step[:-1] + step[1:])
    ell0 = w.sum().clamp_min(1e-12)

    e_xy = p[:, :2] - p0[:, :2]
    e_th = (p[:, 2] - p0[:, 2]) * float(r_theta)
    e2 = (e_xy * e_xy).sum(dim=-1) + e_th * e_th
    return (e2 * w).sum() / ell0


def j_dev(
    p_bar: torch.Tensor,             # kept for call-site compatibility; unused when controls are available
    s_values: np.ndarray,             # kept for compatibility; unused for D_BS
    initial_control_points: torch.Tensor,
    delta: torch.Tensor,
    *,
    degree: int = 3,
    lambda_ctl: float = 0.0,          # ignored (paper no longer uses R_ctl)
    r_theta: float = 1.0,
    n_quad: int = 128,
    current_control_points: torch.Tensor | None = None,
    interior_free_mask: np.ndarray | None = None,
    dbs_ref: DBSReference | None = None,
) -> torch.Tensor:
    """``J_dev := D_BS`` (paper). Control-point / geo regularizers are not used.

    Preferred path: pass ``current_control_points`` or ``(delta, interior_free_mask)``.
    Fallback (tests / legacy): parameter-aligned waypoint mean at ``s_values``.
    """
    del lambda_ctl  # deprecated
    if current_control_points is not None:
        return d_bs(
            current_control_points, initial_control_points,
            degree=degree, r_theta=r_theta, n_quad=n_quad, ref=dbs_ref,
        )
    if interior_free_mask is not None:
        ctrl = _apply_interior_delta(initial_control_points, delta, interior_free_mask)
        return d_bs(
            ctrl, initial_control_points,
            degree=degree, r_theta=r_theta, n_quad=n_quad, ref=dbs_ref,
        )

    # Legacy waypoint-aligned fallback (no ctl term).
    p0_at_s = evaluate_bspline_torch(initial_control_points.detach(), s_values, degree)
    diff_xy = p_bar[:, :2] - p0_at_s[:, :2]
    diff_theta = wrap_to_pi(p_bar[:, 2] - p0_at_s[:, 2]) * float(r_theta)
    per_point = (diff_xy ** 2).sum(dim=-1) + diff_theta ** 2
    return per_point.mean()


def j_len(p_bar: torch.Tensor) -> torch.Tensor:
    """``J_len``: total path length (sum of consecutive-waypoint distances),
    NOT mean squared step length -- see plan 3.3 (differs from the legacy
    ``compute_smooth_length_term``-style mean-squared-step formulation).
    """
    seg = p_bar[1:] - p_bar[:-1]
    return torch.linalg.norm(seg, dim=-1).sum()


def j_cur(p_bar: torch.Tensor) -> torch.Tensor:
    """``J_cur``: mean squared second difference, compensated for unequal
    segment lengths (variable-resolution resampling can produce waypoints
    that are not evenly spaced in arc length, unlike a fixed-count sampling
    grid). Each second difference is divided by the local mean segment
    length so waypoint-density variation does not by itself inflate
    curvature.
    """
    if p_bar.shape[0] < 3:
        return p_bar.sum() * 0.0
    seg = p_bar[1:] - p_bar[:-1]
    seg_len = torch.linalg.norm(seg, dim=-1).clamp_min(1e-9)
    second_diff = p_bar[2:] - 2.0 * p_bar[1:-1] + p_bar[:-2]
    local_scale = 0.5 * (seg_len[1:] + seg_len[:-1])
    compensated = second_diff / local_scale[:, None]
    return (compensated ** 2).sum(dim=-1).mean()


def path_self_intersects_xy(se2: np.ndarray, *, min_index_gap: int = 2) -> bool:
    """Return True if the XY polyline has a proper segment intersection.

    Adjacent and nearly-adjacent segments are ignored (``min_index_gap``).
    This is a discrete topological diagnostic; sparse sampling can miss
    very tight loops, so it complements rather than replaces ``J_cmp``.
    """
    pts = np.asarray(se2[:, :2], dtype=np.float64)
    n = pts.shape[0]
    if n < 4:
        return False

    def _orient(a, b, c) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def _on_segment(a, b, c) -> bool:
        return (
            min(a[0], b[0]) - 1e-12 <= c[0] <= max(a[0], b[0]) + 1e-12
            and min(a[1], b[1]) - 1e-12 <= c[1] <= max(a[1], b[1]) + 1e-12
        )

    def _intersects(p1, q1, p2, q2) -> bool:
        o1 = _orient(p1, q1, p2)
        o2 = _orient(p1, q1, q2)
        o3 = _orient(p2, q2, p1)
        o4 = _orient(p2, q2, q1)
        eps = 1e-12
        if (o1 > eps and o2 < -eps or o1 < -eps and o2 > eps) and (
            o3 > eps and o4 < -eps or o3 < -eps and o4 > eps
        ):
            return True
        if abs(o1) <= 1e-12 and _on_segment(p1, q1, p2):
            return True
        if abs(o2) <= 1e-12 and _on_segment(p1, q1, q2):
            return True
        if abs(o3) <= 1e-12 and _on_segment(p2, q2, p1):
            return True
        if abs(o4) <= 1e-12 and _on_segment(p2, q2, q1):
            return True
        return False

    for i in range(n - 1):
        for j in range(i + min_index_gap, n - 1):
            if j == i + 1:
                continue
            # Skip first/last adjacency only for an actually closed polyline.
            if i == 0 and j == n - 2 and np.linalg.norm(pts[0] - pts[-1]) <= 1e-12:
                continue
            if _intersects(pts[i], pts[i + 1], pts[j], pts[j + 1]):
                return True
    return False


def xy_length_turn_numpy(se2: np.ndarray) -> tuple[float, float]:
    """NumPy XY length and cumulative absolute turning (diagnostic)."""
    segments = np.diff(np.asarray(se2[:, :2], dtype=np.float64), axis=0)
    length = float(np.linalg.norm(segments, axis=1).sum())
    if segments.shape[0] < 2:
        return length, 0.0
    headings = np.unwrap(np.arctan2(segments[:, 1], segments[:, 0]))
    turn = float(np.abs(np.diff(headings)).sum())
    return length, turn


def j_box(p_bar_xy: torch.Tensor, bounds: dict) -> torch.Tensor:
    """``J_box``: squared penalty for (x, y) distance outside the tabletop
    domain ``bounds = {"x_min", "x_max", "y_min", "y_max"}``.
    """
    x, y = p_bar_xy[..., 0], p_bar_xy[..., 1]
    over_x = torch.relu(x - float(bounds["x_max"])) + torch.relu(float(bounds["x_min"]) - x)
    over_y = torch.relu(y - float(bounds["y_max"])) + torch.relu(float(bounds["y_min"]) - y)
    return (over_x ** 2 + over_y ** 2).mean()


def j_geo(
    p_bar: torch.Tensor,
    *,
    lambda_len: float,
    lambda_cur: float,
    lambda_box: float,
    tabletop_bounds: dict | None = None,
) -> torch.Tensor:
    """``J_geo = lambda_len * J_len + lambda_cur * J_cur + lambda_box * J_box``."""
    total = float(lambda_len) * j_len(p_bar) + float(lambda_cur) * j_cur(p_bar)
    if tabletop_bounds is not None and float(lambda_box) != 0.0:
        total = total + float(lambda_box) * j_box(p_bar[:, :2], tabletop_bounds)
    return total


def _xy_length_and_turn(p_bar: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable XY arc length and cumulative chordal turning."""
    xy = p_bar[:, :2]
    if xy.shape[0] < 2:
        zero = xy.sum() * 0.0
        return zero, zero
    segments = xy[1:] - xy[:-1]
    lengths = torch.linalg.vector_norm(segments, dim=-1).clamp_min(1e-9)
    total_length = lengths.sum()
    if segments.shape[0] < 2:
        return total_length, total_length * 0.0
    tangents = segments / lengths[:, None]
    tangent_change = tangents[1:] - tangents[:-1]
    # ||t_{i+1}-t_i|| = 2 sin(|Delta theta|/2): a smooth, bounded local
    # proxy whose sum closely tracks cumulative absolute turning.
    total_turn = torch.sqrt(
        (tangent_change ** 2).sum(dim=-1) + 1e-12
    ).sum()
    return total_length, total_turn


def j_cmp(
    p_bar: torch.Tensor,
    reference_p_bar: torch.Tensor,
    *,
    lambda_len: float = 1.0,
    lambda_cur: float = 1.0,
    lambda_box: float = 0.0,
    tolerance: float = 0.10,
    tabletop_bounds: dict | None = None,
) -> torch.Tensor:
    """Reference-relative XY complexity ``J_cmp`` (paper Eq. j_cmp).

    Penalizes only complexity *above* ``(1+tolerance)`` times the reference
    XY length/turning, so it does not reward collapsing a valid reference
    into an unnaturally short straight line. Yaw is deliberately excluded:
    heading deviation is already regularized by ``J_dev`` via ``r_theta``.
    The term is dimensionless (ratio excess), so proposal scales keep
    ``scale_cmp = 1``.
    """
    length, turn = _xy_length_and_turn(p_bar)
    ref_length, ref_turn = _xy_length_and_turn(reference_p_bar)
    allowed = 1.0 + float(tolerance)
    length_excess = torch.relu(length / ref_length.detach().clamp_min(1e-6) - allowed)
    turn_excess = torch.relu(turn / ref_turn.detach().clamp_min(1e-3) - allowed)
    total = (
        float(lambda_len) * length_excess.square()
        + float(lambda_cur) * turn_excess.square()
    )
    if tabletop_bounds is not None and float(lambda_box) != 0.0:
        total = total + float(lambda_box) * j_box(p_bar[:, :2], tabletop_bounds)
    return total


# Backward-compatible alias used by older diagnostics / presets.
j_geo_relative_xy = j_cmp
