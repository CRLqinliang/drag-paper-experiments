"""Cubic B-spline trajectory generation for ideal trajectory sampling.

All trajectories:
  - Are generated from control_points [N_ctrl, 3] where col-order is (x, y, theta).
  - Have exact start and end waypoints matching control_points[0] and control_points[-1].
  - Handle theta via unwrap-before-spline / wrap-after-eval.

Primary API:
    generate_bspline_trajectory(control_points, num_waypoints, degree=3) -> np.ndarray [L+1, 3]
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

try:
    from scipy.interpolate import make_interp_spline
    _SCIPY_OK = True
except ImportError:
    _SCIPY_OK = False


# ---------- de Boor fallback ----------

def _clamped_knots(n_ctrl: int, degree: int) -> np.ndarray:
    """Clamped (open) knot vector: multiplicity degree+1 at both ends."""
    n_internal = n_ctrl - degree - 1
    if n_internal < 0:
        n_internal = 0
    internal = np.linspace(0.0, 1.0, n_internal + 2)[1:-1] if n_internal > 0 else np.array([])
    knots = np.concatenate([
        np.zeros(degree + 1),
        internal,
        np.ones(degree + 1),
    ])
    return knots


def _de_boor(t: float, ctrl: np.ndarray, degree: int, knots: np.ndarray) -> np.ndarray:
    """Evaluate single B-spline point via de Boor's algorithm (scalar t in [0,1])."""
    # Find knot span
    n = len(ctrl) - 1
    # handle t == 1.0 edge case
    if t >= 1.0:
        return ctrl[-1].copy()
    # find span index k such that knots[k] <= t < knots[k+1]
    k = degree
    for i in range(degree, n + 1):
        if knots[i] <= t < knots[i + 1]:
            k = i
            break
    # de Boor
    d = [ctrl[j].copy() for j in range(k - degree, k + 1)]
    for r in range(1, degree + 1):
        for j in range(degree, r - 1, -1):
            alpha_denom = knots[k - degree + r + j] - knots[k - degree + j]
            if abs(alpha_denom) < 1e-12:
                alpha = 0.0
            else:
                alpha = (t - knots[k - degree + j]) / alpha_denom
            d[j] = (1.0 - alpha) * d[j - 1] + alpha * d[j]
    return d[degree]


def _eval_bspline_fallback(
    ctrl: np.ndarray, t_vals: np.ndarray, degree: int
) -> np.ndarray:
    """Evaluate B-spline at t_vals using clamped knot vector (de Boor)."""
    knots = _clamped_knots(len(ctrl), degree)
    out = np.zeros((len(t_vals), ctrl.shape[1]), dtype=np.float64)
    for i, t in enumerate(t_vals):
        out[i] = _de_boor(float(t), ctrl, degree, knots)
    return out


# ---------- scipy path ----------

def _eval_bspline_scipy(
    ctrl: np.ndarray, t_vals: np.ndarray, degree: int
) -> np.ndarray:
    """Evaluate via scipy make_interp_spline with clamped BC."""
    n = len(ctrl)
    # Parameterize control points by chord length for interpolation
    params = np.zeros(n)
    for i in range(1, n):
        params[i] = params[i - 1] + np.linalg.norm(ctrl[i, :2] - ctrl[i - 1, :2]) + 1e-8
    if params[-1] < 1e-10:
        params = np.linspace(0.0, 1.0, n)
    else:
        params /= params[-1]
    # Force exact 0 and 1
    params[0] = 0.0
    params[-1] = 1.0
    spline = make_interp_spline(params, ctrl, k=min(degree, n - 1))
    out = spline(t_vals)
    return out.astype(np.float64)


# ---------- main API ----------

def generate_bspline_trajectory(
    control_points: np.ndarray,
    num_waypoints: int,
    degree: int = 3,
    clamp_endpoints: bool = True,
    wrap_theta: bool = True,
    tabletop_bounds: Optional[dict] = None,
) -> np.ndarray:
    """Generate a B-spline trajectory from control points.

    Args:
        control_points: [N_ctrl, 3] array of (x, y, theta) control points.
            control_points[0] must equal p_init, control_points[-1] must equal p_goal.
        num_waypoints: number of output waypoints (L+1).
        degree: B-spline degree, default 3 (cubic).
        clamp_endpoints: if True, force output[0] == ctrl[0] and output[-1] == ctrl[-1].
        wrap_theta: if True, wrap output theta to [-pi, pi].
        tabletop_bounds: if provided, clip xy to bounds.

    Returns:
        trajectory: [num_waypoints, 3] float64 array.
    """
    ctrl = np.asarray(control_points, dtype=np.float64)
    n_ctrl = len(ctrl)
    effective_degree = min(degree, n_ctrl - 1)

    # Unwrap theta before fitting
    ctrl_fit = ctrl.copy()
    ctrl_fit[:, 2] = np.unwrap(ctrl[:, 2])

    t_vals = np.linspace(0.0, 1.0, num_waypoints)

    if _SCIPY_OK and n_ctrl >= 2:
        traj = _eval_bspline_scipy(ctrl_fit, t_vals, effective_degree)
    else:
        traj = _eval_bspline_fallback(ctrl_fit, t_vals, effective_degree)

    if clamp_endpoints:
        traj[0] = ctrl[0].copy()
        traj[-1] = ctrl[-1].copy()
        # Re-apply unwrapped theta at endpoints then wrap below
        traj[0, 2] = ctrl_fit[0, 2]
        traj[-1, 2] = ctrl_fit[-1, 2]

    if wrap_theta:
        traj[:, 2] = (traj[:, 2] + math.pi) % (2.0 * math.pi) - math.pi

    if tabletop_bounds is not None:
        traj[:, 0] = np.clip(traj[:, 0], tabletop_bounds["x_min"], tabletop_bounds["x_max"])
        traj[:, 1] = np.clip(traj[:, 1], tabletop_bounds["y_min"], tabletop_bounds["y_max"])

    # Restore exact endpoints after clipping
    if clamp_endpoints:
        traj[0, :2] = ctrl[0, :2]
        traj[-1, :2] = ctrl[-1, :2]
        traj[0, 2] = (ctrl[0, 2] + math.pi) % (2.0 * math.pi) - math.pi
        traj[-1, 2] = (ctrl[-1, 2] + math.pi) % (2.0 * math.pi) - math.pi

    return traj.astype(np.float64)


def bspline_basis_matrix(n_pos: int, n_ctrl: int, degree: int = 3) -> np.ndarray:
    """Fixed clamped-uniform B-spline basis matrix B [n_pos, n_ctrl].

    ``waypoints = B @ control_points`` is linear (differentiable) in the control
    points, so optimizing over control points yields inherently smooth
    trajectories. Endpoints are exact: B[0]=e_0, B[-1]=e_{n_ctrl-1}.
    """
    from scipy.interpolate import BSpline

    deg = min(int(degree), n_ctrl - 1)
    knots = _clamped_knots(n_ctrl, deg)
    t = np.linspace(0.0, 1.0, n_pos)
    B = np.zeros((n_pos, n_ctrl), dtype=np.float64)
    eye = np.eye(n_ctrl)
    for j in range(n_ctrl):
        B[:, j] = BSpline(knots, eye[j], deg, extrapolate=False)(t)
    B[~np.isfinite(B)] = 0.0
    B[0, :] = 0.0
    B[0, 0] = 1.0
    B[-1, :] = 0.0
    B[-1, -1] = 1.0
    return B


def fit_control_points_clamped(
    se2_raw: np.ndarray,
    n_ctrl: int,
    *,
    degree: int = 3,
    lambda_fit: float = 0.01,
) -> np.ndarray:
    """Fit clamped B-spline control points (paper Eq. bspline_fit).

    Minimizes ||B c - p||^2 + lambda_fit * ||D2 c||^2 with exact endpoints.
    """
    se2f = np.asarray(se2_raw, dtype=np.float64).copy()
    se2f[:, 2] = np.unwrap(se2f[:, 2])
    n_pos = se2f.shape[0]
    n_ctrl = max(4, min(int(n_ctrl), n_pos - 1))
    B = bspline_basis_matrix(n_pos, n_ctrl, degree=degree)
    lam = float(lambda_fit)
    if lam > 0.0 and n_ctrl >= 3:
        D2 = np.zeros((n_ctrl - 2, n_ctrl), dtype=np.float64)
        for i in range(n_ctrl - 2):
            D2[i, i] = 1.0
            D2[i, i + 1] = -2.0
            D2[i, i + 2] = 1.0
        lhs = B.T @ B + lam * (D2.T @ D2)
    else:
        lhs = B.T @ B
    rhs = B.T @ se2f
    c = np.linalg.solve(lhs, rhs)
    c[0] = se2f[0]
    c[-1] = se2f[-1]
    return c


def validate_bspline_trajectory(traj: np.ndarray) -> bool:
    """Return False if trajectory has NaN or non-finite values."""
    return bool(np.all(np.isfinite(traj)))


# ---------- Arc-length resampling ----------

def resample_se2_by_arclength(
    se2_dense: np.ndarray,
    target_step_xy: float,
    min_waypoints: int = 10,
    max_waypoints: int = 200,
    target_step_theta: Optional[float] = None,
) -> np.ndarray:
    """Resample a dense SE(2) trajectory by composite (xy, theta) arc length.

    Endpoints are kept exact. theta is interpolated on the unwrapped sequence
    and then wrapped back to [-pi, pi].

    Each dense segment contributes a composite "cost" of

        sqrt((step_xy / target_step_xy)^2 + (step_theta / target_step_theta)^2)

    when ``target_step_theta`` is given (and > 0), so a fast-changing theta
    also adds output waypoints, not just fast-changing xy. If
    ``target_step_theta`` is None/<=0, this reduces exactly to the original
    XY-only arc-length resampling.

    Args:
        se2_dense: [N, 3] dense trajectory (parameter-uniform B-spline output).
        target_step_xy: desired xy spacing in meters.
        min_waypoints: minimum number of output waypoints.
        max_waypoints: maximum number of output waypoints.
        target_step_theta: desired theta spacing in radians (optional).

    Returns:
        [M, 3] resampled trajectory.
    """
    traj = np.asarray(se2_dense, dtype=np.float64)
    n = len(traj)
    if n < 2:
        return traj.copy()

    diff_xy = np.diff(traj[:, :2], axis=0)
    step_xy = np.sqrt((diff_xy ** 2).sum(axis=1))

    theta_unwrapped = np.unwrap(traj[:, 2])
    step_theta = np.abs(np.diff(theta_unwrapped))

    use_theta = target_step_theta is not None and target_step_theta > 0.0
    if use_theta:
        composite_step = np.sqrt(
            (step_xy / target_step_xy) ** 2 + (step_theta / target_step_theta) ** 2
        )
    else:
        composite_step = step_xy / target_step_xy

    carc = np.concatenate([[0.0], np.cumsum(composite_step)])
    total_units = float(carc[-1])

    if total_units < 1e-9:
        return traj[:1].copy()

    # Number of output waypoints (one per "target-step unit" of composite arc length).
    n_out = int(round(total_units)) + 1
    n_out = max(min_waypoints, min(max_waypoints, n_out))

    # Uniform composite-arc-length parameter values for output
    s_out = np.linspace(0.0, total_units, n_out)

    # Interpolate x, y, theta at output composite-arc positions
    x_out = np.interp(s_out, carc, traj[:, 0])
    y_out = np.interp(s_out, carc, traj[:, 1])
    theta_out = np.interp(s_out, carc, theta_unwrapped)
    theta_out = (theta_out + math.pi) % (2.0 * math.pi) - math.pi

    result = np.column_stack([x_out, y_out, theta_out])

    # Restore exact endpoints
    result[0, :2] = traj[0, :2]
    result[-1, :2] = traj[-1, :2]
    result[0, 2] = (traj[0, 2] + math.pi) % (2.0 * math.pi) - math.pi
    result[-1, 2] = (traj[-1, 2] + math.pi) % (2.0 * math.pi) - math.pi

    return result.astype(np.float64)


def generate_resampled_bspline_trajectory(
    control_points: np.ndarray,
    target_step_xy: float,
    min_waypoints: int = 10,
    max_waypoints: int = 200,
    dense_waypoints: int = 300,
    degree: int = 3,
    tabletop_bounds: Optional[dict] = None,
    target_step_theta: Optional[float] = None,
) -> np.ndarray:
    """Generate a B-spline trajectory resampled by composite (xy, theta) arc length.

    Steps:
      1. Dense B-spline evaluation (parameter-uniform, `dense_waypoints` points).
      2. Composite arc-length resample to approximately `target_step_xy` (and,
         if given, `target_step_theta`) spacing -- see `resample_se2_by_arclength`.

    Endpoints are always exact. Theta is unwrapped/interpolated/rewrapped.

    Args:
        control_points: [N_ctrl, 3] control points (p_init ... p_goal).
        target_step_xy: desired XY step in meters.
        min_waypoints: minimum number of output waypoints.
        max_waypoints: maximum number of output waypoints.
        dense_waypoints: number of intermediate dense evaluation points.
        degree: B-spline degree.
        tabletop_bounds: optional xy clip bounds.
        target_step_theta: desired theta step in radians (optional; None/<=0
            keeps the original XY-only resampling behavior).

    Returns:
        [M, 3] arc-length resampled SE(2) trajectory.
    """
    dense = generate_bspline_trajectory(
        control_points,
        num_waypoints=dense_waypoints,
        degree=degree,
        clamp_endpoints=True,
        wrap_theta=True,
        tabletop_bounds=tabletop_bounds,
    )
    return resample_se2_by_arclength(
        dense, target_step_xy, min_waypoints, max_waypoints,
        target_step_theta=target_step_theta,
    )
