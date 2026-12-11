"""Geometric and EBM-descriptor filters for B-spline trajectories.

Filters:
  - workspace bounds check
  - path length (min/max)
  - max adjacent xy step
  - max adjacent theta step
  - smoothness (second-difference energy)
  - min boundary margin
  - epsilon_xy  = p[i+1, :2] - p[i, :2]
  - epsilon_theta = angle_diff(theta[i+1], theta[i])
  - delta_epsilon = epsilon[i+1] - epsilon[i]

Public API:
    compute_geometry_metrics(trajectory, bounds) -> dict
    is_base_geometry_valid(trajectory, geometry_config, bounds, mode) -> bool
    is_ebm_aligned_valid(trajectory, epsilon_config, ebm_filter_config, bounds) -> bool
    is_geometrically_valid(trajectory, config, bounds) -> bool  (calls both above)
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np


DEFAULT_TABLETOP_BOUNDS = {
    "x_min": -0.45, "x_max": 0.45,
    "y_min": 0.10, "y_max": 0.60,
}

DEFAULT_GEOMETRY_CONFIG = {
    "max_adjacent_xy_step": 0.06,
    "max_adjacent_theta_step": 0.35,
    "max_smoothness": 10.0,
    "min_boundary_margin": 0.005,
    "max_path_length": 1.20,
    "min_path_length": 0.12,
}

DEFAULT_EPSILON_CONFIG = {
    "max_epsilon_xy": 0.07,
    "max_epsilon_theta": 0.40,
    "max_delta_epsilon_xy": 0.06,
    "max_delta_epsilon_theta": 0.35,
}

# Two-step xi filter: aligns with Core EBM-SoftDP input xi = se2[i+2] - se2[i].
# plan_b training raw xi_std ≈ [0.00594 m, 0.00594 m, 0.217 rad].
# Default max: ~3 sigma in xy, generous theta.
DEFAULT_EBM_FILTER_CONFIG = {
    "max_two_step_xy": 0.02,
    "max_two_step_theta": 0.45,
}


def _angle_diff(a: float, b: float) -> float:
    """Wrapped angular difference a - b in (-pi, pi]."""
    d = a - b
    return (d + math.pi) % (2.0 * math.pi) - math.pi


def compute_geometry_metrics(
    trajectory: np.ndarray,
    bounds: Optional[dict] = None,
) -> dict:
    """Compute all geometry and epsilon metrics for a trajectory.

    Args:
        trajectory: [L+1, 3] float array of (x, y, theta) waypoints.
        bounds: tabletop bounds dict.

    Returns:
        dict with keys:
            path_length, mean_step_xy, max_step_xy,
            mean_step_theta, max_step_theta,
            smoothness, min_boundary_margin,
            max_epsilon_xy, max_epsilon_theta,
            max_delta_epsilon_xy, max_delta_epsilon_theta,
            all_in_bounds (bool)
    """
    if bounds is None:
        bounds = DEFAULT_TABLETOP_BOUNDS

    traj = np.asarray(trajectory, dtype=np.float64)
    n = len(traj)

    # Workspace check
    xs, ys = traj[:, 0], traj[:, 1]
    all_in_bounds = bool(
        (xs >= bounds["x_min"]).all() and (xs <= bounds["x_max"]).all() and
        (ys >= bounds["y_min"]).all() and (ys <= bounds["y_max"]).all()
    )

    margins = np.min(np.stack([
        xs - bounds["x_min"],
        bounds["x_max"] - xs,
        ys - bounds["y_min"],
        bounds["y_max"] - ys,
    ], axis=0), axis=0)
    min_boundary_margin = float(margins.min()) if len(margins) > 0 else 0.0

    # Step metrics
    if n < 2:
        return {
            "path_length": 0.0, "mean_step_xy": 0.0, "max_step_xy": 0.0,
            "mean_step_theta": 0.0, "max_step_theta": 0.0,
            "smoothness": 0.0, "min_boundary_margin": min_boundary_margin,
            "max_epsilon_xy": 0.0, "max_epsilon_theta": 0.0,
            "max_delta_epsilon_xy": 0.0, "max_delta_epsilon_theta": 0.0,
            "all_in_bounds": all_in_bounds,
        }

    diff_xy = np.diff(traj[:, :2], axis=0)                   # [n-1, 2]
    step_xy = np.sqrt((diff_xy ** 2).sum(axis=1))             # [n-1]
    path_length = float(step_xy.sum())
    mean_step_xy = float(step_xy.mean()) if len(step_xy) > 0 else 0.0
    max_step_xy = float(step_xy.max()) if len(step_xy) > 0 else 0.0

    theta_diffs = np.array([
        _angle_diff(float(traj[i + 1, 2]), float(traj[i, 2]))
        for i in range(n - 1)
    ])
    mean_step_theta = float(np.abs(theta_diffs).mean()) if len(theta_diffs) > 0 else 0.0
    max_step_theta = float(np.abs(theta_diffs).max()) if len(theta_diffs) > 0 else 0.0

    # Smoothness: sum of |p[i+1] - 2*p[i] + p[i-1]|^2 for xy
    if n >= 3:
        second_diff = traj[2:, :2] - 2.0 * traj[1:-1, :2] + traj[:-2, :2]
        smoothness = float((second_diff ** 2).sum())
    else:
        smoothness = 0.0

    # Epsilon: same as step vectors (the EBM motion descriptor uses epsilon_i = p[i+1] - p[i])
    eps_xy = diff_xy                                          # [n-1, 2]
    eps_theta = theta_diffs                                   # [n-1]
    max_epsilon_xy = float(np.sqrt((eps_xy ** 2).sum(axis=1)).max()) if len(eps_xy) > 0 else 0.0
    max_epsilon_theta = float(np.abs(eps_theta).max()) if len(eps_theta) > 0 else 0.0

    # Delta-epsilon: consecutive epsilon differences
    if len(eps_xy) >= 2:
        d_eps_xy = eps_xy[1:] - eps_xy[:-1]                  # [n-2, 2]
        max_delta_epsilon_xy = float(np.sqrt((d_eps_xy ** 2).sum(axis=1)).max())
    else:
        max_delta_epsilon_xy = 0.0

    if len(eps_theta) >= 2:
        d_eps_theta = np.array([
            _angle_diff(float(eps_theta[i + 1]), float(eps_theta[i]))
            for i in range(len(eps_theta) - 1)
        ])
        max_delta_epsilon_theta = float(np.abs(d_eps_theta).max())
    else:
        max_delta_epsilon_theta = 0.0

    # Two-step xi: Core EBM-SoftDP uses xi = se2[i+2] - se2[i]
    if n >= 3:
        two_step_xy_vals = np.sqrt(
            (traj[2:, 0] - traj[:-2, 0]) ** 2 + (traj[2:, 1] - traj[:-2, 1]) ** 2
        )
        max_two_step_xi_xy = float(two_step_xy_vals.max())
        two_step_theta = np.array([
            _angle_diff(float(traj[i + 2, 2]), float(traj[i, 2]))
            for i in range(n - 2)
        ])
        max_two_step_xi_theta = float(np.abs(two_step_theta).max())
    else:
        max_two_step_xi_xy = 0.0
        max_two_step_xi_theta = 0.0

    return {
        "path_length": round(path_length, 6),
        "mean_step_xy": round(mean_step_xy, 6),
        "max_step_xy": round(max_step_xy, 6),
        "mean_step_theta": round(mean_step_theta, 6),
        "max_step_theta": round(max_step_theta, 6),
        "smoothness": round(smoothness, 6),
        "min_boundary_margin": round(min_boundary_margin, 6),
        "max_epsilon_xy": round(max_epsilon_xy, 6),
        "max_epsilon_theta": round(max_epsilon_theta, 6),
        "max_delta_epsilon_xy": round(max_delta_epsilon_xy, 6),
        "max_delta_epsilon_theta": round(max_delta_epsilon_theta, 6),
        "max_two_step_xi_xy": round(max_two_step_xi_xy, 6),
        "max_two_step_xi_theta": round(max_two_step_xi_theta, 6),
        "all_in_bounds": all_in_bounds,
    }


def is_base_geometry_valid(
    trajectory: np.ndarray,
    geometry_config: Optional[dict] = None,
    bounds: Optional[dict] = None,
    mode: str = "default",
) -> bool:
    """Check only basic geometry constraints: bounds, path length, step size, smoothness.

    Does NOT check epsilon or two-step xi.  Use this as the first fast gate
    before running expensive EBM/epsilon checks for specific sampling modes.

    Args:
        trajectory: [L+1, 3] waypoint array.
        geometry_config: dict with geometry filter thresholds.
        bounds: tabletop bounds dict.
        mode: if 'near_boundary', skip min_boundary_margin check.
    """
    return base_geometry_rejection_reason(
        trajectory, geometry_config=geometry_config, bounds=bounds, mode=mode
    ) is None


def base_geometry_rejection_reason(
    trajectory: np.ndarray,
    geometry_config: Optional[dict] = None,
    bounds: Optional[dict] = None,
    mode: str = "default",
) -> Optional[str]:
    """Return the first failed base-geometry constraint, or None if valid."""
    g = dict(DEFAULT_GEOMETRY_CONFIG)
    if geometry_config:
        g.update(geometry_config)

    m = compute_geometry_metrics(trajectory, bounds)

    if not m["all_in_bounds"]:
        return "bounds"
    if mode != "near_boundary" and m["min_boundary_margin"] < g["min_boundary_margin"]:
        return "min_boundary_margin"
    if m["max_step_xy"] > g["max_adjacent_xy_step"]:
        return "max_adjacent_xy_step"
    if m["max_step_theta"] > g["max_adjacent_theta_step"]:
        return "max_adjacent_theta_step"
    if m["smoothness"] > g["max_smoothness"]:
        return "max_smoothness"
    if m["path_length"] < g["min_path_length"]:
        return "path_length_min"
    if m["path_length"] > g["max_path_length"]:
        return "path_length_max"
    return None


def is_ebm_aligned_valid(
    trajectory: np.ndarray,
    epsilon_config: Optional[dict] = None,
    ebm_filter_config: Optional[dict] = None,
    bounds: Optional[dict] = None,
) -> bool:
    """Check only EBM alignment constraints: epsilon, delta-epsilon, two-step xi.

    Args:
        trajectory: [L+1, 3] waypoint array.
        epsilon_config: dict with single-step epsilon thresholds.
        ebm_filter_config: dict with two-step xi thresholds.
        bounds: tabletop bounds dict (only for metric computation).
    """
    return ebm_alignment_rejection_reason(
        trajectory,
        epsilon_config=epsilon_config,
        ebm_filter_config=ebm_filter_config,
        bounds=bounds,
    ) is None


def ebm_alignment_rejection_reason(
    trajectory: np.ndarray,
    epsilon_config: Optional[dict] = None,
    ebm_filter_config: Optional[dict] = None,
    bounds: Optional[dict] = None,
) -> Optional[str]:
    """Return the first failed EBM-alignment constraint, or None if valid."""
    e = dict(DEFAULT_EPSILON_CONFIG)
    if epsilon_config:
        e.update(epsilon_config)
    ebm = dict(DEFAULT_EBM_FILTER_CONFIG)
    if ebm_filter_config:
        ebm.update(ebm_filter_config)

    m = compute_geometry_metrics(trajectory, bounds)

    if m["max_epsilon_xy"] > e["max_epsilon_xy"]:
        return "epsilon_xy"
    if m["max_epsilon_theta"] > e["max_epsilon_theta"]:
        return "epsilon_theta"
    if m["max_delta_epsilon_xy"] > e["max_delta_epsilon_xy"]:
        return "delta_epsilon_xy"
    if m["max_delta_epsilon_theta"] > e["max_delta_epsilon_theta"]:
        return "delta_epsilon_theta"
    if m["max_two_step_xi_xy"] > ebm["max_two_step_xy"]:
        return "two_step_xi_xy"
    if m["max_two_step_xi_theta"] > ebm["max_two_step_theta"]:
        return "two_step_xi_theta"
    return None


def is_geometrically_valid(
    trajectory: np.ndarray,
    geometry_config: Optional[dict] = None,
    epsilon_config: Optional[dict] = None,
    ebm_filter_config: Optional[dict] = None,
    bounds: Optional[dict] = None,
    mode: str = "default",
) -> bool:
    """Return True iff the trajectory passes all geometric, epsilon, and EBM xi constraints.

    Equivalent to is_base_geometry_valid() AND is_ebm_aligned_valid().

    Args:
        trajectory: [L+1, 3] waypoint array.
        geometry_config: dict with geometry filter thresholds.
        epsilon_config: dict with single-step epsilon thresholds.
        ebm_filter_config: dict with two-step xi thresholds for EBM alignment.
        bounds: tabletop bounds dict.
        mode: if 'near_boundary', skip min_boundary_margin check.
    """
    return is_base_geometry_valid(
        trajectory, geometry_config=geometry_config, bounds=bounds, mode=mode
    ) and is_ebm_aligned_valid(
        trajectory, epsilon_config=epsilon_config, ebm_filter_config=ebm_filter_config, bounds=bounds
    )
