"""Control-point perturbations for B-spline local improvability testing.

Instead of perturbing every waypoint, we perturb 1-2 intermediate B-spline
control points and regenerate the trajectory. This ensures local
improvability is defined in the smooth B-spline control space.

Public API:
    sample_control_point_neighbors(
        control_points, num_neighbors, num_waypoints, degree, config, rng
    ) -> list of (perturbed_ctrl_pts, perturbed_trajectory) pairs
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

from .bspline_paths import generate_bspline_trajectory, generate_resampled_bspline_trajectory

DEFAULT_TABLETOP_BOUNDS = {
    "x_min": -0.45, "x_max": 0.45,
    "y_min": 0.10, "y_max": 0.60,
}

DEFAULT_NEIGHBOR_CONFIG = {
    "xy_std": 0.025,
    "theta_std": 0.12,
    "perturb_one_or_two_ctrl_points": True,
    "smooth_ctrl_perturb_prob": 0.30,
}


def _wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _clip_ctrl_xy(ctrl: np.ndarray, bounds: dict) -> np.ndarray:
    out = ctrl.copy()
    out[:, 0] = np.clip(out[:, 0], bounds["x_min"], bounds["x_max"])
    out[:, 1] = np.clip(out[:, 1], bounds["y_min"], bounds["y_max"])
    return out


def _perturb_control_points(
    control_points: np.ndarray,
    rng: np.random.Generator,
    xy_std: float,
    theta_std: float,
    perturb_two: bool,
    smooth_prob: float,
    bounds: dict,
) -> np.ndarray:
    """Return a copy of control_points with 1 or 2 intermediate points perturbed.

    First and last control points are always kept fixed.
    """
    ctrl = control_points.copy()
    n = len(ctrl)
    n_mid = n - 2

    if n_mid <= 0:
        return ctrl

    # Compute start-goal direction for lateral/longitudinal decomposition
    dx = ctrl[-1, 0] - ctrl[0, 0]
    dy = ctrl[-1, 1] - ctrl[0, 1]
    dist = math.sqrt(dx * dx + dy * dy) + 1e-9
    main_dir = np.array([dx / dist, dy / dist])
    perp_dir = np.array([-dy / dist, dx / dist])

    # Choose target indices (1-indexed intermediate points)
    if perturb_two and n_mid >= 2:
        n_perturb = 2
        indices = sorted(rng.choice(n_mid, size=2, replace=False).tolist())
        indices = [i + 1 for i in indices]  # shift to ctrl array indices
    else:
        n_perturb = 1
        idx = int(rng.integers(0, n_mid))
        indices = [idx + 1]

    if rng.random() < smooth_prob and n_mid >= 3:
        # Smooth perturbation: apply a Gaussian envelope across all mid ctrl points
        center = float(rng.uniform(0.0, 1.0))
        width = float(rng.uniform(0.1, 0.5))
        mid_idx = np.arange(1, n - 1)
        alpha = mid_idx / (n - 1)
        envelope = np.exp(-0.5 * ((alpha - center) / width) ** 2)
        lat = float(rng.normal(0.0, xy_std))
        dth = float(rng.normal(0.0, theta_std))
        for i, env in zip(mid_idx, envelope):
            ctrl[i, 0] += env * lat * perp_dir[0]
            ctrl[i, 1] += env * lat * perp_dir[1]
            ctrl[i, 2] = _wrap_pi(ctrl[i, 2] + env * dth)
    else:
        for idx in indices:
            lat = float(rng.normal(0.0, xy_std))
            lon = float(rng.normal(0.0, xy_std * 0.5))
            dth = float(rng.normal(0.0, theta_std))
            ctrl[idx, 0] += lat * perp_dir[0] + lon * main_dir[0]
            ctrl[idx, 1] += lat * perp_dir[1] + lon * main_dir[1]
            ctrl[idx, 2] = _wrap_pi(ctrl[idx, 2] + dth)

    # Clip intermediate points to bounds; keep endpoints exact
    ctrl[1:-1, 0] = np.clip(ctrl[1:-1, 0], bounds["x_min"], bounds["x_max"])
    ctrl[1:-1, 1] = np.clip(ctrl[1:-1, 1], bounds["y_min"], bounds["y_max"])
    ctrl[0] = control_points[0].copy()
    ctrl[-1] = control_points[-1].copy()
    return ctrl


def sample_control_point_neighbors(
    control_points: np.ndarray,
    num_neighbors: int,
    num_waypoints: int,
    degree: int = 3,
    config: Optional[dict] = None,
    rng: Optional[np.random.Generator] = None,
    tabletop_bounds: Optional[dict] = None,
    target_step_xy: float = 0.0,
    dense_waypoints: int = 300,
    min_waypoints: int = 10,
    max_waypoints: int = 200,
) -> list:
    """Generate neighbor trajectories by perturbing B-spline control points.

    Args:
        control_points: [N_ctrl, 3] base control points.
        num_neighbors: number of neighbors to generate.
        num_waypoints: fallback fixed waypoint count when target_step_xy == 0.
        degree: B-spline degree.
        config: neighbor sampling config dict.
        rng: numpy random Generator.
        tabletop_bounds: workspace bounds.
        target_step_xy: if > 0, use arc-length resampling with this step size.
        dense_waypoints: dense evaluation count for arc-length resampling.
        min_waypoints: minimum output waypoints when resampling.
        max_waypoints: maximum output waypoints when resampling.

    Returns:
        List of (perturbed_ctrl_pts [N_ctrl, 3], trajectory [L+1, 3]) pairs.
    """
    if rng is None:
        rng = np.random.default_rng()
    if tabletop_bounds is None:
        tabletop_bounds = DEFAULT_TABLETOP_BOUNDS
    cfg = dict(DEFAULT_NEIGHBOR_CONFIG)
    if config:
        cfg.update(config)

    n_mid = len(control_points) - 2
    perturb_two = bool(cfg["perturb_one_or_two_ctrl_points"]) and n_mid >= 2
    use_resample = target_step_xy > 0.0

    neighbors = []
    for _ in range(num_neighbors):
        nb_ctrl = _perturb_control_points(
            control_points, rng,
            xy_std=cfg["xy_std"],
            theta_std=cfg["theta_std"],
            perturb_two=perturb_two,
            smooth_prob=cfg["smooth_ctrl_perturb_prob"],
            bounds=tabletop_bounds,
        )
        if use_resample:
            nb_traj = generate_resampled_bspline_trajectory(
                nb_ctrl,
                target_step_xy=target_step_xy,
                min_waypoints=min_waypoints,
                max_waypoints=max_waypoints,
                dense_waypoints=dense_waypoints,
                degree=degree,
                tabletop_bounds=tabletop_bounds,
            )
        else:
            nb_traj = generate_bspline_trajectory(
                nb_ctrl, num_waypoints, degree=degree,
                clamp_endpoints=True, wrap_theta=True,
                tabletop_bounds=tabletop_bounds,
            )
        neighbors.append((nb_ctrl, nb_traj))
    return neighbors
