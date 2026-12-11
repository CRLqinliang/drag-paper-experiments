"""B-spline control point sampler for ideal trajectory generation.

Implements three sampling modes:
  - mild: light Gaussian perturbation around the straight start-goal line,
    used to produce feasible-but-not-trivial trajectories.
  - repairable_infeasible: same base perturbation plus a local bump (xy +
    theta) on one or more interior control points (count controlled by
    ``local_bump_count``), used to produce short, locally-infeasible
    ("near-infeasible") trajectories.
  - heavily_infeasible: stronger global perturbation plus multiple large
    local bumps, used to produce harder-to-repair infeasible trajectories.

Each mode perturbs intermediate control points around the straight line
between p_init and p_goal. Perturbation is decomposed into:
  - longitudinal: along start-goal direction
  - lateral: perpendicular to start-goal direction
  - theta: independent heading perturbation
"""
from __future__ import annotations

import math
from typing import Optional
import numpy as np

DEFAULT_TABLETOP_BOUNDS = {
    "x_min": -0.45, "x_max": 0.45,
    "y_min": 0.10, "y_max": 0.60,
}

# Default mode configs (can be overridden from YAML/JSON).
DEFAULT_MODE_CONFIGS: dict = {
    "mild": {
        "lateral_std": 0.025,
        "longitudinal_std": 0.010,
        "theta_std": 0.08,
        "local_bump_prob": 0.0,
        "local_bump_xy_std": 0.0,
        "local_bump_theta_std": 0.0,
        "local_bump_count": 1,
    },
    "repairable_infeasible": {
        "lateral_std": 0.075,
        "longitudinal_std": 0.025,
        "theta_std": 0.25,
        "local_bump_prob": 0.90,
        "local_bump_xy_std": 0.07,
        "local_bump_theta_std": 0.35,
        "local_bump_count": 1,
    },
    "heavily_infeasible": {
        "lateral_std": 0.08,
        "longitudinal_std": 0.03,
        "theta_std": 0.8,
        "local_bump_prob": 1.0,
        "local_bump_xy_std": 0.25,
        "local_bump_theta_std": 1.2,
        "local_bump_count": 5,
    },
}

ALL_MODES = list(DEFAULT_MODE_CONFIGS.keys())
DEFAULT_MODE_PROBS = {
    "mild": 0.20,
    "repairable_infeasible": 0.40,
    "heavily_infeasible": 0.40,
}


def _wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _clip_xy_to_bounds(xy: np.ndarray, bounds: dict) -> np.ndarray:
    out = xy.copy()
    out[0] = float(np.clip(out[0], bounds["x_min"], bounds["x_max"]))
    out[1] = float(np.clip(out[1], bounds["y_min"], bounds["y_max"]))
    return out


def sample_bspline_control_points(
    p_init: np.ndarray,
    p_goal: np.ndarray,
    num_control_points: int,
    tabletop_bounds: Optional[dict] = None,
    mode: str = "mild",
    rng: Optional[np.random.Generator] = None,
    mode_configs: Optional[dict] = None,
) -> np.ndarray:
    """Sample B-spline control points for a single trajectory.

    Args:
        p_init: [3] start pose (x, y, theta).
        p_goal:  [3] goal pose (x, y, theta).
        num_control_points: total number of control points (including endpoints).
        tabletop_bounds: workspace bounds dict.
        mode: one of 'mild', 'repairable_infeasible', 'heavily_infeasible'.
        rng: numpy random Generator.
        mode_configs: per-mode parameter overrides.

    Returns:
        control_points: [num_control_points, 3] float64 array.
            control_points[0] == p_init, control_points[-1] == p_goal.
    """
    if rng is None:
        rng = np.random.default_rng()
    if tabletop_bounds is None:
        tabletop_bounds = DEFAULT_TABLETOP_BOUNDS

    merged_configs = {}
    for m, cfg in DEFAULT_MODE_CONFIGS.items():
        merged_configs[m] = dict(cfg)
    if mode_configs:
        for m, cfg in mode_configs.items():
            if m in merged_configs:
                merged_configs[m].update(cfg)

    cfg = merged_configs.get(mode, merged_configs["mild"])

    p0 = np.asarray(p_init, dtype=np.float64)
    pg = np.asarray(p_goal, dtype=np.float64)

    dx = pg[0] - p0[0]
    dy = pg[1] - p0[1]
    dist = math.sqrt(dx * dx + dy * dy) + 1e-9
    main_dir = np.array([dx / dist, dy / dist])
    perp_dir = np.array([-dy / dist, dx / dist])

    dtheta_total = _wrap_pi(pg[2] - p0[2])

    ctrl = np.zeros((num_control_points, 3), dtype=np.float64)
    ctrl[0] = p0
    ctrl[-1] = pg

    n_mid = num_control_points - 2

    # Pick bump indices for local_bump (applied to `local_bump_count` distinct
    # mid control points). Prefer strictly interior mid points (not adjacent
    # to start/goal) so the resulting failure, if any, cannot land in the
    # fixed-endpoint boundary window.
    n_bumps = max(0, min(int(cfg.get("local_bump_count", 1)), n_mid))
    if n_bumps == 0 or n_mid == 0:
        bump_indices: set[int] = set()
    else:
        interior_candidates = list(range(1, n_mid - 1)) if n_mid >= 3 else list(range(n_mid))
        if len(interior_candidates) >= n_bumps:
            pool = interior_candidates
        else:
            pool = list(range(n_mid))
        bump_indices = set(rng.choice(pool, size=n_bumps, replace=False).tolist())

    for r in range(1, num_control_points - 1):
        alpha = r / (num_control_points - 1)
        base_xy = p0[:2] + alpha * (pg[:2] - p0[:2])
        base_theta = p0[2] + alpha * dtheta_total

        # --- XY perturbation ---
        lat = float(rng.normal(0.0, cfg["lateral_std"]))
        lon = float(rng.normal(0.0, cfg["longitudinal_std"]))
        delta_xy = lat * perp_dir + lon * main_dir

        # local bump mode: apply to each selected mid control point independently
        mid_r = r - 1
        is_bump_point = mid_r in bump_indices
        apply_bump = is_bump_point and cfg["local_bump_prob"] > 0 and rng.random() < cfg["local_bump_prob"]
        if apply_bump:
            bump_lat = float(rng.normal(0.0, cfg["local_bump_xy_std"]))
            bump_lon = float(rng.normal(0.0, cfg["local_bump_xy_std"]))
            delta_xy += bump_lat * perp_dir + bump_lon * main_dir

        new_xy = _clip_xy_to_bounds(base_xy + delta_xy, tabletop_bounds)

        # --- Theta perturbation ---
        dth = float(rng.normal(0.0, cfg["theta_std"]))
        if apply_bump and cfg["local_bump_theta_std"] > 0:
            dth += float(rng.normal(0.0, cfg["local_bump_theta_std"]))

        new_theta = _wrap_pi(base_theta + dth)

        ctrl[r, 0] = new_xy[0]
        ctrl[r, 1] = new_xy[1]
        ctrl[r, 2] = new_theta

    return ctrl


def sample_mode(
    rng: np.random.Generator,
    mode_probs: Optional[dict] = None,
) -> str:
    """Sample a sampling mode according to given probabilities."""
    if mode_probs is None:
        mode_probs = DEFAULT_MODE_PROBS
    modes = list(mode_probs.keys())
    probs = np.array([mode_probs[m] for m in modes], dtype=np.float64)
    probs /= probs.sum()
    idx = int(rng.choice(len(modes), p=probs))
    return modes[idx]
