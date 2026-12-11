"""Object-radius-aware SE(2) path length and stretch budget."""
from __future__ import annotations

import math

import numpy as np
import torch

from new_experiment.core.bspline import path_self_intersects_xy, wrap_to_pi


def se2_path_length(se2: np.ndarray | torch.Tensor, object_radius: float) -> float | torch.Tensor:
    """Discrete L_r = sum sqrt(dx^2 + dy^2 + r^2 * dtheta_wrapped^2)."""
    r2 = float(object_radius) ** 2
    if isinstance(se2, torch.Tensor):
        dxy = se2[1:, :2] - se2[:-1, :2]
        dth = wrap_to_pi(se2[1:, 2] - se2[:-1, 2])
        return torch.sqrt((dxy * dxy).sum(dim=-1) + r2 * dth * dth).sum()
    arr = np.asarray(se2, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3 or arr.shape[0] < 2:
        raise ValueError(f"se2 must be [L,3] with L>=2, got {arr.shape}")
    dxy = arr[1:, :2] - arr[:-1, :2]
    dth = arr[1:, 2] - arr[:-1, 2]
    dth = (dth + math.pi) % (2.0 * math.pi) - math.pi
    return float(np.sqrt((dxy * dxy).sum(axis=-1) + r2 * dth * dth).sum())


def straight_se2(start: np.ndarray, goal: np.ndarray, *, n: int | None = None,
                 step_xy: float = 0.01, step_theta: float = 0.05) -> np.ndarray:
    """SE(2) linear interpolation with shortest-angle yaw."""
    s = np.asarray(start, dtype=np.float64).reshape(3)
    g = np.asarray(goal, dtype=np.float64).reshape(3)
    dxy = g[:2] - s[:2]
    dth = (g[2] - s[2] + math.pi) % (2.0 * math.pi) - math.pi
    if n is None:
        n_xy = int(math.ceil(float(np.linalg.norm(dxy)) / max(step_xy, 1e-12))) + 1
        n_th = int(math.ceil(abs(dth) / max(step_theta, 1e-12))) + 1
        n = max(2, n_xy, n_th)
    n = max(int(n), 2)
    t = np.linspace(0.0, 1.0, n)
    out = np.zeros((n, 3), dtype=np.float64)
    out[:, 0] = s[0] + t * dxy[0]
    out[:, 1] = s[1] + t * dxy[1]
    out[:, 2] = s[2] + t * dth
    return out


def stretch_ratio(
    se2: np.ndarray | torch.Tensor,
    se2_line: np.ndarray | torch.Tensor,
    object_radius: float,
    *,
    eps: float = 1e-9,
) -> float | torch.Tensor:
    """s = L_r(tau) / L_r(tau_line). Raises if straight length ~ 0."""
    ell_line = se2_path_length(se2_line, object_radius)
    if isinstance(ell_line, torch.Tensor):
        if float(ell_line.detach()) < eps:
            raise ValueError("straight path length ~ 0; exclude from main cohort")
        return se2_path_length(se2, object_radius) / ell_line
    if float(ell_line) < eps:
        raise ValueError("straight path length ~ 0; exclude from main cohort")
    return float(se2_path_length(se2, object_radius) / float(ell_line))


def within_stretch_budget(
    se2: np.ndarray,
    se2_line: np.ndarray,
    object_radius: float,
    s_max: float,
) -> bool:
    return stretch_ratio(se2, se2_line, object_radius) <= float(s_max) + 1e-12


def path_constraint_failures(
    se2: np.ndarray,
    se2_line: np.ndarray,
    object_radius: float,
    *,
    s_max: float | None,
    reject_self_intersection: bool,
) -> tuple[bool, bool]:
    stretch_fail = (
        s_max is not None
        and not within_stretch_budget(se2, se2_line, object_radius, s_max)
    )
    self_intersection_fail = (
        reject_self_intersection and path_self_intersects_xy(se2)
    )
    return bool(stretch_fail), bool(self_intersection_fail)
