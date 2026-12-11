"""合成 drag 轨迹 (SE(2) 序列) 与 pos/rotmat 输出。"""

from __future__ import annotations

import numpy as np

from .se2_utils import apply_delta_se2, se2_to_pos_rotmat


def se2_straight_line(
    p0: np.ndarray,
    goal_xy: np.ndarray,
    n_segments: int,
) -> np.ndarray:
    p0 = np.asarray(p0, dtype=np.float64).reshape(3)
    g = np.asarray(goal_xy, dtype=np.float64).reshape(2)
    dx = (g[0] - p0[0]) / n_segments
    dy = (g[1] - p0[1]) / n_segments
    out = [p0.copy()]
    p = p0.copy()
    for _ in range(n_segments):
        p = apply_delta_se2(p, np.array([dx, dy, 0.0]))
        out.append(p.copy())
    return np.stack(out, axis=0)


def se2_circular_arc(
    p0: np.ndarray,
    n_segments: int,
    dtheta: float,
) -> np.ndarray:
    p0 = np.asarray(p0, dtype=np.float64).reshape(3)
    dth = float(dtheta) / n_segments
    out = [p0.copy()]
    p = p0.copy()
    for _ in range(n_segments):
        p = apply_delta_se2(p, np.array([0.0, 0.0, dth]))
        out.append(p.copy())
    return np.stack(out, axis=0)


def se2_sinusoid_xy(
    p0: np.ndarray,
    n_segments: int,
    amp: float = 0.02,
    period: int = 20,
) -> np.ndarray:
    p0 = np.asarray(p0, dtype=np.float64).reshape(3)
    out = [p0.copy()]
    p = p0.copy()
    for t in range(n_segments):
        dx = amp * np.sin(2.0 * np.pi * t / max(period, 1))
        dy = amp * 0.5 * np.cos(2.0 * np.pi * t / max(period, 1))
        p = apply_delta_se2(p, np.array([dx, dy, 0.0]))
        out.append(p.copy())
    return np.stack(out, axis=0)


def se2_composite(*parts: np.ndarray) -> np.ndarray:
    if not parts:
        return np.zeros((0, 3))
    a = parts[0]
    for p in parts[1:]:
        a = np.vstack([a, p[1:]])
    return a


def se2_random_smooth(
    p0: np.ndarray,
    n_segments: int,
    rng: np.random.Generator,
    max_step: float = 0.02,
    max_dtheta: float = 0.1,
) -> np.ndarray:
    p0 = np.asarray(p0, dtype=np.float64).reshape(3)
    out = [p0.copy()]
    p = p0.copy()
    for _ in range(n_segments):
        dx = float(rng.uniform(-max_step, max_step))
        dy = float(rng.uniform(-max_step, max_step))
        dth = float(rng.uniform(-max_dtheta, max_dtheta))
        p = apply_delta_se2(p, np.array([dx, dy, dth]))
        out.append(p.copy())
    return np.stack(out, axis=0)


def se2_from_pos_rot(
    se2: np.ndarray,
    z0: float = 0.0,
) -> tuple:
    n = se2.shape[0]
    pos = np.zeros((n, 3), dtype=np.float64)
    rot = np.zeros((n, 3, 3), dtype=np.float64)
    for i in range(n):
        pos[i], rot[i] = se2_to_pos_rotmat(se2[i], z0=z0)
    return pos, rot
