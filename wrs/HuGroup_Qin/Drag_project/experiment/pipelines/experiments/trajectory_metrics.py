"""Shared trajectory geometry metrics for experiment reporting."""
from __future__ import annotations

import numpy as np


def roughness_xy(se2: np.ndarray) -> float:
    """Mean magnitude of discrete second difference of xy (jaggedness)."""
    xy = np.asarray(se2, dtype=np.float64)[:, :2]
    if xy.shape[0] < 3:
        return 0.0
    d2 = np.diff(xy, n=2, axis=0)
    return float(np.sqrt((d2 ** 2).sum(axis=1)).mean())


def path_length_xy(se2: np.ndarray) -> float:
    """Sum of Euclidean segment lengths in the xy plane."""
    xy = np.asarray(se2, dtype=np.float64)[:, :2]
    if xy.shape[0] < 2:
        return 0.0
    seg = np.diff(xy, axis=0)
    return float(np.sqrt((seg ** 2).sum(axis=1)).sum())


def delta_len_fraction(se2_after: np.ndarray, se2_before: np.ndarray) -> float | None:
    """Relative path-length change (after - before) / before."""
    before = path_length_xy(se2_before)
    after = path_length_xy(se2_after)
    if before <= 1e-12:
        return None
    return float((after - before) / before)
