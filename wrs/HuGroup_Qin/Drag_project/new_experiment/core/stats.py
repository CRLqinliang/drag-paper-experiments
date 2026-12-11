"""Shared statistics helpers: task-level bootstrap confidence intervals
(paper Setup paragraph: "Results are reported per object and in aggregate
with bootstrap confidence intervals.").
"""
from __future__ import annotations

import numpy as np


def bootstrap_ci(
    values: list[float],
    *,
    n_boot: int = 2000,
    ci: float = 0.95,
    seed: int = 0,
    statistic=np.mean,
) -> tuple[float, tuple[float, float] | None]:
    """Resample TASKS (not individual proposals) with replacement.

    Returns ``(point_estimate, (lo, hi))``; ``(nan, None)`` if there are no
    finite values, or ``(point_estimate, None)`` if there is only one.
    """
    finite = [v for v in values if v is not None and np.isfinite(v)]
    if not finite:
        return float("nan"), None
    arr = np.asarray(finite, dtype=np.float64)
    point = float(statistic(arr))
    if arr.size < 2:
        return point, None
    rng = np.random.default_rng(seed)
    n = arr.size
    boots = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[i] = statistic(arr[idx])
    alpha = (1.0 - ci) / 2.0
    lo, hi = np.quantile(boots, [alpha, 1.0 - alpha])
    return point, (float(lo), float(hi))
