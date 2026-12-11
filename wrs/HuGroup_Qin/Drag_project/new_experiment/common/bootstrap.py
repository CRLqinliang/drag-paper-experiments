"""Task- and parent-cluster bootstrap confidence intervals."""
from __future__ import annotations

from collections import defaultdict
from typing import Callable, Sequence

import numpy as np


def task_cluster_bootstrap(
    task_values: Sequence[float],
    *,
    n_boot: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
    statistic: Callable[[np.ndarray], float] | None = None,
) -> dict[str, float]:
    """Bootstrap CI treating each task as one cluster (resample tasks with replacement)."""
    arr = np.asarray(task_values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    stat = statistic or (lambda x: float(np.mean(x)))
    point = float(stat(arr))
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    n = arr.size
    for i in range(n_boot):
        sample = arr[rng.integers(0, n, size=n)]
        boots[i] = float(stat(sample))
    alpha = 0.5 * (1.0 - confidence)
    lo, hi = np.quantile(boots, [alpha, 1.0 - alpha])
    return {"mean": point, "lo": float(lo), "hi": float(hi), "n": int(n)}


def parent_cluster_bootstrap(
    parent_ids: Sequence[str],
    values: Sequence[float],
    *,
    n_boot: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
    statistic: Callable[[np.ndarray], float] | None = None,
) -> dict[str, float]:
    """Bootstrap CI by resampling whole start--goal parent clusters.

    Point estimate is still the mean over trajectories; the CI resamples
    parents with replacement and concatenates all of their trajectory values.
    """
    by: dict[str, list[float]] = defaultdict(list)
    for pid, v in zip(parent_ids, values):
        if v is None:
            continue
        fv = float(v)
        if fv == fv:
            by[str(pid)].append(fv)
    keys = sorted(by)
    if not keys:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0, "n_parents": 0}
    flat = np.asarray([v for k in keys for v in by[k]], dtype=np.float64)
    stat = statistic or (lambda x: float(np.mean(x)))
    point = float(stat(flat))
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    n_p = len(keys)
    for i in range(n_boot):
        chosen = [keys[j] for j in rng.integers(0, n_p, size=n_p)]
        sample = np.asarray([v for k in chosen for v in by[k]], dtype=np.float64)
        boots[i] = float(stat(sample))
    alpha = 0.5 * (1.0 - confidence)
    lo, hi = np.quantile(boots, [alpha, 1.0 - alpha])
    return {
        "mean": point, "lo": float(lo), "hi": float(hi),
        "n": int(flat.size), "n_parents": int(n_p),
    }


def paired_bootstrap_delta(
    a: Sequence[float],
    b: Sequence[float],
    *,
    n_boot: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict[str, float]:
    """Bootstrap CI for mean(a - b) with paired task resampling."""
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    if aa.shape != bb.shape:
        raise ValueError("paired bootstrap requires equal-length arrays")
    mask = np.isfinite(aa) & np.isfinite(bb)
    aa, bb = aa[mask], bb[mask]
    if aa.size == 0:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    delta = aa - bb
    return task_cluster_bootstrap(delta, n_boot=n_boot, confidence=confidence, seed=seed)
