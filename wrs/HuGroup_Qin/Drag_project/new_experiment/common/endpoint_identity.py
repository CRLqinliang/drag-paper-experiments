"""Stable start--goal parent identity via endpoint hash."""
from __future__ import annotations

import hashlib
from typing import Any

import numpy as np


def endpoint_hash(
    p0: np.ndarray | list[float],
    goal: np.ndarray | list[float],
    *,
    decimals: int = 4,
) -> str:
    """SHA1 of rounded ``[p0; goal]`` SE(2) rows; stable across caches."""
    a = np.asarray(p0, dtype=np.float64).reshape(3)
    b = np.asarray(goal, dtype=np.float64).reshape(3)
    return hashlib.sha1(np.round(np.vstack([a, b]), decimals=decimals).tobytes()).hexdigest()[:16]


def endpoints_from_traj(tr: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    meta = tr.get("meta") or {}
    if meta.get("p0_se2") is not None and meta.get("goal_se2") is not None:
        return np.asarray(meta["p0_se2"], dtype=np.float64), np.asarray(meta["goal_se2"], dtype=np.float64)
    se2 = np.asarray(tr["se2"], dtype=np.float64)
    return se2[0].copy(), se2[-1].copy()


def endpoint_hash_from_traj(tr: dict[str, Any], *, decimals: int = 4) -> str:
    p0, g = endpoints_from_traj(tr)
    return endpoint_hash(p0, g, decimals=decimals)


def endpoint_hash_from_se2(se2: np.ndarray | list, *, decimals: int = 4) -> str:
    a = np.asarray(se2, dtype=np.float64)
    return endpoint_hash(a[0], a[-1], decimals=decimals)


def assert_disjoint_parent_sets(*named_sets: tuple[str, set[str]]) -> None:
    for i in range(len(named_sets)):
        for j in range(i + 1, len(named_sets)):
            na, sa = named_sets[i]
            nb, sb = named_sets[j]
            overlap = sa & sb
            assert not overlap, f"parent overlap {na}∩{nb}={sorted(overlap)[:8]}"
