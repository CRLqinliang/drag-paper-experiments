"""Pareto / crowding / knee helpers for IC two-stage BO."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class ObjectivePoint:
    """One configuration in a 2D minimize-minimize objective space."""

    config_id: str
    f1: float
    f2: float
    meta: dict[str, Any] | None = None


def _finite_pair(p: ObjectivePoint) -> bool:
    return bool(np.isfinite(p.f1) and np.isfinite(p.f2))


def dominates(a: ObjectivePoint, b: ObjectivePoint) -> bool:
    """True iff ``a`` weakly dominates ``b`` and is strictly better on one axis."""
    if not _finite_pair(a) or not _finite_pair(b):
        return False
    return (a.f1 <= b.f1 and a.f2 <= b.f2) and (a.f1 < b.f1 or a.f2 < b.f2)


def nondominated_indices(points: Sequence[ObjectivePoint]) -> list[int]:
    keep: list[int] = []
    for i, p in enumerate(points):
        if not _finite_pair(p):
            continue
        if any(dominates(q, p) for j, q in enumerate(points) if j != i and _finite_pair(q)):
            continue
        keep.append(i)
    return keep


def pareto_front_2d(points: Sequence[ObjectivePoint]) -> list[ObjectivePoint]:
    return [points[i] for i in nondominated_indices(points)]


def _minmax_axis(values: np.ndarray) -> np.ndarray:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.zeros_like(values)
    lo, hi = float(finite.min()), float(finite.max())
    span = hi - lo
    if span <= 1e-12:
        return np.zeros_like(values)
    return (values - lo) / span


def normalize_objectives(points: Sequence[ObjectivePoint]) -> np.ndarray:
    """Return ``(N, 2)`` min-max normalized objectives in ``[0, 1]``."""
    arr = np.asarray([[p.f1, p.f2] for p in points], dtype=np.float64)
    if arr.size == 0:
        return arr.reshape(0, 2)
    out = np.column_stack([_minmax_axis(arr[:, 0]), _minmax_axis(arr[:, 1])])
    out[~np.isfinite(arr)] = 1.0
    return out


def crowding_distances(points: Sequence[ObjectivePoint]) -> np.ndarray:
    """NSGA-II style crowding distance on normalized objective space."""
    n = len(points)
    if n == 0:
        return np.asarray([], dtype=np.float64)
    if n <= 2:
        return np.full(n, np.inf, dtype=np.float64)
    norm = normalize_objectives(points)
    dist = np.zeros(n, dtype=np.float64)
    for axis in (0, 1):
        order = np.argsort(norm[:, axis], kind="mergesort")
        dist[order[0]] = float("inf")
        dist[order[-1]] = float("inf")
        span = float(norm[order[-1], axis] - norm[order[0], axis])
        if span <= 1e-12:
            continue
        for k in range(1, n - 1):
            prev_i, next_i = int(order[k - 1]), int(order[k + 1])
            cur_i = int(order[k])
            dist[cur_i] += (norm[next_i, axis] - norm[prev_i, axis]) / span
    return dist


def ideal_distances(points: Sequence[ObjectivePoint]) -> np.ndarray:
    """Euclidean distance to utopia ``(0, 0)`` in normalized objective space."""
    norm = normalize_objectives(points)
    if norm.size == 0:
        return np.asarray([], dtype=np.float64)
    return np.linalg.norm(norm, axis=1)


def select_diverse(
    points: Sequence[ObjectivePoint],
    k: int,
) -> list[ObjectivePoint]:
    """Select ``k`` diverse representatives from a 2D front.

    Prefer nondominated points by crowding distance; if fewer than ``k``,
    fill from remaining points by closest normalized ideal distance.
    """
    if k <= 0:
        return []
    if len(points) <= k:
        return list(points)
    nd_idx = nondominated_indices(points)
    nd = [points[i] for i in nd_idx]
    chosen: list[ObjectivePoint] = []
    if nd:
        crowd = crowding_distances(nd)
        order = sorted(
            range(len(nd)),
            key=lambda i: (-float(crowd[i]), nd[i].config_id),
        )
        chosen.extend(nd[i] for i in order[: min(k, len(nd))])
    if len(chosen) >= k:
        return chosen[:k]
    chosen_ids = {p.config_id for p in chosen}
    remaining = [p for p in points if p.config_id not in chosen_ids and _finite_pair(p)]
    if remaining:
        dist = ideal_distances(remaining)
        order = sorted(
            range(len(remaining)),
            key=lambda i: (float(dist[i]), remaining[i].config_id),
        )
        for i in order:
            chosen.append(remaining[i])
            if len(chosen) >= k:
                break
    return chosen[:k]


def _fingerprint(p: ObjectivePoint) -> str:
    meta = p.meta or {}
    if "fingerprint" in meta:
        return str(meta["fingerprint"])
    return str(p.config_id)


def dedupe_objective_points(points: Sequence[ObjectivePoint]) -> list[ObjectivePoint]:
    """Keep one finite point per fingerprint; prefer lower (f1,f2,config_id)."""
    best: dict[str, ObjectivePoint] = {}
    for p in points:
        if not _finite_pair(p):
            continue
        fp = _fingerprint(p)
        cur = best.get(fp)
        if cur is None or (p.f1, p.f2, p.config_id) < (cur.f1, cur.f2, cur.config_id):
            best[fp] = p
    return sorted(best.values(), key=lambda q: (q.f1, q.f2, q.config_id))


def nondominated_layers(points: Sequence[ObjectivePoint]) -> list[list[int]]:
    """NSGA-II nondominated sorting; returns layers of original indices."""
    valid = [i for i, p in enumerate(points) if _finite_pair(p)]
    remaining = set(valid)
    layers: list[list[int]] = []
    while remaining:
        front = []
        for i in sorted(remaining):
            if any(dominates(points[j], points[i]) for j in remaining if j != i):
                continue
            front.append(i)
        if not front:
            front = sorted(remaining)
        layers.append(front)
        remaining -= set(front)
    return layers


def select_nsga2(
    points: Sequence[ObjectivePoint],
    k: int,
    *,
    dedupe: bool = True,
) -> list[ObjectivePoint]:
    """Deterministic NSGA-II selection of at most ``k`` unique points."""
    if k <= 0:
        return []
    pool = dedupe_objective_points(points) if dedupe else [p for p in points if _finite_pair(p)]
    if len(pool) <= k:
        return list(pool)
    layers = nondominated_layers(pool)
    chosen: list[ObjectivePoint] = []
    for layer_idx in layers:
        layer = [pool[i] for i in layer_idx]
        if len(chosen) + len(layer) <= k:
            chosen.extend(sorted(layer, key=lambda p: (p.f1, p.f2, p.config_id)))
            continue
        need = k - len(chosen)
        crowd = crowding_distances(layer)
        order = sorted(
            range(len(layer)),
            key=lambda i: (-float(crowd[i]), layer[i].f1, layer[i].f2, layer[i].config_id),
        )
        chosen.extend(layer[i] for i in order[:need])
        break
    return chosen[:k]


def recovery_rate(recovered_flags: Sequence[bool]) -> float:
    n = len(recovered_flags)
    if n == 0:
        raise ValueError("recovered_flags must be non-empty")
    return float(sum(bool(x) for x in recovered_flags) / float(n))


def apply_near_best_gate(
    points: Sequence[ObjectivePoint],
    *,
    r5_key: str = "R_5",
    tolerance: float = 1.0 / 30.0,
) -> list[ObjectivePoint]:
    """Keep configs with ``R_5 >= R_5_max - tolerance``."""
    rates: list[float] = []
    for p in points:
        meta = p.meta or {}
        if r5_key not in meta:
            raise KeyError(f"point {p.config_id!r} missing meta[{r5_key!r}]")
        rates.append(float(meta[r5_key]))
    if not rates:
        return []
    r_max = max(rates)
    thr = r_max - float(tolerance)
    return [p for p, r in zip(points, rates) if r + 1e-12 >= thr]


def knee_utopia(
    points: Sequence[ObjectivePoint],
    *,
    r5_key: str = "R_5",
    fingerprint_key: str = "fingerprint",
) -> ObjectivePoint | None:
    """Fixed knee rule on a 2D minimize-minimize front.

    1. min-max normalize axes
    2. utopia = (0, 0)
    3. closest Euclidean distance
    4. ties: higher R_5, then smaller fingerprint
    """
    if not points:
        return None
    if len(points) == 1:
        return points[0]

    arr = np.asarray([[p.f1, p.f2] for p in points], dtype=np.float64)
    finite_mask = np.isfinite(arr).all(axis=1)
    valid = [p for p, ok in zip(points, finite_mask) if ok]
    if not valid:
        return None
    if len(valid) == 1:
        return valid[0]

    f1 = np.asarray([p.f1 for p in valid], dtype=np.float64)
    f2 = np.asarray([p.f2 for p in valid], dtype=np.float64)
    span1 = float(f1.max() - f1.min())
    span2 = float(f2.max() - f2.min())

    if span1 <= 1e-12 and span2 <= 1e-12:
        def key_fn(p: ObjectivePoint):
            meta = p.meta or {}
            r5 = float(meta.get(r5_key, -1.0))
            fp = str(meta.get(fingerprint_key, p.config_id))
            return (-r5, fp)
        return min(valid, key=key_fn)
    if span1 <= 1e-12:
        # Only Preserve axis varies.
        best = min(valid, key=lambda p: (p.f2, -(p.meta or {}).get(r5_key, -1.0), p.config_id))
        return best
    if span2 <= 1e-12:
        best = min(valid, key=lambda p: (p.f1, -(p.meta or {}).get(r5_key, -1.0), p.config_id))
        return best

    norm = normalize_objectives(valid)
    dist = np.linalg.norm(norm, axis=1)

    def rank_key(i: int):
        p = valid[i]
        meta = p.meta or {}
        r5 = float(meta.get(r5_key, -1.0))
        fp = str(meta.get(fingerprint_key, p.config_id))
        return (float(dist[i]), -r5, fp)

    best_i = min(range(len(valid)), key=rank_key)
    return valid[best_i]


def paired_common_recovered(
    a_task_ids: Sequence[str],
    a_j: Sequence[float],
    a_d: Sequence[float],
    b_task_ids: Sequence[str],
    b_j: Sequence[float],
    b_d: Sequence[float],
) -> dict[str, Any]:
    """Recompute mean axes on the intersection of recovered task IDs."""
    a_map = {str(t): (float(j), float(d)) for t, j, d in zip(a_task_ids, a_j, a_d)}
    b_map = {str(t): (float(j), float(d)) for t, j, d in zip(b_task_ids, b_j, b_d)}
    common = sorted(set(a_map) & set(b_map))
    if not common:
        return {
            "n_common": 0,
            "mean_j_a": float("nan"),
            "mean_d_a": float("nan"),
            "mean_j_b": float("nan"),
            "mean_d_b": float("nan"),
            "common_task_ids": [],
        }
    ja = np.asarray([a_map[t][0] for t in common], dtype=np.float64)
    da = np.asarray([a_map[t][1] for t in common], dtype=np.float64)
    jb = np.asarray([b_map[t][0] for t in common], dtype=np.float64)
    db = np.asarray([b_map[t][1] for t in common], dtype=np.float64)
    return {
        "n_common": len(common),
        "mean_j_a": float(np.mean(ja)),
        "mean_d_a": float(np.mean(da)),
        "mean_j_b": float(np.mean(jb)),
        "mean_d_b": float(np.mean(db)),
        "common_task_ids": common,
    }
