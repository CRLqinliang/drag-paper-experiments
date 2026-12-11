"""Canonical EBM / sampling workspace bounds for drag experiments.

Hard domain matches the family-aware EBM training LHS:
  x in [-0.7, 0.7], y in [0.1, 1.0]
Sampling for optimization parents uses a stricter inner domain:
  x in [-0.65, 0.65], y in [0.1, 1.0]
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping

import numpy as np

EBM_HARD_BOUNDS: dict[str, float] = {
    "x_min": -0.7,
    "x_max": 0.7,
    "y_min": 0.1,
    "y_max": 1.0,
}

OPT_SAMPLING_BOUNDS: dict[str, float] = {
    "x_min": -0.65,
    "x_max": 0.65,
    "y_min": 0.1,
    "y_max": 1.0,
}


def bounds_dict(kind: str = "ebm") -> dict[str, float]:
    if kind == "ebm":
        return dict(EBM_HARD_BOUNDS)
    if kind == "sampling":
        return dict(OPT_SAMPLING_BOUNDS)
    raise ValueError(f"unknown bounds kind {kind!r}")


def xyrange_tuple(kind: str = "sampling") -> tuple[float, float, float, float, float, float]:
    b = bounds_dict(kind)
    return (
        float(b["x_min"]), float(b["x_max"]),
        float(b["y_min"]), float(b["y_max"]),
        0.0, float(2.0 * np.pi),
    )


def bounds_hash(kind: str = "ebm", *, n: int = 16) -> str:
    blob = json.dumps(bounds_dict(kind), sort_keys=True).encode("utf-8")
    return hashlib.sha1(blob).hexdigest()[:n]


def bounds_meta() -> dict[str, Any]:
    return {
        "ebm_hard_bounds": bounds_dict("ebm"),
        "opt_sampling_bounds": bounds_dict("sampling"),
        "bounds_hash": bounds_hash("ebm"),
        "sampling_bounds_hash": bounds_hash("sampling"),
    }


def _as_bounds(bounds: Mapping[str, float] | None) -> dict[str, float]:
    return dict(EBM_HARD_BOUNDS if bounds is None else bounds)


def xy_in_bounds(
    xy: np.ndarray,
    bounds: Mapping[str, float] | None = None,
    *,
    eps: float = 1e-9,
) -> np.ndarray:
    """Per-row boolean mask: True iff (x, y) lies inside the axis-aligned box."""
    a = np.asarray(xy, dtype=np.float64)
    if a.ndim == 1:
        a = a.reshape(1, -1)
    if a.shape[-1] < 2:
        raise ValueError(f"xy must have >=2 columns, got shape {a.shape}")
    b = _as_bounds(bounds)
    return (
        (a[:, 0] >= float(b["x_min"]) - eps)
        & (a[:, 0] <= float(b["x_max"]) + eps)
        & (a[:, 1] >= float(b["y_min"]) - eps)
        & (a[:, 1] <= float(b["y_max"]) + eps)
    )


def se2_in_bounds(
    se2: np.ndarray,
    bounds: Mapping[str, float] | None = None,
    *,
    eps: float = 1e-9,
) -> bool:
    a = np.asarray(se2, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] < 2:
        raise ValueError(f"se2 must be [N, >=2], got {a.shape}")
    return bool(xy_in_bounds(a[:, :2], bounds, eps=eps).all())


def assert_se2_in_ebm_domain(
    se2: np.ndarray,
    *,
    bounds: Mapping[str, float] | None = None,
    name: str = "se2",
    eps: float = 1e-9,
) -> None:
    a = np.asarray(se2, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] < 2:
        raise ValueError(f"{name} must be [N, >=2], got {a.shape}")
    b = _as_bounds(bounds)
    ok = xy_in_bounds(a[:, :2], b, eps=eps)
    if bool(ok.all()):
        return
    bad = np.flatnonzero(~ok)
    i = int(bad[0])
    raise AssertionError(
        f"{name} out of EBM domain at waypoint {i}/{len(a)}: "
        f"xy=({a[i, 0]:.6f},{a[i, 1]:.6f}) "
        f"box=[{b['x_min']},{b['x_max']}]x[{b['y_min']},{b['y_max']}] "
        f"n_oob={int((~ok).sum())}"
    )


def project_xy(
    xy: np.ndarray,
    bounds: Mapping[str, float] | None = None,
) -> np.ndarray:
    """Clamp XY into the axis-aligned box (copy)."""
    a = np.asarray(xy, dtype=np.float64).copy()
    b = _as_bounds(bounds)
    if a.ndim == 1:
        a[0] = min(max(float(a[0]), float(b["x_min"])), float(b["x_max"]))
        a[1] = min(max(float(a[1]), float(b["y_min"])), float(b["y_max"]))
        return a
    a[:, 0] = np.clip(a[:, 0], float(b["x_min"]), float(b["x_max"]))
    a[:, 1] = np.clip(a[:, 1], float(b["y_min"]), float(b["y_max"]))
    return a


def project_control_xy(
    ctrl: np.ndarray,
    free_mask: np.ndarray | None = None,
    bounds: Mapping[str, float] | None = None,
) -> np.ndarray:
    """Project free control XY into bounds; fixed endpoints stay unchanged."""
    c = np.asarray(ctrl, dtype=np.float64).copy()
    if c.ndim != 2 or c.shape[1] < 2:
        raise ValueError(f"ctrl must be [N, >=2], got {c.shape}")
    if free_mask is None:
        mask = np.ones(c.shape[0], dtype=bool)
        mask[0] = False
        mask[-1] = False
    else:
        mask = np.asarray(free_mask, dtype=bool)
        if mask.shape[0] != c.shape[0]:
            raise ValueError("free_mask length must match n_ctrl")
    if mask.any():
        c[mask, :2] = project_xy(c[mask, :2], bounds)
    return c


def project_delta_to_bounds(
    control_points0: np.ndarray,
    delta: np.ndarray,
    interior_free_mask: np.ndarray,
    bounds: Mapping[str, float] | None = None,
) -> np.ndarray:
    """Return a new delta so free control XY stay inside bounds."""
    c0 = np.asarray(control_points0, dtype=np.float64)
    d = np.asarray(delta, dtype=np.float64).copy()
    mask = np.asarray(interior_free_mask, dtype=bool)
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return d
    if d.shape[0] != idx.size:
        raise ValueError(f"delta rows {d.shape[0]} != free controls {idx.size}")
    xy = c0[idx, :2] + d[:, :2]
    xy_p = project_xy(xy, bounds)
    d[:, :2] = xy_p - c0[idx, :2]
    return d


def oob_summary(
    se2: np.ndarray,
    bounds: Mapping[str, float] | None = None,
    *,
    eps: float = 1e-9,
) -> dict[str, Any]:
    a = np.asarray(se2, dtype=np.float64)
    b = _as_bounds(bounds)
    ok = xy_in_bounds(a[:, :2], b, eps=eps)
    xy = a[:, :2]
    return {
        "n_waypoints": int(len(a)),
        "n_oob": int((~ok).sum()),
        "in_bounds": bool(ok.all()),
        "endpoint_oob": bool((~ok[[0, -1]]).any()) if len(a) else False,
        "x_min": float(xy[:, 0].min()) if len(a) else None,
        "x_max": float(xy[:, 0].max()) if len(a) else None,
        "y_min": float(xy[:, 1].min()) if len(a) else None,
        "y_max": float(xy[:, 1].max()) if len(a) else None,
        "bounds": b,
        "bounds_hash": hashlib.sha1(
            json.dumps(b, sort_keys=True).encode("utf-8")
        ).hexdigest()[:16],
    }
