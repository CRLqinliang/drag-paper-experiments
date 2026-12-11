"""Geometry / Full-DP distribution stats for trajectory caches.

Groups trajectories by case_type and reports percentiles for waypoint
geometry metrics and repair-relevant Full-DP fields.

Example::

    cd .../Drag_project
    python experiment/trajectory_cache/analyze_geometry_stats.py \\
        --cache experiment/trajectory_cache/data/bspline_near_infeasible_smoke_bottle_57.pkl \\
        --out experiment/trajectory_cache/data/geometry_stats_near_infeasible.json
"""
from __future__ import annotations

import argparse
import json
import pickle
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from experiment.trajectory_cache.geometry_filters import compute_geometry_metrics
from experiment.trajectory_cache.ideal_selector import failed_window_ratio


_METRIC_KEYS = (
    "max_step_xy", "mean_step_xy", "max_step_theta", "mean_step_theta",
    "path_length", "smoothness", "min_boundary_margin",
    "max_two_step_xi_xy", "max_two_step_xi_theta",
    "pose_feasible_ratio", "failed_window_ratio", "reach_gap", "J_sFDP",
    "n_pos",
)


def _percentiles(xs: list[float], ps: tuple[float, ...] = (0.5, 0.75, 0.9, 0.95, 0.99)) -> dict[str, float | None]:
    if not xs:
        return {f"p{int(p * 100)}": None for p in ps}
    arr = np.asarray(xs, dtype=np.float64)
    out: dict[str, float | None] = {}
    for p in ps:
        out[f"p{int(p * 100)}"] = float(np.quantile(arr, p))
    out["min"] = float(arr.min())
    out["max"] = float(arr.max())
    out["mean"] = float(arr.mean())
    out["n"] = int(arr.size)
    return out


def _traj_metrics(tr: dict, bounds: dict | None) -> dict[str, float]:
    se2 = tr.get("se2")
    if se2 is None:
        return {}
    se2 = np.asarray(se2, np.float64)
    gm = compute_geometry_metrics(se2, bounds=bounds)
    fdp = tr.get("full_dp") or {}
    meta = tr.get("meta") or {}
    n_pos = int(se2.shape[0])
    j = fdp.get("J_sFDP", meta.get("J_sFDP"))
    jf = float(j) if j is not None and np.isfinite(float(j)) else float("inf")
    return {
        "max_step_xy": float(gm["max_step_xy"]),
        "mean_step_xy": float(gm["mean_step_xy"]),
        "max_step_theta": float(gm["max_step_theta"]),
        "mean_step_theta": float(gm["mean_step_theta"]),
        "path_length": float(gm["path_length"]),
        "smoothness": float(gm["smoothness"]),
        "min_boundary_margin": float(gm["min_boundary_margin"]),
        "max_two_step_xi_xy": float(gm["max_two_step_xi_xy"]),
        "max_two_step_xi_theta": float(gm["max_two_step_xi_theta"]),
        "pose_feasible_ratio": float(meta.get("pose_feasible_ratio", 1.0)),
        "failed_window_ratio": float(failed_window_ratio(fdp, n_pos)),
        "reach_gap": float(fdp.get("reach_gap", meta.get("reach_gap", 0))),
        "J_sFDP": jf,
        "n_pos": float(n_pos),
    }


def analyze_cache(cache_path: Path) -> dict[str, Any]:
    with open(cache_path, "rb") as f:
        blob = pickle.load(f)
    trs = blob.get("trajectories") or []
    meta = blob.get("meta") or {}
    bounds = meta.get("trajectory_bounds")

    by_case: dict[str, list[dict[str, float]]] = defaultdict(list)
    for tr in trs:
        ct = tr.get("case_type") or (tr.get("meta") or {}).get("case_type") or "unknown"
        m = _traj_metrics(tr, bounds)
        if m:
            by_case[ct].append(m)

    groups: dict[str, Any] = {}
    for ct, rows in sorted(by_case.items()):
        groups[ct] = {
            k: _percentiles([r[k] for r in rows if np.isfinite(r[k])])
            for k in _METRIC_KEYS
        }

    return {
        "cache": str(cache_path),
        "n_trajectories": len(trs),
        "meta": {
            "control_point_bounds": meta.get("control_point_bounds"),
            "trajectory_bounds": meta.get("trajectory_bounds"),
            "total_attempts": meta.get("total_attempts"),
            "rejected_geom": meta.get("rejected_geom"),
            "rejected_selector": meta.get("rejected_selector"),
        },
        "groups": groups,
        "suggested_geometry_filter": _suggest_thresholds(groups),
    }


def _suggest_thresholds(groups: dict[str, Any]) -> dict[str, float | None]:
    """P95 across all trajectories as a starting point for geometry_filter."""
    all_rows: list[dict[str, float]] = []
    for g in groups.values():
        n = int((g.get("max_step_xy") or {}).get("n") or 0)
        if n <= 0:
            continue
    pooled: dict[str, list[float]] = defaultdict(list)
    return {
        "max_adjacent_xy_step": _pick_p95(groups, "max_step_xy", default=0.06),
        "max_adjacent_theta_step": _pick_p95(groups, "max_step_theta", default=0.45),
        "max_path_length": _pick_p95(groups, "path_length", default=1.40, scale=1.1),
        "min_path_length": None,
        "max_smoothness": _pick_p95(groups, "smoothness", default=15.0, scale=1.1),
    }


def _pick_p95(groups: dict, key: str, default: float, scale: float = 1.0) -> float | None:
    vals = []
    for g in groups.values():
        p95 = (g.get(key) or {}).get("p95")
        if p95 is not None:
            vals.append(float(p95))
    if not vals:
        return default
    return round(max(vals) * scale, 4)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, action="append", required=True)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    report: dict[str, Any] = {"caches": []}
    for cp in args.cache:
        report["caches"].append(analyze_cache(cp))

    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(f"saved {args.out}")
    else:
        print(text)


if __name__ == "__main__":
    main()
