"""Map HG-DP cuts / broken regions to local B-spline control-point free masks."""
from __future__ import annotations

from typing import Any

import numpy as np

from experiment.protocol_v2.bspline import bspline_basis_matrix_at
from experiment.protocol_v2.hgdp_diagnostics import (
    BrokenRegionReport,
    HgdpFailureAnatomy,
    hgdp_broken_regions,
)


class FixedEndpointUnrepairable(ValueError):
    """Broken region only involves immovable B-spline endpoints."""

    def __init__(self, message: str, *, report: BrokenRegionReport | None = None):
        super().__init__(message)
        self.report = report


def control_support_for_waypoints(
    s_values: np.ndarray,
    waypoint_indices: list[int] | tuple[int, ...],
    *,
    n_ctrl: int,
    degree: int = 3,
    basis_eps: float = 1e-6,
) -> np.ndarray:
    """Return boolean mask over control points that influence given waypoints."""
    s = np.asarray(s_values, dtype=np.float64)
    B = bspline_basis_matrix_at(s, int(n_ctrl), int(degree))
    mask = np.zeros(int(n_ctrl), dtype=bool)
    for idx in waypoint_indices:
        i = int(idx)
        if i < 0 or i >= B.shape[0]:
            continue
        mask |= B[i] > float(basis_eps)
    # Endpoints are never free in repair.
    mask[0] = False
    mask[-1] = False
    return mask


def free_mask_for_cut(
    anatomy: HgdpFailureAnatomy,
    s_values: np.ndarray,
    *,
    n_ctrl: int,
    degree: int = 3,
    window: int = 1,
) -> np.ndarray:
    """Build a local free mask around the first cut (legacy first-cut protocol).

    - empty_valid_at_layer: free controls covering the cut waypoint (+/- window)
    - no_drag / release_disconnect: cover cut and its predecessor
    - start_unreachable: free the first movable interior controls
    - hard_pass: empty free set (caller should skip guided restart)
    """
    L = int(anatomy.n_waypoints)
    cut = anatomy.first_cut_layer
    kind = anatomy.cut_kind
    if kind == "hard_pass" or cut is None:
        return np.zeros(int(n_ctrl), dtype=bool)

    if kind == "start_unreachable":
        mask = np.zeros(int(n_ctrl), dtype=bool)
        # First half of interior controls (still keep endpoints fixed).
        interior = np.arange(1, max(1, int(n_ctrl) - 1))
        take = max(1, len(interior) // 2)
        mask[interior[:take]] = True
        return mask

    indices: list[int] = []
    if kind in ("no_drag_from_any_reachable", "release_disconnect"):
        indices.append(max(0, int(cut) - 1))
        indices.append(int(cut))
    else:
        indices.append(int(cut))
    for d in range(1, int(window) + 1):
        indices.append(max(0, int(cut) - d))
        indices.append(min(L - 1, int(cut) + d))
    return control_support_for_waypoints(
        s_values, indices, n_ctrl=n_ctrl, degree=degree,
    )


def waypoint_indices_for_broken_regions(
    report: BrokenRegionReport,
    *,
    window: int = 1,
    n_waypoints: int | None = None,
) -> list[int]:
    """Expand each broken region by ``window`` and return unique waypoint indices."""
    L = int(report.n_waypoints if n_waypoints is None else n_waypoints)
    indices: set[int] = set()
    for region in report.regions:
        lo = max(0, int(region.waypoint_lo) - int(window))
        hi = min(L - 1, int(region.waypoint_hi) + int(window))
        for i in range(lo, hi + 1):
            indices.add(i)
    return sorted(indices)


def free_mask_for_broken_regions(
    valid: np.ndarray | Any = None,
    drag_valid: np.ndarray | Any = None,
    s_values: np.ndarray | None = None,
    *,
    n_ctrl: int,
    degree: int = 3,
    window: int = 1,
    report: BrokenRegionReport | None = None,
    raise_on_fixed_endpoint: bool = True,
) -> tuple[np.ndarray, BrokenRegionReport, dict[str, Any]]:
    """Union B-spline free mask over all broken regions.

    Returns ``(free_mask, report, meta)``.  Endpoints are always fixed.  If the
    only involved waypoints are immovable endpoints (so the free mask is empty
    while regions remain), raises ``FixedEndpointUnrepairable`` when
    ``raise_on_fixed_endpoint`` is True; otherwise returns an empty mask with
    ``meta['failure_type'] = 'fixed_endpoint_unrepairable'``.
    """
    if report is None:
        if valid is None or drag_valid is None:
            raise ValueError("valid/drag_valid or report is required")
        report = hgdp_broken_regions(valid, drag_valid, s_values=s_values)
    if s_values is None:
        raise ValueError("s_values is required to map regions onto controls")

    meta: dict[str, Any] = {
        "n_regions": int(len(report.regions)),
        "waypoint_indices": [],
        "failure_type": None,
    }
    if report.hard_pass or not report.regions:
        mask = np.zeros(int(n_ctrl), dtype=bool)
        meta["failure_type"] = None if report.hard_pass else "no_broken_regions"
        return mask, report, meta

    indices = waypoint_indices_for_broken_regions(
        report, window=int(window), n_waypoints=int(report.n_waypoints),
    )
    meta["waypoint_indices"] = list(indices)
    mask = control_support_for_waypoints(
        s_values, indices, n_ctrl=n_ctrl, degree=degree,
    )
    if not bool(mask.any()):
        # Broken content only touches fixed endpoints (or basis support collapsed).
        meta["failure_type"] = "fixed_endpoint_unrepairable"
        if raise_on_fixed_endpoint:
            raise FixedEndpointUnrepairable(
                "broken regions only involve fixed B-spline endpoints; "
                "refusing silent fallback to all-interior controls",
                report=report,
            )
        return mask, report, meta
    return mask, report, meta
