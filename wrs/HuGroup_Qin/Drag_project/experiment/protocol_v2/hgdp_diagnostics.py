"""Forward-reach / cut failure anatomy for HG-DP hard-fail trajectories.

Pure structural diagnostics over ``valid`` / ``drag_valid`` masks.  Mirrors
the phase topology of ``viterbi_best_path`` / ``log_z_h``:

  - drag 0 -> 1 with no release
  - for interior layers ``l = 1..L-1``: release then drag ``l -> l+1``

Does not mutate inputs and does not require the robot.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch


CUT_KINDS = (
    "hard_pass",
    "start_unreachable",
    "empty_valid_at_layer",
    "no_drag_from_any_reachable",
    "release_disconnect",
)


@dataclass(frozen=True)
class HgdpFailureAnatomy:
    hard_pass: bool
    l_max_fwd: int
    first_cut_layer: int | None
    reach_gap: int
    cut_kind: str
    n_waypoints: int
    n_modes: int
    n_valid_modes_by_layer: tuple[int, ...]
    n_reachable_modes_by_layer: tuple[int, ...]
    n_drag_valid_by_layer: tuple[int, ...]
    n_drag_fail_despite_valid_endpoints_by_layer: tuple[int, ...]
    m_reach: int
    pose_infeasible_layers: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _as_bool_np(x: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy().astype(bool)
    return np.asarray(x, dtype=bool)


def hgdp_forward_reach(
    valid: torch.Tensor | np.ndarray,
    drag_valid: torch.Tensor | np.ndarray,
) -> HgdpFailureAnatomy:
    """Compute forward reachability and classify the first hard cut."""
    valid_np = _as_bool_np(valid)
    drag_np = _as_bool_np(drag_valid)
    if valid_np.ndim != 2:
        raise ValueError(f"valid must be [L+1, U], got shape {valid_np.shape}")
    L_plus_1, U = valid_np.shape
    if L_plus_1 < 2:
        raise ValueError("need at least 2 waypoints")
    if drag_np.shape != (L_plus_1 - 1, U):
        raise ValueError(
            f"drag_valid must be [L, U]=[{L_plus_1 - 1}, {U}], got {drag_np.shape}"
        )

    n_valid = tuple(int(valid_np[l].sum()) for l in range(L_plus_1))
    n_drag = tuple(int(drag_np[l].sum()) for l in range(L_plus_1 - 1))
    n_drag_fail = tuple(
        int((valid_np[l] & valid_np[l + 1] & ~drag_np[l]).sum())
        for l in range(L_plus_1 - 1)
    )
    pose_infeas = tuple(l for l in range(L_plus_1) if n_valid[l] == 0)

    reachable: list[np.ndarray] = [np.zeros(U, dtype=bool) for _ in range(L_plus_1)]
    reachable[0] = valid_np[0].copy()
    n_reachable = [int(reachable[0].sum())]
    cut_kind = "hard_pass"
    first_cut: int | None = None

    if n_reachable[0] == 0:
        cut_kind = "start_unreachable"
        first_cut = 0
        for l in range(1, L_plus_1):
            n_reachable.append(0)
    else:
        # drag 0 -> 1
        if n_valid[1] == 0:
            cut_kind = "empty_valid_at_layer"
            first_cut = 1
            for l in range(1, L_plus_1):
                n_reachable.append(0)
        else:
            reachable[1] = reachable[0] & valid_np[1] & drag_np[0]
            n_reachable.append(int(reachable[1].sum()))
            if n_reachable[1] == 0:
                cut_kind = "no_drag_from_any_reachable"
                first_cut = 1

        if first_cut is None:
            for l in range(1, L_plus_1 - 1):
                if n_valid[l] == 0:
                    cut_kind = "empty_valid_at_layer"
                    first_cut = l
                    for t in range(l + 1, L_plus_1):
                        n_reachable.append(0)
                    break
                if n_valid[l + 1] == 0:
                    cut_kind = "empty_valid_at_layer"
                    first_cut = l + 1
                    # still record release reachability at l for diagnostics
                    release_reach = np.zeros(U, dtype=bool)
                    if reachable[l].any():
                        # any source that arrived can release to any valid target
                        release_reach = valid_np[l].copy()
                    if not release_reach.any():
                        cut_kind = "release_disconnect"
                        first_cut = l
                    for t in range(l + 1, L_plus_1):
                        n_reachable.append(0)
                    break

                # Release: any reachable source can move to any valid mode at l
                # (stay / ik-switch / regrasp are all allowed for reachability).
                if not reachable[l].any():
                    cut_kind = "release_disconnect"
                    first_cut = l
                    for t in range(l + 1, L_plus_1):
                        n_reachable.append(0)
                    break
                release_reach = valid_np[l].copy()
                if not release_reach.any():
                    cut_kind = "empty_valid_at_layer"
                    first_cut = l
                    for t in range(l + 1, L_plus_1):
                        n_reachable.append(0)
                    break

                nxt = release_reach & valid_np[l + 1] & drag_np[l]
                reachable[l + 1] = nxt
                n_reachable.append(int(nxt.sum()))
                if not nxt.any():
                    # Distinguish: release could not produce a drag-capable mode
                    # vs release empty (already handled) vs drag edges dead.
                    drag_candidates = release_reach & valid_np[l + 1]
                    if not drag_candidates.any():
                        cut_kind = "release_disconnect"
                    else:
                        cut_kind = "no_drag_from_any_reachable"
                    first_cut = l + 1
                    for t in range(l + 2, L_plus_1):
                        n_reachable.append(0)
                    break

    while len(n_reachable) < L_plus_1:
        n_reachable.append(0)

    # l_max_fwd: farthest layer with nonempty reachable set
    l_max_fwd = -1
    for l, n in enumerate(n_reachable):
        if n > 0:
            l_max_fwd = l
    hard_pass = l_max_fwd == (L_plus_1 - 1) and n_reachable[-1] > 0
    if hard_pass:
        cut_kind = "hard_pass"
        first_cut = None
        reach_gap = 0
    else:
        if first_cut is None:
            first_cut = min(L_plus_1 - 1, max(0, l_max_fwd + 1))
        reach_gap = (L_plus_1 - 1) - max(l_max_fwd, -1)

    m_reach = int(sum(n_reachable))
    return HgdpFailureAnatomy(
        hard_pass=bool(hard_pass),
        l_max_fwd=int(l_max_fwd),
        first_cut_layer=None if first_cut is None else int(first_cut),
        reach_gap=int(reach_gap),
        cut_kind=str(cut_kind),
        n_waypoints=int(L_plus_1),
        n_modes=int(U),
        n_valid_modes_by_layer=n_valid,
        n_reachable_modes_by_layer=tuple(int(x) for x in n_reachable),
        n_drag_valid_by_layer=n_drag,
        n_drag_fail_despite_valid_endpoints_by_layer=n_drag_fail,
        m_reach=m_reach,
        pose_infeasible_layers=pose_infeas,
    )


def hgdp_failure_anatomy(
    valid: torch.Tensor | np.ndarray,
    drag_valid: torch.Tensor | np.ndarray,
) -> HgdpFailureAnatomy:
    """Alias used by repair / IC tooling."""
    return hgdp_forward_reach(valid, drag_valid)


@dataclass(frozen=True)
class BrokenRegion:
    """One maximal contiguous broken region on the full trajectory."""

    region_idx: int
    waypoint_lo: int
    waypoint_hi: int  # inclusive
    kinds: tuple[str, ...]
    broken_waypoints: tuple[int, ...]
    broken_segments: tuple[int, ...]
    n_valid_modes_in_region: tuple[int, ...]
    n_drag_support_in_region: tuple[int, ...]
    s_lo: float | None = None
    s_hi: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BrokenRegionReport:
    """Full-trajectory broken-region diagnosis (not first-cut)."""

    hard_pass: bool
    n_waypoints: int
    n_modes: int
    broken_waypoints: tuple[int, ...]
    broken_segments: tuple[int, ...]
    regions: tuple[BrokenRegion, ...]
    n_valid_modes_by_layer: tuple[int, ...]
    n_drag_support_by_layer: tuple[int, ...]
    total_valid_support: int
    total_drag_support: int

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["regions"] = [r.to_dict() for r in self.regions]
        d["region_signature"] = region_signature(self)
        return d


def broken_waypoints_and_segments(
    valid: torch.Tensor | np.ndarray,
    drag_valid: torch.Tensor | np.ndarray,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Return broken waypoints/segments and per-layer support counts.

    Broken waypoint ``l``: ``valid[l, :].sum() == 0``.
    Broken drag segment ``l`` (``l -> l+1``): after retain / IK-switch /
    regrasp at layer ``l``, no mode satisfies
    ``valid[l,u] & valid[l+1,u] & drag_valid[l,u]``.
    """
    valid_np = _as_bool_np(valid)
    drag_np = _as_bool_np(drag_valid)
    if valid_np.ndim != 2:
        raise ValueError(f"valid must be [L+1, U], got shape {valid_np.shape}")
    L_plus_1, U = valid_np.shape
    if L_plus_1 < 2:
        raise ValueError("need at least 2 waypoints")
    if drag_np.shape != (L_plus_1 - 1, U):
        raise ValueError(
            f"drag_valid must be [L, U]=[{L_plus_1 - 1}, {U}], got {drag_np.shape}"
        )

    n_valid = tuple(int(valid_np[l].sum()) for l in range(L_plus_1))
    # Drag support after release-compatible mode choice at layer l.
    n_drag_support = tuple(
        int((valid_np[l] & valid_np[l + 1] & drag_np[l]).sum())
        for l in range(L_plus_1 - 1)
    )
    broken_wp = tuple(l for l in range(L_plus_1) if n_valid[l] == 0)
    broken_seg = tuple(l for l in range(L_plus_1 - 1) if n_drag_support[l] == 0)
    return broken_wp, broken_seg, n_valid, n_drag_support


def hgdp_broken_regions(
    valid: torch.Tensor | np.ndarray,
    drag_valid: torch.Tensor | np.ndarray,
    *,
    s_values: np.ndarray | None = None,
) -> BrokenRegionReport:
    """Enumerate all maximal contiguous broken regions over the trajectory.

    Regions merge empty waypoints with both endpoints of every broken drag
    segment.  This is independent of forward-reach / first-cut diagnostics.
    """
    valid_np = _as_bool_np(valid)
    L_plus_1, U = valid_np.shape
    broken_wp, broken_seg, n_valid, n_drag_support = broken_waypoints_and_segments(
        valid, drag_valid,
    )
    involved = set(broken_wp)
    for l in broken_seg:
        involved.add(int(l))
        involved.add(int(l) + 1)

    s = None if s_values is None else np.asarray(s_values, dtype=np.float64)
    regions: list[BrokenRegion] = []
    if involved:
        ordered = sorted(involved)
        run_start = ordered[0]
        prev = ordered[0]
        for idx in ordered[1:]:
            if idx == prev + 1:
                prev = idx
                continue
            regions.append(
                _make_region(
                    region_idx=len(regions),
                    lo=run_start,
                    hi=prev,
                    broken_wp=broken_wp,
                    broken_seg=broken_seg,
                    n_valid=n_valid,
                    n_drag_support=n_drag_support,
                    s=s,
                )
            )
            run_start = idx
            prev = idx
        regions.append(
            _make_region(
                region_idx=len(regions),
                lo=run_start,
                hi=prev,
                broken_wp=broken_wp,
                broken_seg=broken_seg,
                n_valid=n_valid,
                n_drag_support=n_drag_support,
                s=s,
            )
        )

    hard_pass = (len(broken_wp) == 0 and len(broken_seg) == 0)
    return BrokenRegionReport(
        hard_pass=bool(hard_pass),
        n_waypoints=int(L_plus_1),
        n_modes=int(U),
        broken_waypoints=broken_wp,
        broken_segments=broken_seg,
        regions=tuple(regions),
        n_valid_modes_by_layer=n_valid,
        n_drag_support_by_layer=n_drag_support,
        total_valid_support=int(sum(n_valid)),
        total_drag_support=int(sum(n_drag_support)),
    )


def _make_region(
    *,
    region_idx: int,
    lo: int,
    hi: int,
    broken_wp: tuple[int, ...],
    broken_seg: tuple[int, ...],
    n_valid: tuple[int, ...],
    n_drag_support: tuple[int, ...],
    s: np.ndarray | None,
) -> BrokenRegion:
    wp_in = tuple(l for l in broken_wp if lo <= l <= hi)
    # Segments whose both endpoints lie in [lo, hi].
    seg_in = tuple(l for l in broken_seg if lo <= l and (l + 1) <= hi)
    kinds: list[str] = []
    if wp_in:
        kinds.append("empty_waypoint")
    if seg_in:
        kinds.append("broken_drag_segment")
    if not kinds:
        kinds.append("involved_endpoint")
    s_lo = s_hi = None
    if s is not None and s.shape[0] > hi:
        s_lo = float(s[lo])
        s_hi = float(s[hi])
    return BrokenRegion(
        region_idx=int(region_idx),
        waypoint_lo=int(lo),
        waypoint_hi=int(hi),
        kinds=tuple(kinds),
        broken_waypoints=wp_in,
        broken_segments=seg_in,
        n_valid_modes_in_region=tuple(n_valid[l] for l in range(lo, hi + 1)),
        n_drag_support_in_region=tuple(
            n_drag_support[l] for l in range(lo, hi) if l < len(n_drag_support)
        ),
        s_lo=s_lo,
        s_hi=s_hi,
    )


def region_signature(report: BrokenRegionReport | dict[str, Any]) -> dict[str, Any]:
    """Compact global signature used for union-regions rebase."""
    if isinstance(report, BrokenRegionReport):
        return {
            "n_broken_segments": int(len(report.broken_segments)),
            "n_broken_waypoints": int(len(report.broken_waypoints)),
            "total_valid_support": int(report.total_valid_support),
            "total_drag_support": int(report.total_drag_support),
            "broken_waypoints": list(report.broken_waypoints),
            "broken_segments": list(report.broken_segments),
            "n_regions": int(len(report.regions)),
        }
    return {
        "n_broken_segments": int(len(report.get("broken_segments") or ())),
        "n_broken_waypoints": int(len(report.get("broken_waypoints") or ())),
        "total_valid_support": int(report.get("total_valid_support") or 0),
        "total_drag_support": int(report.get("total_drag_support") or 0),
        "broken_waypoints": list(report.get("broken_waypoints") or ()),
        "broken_segments": list(report.get("broken_segments") or ()),
        "n_regions": int(len(report.get("regions") or ())),
    }


def region_signature_key(sig: dict[str, Any], j_pr: float = 0.0, j_dev: float = 0.0) -> tuple:
    """Lexicographic improvement key (larger is better).

    Prefer fewer broken segments, then fewer empty waypoints, then more
    full-trajectory valid/drag support; break ties with ``-J_pr``, ``-J_dev``.
    """
    return (
        -int(sig.get("n_broken_segments") or 0),
        -int(sig.get("n_broken_waypoints") or 0),
        int(sig.get("total_valid_support") or 0),
        int(sig.get("total_drag_support") or 0),
        -float(j_pr),
        -float(j_dev),
    )


def region_signature_strictly_improves(
    new_sig: dict[str, Any],
    old_sig: dict[str, Any],
    *,
    new_j_pr: float = 0.0,
    old_j_pr: float = 0.0,
    new_j_dev: float = 0.0,
    old_j_dev: float = 0.0,
) -> bool:
    return region_signature_key(new_sig, new_j_pr, new_j_dev) > region_signature_key(
        old_sig, old_j_pr, old_j_dev,
    )
