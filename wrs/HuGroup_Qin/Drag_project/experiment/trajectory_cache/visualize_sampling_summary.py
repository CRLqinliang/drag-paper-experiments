"""Top-down (SE(2) xy) static summary of a sampled trajectory cache.

Quick, Panda3D-free overview to inspect the sampling distribution: paths grouped
by ``case_type``, control points, start/goal markers, and per-waypoint pose
infeasibility (no grasp has IK+collision-free at that pose).

Example::

    cd .../Drag_project
    python experiment/trajectory_cache/visualize_sampling_summary.py \
        --cache /home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project/experiment/trajectory_cache/data/bspline_near_infeasible_smoke_bottle_57.pkl \
        --out /home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project/experiment/trajectory_cache/data/figures/bspline_near_infeasible_smoke_bottle_57_summary.png
"""
from __future__ import annotations

import argparse
import math
import pickle
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

_drag_project = Path(__file__).resolve().parent.parent.parent
if str(_drag_project) not in sys.path:
    sys.path.insert(0, str(_drag_project))

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_trajectories(cache_path: Path) -> list[dict]:
    with open(cache_path, "rb") as f:
        blob = pickle.load(f)
    trs = blob.get("trajectories")
    if not isinstance(trs, list) or not trs:
        raise ValueError(f"no trajectories in {cache_path}")
    return trs


def _se2(tr: dict) -> np.ndarray:
    se2 = tr.get("se2")
    if se2 is not None:
        return np.asarray(se2, np.float64)
    pos = tr.get("pos")
    if pos is not None:
        return np.asarray(pos, np.float64)
    raise ValueError(f"trajectory {tr.get('trajectory_id')} has no se2/pos")


def _se2_xy(tr: dict) -> np.ndarray:
    return _se2(tr)[:, :2]


from experiment.trajectory_cache.grasp_feasibility_viz import (
    pose_infeasible_segment_mask,
    pose_infeasible_waypoint_mask,
)

_TRAJ_COLOR = "tab:blue"
_FAILED_COLOR = "tab:red"
_START_COLOR = "tab:green"
_GOAL_COLOR = "gold"
_CONTROL_COLOR = "black"


def _draw_theta_arrows(ax: plt.Axes, se2: np.ndarray, color: str, *, scale: float = 0.045) -> None:
    if se2.shape[1] < 3:
        return
    step = max(1, se2.shape[0] // 8)
    pts = se2[::step]
    ax.quiver(
        pts[:, 0], pts[:, 1],
        np.cos(pts[:, 2]) * scale, np.sin(pts[:, 2]) * scale,
        angles="xy", scale_units="xy", scale=1.0,
        color=color, width=0.008, alpha=1.0,
        headwidth=4, headlength=5, headaxislength=4,
        zorder=5,
    )


def _draw_pose_theta_arrow(
    ax: plt.Axes,
    pose: np.ndarray,
    color: str,
    *,
    scale: float = 0.07,
    width: float = 0.012,
    zorder: int = 9,
) -> None:
    if pose.shape[0] < 3:
        return
    th = float(pose[2])
    ax.quiver(
        pose[0], pose[1],
        math.cos(th) * scale, math.sin(th) * scale,
        angles="xy", scale_units="xy", scale=1.0,
        color=color, width=width, alpha=1.0,
        headwidth=5, headlength=6, headaxislength=5,
        zorder=zorder,
    )


def _draw_one(
    ax: plt.Axes,
    tr: dict,
    color: str,
    *,
    color_failed: bool = False,
    show_endpoint_theta: bool = False,
) -> None:
    se2 = _se2(tr)
    xy = se2[:, :2]
    if color_failed:
        infeas_wp = pose_infeasible_waypoint_mask(tr, xy.shape[0])
        infeas_seg = pose_infeasible_segment_mask(tr, xy.shape[0])
        for i in range(xy.shape[0] - 1):
            seg_color = _FAILED_COLOR if infeas_seg[i] else _TRAJ_COLOR
            lw = 3.0 if infeas_seg[i] else 1.6
            alpha = 0.95 if infeas_seg[i] else 0.75
            ax.plot(xy[i:i + 2, 0], xy[i:i + 2, 1], "-", color=seg_color, lw=lw, alpha=alpha)
        for k in np.flatnonzero(infeas_wp):
            ax.plot(xy[int(k), 0], xy[int(k), 1], "o", color=_FAILED_COLOR, ms=5, alpha=0.95, zorder=7)
    else:
        ax.plot(xy[:, 0], xy[:, 1], "-", color=_TRAJ_COLOR, lw=1.6, alpha=0.75)
    _draw_theta_arrows(ax, se2, color="tab:purple")
    if show_endpoint_theta:
        _draw_pose_theta_arrow(ax, se2[0], _START_COLOR)
        _draw_pose_theta_arrow(ax, se2[-1], _GOAL_COLOR)
    ax.plot(
        xy[0, 0], xy[0, 1], "o",
        color=_START_COLOR, mec="black", mew=0.8, ms=7, zorder=6,
    )
    ax.plot(
        xy[-1, 0], xy[-1, 1], "o",
        color=_GOAL_COLOR, mec="black", mew=0.8, ms=7, zorder=6,
    )

    cps = tr.get("control_points")
    if cps is not None:
        cps = np.asarray(cps, np.float64)
        ax.plot(cps[:, 0], cps[:, 1], "x", color=_CONTROL_COLOR, ms=5, mew=1.2, alpha=0.75)


def _draw_bounds(ax: plt.Axes, bounds: dict | None, *, color: str, label: str) -> None:
    if not bounds:
        return
    x0, x1 = bounds.get("x_min"), bounds.get("x_max")
    y0, y1 = bounds.get("y_min"), bounds.get("y_max")
    if None in (x0, x1, y0, y1):
        return
    ax.add_patch(plt.Rectangle(
        (x0, y0), x1 - x0, y1 - y0,
        fill=False, edgecolor=color, lw=1.2, ls="--", alpha=0.7, label=label,
    ))


def _draw_fixed_pair(ax: plt.Axes, p0_se2: Any, goal_se2: Any) -> None:
    if p0_se2 is None or goal_se2 is None:
        return
    p0 = np.asarray(p0_se2, np.float64)
    pg = np.asarray(goal_se2, np.float64)
    ax.plot(p0[0], p0[1], "o", color=_START_COLOR, ms=5, mec="black", mew=1.0, zorder=8, label="start")
    ax.plot(pg[0], pg[1], "o", color=_GOAL_COLOR, ms=5, mec="black", mew=1.0, zorder=8, label="goal")


def _draw_fixed_pairs(ax: plt.Axes, fixed_pairs: Any, *, pair_indices: set[int] | None = None) -> None:
    if not fixed_pairs:
        return
    for i, pair in enumerate(fixed_pairs):
        if pair_indices is not None and i not in pair_indices:
            continue
        p0 = pair.get("p0_se2") if isinstance(pair, dict) else None
        goal = pair.get("goal_se2") if isinstance(pair, dict) else None
        if p0 is None or goal is None:
            continue
        p0_np = np.asarray(p0, np.float64)
        goal_np = np.asarray(goal, np.float64)
        ax.plot(
            p0_np[0], p0_np[1], "o", color=_START_COLOR, ms=5,
            mec="black", mew=1.0, zorder=8,
            label="start" if i == 0 else None,
        )
        ax.plot(
            goal_np[0], goal_np[1], "o", color=_GOAL_COLOR, ms=5,
            mec="black", mew=1.0, zorder=8,
            label="goal" if i == 0 else None,
        )


def _pair_indices_for_trajs(trs: list[dict]) -> set[int]:
    out: set[int] = set()
    for tr in trs:
        idx = (tr.get("meta") or {}).get("fixed_pair_index")
        if idx is not None:
            out.add(int(idx))
    return out


def render_summary(trs: list[dict], out_path: Path, *, title: str = "", meta: dict | None = None) -> Path:
    meta = meta or {}
    control_bounds = meta.get("control_point_bounds")
    traj_bounds = meta.get("trajectory_bounds")
    p0_se2 = meta.get("fixed_pair_p0_se2")
    goal_se2 = meta.get("fixed_pair_goal_se2")
    fixed_pairs = meta.get("fixed_pairs")

    groups: dict[str, list[dict]] = defaultdict(list)
    for tr in trs:
        ct = tr.get("case_type") or (tr.get("meta") or {}).get("case_type") or "unknown"
        groups[ct].append(tr)

    keys = sorted(groups.keys())
    infeasible_trs = groups.get("infeasible_trajectory", [])
    detail_panels = [("infeasible detail", tr) for tr in infeasible_trs]
    n = len(keys) + 1 + len(detail_panels)  # combined + groups + infeasible details
    ncol = min(3, n)
    nrow = (n + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.0 * ncol, 4.5 * nrow), squeeze=False)

    def _finish_axis(ax: plt.Axes, title_: str, panel_trs: list[dict] | None = None) -> None:
        _draw_bounds(ax, traj_bounds, color="tab:orange", label="trajectory bounds")
        _draw_bounds(ax, control_bounds, color="tab:gray", label="control-point bounds")
        if fixed_pairs:
            pair_indices = None if panel_trs is None else _pair_indices_for_trajs(panel_trs)
            _draw_fixed_pairs(ax, fixed_pairs, pair_indices=pair_indices)
        else:
            _draw_fixed_pair(ax, p0_se2, goal_se2)
        ax.set_title(title_)
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(True, ls=":", alpha=0.4)

    # combined panel
    ax0 = axes[0][0]
    for ct in keys:
        for tr in groups[ct]:
            _draw_one(ax0, tr, _TRAJ_COLOR)
    _finish_axis(ax0, f"all ({len(trs)})")
    ax0.legend(loc="upper right", fontsize=7)

    for i, ct in enumerate(keys, start=1):
        ax = axes[i // ncol][i % ncol]
        color_failed = ct == "infeasible_trajectory"
        for tr in groups[ct]:
            _draw_one(ax, tr, _TRAJ_COLOR, color_failed=color_failed)
        _finish_axis(ax, f"{ct} ({len(groups[ct])})")

    offset = len(keys) + 1
    for j, (_, tr) in enumerate(detail_panels, start=offset):
        ax = axes[j // ncol][j % ncol]
        _draw_one(ax, tr, _TRAJ_COLOR, color_failed=True, show_endpoint_theta=True)
        tid = str(tr.get("trajectory_id", j))
        short_tid = tid[-18:] if len(tid) > 18 else tid
        _finish_axis(ax, f"infeasible {short_tid}", panel_trs=[tr])

    for j in range(n, nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")

    if title:
        fig.suptitle(title)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    with open(args.cache, "rb") as f:
        blob = pickle.load(f)
    trs = blob.get("trajectories")
    if not isinstance(trs, list) or not trs:
        raise ValueError(f"no trajectories in {args.cache}")
    out = args.out or (args.cache.parent / "figures" / f"{args.cache.stem}_summary.png")
    path = render_summary(trs, out, title=args.cache.name, meta=blob.get("meta"))
    print(f"saved {path}")


if __name__ == "__main__":
    main()
