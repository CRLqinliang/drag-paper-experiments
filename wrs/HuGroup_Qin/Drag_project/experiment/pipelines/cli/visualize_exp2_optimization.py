"""Visualize the four Exp.2 proposal-optimization processes as a 4x6 grid.

FP/FC share one initially feasible trajectory; IP/IC share one initially
infeasible trajectory.  Every panel overlays all S Langevin chains at one
optimization state and highlights the chain with the lowest current J_pr.

Run from the Drag_project root:

    python -m experiment.pipelines.cli.visualize_exp2_optimization \
        --base_config experiment/pipelines/pipeline_configs/core_exp.example.json \
        --device cuda
"""
from __future__ import annotations

import argparse
import json
import random
import pickle
from dataclasses import asdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from experiment.lib.core.config import load_experiment_config
from experiment.pipelines.experiments.bo_common import BORunner
from experiment.pipelines.experiments.repair_common import trajectory_row_to_trajectory
from experiment.protocol_v2.bo_weights import load_all_case_presets
from experiment.protocol_v2.bspline import fit_initial_spline, resample_once
from experiment.protocol_v2.ebm_bridge import make_local_cost_fn
from experiment.protocol_v2.exp2_v2 import _CASES, ids_for_split, select_test_ids
from experiment.protocol_v2.mode_index import ModeIndex, action_matrix
from experiment.protocol_v2.proposal import ComponentScales
from experiment.protocol_v2.proposal_trace import trace_langevin_search
from experiment.trajectory_cache.grasp_feasibility_viz import (
    pose_infeasible_waypoint_mask,
)


_DEFAULT_CACHE = (
    "experiment/trajectory_cache/data/"
    "bspline_near_infeasible_full_bottle_57.pkl"
)
_CASE_STYLE = {
    "feasible_preserve": ("FP", "Feasible · Preserve", "#2A9D8F", "#006D77"),
    "feasible_connectivity": (
        "FC",
        "Feasible · Connectivity",
        "#E76F51",
        "#B23A2B",
    ),
    "infeasible_preserve": ("IP", "Infeasible · Preserve", "#2A9D8F", "#006D77"),
    "infeasible_connectivity": (
        "IC",
        "Infeasible · Connectivity",
        "#E76F51",
        "#B23A2B",
    ),
}
_INITIAL_COLOR = "#59636E"
_INFEASIBLE_COLOR = "#D62728"
_START_COLOR = "#3A7D44"
_GOAL_COLOR = "#E9B949"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot FP/FC/IP/IC Langevin optimization in a 4x6 grid"
    )
    parser.add_argument("--base_config", required=True)
    parser.add_argument("--cache", default=_DEFAULT_CACHE)
    parser.add_argument("--family_aware_checkpoint", default=None)
    parser.add_argument("--bo_dir", default="experiment/results/paper/bo_v4_dbs")
    parser.add_argument(
        "--out_dir",
        default="experiment/results/paper/figures/exp2_optimization",
    )
    parser.add_argument("--feasible_tid", default=None)
    parser.add_argument("--infeasible_tid", default=None)
    parser.add_argument(
        "--cases",
        default="all",
        help=(
            "Comma-separated cases to plot, or 'all' / 'fpfc'. "
            "FP/FC-only produces a 2x6 figure."
        ),
    )
    parser.add_argument(
        "--figure_stem",
        default=None,
        help="Output basename without extension (default depends on --cases).",
    )
    parser.add_argument("--S", type=int, default=10)
    parser.add_argument("--opt_steps", type=int, default=10)
    parser.add_argument("--snapshot_stride", type=int, default=2)
    parser.add_argument("--n_cal", type=int, default=20)
    parser.add_argument("--split_seed", type=int, default=0)
    parser.add_argument("--proposal_seed_offset", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--snapshot_mode",
        choices=("updates", "table_exact"),
        default="updates",
        help=(
            "updates: states 0,2,...,10 after each update; table_exact: "
            "0,2,...,8,9, matching the current production return geometry"
        ),
    )
    parser.add_argument(
        "--force_trace",
        action="store_true",
        help="Ignore a compatible trace cache and recompute EBM gradients",
    )
    parser.add_argument(
        "--freeze_resample_after_init",
        action="store_true",
        help=(
            "Diagnostic: resample each proposal at step 0 only, then retain "
            "that chain's fixed spline-parameter grid for all later updates."
        ),
    )
    parser.add_argument("--dpi", type=int, default=300)
    return parser


def _snapshot_steps(args: argparse.Namespace) -> list[int]:
    if args.opt_steps <= 0:
        raise ValueError("--opt_steps must be positive")
    if args.snapshot_stride <= 0:
        raise ValueError("--snapshot_stride must be positive")
    if args.snapshot_mode == "table_exact":
        regular = list(range(0, args.opt_steps, args.snapshot_stride))
        return sorted(set(regular + [args.opt_steps - 1]))
    regular = list(range(0, args.opt_steps + 1, args.snapshot_stride))
    return sorted(set(regular + [args.opt_steps]))


def _parse_cases(raw: str) -> tuple[str, ...]:
    text = str(raw).strip().lower()
    if text in ("", "all", "4"):
        return tuple(_CASES)
    if text in ("fpfc", "feasible", "2"):
        return ("feasible_preserve", "feasible_connectivity")
    alias = {
        "fp": "feasible_preserve",
        "fc": "feasible_connectivity",
        "ip": "infeasible_preserve",
        "ic": "infeasible_connectivity",
    }
    cases: list[str] = []
    for token in text.replace(" ", "").split(","):
        case = alias.get(token, token)
        if case not in _CASES:
            raise ValueError(f"Unknown case {token!r}; expected one of {list(_CASES) + list(alias)}")
        if case not in cases:
            cases.append(case)
    if not cases:
        raise ValueError("--cases resolved to an empty list")
    return tuple(cases)


def _default_figure_stem(cases: tuple[str, ...]) -> str:
    if cases == tuple(_CASES):
        return "exp2_optimization_4x6"
    if cases == ("feasible_preserve", "feasible_connectivity"):
        return "exp2_optimization_fpfc_2x6"
    if cases == ("infeasible_preserve", "infeasible_connectivity"):
        return "exp2_optimization_ipic_2x6"
    return "exp2_optimization_" + "_".join(_CASE_STYLE[c][0].lower() for c in cases)


def _load_calibration(
    checkpoint_path: str,
    device: torch.device,
) -> tuple[float, float]:
    from family_aware_ebm.utils.checkpoint import get_calibration, load_checkpoint

    checkpoint = load_checkpoint(checkpoint_path, device)
    calibration = get_calibration(checkpoint, required=True)
    return float(calibration["h_e"]), float(calibration["t_e"])


def _choose_shared_tids(
    runner: BORunner,
    args: argparse.Namespace,
    presets: dict[str, dict[str, Any]],
) -> tuple[str, str]:
    feasible = args.feasible_tid
    infeasible = args.infeasible_tid
    if feasible is None:
        excluded = {
            tid
            for case in ("feasible_preserve", "feasible_connectivity")
            for tid in presets[case].get("calibration_task_ids", [])
        }
        if excluded:
            tids = ids_for_split(runner.trs_by_id, True)
            random.Random(args.split_seed).shuffle(tids)
            tids = [tid for tid in tids if tid not in excluded]
        else:
            _, tids = select_test_ids(
                runner.trs_by_id, "feasible_preserve",
                n_cal=args.n_cal, n_test=len(runner.trs_by_id), seed=args.split_seed,
            )
        if not tids:
            raise RuntimeError("No held-out feasible trajectory is available")
        feasible = tids[0]
    if infeasible is None:
        excluded = {
            tid
            for case in ("infeasible_preserve", "infeasible_connectivity")
            for tid in presets[case].get("calibration_task_ids", [])
        }
        if excluded:
            tids = ids_for_split(runner.trs_by_id, False)
            random.Random(args.split_seed).shuffle(tids)
            tids = [tid for tid in tids if tid not in excluded]
        else:
            _, tids = select_test_ids(
                runner.trs_by_id, "infeasible_preserve",
                n_cal=args.n_cal, n_test=len(runner.trs_by_id), seed=args.split_seed,
            )
        if not tids:
            raise RuntimeError("No held-out infeasible trajectory is available")
        infeasible = tids[0]
    for tid in (feasible, infeasible):
        if tid not in runner.trs_by_id:
            raise KeyError(f"Trajectory not found in cache: {tid}")
    return str(feasible), str(infeasible)


def _signature(
    args: argparse.Namespace,
    *,
    feasible_tid: str,
    infeasible_tid: str,
    snapshot_steps: list[int],
    checkpoint_path: str,
    presets: dict[str, dict[str, Any]],
    cases: tuple[str, ...],
) -> dict[str, Any]:
    return {
        "format_version": 1,
        "base_config": str(Path(args.base_config).expanduser().resolve()),
        "cache": str(Path(args.cache).expanduser().resolve()),
        "checkpoint": str(Path(checkpoint_path).expanduser().resolve()),
        "bo_dir": str(Path(args.bo_dir).expanduser().resolve()),
        "feasible_tid": feasible_tid,
        "infeasible_tid": infeasible_tid,
        "cases": list(cases),
        "S": int(args.S),
        "opt_steps": int(args.opt_steps),
        "snapshot_steps": snapshot_steps,
        "snapshot_mode": args.snapshot_mode,
        "proposal_seed_offset": int(args.proposal_seed_offset),
        "freeze_resample_after_init": bool(args.freeze_resample_after_init),
        "case_parameters": {
            case: {
                "weights": asdict(presets[case]["weights"]),
                "noise_std": float(presets[case]["noise_std"]),
                "lr": float(presets[case]["lr"]),
                "component_scales": presets[case].get("component_scales"),
                "r_theta": float(presets[case]["r_theta"]),
                "grad_clip_norm": presets[case]["grad_clip_norm"],
                "noise_anneal_final_frac": float(
                    presets[case]["noise_anneal_final_frac"]
                ),
                "opt_scale_xy": float(presets[case]["opt_scale_xy"]),
                "opt_scale_theta": float(presets[case]["opt_scale_theta"]),
                "init_perturb_std": float(presets[case]["init_perturb_std"]),
                "init_corr_length": float(presets[case]["init_corr_length"]),
                "best_value": presets[case].get("best_value"),
                "diagnostic_note": presets[case].get("diagnostic_note"),
            }
            for case in cases
        },
    }


def _trace_case(
    runner: BORunner,
    *,
    case: str,
    tid: str,
    preset: dict[str, Any],
    h_e: float,
    t_e: float,
    args: argparse.Namespace,
    snapshot_steps: list[int],
) -> dict[str, Any]:
    trajectory_row = runner.trs_by_id[tid]
    trajectory = trajectory_row_to_trajectory(trajectory_row)
    grasp_ids = sorted(int(key) for key in trajectory_row["grasps"])
    if not grasp_ids:
        raise RuntimeError(f"{tid} has no grasp modes")

    control_points_np = fit_initial_spline(
        np.asarray(trajectory.se2, dtype=np.float64),
        n_ctrl=8,
        degree=3,
    )
    control_points0 = torch.as_tensor(control_points_np, dtype=torch.float64)
    initial = resample_once(
        control_points_np,
        target_step_xy=0.01,
        target_step_theta=0.05,
        min_waypoints=20,
        max_waypoints=300,
        degree=3,
    )
    interior_mask = np.zeros(control_points0.shape[0], dtype=bool)
    interior_mask[1:-1] = True

    pos0 = torch.as_tensor(trajectory.pos[0], dtype=torch.float32)
    rot0 = torch.as_tensor(trajectory.rotmat[0], dtype=torch.float32)
    local_cost_fn = make_local_cost_fn(
        runner.fa_rt,
        runner.gf_cpu,
        grasp_ids,
        pos0,
        rot0,
        h_e,
        t_e,
    )
    modes = ModeIndex(num_grasps=len(grasp_ids), num_families=8)
    actions = action_matrix(
        modes,
        mu_rg=1.0,
        mu_sw=1.0,
        dtype=torch.float64,
    )
    resample_kwargs = {
        "target_step_xy": 0.01,
        "target_step_theta": 0.05,
        "min_waypoints": 20,
        "max_waypoints": 300,
    }

    chains: list[list[dict[str, Any]]] = []
    for proposal_idx in range(args.S):
        seed = args.proposal_seed_offset + proposal_idx
        snapshots = trace_langevin_search(
            control_points0,
            interior_mask,
            local_cost_fn,
            actions,
            preset["weights"],
            num_steps=args.opt_steps,
            lr=float(preset["lr"]),
            noise_std=float(preset["noise_std"]),
            resample_kwargs=resample_kwargs,
            snapshot_steps=snapshot_steps,
            degree=3,
            seed=seed,
            scales=(
                ComponentScales(**preset["component_scales"])
                if preset.get("component_scales") is not None
                else None
            ),
            r_theta=float(preset["r_theta"]),
            opt_scale_xy=float(preset["opt_scale_xy"]),
            opt_scale_theta=float(preset["opt_scale_theta"]),
            init_perturb_std=float(preset["init_perturb_std"]),
            init_corr_length=float(preset["init_corr_length"]),
            freeze_resample_after_init=bool(args.freeze_resample_after_init),
            grad_clip_norm=preset["grad_clip_norm"],
            noise_anneal_final_frac=float(preset["noise_anneal_final_frac"]),
        )
        chains.append(
            [
                {
                    "step": snapshot.step,
                    "se2": snapshot.se2,
                    "s_values": snapshot.s_values,
                    "terms": snapshot.serializable_terms(),
                }
                for snapshot in snapshots
            ]
        )
        print(
            f"[exp2-opt-viz] {case} {proposal_idx + 1:02d}/{args.S} "
            f"seed={seed} final J_pr={snapshots[-1].terms.j_pr:.4f}",
            flush=True,
        )

    return {
        "case": case,
        "tid": tid,
        "initial_se2": np.asarray(initial.se2, dtype=np.float64),
        "grasp_ids": grasp_ids,
        "chains": chains,
    }


def _generate_payload(
    runner: BORunner,
    presets: dict[str, dict[str, Any]],
    *,
    signature: dict[str, Any],
    h_e: float,
    t_e: float,
    args: argparse.Namespace,
    snapshot_steps: list[int],
    cases: tuple[str, ...],
) -> dict[str, Any]:
    feasible_tid = signature["feasible_tid"]
    infeasible_tid = signature["infeasible_tid"]
    case_data = {}
    for case in cases:
        tid = feasible_tid if case.startswith("feasible") else infeasible_tid
        case_data[case] = _trace_case(
            runner,
            case=case,
            tid=tid,
            preset=presets[case],
            h_e=h_e,
            t_e=t_e,
            args=args,
            snapshot_steps=snapshot_steps,
        )
    return {"metadata": signature, "cases": case_data}


def _attach_initial_infeasible_waypoints(
    payload: dict[str, Any],
    runner: BORunner,
) -> None:
    """Map cached pose-infeasible waypoints onto the plotted fitted tau0."""
    for case_data in payload["cases"].values():
        trajectory_row = runner.trs_by_id[case_data["tid"]]
        raw_se2 = np.asarray(trajectory_row.get("se2"), dtype=np.float64)
        has_steps_ok = any(
            isinstance(grasp_data, dict)
            and grasp_data.get("steps_ok") is not None
            for grasp_data in (trajectory_row.get("grasps") or {}).values()
        )
        if raw_se2.ndim != 2 or raw_se2.shape[0] == 0 or not has_steps_ok:
            case_data["initial_pose_infeasible_xy"] = np.empty((0, 2))
            continue

        mask = pose_infeasible_waypoint_mask(trajectory_row, raw_se2.shape[0])
        bad_xy = raw_se2[mask, :2]
        if bad_xy.shape[0] == 0:
            case_data["initial_pose_infeasible_xy"] = np.empty((0, 2))
            continue

        # The plot uses the fitted/resampled tau0, whose waypoint count can
        # differ from the cached raw path.  Snap each raw failed pose to the
        # nearest plotted tau0 waypoint so red markers remain on the curve.
        initial_xy = np.asarray(case_data["initial_se2"], dtype=np.float64)[:, :2]
        squared_distance = ((bad_xy[:, None, :] - initial_xy[None, :, :]) ** 2).sum(
            axis=2
        )
        nearest_indices = np.unique(np.argmin(squared_distance, axis=1))
        case_data["initial_pose_infeasible_xy"] = initial_xy[nearest_indices]


def _snapshot_for_step(chain: list[dict[str, Any]], step: int) -> dict[str, Any]:
    for snapshot in chain:
        if int(snapshot["step"]) == step:
            return snapshot
    raise KeyError(f"Missing step {step} in proposal chain")


def _pair_limits(
    payload: dict[str, Any],
    cases: tuple[str, ...],
) -> tuple[float, float, float, float]:
    points: list[np.ndarray] = []
    for case in cases:
        data = payload["cases"][case]
        points.append(np.asarray(data["initial_se2"])[:, :2])
        for chain in data["chains"]:
            points.extend(np.asarray(snapshot["se2"])[:, :2] for snapshot in chain)
    xy = np.concatenate(points, axis=0)
    x_min, y_min = np.nanmin(xy, axis=0)
    x_max, y_max = np.nanmax(xy, axis=0)
    span = max(float(x_max - x_min), float(y_max - y_min), 1e-3)
    padding = 0.07 * span
    return (
        float(x_min - padding),
        float(x_max + padding),
        float(y_min - padding),
        float(y_max + padding),
    )


def _draw_heading_arrows(
    ax: plt.Axes,
    se2: np.ndarray,
    *,
    color: str,
    scale: float,
    n_arrows: int = 7,
    alpha: float = 0.92,
    width: float = 0.0075,
    zorder: int = 7,
) -> None:
    """Sample ``n_arrows`` waypoints and draw ``theta_z`` heading quivers."""
    if se2.shape[0] == 0 or se2.shape[1] < 3:
        return
    n_arrows = max(2, min(int(n_arrows), int(se2.shape[0])))
    indices = np.unique(np.linspace(0, se2.shape[0] - 1, n_arrows).astype(int))
    points = se2[indices]
    ax.quiver(
        points[:, 0],
        points[:, 1],
        np.cos(points[:, 2]) * scale,
        np.sin(points[:, 2]) * scale,
        angles="xy",
        scale_units="xy",
        scale=1.0,
        width=width,
        headwidth=3.6,
        headlength=4.6,
        headaxislength=4.0,
        color=color,
        alpha=alpha,
        zorder=zorder,
    )


def _draw_panel(
    ax: plt.Axes,
    case_data: dict[str, Any],
    *,
    step: int,
    ensemble_color: str,
    best_color: str,
    limits: tuple[float, float, float, float],
    show_y_label: bool,
    show_x_label: bool,
) -> None:
    initial = np.asarray(case_data["initial_se2"])
    snapshots = [
        _snapshot_for_step(chain, step) for chain in case_data["chains"]
    ]
    scores = np.asarray(
        [float(snapshot["terms"]["j_pr"]) for snapshot in snapshots],
        dtype=np.float64,
    )
    j_esdp = np.asarray(
        [float(snapshot["terms"]["j_sdp"]) for snapshot in snapshots],
        dtype=np.float64,
    )
    j_pos = np.asarray(
        [float(snapshot["terms"]["j_pos"]) for snapshot in snapshots],
        dtype=np.float64,
    )
    j_esdp_pos = j_esdp + j_pos
    j_dev = np.asarray(
        [float(snapshot["terms"]["j_dev"]) for snapshot in snapshots],
        dtype=np.float64,
    )
    best_idx = int(np.nanargmin(scores))

    ax.set_facecolor("#FBFBF8")
    ax.plot(
        initial[:, 0],
        initial[:, 1],
        color=_INITIAL_COLOR,
        lw=1.25,
        ls=(0, (3, 2)),
        alpha=0.82,
        zorder=2,
    )
    infeasible_xy = np.asarray(
        case_data.get("initial_pose_infeasible_xy", np.empty((0, 2))),
        dtype=np.float64,
    )
    if infeasible_xy.shape[0] > 0:
        ax.scatter(
            infeasible_xy[:, 0],
            infeasible_xy[:, 1],
            s=8,
            marker="o",
            facecolor=_INFEASIBLE_COLOR,
            edgecolor="none",
            alpha=0.82,
            zorder=5,
        )
    for idx, snapshot in enumerate(snapshots):
        if idx == best_idx:
            continue
        se2 = np.asarray(snapshot["se2"])
        ax.plot(
            se2[:, 0],
            se2[:, 1],
            color=ensemble_color,
            lw=0.75,
            alpha=0.23,
            zorder=3,
        )

    best = np.asarray(snapshots[best_idx]["se2"])
    ax.plot(
        best[:, 0],
        best[:, 1],
        color=best_color,
        lw=2.05,
        alpha=0.98,
        zorder=6,
    )
    span = max(limits[1] - limits[0], limits[3] - limits[2])
    arrow_scale = 0.045 * span
    # Initial tau0 headings (muted) + best-proposal headings (strong).
    _draw_heading_arrows(
        ax,
        initial,
        color=_INITIAL_COLOR,
        scale=arrow_scale,
        n_arrows=7,
        alpha=0.55,
        width=0.0055,
        zorder=4,
    )
    _draw_heading_arrows(
        ax,
        best,
        color=best_color,
        scale=arrow_scale,
        n_arrows=7,
        alpha=0.95,
        width=0.008,
        zorder=8,
    )
    ax.scatter(
        initial[0, 0],
        initial[0, 1],
        s=25,
        marker="o",
        facecolor=_START_COLOR,
        edgecolor="white",
        linewidth=0.7,
        zorder=9,
    )
    ax.scatter(
        initial[-1, 0],
        initial[-1, 1],
        s=36,
        marker="*",
        facecolor=_GOAL_COLOR,
        edgecolor="#6F5A00",
        linewidth=0.55,
        zorder=9,
    )
    ax.text(
        0.035,
        0.965,
        rf"$\overline{{J}}_{{\mathrm{{esdp}}}}={np.nanmean(j_esdp):.2f}$"
        + "\n"
        + rf"$\overline{{J}}_{{\mathrm{{esdp}}+\mathrm{{pos}}}}={np.nanmean(j_esdp_pos):.2f}$"
        + "\n"
        + rf"$\overline{{J}}_{{\mathrm{{dev}}}}={np.nanmean(j_dev):.3f}$"
        + "\n"
        + rf"$J_{{\mathrm{{pr}}}}^{{\mathrm{{min}}}}={np.nanmin(scores):.2f}$",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=5.7,
        color="#30343B",
        bbox={
            "boxstyle": "round,pad=0.24",
            "facecolor": "white",
            "edgecolor": "none",
            "alpha": 0.78,
        },
        zorder=10,
    )
    ax.set_xlim(limits[0], limits[1])
    ax.set_ylim(limits[2], limits[3])
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, color="#D8DADF", lw=0.45, ls=":", alpha=0.7)
    ax.tick_params(axis="both", labelsize=6.5, length=2.5, colors="#59606A")
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.yaxis.set_major_locator(MaxNLocator(4))
    if show_y_label:
        ax.set_ylabel("y [m]", fontsize=7.5)
    else:
        ax.set_yticklabels([])
    if show_x_label:
        ax.set_xlabel("x [m]", fontsize=7.5)
    else:
        ax.set_xticklabels([])
    for spine in ax.spines.values():
        spine.set_color("#CFD2D7")
        spine.set_linewidth(0.7)


def _plot_payload(
    payload: dict[str, Any],
    *,
    out_dir: Path,
    dpi: int,
    figure_stem: str,
) -> tuple[Path, Path]:
    metadata = payload["metadata"]
    steps = [int(step) for step in metadata["snapshot_steps"]]
    if len(steps) != 6:
        raise ValueError(
            f"The requested Nx6 layout needs exactly 6 snapshots, got {steps}"
        )
    cases = tuple(metadata.get("cases") or list(payload["cases"].keys()))
    n_rows = len(cases)
    if n_rows == 0:
        raise ValueError("No cases to plot")

    # Share axis limits within the same feasibility split when both rows exist.
    limit_by_case: dict[str, tuple[float, float, float, float]] = {}
    feasible_pair = tuple(c for c in cases if c.startswith("feasible"))
    infeasible_pair = tuple(c for c in cases if c.startswith("infeasible"))
    if len(feasible_pair) >= 1:
        lim = _pair_limits(payload, feasible_pair)
        for case in feasible_pair:
            limit_by_case[case] = lim
    if len(infeasible_pair) >= 1:
        lim = _pair_limits(payload, infeasible_pair)
        for case in infeasible_pair:
            limit_by_case[case] = lim

    fig_h = 5.5 if n_rows == 2 else 10.8
    fig, axes = plt.subplots(
        n_rows,
        6,
        figsize=(18.2, fig_h),
        squeeze=False,
        constrained_layout=False,
    )
    fig.patch.set_facecolor("white")
    for row, case in enumerate(cases):
        short_name, row_name, ensemble_color, best_color = _CASE_STYLE[case]
        limits = limit_by_case[case]
        for col, step in enumerate(steps):
            _draw_panel(
                axes[row, col],
                payload["cases"][case],
                step=step,
                ensemble_color=ensemble_color,
                best_color=best_color,
                limits=limits,
                show_y_label=(col == 0),
                show_x_label=(row == n_rows - 1),
            )
            if row == 0:
                title = f"Step {step} · {step} updates"
                if step == 0:
                    title = "Step 0 · initialization"
                if (
                    metadata["snapshot_mode"] == "table_exact"
                    and step == metadata["opt_steps"] - 1
                ):
                    title = f"Step {step} · final evaluated"
                elif step == metadata["opt_steps"]:
                    title = f"Step {step} · post-update"
                axes[row, col].set_title(
                    title,
                    fontsize=9.2,
                    fontweight="semibold",
                    color="#252A30",
                    pad=7,
                )
        axes[row, 0].annotate(
            f"{short_name}\n{row_name}",
            xy=(-0.31, 0.5),
            xycoords="axes fraction",
            ha="right",
            va="center",
            fontsize=9.0,
            fontweight="semibold",
            color=best_color,
            annotation_clip=False,
        )

    legend = [
        Line2D(
            [0],
            [0],
            color=_INITIAL_COLOR,
            lw=1.4,
            ls=(0, (3, 2)),
            label=r"Initial $\tau^0$",
        ),
        Line2D(
            [0],
            [0],
            color="#6BAFA6",
            lw=1.1,
            alpha=0.55,
            label=rf"All proposals ($S={metadata['S']}$)",
        ),
        Line2D(
            [0],
            [0],
            color="#7F2634",
            lw=2.1,
            label=r"Lowest current $J_{\rm pr}$",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=_INFEASIBLE_COLOR,
            markeredgecolor="none",
            markersize=4.5,
            label=r"Pose-infeasible waypoint on $\tau^0$",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=_START_COLOR,
            markeredgecolor="white",
            markersize=6,
            label="Start",
        ),
        Line2D(
            [0],
            [0],
            marker="*",
            color="none",
            markerfacecolor=_GOAL_COLOR,
            markeredgecolor="#6F5A00",
            markersize=8,
            label="Goal",
        ),
    ]
    fig.legend(
        handles=legend,
        loc="lower center",
        ncol=6,
        frameon=False,
        fontsize=7.8,
        bbox_to_anchor=(0.55, 0.027 if n_rows == 4 else 0.01),
    )
    note = (
        "Proposal states are shown before HG-DP screening; Preserve is applied "
        "during final selection, not as a per-step hard constraint."
    )
    has_diagnostic_override = any(
        bool(payload["metadata"]["case_parameters"][c].get("diagnostic_note"))
        for c in cases
    )
    if has_diagnostic_override:
        note = "Diagnostic objective/runtime overrides are active. " + note
    elif any(bool(payload["metadata"]["case_parameters"][c].get("best_value") is not None) for c in cases):
        note = (
            "Weights from current BO best under j_shgdp_v4_dbs_scaled "
            "(interim if study unfinished). " + note
        )
    fig.text(
        0.55,
        0.008 if n_rows == 4 else -0.01,
        note,
        ha="center",
        va="bottom",
        fontsize=7.1,
        color="#646B75",
    )
    if cases == tuple(_CASES):
        title = "Evolution of Langevin Trajectory Proposals Across Four Operating Cases"
    elif cases == ("feasible_preserve", "feasible_connectivity"):
        suffix = "custom diagnostic weights" if has_diagnostic_override else "BO-best weights"
        title = f"Evolution of Langevin Trajectory Proposals · FP / FC ({suffix})"
    else:
        title = "Evolution of Langevin Trajectory Proposals"
    fig.suptitle(
        title,
        x=0.55,
        y=0.987 if n_rows == 4 else 1.02,
        fontsize=14,
        fontweight="semibold",
        color="#20242A",
    )
    seed_bits = []
    if any(c.startswith("feasible") for c in cases):
        seed_bits.append(f"Feasible seed: {metadata['feasible_tid']}")
    if any(c.startswith("infeasible") for c in cases):
        seed_bits.append(f"Infeasible seed: {metadata['infeasible_tid']}")
    fig.text(
        0.55,
        0.958 if n_rows == 4 else 0.96,
        "    ·    ".join(seed_bits),
        ha="center",
        va="center",
        fontsize=7.7,
        color="#646B75",
    )
    fig.subplots_adjust(
        left=0.125,
        right=0.992,
        top=0.90 if n_rows == 2 else 0.925,
        bottom=0.12 if n_rows == 2 else 0.09,
        wspace=0.11,
        hspace=0.16,
    )
    if n_rows == 4:
        # Visually separate the feasible and infeasible trajectory pairs.
        fig.add_artist(
            Line2D(
                [0.11, 0.992],
                [0.505, 0.505],
                transform=fig.transFigure,
                color="#B7BBC2",
                lw=0.8,
                alpha=0.75,
            )
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{figure_stem}.png"
    pdf_path = out_dir / f"{figure_stem}.pdf"
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return png_path, pdf_path


def main() -> None:
    args = _build_parser().parse_args()
    try:
        cases = _parse_cases(args.cases)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    figure_stem = args.figure_stem or _default_figure_stem(cases)
    snapshot_steps = _snapshot_steps(args)
    if len(snapshot_steps) != 6:
        raise SystemExit(
            "The figure requires exactly six snapshots; "
            f"current settings produce {snapshot_steps}"
        )
    if args.S <= 0:
        raise SystemExit("--S must be positive")

    config = load_experiment_config(
        str(Path(args.base_config).expanduser().resolve())
    )
    if args.device is not None:
        config.device = args.device
    if str(getattr(config, "device", "")).lower() == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit(
                "CUDA was requested but is unavailable. Use the CUDA-compatible "
                "wrs environment (/home/lqin/miniconda3/envs/wrs/bin/python)."
            )

    checkpoint_path = args.family_aware_checkpoint or str(
        getattr(config, "family_aware_checkpoint", "") or ""
    )
    if not checkpoint_path:
        raw_config = json.loads(
            Path(args.base_config).expanduser().read_text(encoding="utf-8")
        )
        checkpoint_path = str(raw_config.get("family_aware_checkpoint") or "")
    if not checkpoint_path:
        raise SystemExit(
            "--family_aware_checkpoint or the matching config field is required"
        )

    runner = BORunner(
        config,
        args.cache,
        family_aware_checkpoint=checkpoint_path,
    )
    h_e, t_e = _load_calibration(checkpoint_path, runner.fa_rt.device)
    presets = load_all_case_presets(
        Path(args.bo_dir),
        cases=cases,
        require_all=True,
    )
    need_feasible = any(c.startswith("feasible") for c in cases)
    need_infeasible = any(c.startswith("infeasible") for c in cases)
    if need_feasible and need_infeasible:
        feasible_tid, infeasible_tid = _choose_shared_tids(runner, args, presets)
    elif need_feasible:
        choose_args = argparse.Namespace(**vars(args))
        # Provide a placeholder infeasible tid so the shared helper can still
        # resolve the feasible seed when --infeasible_tid is omitted.
        if choose_args.infeasible_tid is None:
            choose_args.infeasible_tid = next(
                tid for tid in runner.trs_by_id
                if not bool((runner.trs_by_id[tid].get("full_dp") or {}).get("success", False))
            )
        feasible_tid, infeasible_tid = _choose_shared_tids(runner, choose_args, presets)
    else:
        choose_args = argparse.Namespace(**vars(args))
        if choose_args.feasible_tid is None:
            choose_args.feasible_tid = next(
                tid for tid in runner.trs_by_id
                if bool((runner.trs_by_id[tid].get("full_dp") or {}).get("success", False))
            )
        feasible_tid, infeasible_tid = _choose_shared_tids(runner, choose_args, presets)
    signature = _signature(
        args,
        feasible_tid=feasible_tid,
        infeasible_tid=infeasible_tid,
        snapshot_steps=snapshot_steps,
        checkpoint_path=checkpoint_path,
        presets=presets,
        cases=cases,
    )

    out_dir = Path(args.out_dir)
    trace_path = out_dir / f"{figure_stem}_trace.pkl"
    payload = None
    if trace_path.exists() and not args.force_trace:
        with trace_path.open("rb") as stream:
            cached = pickle.load(stream)
        if cached.get("metadata") == signature:
            payload = cached
            print(f"[exp2-opt-viz] reusing compatible trace {trace_path}")
        else:
            print("[exp2-opt-viz] trace cache metadata changed; recomputing")

    if payload is None:
        payload = _generate_payload(
            runner,
            presets,
            signature=signature,
            h_e=h_e,
            t_e=t_e,
            args=args,
            snapshot_steps=snapshot_steps,
            cases=cases,
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        with trace_path.open("wb") as stream:
            pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"[exp2-opt-viz] wrote trace {trace_path}")

    _attach_initial_infeasible_waypoints(payload, runner)
    metadata_path = out_dir / f"{figure_stem}_metadata.json"
    metadata_path.write_text(
        json.dumps(signature, indent=2) + "\n",
        encoding="utf-8",
    )
    png_path, pdf_path = _plot_payload(
        payload, out_dir=out_dir, dpi=args.dpi, figure_stem=figure_stem,
    )
    print(f"[exp2-opt-viz] wrote {png_path}")
    print(f"[exp2-opt-viz] wrote {pdf_path}")


if __name__ == "__main__":
    main()
