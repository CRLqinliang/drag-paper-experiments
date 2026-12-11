"""Plot final FC proposals for a lambda_dev sweep (no optimization history)."""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


_SWEEPS = {
    "lambda_dev": {
        "entries": (
            (0.05, "exp2_optimization_fpfc_2x6_optimized_multistart_trace.pkl"),
            (0.25, "exp2_optimization_fc_rawsum_dev5_grad30_trace.pkl"),
            (0.50, "exp2_optimization_fc_rawsum_dev10_grad30_trace.pkl"),
            (1.00, "exp2_optimization_fc_rawsum_dev20_grad30_trace.pkl"),
        ),
        "title": "FC Final Proposals: Connectivity--Deviation Sweep",
    },
    "init_corr_length": {
        "entries": (
            (0.00, "exp2_optimization_fc_rawsum_dev5_grad30_trace.pkl"),
            (0.75, "exp2_optimization_fc_corr075_grad30_trace.pkl"),
            (1.50, "exp2_optimization_fc_corr15_grad30_trace.pkl"),
            (3.00, "exp2_optimization_fc_corr3_grad30_trace.pkl"),
            (5.00, "exp2_optimization_fc_corr5_grad30_trace.pkl"),
            (10.0, "exp2_optimization_fc_corr10_grad30_trace.pkl"),
        ),
        "title": "FC Final Proposals: Multistart Correlation Sweep",
    },
    "lambda_complexity": {
        "entries": (
            (0.00, "exp2_optimization_fc_corr3_grad30_trace.pkl"),
            (0.05, "exp2_optimization_fc_geo005_grad30_trace.pkl"),
            (0.10, "exp2_optimization_fc_geo01_grad30_trace.pkl"),
            (0.25, "exp2_optimization_fc_geo025_grad30_trace.pkl"),
            (0.50, "exp2_optimization_fc_geo05_grad30_trace.pkl"),
        ),
        "title": "FC Final Proposals: XY Complexity-Weight Sweep",
    },
}
_CASE = "feasible_connectivity"
_INITIAL_COLOR = "#59636E"
_ENSEMBLE_COLOR = "#E89C8F"
_BEST_COLOR = "#B23A2B"
_START_COLOR = "#3A7D44"
_GOAL_COLOR = "#E9B949"


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--trace_dir",
        default="experiment/results/paper/figures/exp2_optimization",
    )
    p.add_argument(
        "--out_dir",
        default="experiment/results/paper/figures/exp2_optimization",
    )
    p.add_argument("--sweep", choices=tuple(_SWEEPS), default="lambda_dev")
    p.add_argument("--figure_stem", default=None)
    p.add_argument("--dpi", type=int, default=300)
    return p


def _final_snapshot(chain: list[dict[str, Any]]) -> dict[str, Any]:
    return max(chain, key=lambda snapshot: int(snapshot["step"]))


def _initial_snapshot(chain: list[dict[str, Any]]) -> dict[str, Any]:
    return min(chain, key=lambda snapshot: int(snapshot["step"]))


def _connectivity(snapshot: dict[str, Any]) -> float:
    terms = snapshot["terms"]
    return float(terms["j_sdp"]) + float(terms["j_pos"])


def _xy_metrics(se2: np.ndarray) -> tuple[float, float]:
    segments = np.diff(se2[:, :2], axis=0)
    length = float(np.linalg.norm(segments, axis=1).sum())
    if segments.shape[0] < 2:
        return length, 0.0
    headings = np.unwrap(np.arctan2(segments[:, 1], segments[:, 0]))
    total_turn = float(np.abs(np.diff(headings)).sum())
    return length, total_turn


def _heading_arrows(
    ax: plt.Axes,
    se2: np.ndarray,
    *,
    color: str,
    scale: float,
) -> None:
    indices = np.unique(np.linspace(0, len(se2) - 1, 7).astype(int))
    points = se2[indices]
    ax.quiver(
        points[:, 0],
        points[:, 1],
        np.cos(points[:, 2]) * scale,
        np.sin(points[:, 2]) * scale,
        angles="xy",
        scale_units="xy",
        scale=1.0,
        width=0.007,
        headwidth=3.5,
        headlength=4.5,
        color=color,
        alpha=0.92,
        zorder=7,
    )


def _load_sweep(trace_dir: Path, sweep: str) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for parameter_value, filename in _SWEEPS[sweep]["entries"]:
        with (trace_dir / filename).open("rb") as stream:
            payload = pickle.load(stream)
        case_data = payload["cases"][_CASE]
        snapshots = [_final_snapshot(chain) for chain in case_data["chains"]]
        init_snapshots = [_initial_snapshot(chain) for chain in case_data["chains"]]
        scale_dev = float(
            payload["metadata"]["case_parameters"][_CASE]["component_scales"]["scale_dev"]
        )
        entries.append(
            {
                "parameter_value": parameter_value,
                "effective_dev": (
                    parameter_value / scale_dev if sweep == "lambda_dev" else None
                ),
                "initial": np.asarray(case_data["initial_se2"], dtype=np.float64),
                "snapshots": snapshots,
                "init_snapshots": init_snapshots,
                "step": int(snapshots[0]["step"]),
                "init_step": int(init_snapshots[0]["step"]),
            }
        )
    return entries


def _plot(
    entries: list[dict[str, Any]],
    *,
    out_dir: Path,
    figure_stem: str,
    dpi: int,
    sweep: str,
) -> dict[str, Any]:
    all_xy = []
    for entry in entries:
        all_xy.append(entry["initial"][:, :2])
        all_xy.extend(np.asarray(snapshot["se2"])[:, :2] for snapshot in entry["snapshots"])
    xy = np.concatenate(all_xy)
    x_min, y_min = np.nanmin(xy, axis=0)
    x_max, y_max = np.nanmax(xy, axis=0)
    span = max(float(x_max - x_min), float(y_max - y_min), 1e-3)
    pad = 0.06 * span
    limits = (x_min - pad, x_max + pad, y_min - pad, y_max + pad)

    fig, axes = plt.subplots(
        1, len(entries), figsize=(max(16.0, 3.25 * len(entries)), 4.25), squeeze=False,
    )
    summary: dict[str, Any] = {
        "sweep_parameter": sweep,
        "case": _CASE,
        "panels": [],
    }
    for col, entry in enumerate(entries):
        ax = axes[0, col]
        initial = entry["initial"]
        snapshots = entry["snapshots"]
        scores = np.asarray([snapshot["terms"]["j_pr"] for snapshot in snapshots])
        best_idx = int(np.nanargmin(scores))
        ax.set_facecolor("#FBFBF8")
        ax.plot(
            initial[:, 0], initial[:, 1],
            color=_INITIAL_COLOR, lw=1.25, ls=(0, (3, 2)), alpha=0.85, zorder=2,
        )
        for idx, snapshot in enumerate(snapshots):
            if idx == best_idx:
                continue
            se2 = np.asarray(snapshot["se2"])
            ax.plot(
                se2[:, 0], se2[:, 1],
                color=_ENSEMBLE_COLOR, lw=0.85, alpha=0.28, zorder=3,
            )
        best = np.asarray(snapshots[best_idx]["se2"])
        ax.plot(best[:, 0], best[:, 1], color=_BEST_COLOR, lw=2.15, zorder=6)
        _heading_arrows(ax, best, color=_BEST_COLOR, scale=0.035 * span)
        ax.scatter(
            initial[0, 0], initial[0, 1], s=28, marker="o",
            facecolor=_START_COLOR, edgecolor="white", linewidth=0.7, zorder=9,
        )
        ax.scatter(
            initial[-1, 0], initial[-1, 1], s=42, marker="*",
            facecolor=_GOAL_COLOR, edgecolor="#6F5A00", linewidth=0.55, zorder=9,
        )

        connectivity = np.asarray(
            [_connectivity(snapshot) for snapshot in snapshots],
            dtype=np.float64,
        )
        connectivity_init = np.asarray(
            [_connectivity(snapshot) for snapshot in entry["init_snapshots"]],
            dtype=np.float64,
        )
        deviation = np.asarray(
            [snapshot["terms"]["j_dev"] for snapshot in snapshots],
            dtype=np.float64,
        )
        geometry = np.asarray(
            [_xy_metrics(np.asarray(snapshot["se2"])) for snapshot in snapshots],
            dtype=np.float64,
        )
        delta_conn = float(connectivity.mean() - connectivity_init.mean())
        ax.text(
            0.035,
            0.965,
            rf"init $\overline{{J}}_{{\rm esdp+pos}}={connectivity_init.mean():.2f}$"
            + "\n"
            + rf"final $\overline{{J}}_{{\rm esdp+pos}}={connectivity.mean():.2f}$"
            + "\n"
            + rf"$\Delta={delta_conn:+.2f}$"
            + "\n"
            + rf"$\overline{{J}}_{{\rm dev}}={deviation.mean():.3f}$"
            + "\n"
            + rf"$\overline{{L}}_{{xy}}={geometry[:, 0].mean():.3f}\,m$"
            + "\n"
            + rf"$\overline{{\Theta}}_{{xy}}={geometry[:, 1].mean():.2f}\,rad$",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=6.4,
            color="#30343B",
            bbox={
                "boxstyle": "round,pad=0.25",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.82,
            },
            zorder=10,
        )
        if sweep == "lambda_dev":
            panel_title = (
                rf"$\lambda_{{dev}}={entry['parameter_value']:.2g}$"
                + "\n"
                + rf"(effective coefficient $\beta_{{dev}}={entry['effective_dev']:.0f}$)"
            )
        elif sweep == "init_corr_length":
            panel_title = rf"initial correlation length $\ell={entry['parameter_value']:.2g}$"
        else:
            panel_title = rf"complexity weight $\lambda_{{cmp}}={entry['parameter_value']:.2g}$"
        ax.set_title(panel_title, fontsize=10, fontweight="semibold")
        ax.set_xlim(limits[0], limits[1])
        ax.set_ylim(limits[2], limits[3])
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, color="#D8DADF", lw=0.45, ls=":", alpha=0.7)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.tick_params(axis="both", labelsize=7)
        ax.set_xlabel("x [m]", fontsize=8)
        if col == 0:
            ax.set_ylabel("y [m]", fontsize=8)
        else:
            ax.set_yticklabels([])
        for spine in ax.spines.values():
            spine.set_color("#CFD2D7")
            spine.set_linewidth(0.7)

        summary["panels"].append(
            {
                sweep: float(entry["parameter_value"]),
                "effective_dev_coefficient": (
                    None
                    if entry["effective_dev"] is None
                    else float(entry["effective_dev"])
                ),
                "step": int(entry["step"]),
                "init_step": int(entry["init_step"]),
                "mean_j_esdp_plus_pos_init": float(connectivity_init.mean()),
                "mean_j_esdp_plus_pos_final": float(connectivity.mean()),
                "delta_mean_j_esdp_plus_pos": float(delta_conn),
                "min_j_esdp_plus_pos_final": float(connectivity.min()),
                "mean_j_dev": float(deviation.mean()),
                "mean_xy_length_m": float(geometry[:, 0].mean()),
                "mean_xy_total_turn_rad": float(geometry[:, 1].mean()),
                "best_proposal_index_by_j_pr": best_idx,
            }
        )

    fig.suptitle(
        _SWEEPS[sweep]["title"],
        fontsize=14,
        fontweight="semibold",
        y=0.99,
    )
    fig.text(
        0.5,
        0.925,
        "S=10 multistarts · 30 deterministic updates · fixed sampling grid · no process noise",
        ha="center",
        fontsize=8,
        color="#646B75",
    )
    legend = [
        Line2D([0], [0], color=_INITIAL_COLOR, lw=1.4, ls=(0, (3, 2)), label=r"Initial $\tau^0$"),
        Line2D([0], [0], color=_ENSEMBLE_COLOR, lw=1.1, alpha=0.65, label="Final proposals"),
        Line2D([0], [0], color=_BEST_COLOR, lw=2.1, label=r"Lowest final $J_{\rm pr}$"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=_START_COLOR, label="Start"),
        Line2D([0], [0], marker="*", color="none", markerfacecolor=_GOAL_COLOR, label="Goal"),
    ]
    fig.legend(
        handles=legend,
        loc="lower center",
        ncol=5,
        frameon=False,
        fontsize=8,
        bbox_to_anchor=(0.5, 0.015),
    )
    fig.subplots_adjust(left=0.06, right=0.995, top=0.84, bottom=0.15, wspace=0.09)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{figure_stem}.png", dpi=dpi, bbox_inches="tight")
    fig.savefig(out_dir / f"{figure_stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    return summary


def main() -> None:
    args = _parser().parse_args()
    trace_dir = Path(args.trace_dir)
    out_dir = Path(args.out_dir)
    figure_stem = args.figure_stem or f"exp2_optimization_fc_{args.sweep}_sweep_final"
    summary = _plot(
        _load_sweep(trace_dir, args.sweep),
        out_dir=out_dir,
        figure_stem=figure_stem,
        dpi=args.dpi,
        sweep=args.sweep,
    )
    summary_path = out_dir / f"{figure_stem}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[fc-final-sweep] wrote {out_dir / f'{figure_stem}.png'}")
    print(f"[fc-final-sweep] wrote {out_dir / f'{figure_stem}.pdf'}")
    print(f"[fc-final-sweep] wrote {summary_path}")


if __name__ == "__main__":
    main()
