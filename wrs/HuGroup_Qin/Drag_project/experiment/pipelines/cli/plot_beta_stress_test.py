"""Paper figure for the IK-family conditioning stress test.

Uses the already-computed counterfactual outputs:

* Panel A: task-stratified local family-ranking accuracy for the family-aware
  and grasp-only EBMs.
* Panel B: task-stratified probability that family conditioning improves the
  counterfactual path margin, split by the minimum number of hard-graph IK
  switches required by the trajectory.

No EBM or HG-DP computation is repeated.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiment.pipelines.cli.plot_exp1_v2 import (
    _apply_axis_fonts,
    _paper_rc,
    _paper_serif_family,
    _paper_usetex_available,
)


def _task_bootstrap_positive_fraction(
    rows: list[dict[str, str]],
    predicate: Callable[[int], bool],
    *,
    seed: int,
    n_boot: int = 10_000,
) -> tuple[float, tuple[float, float], int, int, list[float]]:
    by_task: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if predicate(int(row["n_sw_star"])):
            by_task[row["task_id"]].append(float(float(row["delta_m"]) > 0.0))
    task_values = [float(np.mean(values)) for values in by_task.values()]
    if not task_values:
        return float("nan"), (float("nan"), float("nan")), 0, 0, []
    values = np.asarray(task_values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    boot = np.mean(
        rng.choice(values, size=(n_boot, values.size), replace=True),
        axis=1,
    )
    ci = np.quantile(boot, [0.025, 0.975])
    n_rows = sum(len(values) for values in by_task.values())
    return (
        float(values.mean()),
        (float(ci[0]), float(ci[1])),
        len(by_task),
        n_rows,
        task_values,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot IK-family conditioning stress test")
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--out", required=True, help="Output path without suffix")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    summary = json.loads(
        (input_dir / "beta_counterfactual_summary.json").read_text(encoding="utf-8")
    )
    local = summary["local_ranking_combined"]
    with (input_dir / "beta_counterfactual_raw.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        rows = list(csv.DictReader(stream))

    local_plus = local["A_beta_pg_plus"]
    local_no = local["A_beta_pg_no"]
    local_values = [float(local_no["mean"]), float(local_plus["mean"])]
    local_ci = [
        tuple(float(v) for v in local_no["ci95"]),
        tuple(float(v) for v in local_plus["ci95"]),
    ]
    local_task_plus = [
        float(v["A_beta_pg_plus"]) for v in local["per_task"].values()
    ]
    local_task_no = [
        float(v["A_beta_pg_no"]) for v in local["per_task"].values()
    ]

    groups = (
        (r"$N_{\mathrm{sw}}^{*}=1$", lambda n: n == 1),
        (r"$N_{\mathrm{sw}}^{*}\geq2$", lambda n: n >= 2),
        ("All", lambda n: True),
    )
    grouped = [
        _task_bootstrap_positive_fraction(rows, pred, seed=41 + i)
        for i, (_, pred) in enumerate(groups)
    ]

    usetex = _paper_usetex_available()
    serif = _paper_serif_family()
    rc = _paper_rc(26, usetex=usetex)
    colors = ("#a0cbe8", "#4e79a7")

    with plt.rc_context(rc):
        fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4))

        # Panel A: local family discrimination.
        ax = axes[0]
        x = np.arange(2)
        yerr = np.asarray(
            [
                [value - ci[0] for value, ci in zip(local_values, local_ci)],
                [ci[1] - value for value, ci in zip(local_values, local_ci)],
            ]
        )
        ax.bar(
            x,
            local_values,
            yerr=yerr,
            capsize=6,
            width=0.58,
            color=colors,
            edgecolor="0.25",
            linewidth=1.0,
            zorder=2,
        )
        jitter = np.linspace(-0.11, 0.11, len(local_task_plus))
        ax.scatter(
            np.zeros(len(local_task_no)) + jitter,
            local_task_no,
            s=28,
            facecolor="white",
            edgecolor="0.25",
            linewidth=0.8,
            zorder=3,
        )
        ax.scatter(
            np.ones(len(local_task_plus)) + jitter,
            local_task_plus,
            s=28,
            facecolor="white",
            edgecolor="0.25",
            linewidth=0.8,
            zorder=3,
        )
        for i, value in enumerate(local_values):
            ax.text(i, value + 0.025, f"{value:.2f}", ha="center", va="bottom", fontsize=22)
        ax.set_xticks(x)
        ax.set_xticklabels(
            [r"$J_{\mathrm{esdp}}^{-\beta}$", r"$J_{\mathrm{esdp}}$"]
        )
        ax.set_ylabel("Local family-ranking accuracy")
        ax.set_ylim(0.42, 1.02)
        ax.set_title("(a) Local family discrimination")
        ax.grid(True, axis="y", linestyle=":", alpha=0.35, zorder=0)

        # Panel B: path-level counterfactual benefit on family-critical paths.
        ax = axes[1]
        gx = np.arange(len(groups))
        gvals = [item[0] for item in grouped]
        gyerr = np.asarray(
            [
                [value - item[1][0] for value, item in zip(gvals, grouped)],
                [item[1][1] - value for value, item in zip(gvals, grouped)],
            ]
        )
        gcolors = ["#76b7b2", "#4e79a7", "#59a14f"]
        ax.bar(
            gx,
            gvals,
            yerr=gyerr,
            capsize=6,
            width=0.62,
            color=gcolors,
            edgecolor="0.25",
            linewidth=1.0,
            zorder=2,
        )
        for i, (value, item) in enumerate(zip(gvals, grouped)):
            task_values = item[4]
            jitter = np.linspace(-0.13, 0.13, len(task_values))
            ax.scatter(
                np.full(len(task_values), i) + jitter,
                task_values,
                s=25,
                facecolor="white",
                edgecolor="0.25",
                linewidth=0.8,
                zorder=3,
            )
            ax.text(
                i,
                0.34,
                f"{value:.2f} ({item[3]} traj.)",
                ha="center",
                va="bottom",
                fontsize=16,
            )
        ax.axhline(0.5, color="0.35", linewidth=1.2, linestyle="--")
        ax.set_xticks(gx)
        ax.set_xticklabels([label for label, _ in groups])
        ax.set_ylabel(r"Task fraction with $\Delta M>0$")
        ax.set_ylim(0.30, 1.08)
        ax.set_title("(b) Family-critical path advantage")
        ax.grid(True, axis="y", linestyle=":", alpha=0.35, zorder=0)

        for ax in axes:
            _apply_axis_fonts(ax, serif=serif, label_fs=25, tick_fs=23)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        fig.subplots_adjust(top=0.85, bottom=0.20, left=0.11, right=0.99, wspace=0.30)
        fig.savefig(out.with_suffix(".png"), dpi=200)
        fig.savefig(out.with_suffix(".pdf"), dpi=200)
        plt.close(fig)

    print(f"wrote {out.with_suffix('.png')}")
    print(f"wrote {out.with_suffix('.pdf')}")
    for label, item in zip((g[0] for g in groups), grouped):
        print(
            f"{label}: task_mean={item[0]:.3f} "
            f"ci95=[{item[1][0]:.3f},{item[1][1]:.3f}] "
            f"n_tasks={item[2]} n_traj={item[3]}"
        )


if __name__ == "__main__":
    main()
