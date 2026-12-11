"""Plot 1x2 heatmaps for HG-DP discretization sensitivity.

Left: hard-pass rate (green=high). Right: N_rg* + N_sw* (green=low).
Axes: alpha (x), tau_j degrees (y). Star = nominal (1.0, ~17.2 deg).
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap


def _yg_cmap():
    # Lighter green end so high hard-pass / low N* cells stay readable.
    return LinearSegmentedColormap.from_list(
        "disc_yg", ["#5cbf78", "#7dcc7a", "#a8d97a", "#d4e06e", "#f0d060"],
    )


def plot_heatmaps(summary: dict, out_pdf: Path, out_png: Path | None = None) -> None:
    heat = summary["heatmap"]
    alphas = np.asarray(heat["alpha_values"], dtype=np.float64)
    taus = np.asarray(heat["tau_joint_deg_values"], dtype=np.float64)
    hard = np.asarray(heat["hard_pass_rate"], dtype=np.float64)
    n_star = np.asarray(heat["n_star_total_mean"], dtype=np.float64)
    nom_a = float(heat.get("nominal_alpha", 1.0))
    nom_t = float(heat.get("nominal_tau_joint_deg", 17.19))

    fs = 22
    title_fs = 24
    cmap = _yg_cmap()
    rc = {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman No9 L", "DejaVu Serif"],
        "font.size": fs,
        "axes.labelsize": fs,
        "axes.titlesize": title_fs,
        "xtick.labelsize": fs,
        "ytick.labelsize": fs,
        "figure.titlesize": title_fs,
        "mathtext.fontset": "stix",
    }

    with plt.rc_context(rc):
        fig, axes = plt.subplots(1, 2, figsize=(14.0, 3.5), constrained_layout=True)

        dx = 0.5 * (alphas[1] - alphas[0])
        dy = 0.5 * (taus[1] - taus[0])
        extent = [alphas[0] - dx, alphas[-1] + dx, taus[0] - dy, taus[-1] + dy]

        def _panel(ax, display_mat, annot_mat, title, cbar_label, vmin, vmax, fmt, cmap=cmap):
            im = ax.imshow(
                display_mat, origin="lower", aspect="auto", cmap=cmap,
                vmin=vmin, vmax=vmax, extent=extent,
            )
            ax.set_xticks(alphas)
            ax.set_yticks(taus)
            ax.set_yticklabels([f"{np.deg2rad(t):.2f}" for t in taus])
            ax.set_xlabel(r"$\eta$", fontsize=fs)
            ax.set_ylabel(r"$\Delta q_{\max}$ (rad)", fontsize=fs)
            ax.set_title(title, fontsize=title_fs)
            for i, t in enumerate(taus):
                for j, a in enumerate(alphas):
                    val = annot_mat[i, j]
                    if not np.isfinite(val):
                        txt = r"---"
                    else:
                        txt = rf"${format(val, fmt)}$"
                    ax.text(
                        a, t, txt, ha="center", va="center", fontsize=fs, color="black",
                    )
            ax.plot(
                [nom_a], [nom_t], marker="*", markersize=18, color="black",
                markerfacecolor="white", markeredgewidth=1.2, zorder=5,
            )
            cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cbar.set_label(cbar_label, fontsize=fs)
            cbar.ax.tick_params(labelsize=fs)
            ax.tick_params(labelsize=fs)

        hard_vmin, hard_vmax = 0.9, 1.0
        _panel(
            axes[0], hard, hard,
            r"(a) Graph-validity rate",
            r"Graph-validity rate",
            vmin=hard_vmin, vmax=hard_vmax, fmt=".2f",
            cmap=cmap.reversed(),
        )

        finite_n = n_star[np.isfinite(n_star)]
        n_vmin = float(np.nanmin(finite_n)) if finite_n.size else 0.0
        n_vmax = float(np.nanmax(finite_n)) if finite_n.size else 1.0
        if n_vmax <= n_vmin:
            n_vmax = n_vmin + 1.0
        _panel(
            axes[1], n_star, n_star,
            r"(b) Mean $C^{\star}$",
            r"Mean $C^{\star}$",
            vmin=n_vmin, vmax=n_vmax, fmt=".2f",
        )

        out_pdf.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_pdf, dpi=200)
        if out_png is not None:
            fig.savefig(out_png, dpi=200)
        plt.close(fig)
    print(f"[plot_discretization_v2] wrote {out_pdf}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--summary",
        default="experiment/results/paper/discretization_v2_grid30/discretization_v2_summary.json",
    )
    p.add_argument("--out_dir", default=None)
    args = p.parse_args()
    summary_path = Path(args.summary)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir) if args.out_dir else summary_path.parent
    out_pdf = out_dir / "discretization_sensitivity.pdf"
    out_png = out_dir / "discretization_sensitivity.png"
    plot_heatmaps(summary, out_pdf, out_png)
    paper_imgs = Path("paper/imgs")
    if paper_imgs.is_dir():
        shutil.copy2(out_pdf, paper_imgs / "discretization_sensitivity.pdf")
        shutil.copy2(out_png, paper_imgs / "discretization_sensitivity.png")
        print(f"[plot_discretization_v2] copied to {paper_imgs}")


if __name__ == "__main__":
    main()
