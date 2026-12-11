#!/usr/bin/env python3
"""Standalone drawer. Always Agg. Style via --style JSON."""
import argparse
import json
import os
os.environ["MPLBACKEND"] = "Agg"

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

HERE = Path(__file__).resolve().parent
DUMP = HERE.parents[2] / "experiment/results/paper/discretization_v2_grid30/discretization_v2_summary.json"

DEFAULTS = dict(
    DPI=300, FIGSIZE=(14.0, 5.6), WSPACE=0.25,
    FS=28, TITLE_FS=32, TITLE_PAD=18, TICK_FS=28, CBAR_FS=24, ANNOT_FS=22, STAR_MS=22,
    HARD_VMIN=0.9, HARD_VMAX=1.0, CBAR_FRAC=0.046, CBAR_PAD=0.04,
    CMAP_ALPHA=0.55, JPG_QUALITY=95, PAD_INCHES=0.05,
)


def _fonts():
    for _p in (
        "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf",
        "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Bold.ttf",
        "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Italic.ttf",
        "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Bold_Italic.ttf",
    ):
        p = Path(_p)
        if p.is_file():
            font_manager.fontManager.addfont(str(p))


def plot_heatmaps(summary, out_stem, style=None):
    S = {**DEFAULTS, **(style or {})}
    heat = summary["heatmap"]
    alphas = np.asarray(heat["alpha_values"], float)
    thetas = np.asarray(heat["tau_joint_deg_values"], float)
    hard = np.asarray(heat["hard_pass_rate"], float)
    n_star = np.asarray(heat["n_star_total_mean"], float)
    nom_a = float(heat.get("nominal_alpha", 1.0))
    nom_t = float(heat.get("nominal_tau_joint_deg", 17.19))
    # both panels: small=blue → large=red
    cmap = LinearSegmentedColormap.from_list(
        "disc_br", ["#2166ac", "#67a9cf", "#f7f7f7", "#ef8a62", "#b2182b"],
    )
    plt.rcParams.update({
        "font.family": "Times New Roman",
        "font.serif": ["Times New Roman"],
        "mathtext.fontset": "stix",
        "font.size": S["FS"],
        "axes.labelsize": S["FS"],
        "axes.titlesize": S["TITLE_FS"],
        "xtick.labelsize": S["TICK_FS"],
        "ytick.labelsize": S["TICK_FS"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, axes = plt.subplots(1, 2, figsize=tuple(S["FIGSIZE"]), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=S["WSPACE"] * 0.5)
    dx = 0.5 * (alphas[1] - alphas[0])
    dy = 0.5 * (thetas[1] - thetas[0])
    extent = [alphas[0] - dx, alphas[-1] + dx, thetas[0] - dy, thetas[-1] + dy]

    def panel(ax, mat, title, cbar_label, vmin, vmax):
        im = ax.imshow(
            mat, origin="lower", aspect="auto", cmap=cmap,
            vmin=vmin, vmax=vmax, extent=extent, alpha=S["CMAP_ALPHA"],
        )
        ax.set_xticks(alphas)
        ax.set_yticks(thetas)
        ax.set_xticklabels([f"{a:g}" for a in alphas])
        ax.set_yticklabels([f"{t:g}" for t in thetas])
        ax.set_xlabel(r"$\alpha$")
        ax.set_ylabel(r"$\theta_j$ (deg)")
        ax.set_title(title, fontsize=S["TITLE_FS"], pad=S["TITLE_PAD"])
        for i, t in enumerate(thetas):
            for j, a in enumerate(alphas):
                ax.text(a, t, f"{mat[i, j]:.2f}", ha="center", va="center",
                        fontsize=S["ANNOT_FS"], color="black")
        ax.plot([nom_a], [nom_t], marker="*", markersize=S["STAR_MS"], color="black",
                markerfacecolor="white", markeredgewidth=1.2, zorder=5)
        cbar = fig.colorbar(im, ax=ax, fraction=S["CBAR_FRAC"], pad=S["CBAR_PAD"])
        cbar.ax.tick_params(labelsize=S["TICK_FS"])

    panel(axes[0], hard, r"(a) Hard-pass rate $\uparrow$", "Hard-pass rate",
          S["HARD_VMIN"], S["HARD_VMAX"])
    panel(axes[1], n_star, r"(b) $N_{\mathrm{rg}}^{\star}+N_{\mathrm{sw}}^{\star}$ $\downarrow$",
          r"$N^{\star}$",
          float(np.nanmin(n_star)), float(np.nanmax(n_star)))

    out_stem = Path(out_stem)
    png = out_stem.with_suffix(".png")
    fig.savefig(png, dpi=S["DPI"], bbox_inches="tight", pad_inches=S["PAD_INCHES"])
    plt.close(fig)
    Image.open(png).convert("RGB").save(out_stem.with_suffix(".jpg"), quality=S["JPG_QUALITY"])
    png.unlink(missing_ok=True)
    print("wrote", out_stem.with_suffix(".jpg"), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--style", type=Path, default=None)
    ap.add_argument("--summary", type=Path, default=DUMP)
    ap.add_argument("--out", type=Path, default=HERE / "discretization_sensitivity")
    args = ap.parse_args()
    print("backend", matplotlib.get_backend(), flush=True)
    _fonts()
    style = json.loads(args.style.read_text()) if args.style else {}
    summary = json.loads(args.summary.read_text())
    plot_heatmaps(summary, args.out, style)


if __name__ == "__main__":
    main()
