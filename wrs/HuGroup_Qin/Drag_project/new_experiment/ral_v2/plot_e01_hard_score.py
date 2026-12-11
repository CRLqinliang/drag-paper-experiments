"""Plot E01 hard-score anatomy: dual-axis W_k bars + J line."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_STYLE: dict[str, Any] = {
    "figsize": (6.2, 3.8),
    "font_size": 14,
    "tick_size": 12,
    "legend_size": 12,
    # bars (W_k)
    "bar_width": 0.22,
    "bar_edgecolor": "white",
    "bar_edgewidth": 0.8,
    "bar_alpha": 1.0,
    "w_colors": ["#2166ac", "#7c4b69", "#d73027"],
    "w_ylim": (1e1, 3e7),
    "w_yticks": [1e1, 1e3, 1e5, 1e7],
    "w_grid_alpha": 0.75,
    "w_grid_lw": 1.0,
    # J curve
    "j_color": "#333333",
    "j_linewidth": 2.4,
    "j_markersize": 8,
    "j_markeredgewidth": 2.0,
    "j_markerfacecolor": "white",
    "j_ylim": (7.8, 13.5),
    # legend
    "legend_y": -0.20,
    "legend_ncol": 4,
    "legend_handlelength": 1.6,
    "legend_columnspacing": 1.1,
    # layout
    "bottom": 0.28,
    "left": 0.14,
    "right": 0.88,
    "top": 0.96,
    "dpi": 300,
    "pad_inches": 0.06,
    "title": "",
}


def _apply_fonts(cfg: dict[str, Any]) -> None:
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    font_dir = Path("/usr/share/fonts/truetype/msttcorefonts")
    for name in (
        "Times_New_Roman.ttf",
        "Times_New_Roman_Bold.ttf",
        "Times_New_Roman_Italic.ttf",
        "Times_New_Roman_Bold_Italic.ttf",
    ):
        p = font_dir / name
        if p.is_file():
            font_manager.fontManager.addfont(str(p))

    fs = float(cfg["font_size"])
    ts = float(cfg["tick_size"])
    ls = float(cfg["legend_size"])
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "font.size": fs,
        "axes.labelsize": fs,
        "axes.titlesize": fs,
        "xtick.labelsize": ts,
        "ytick.labelsize": ts,
        "legend.fontsize": ls,
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def draw_hard_score(
    ax_w,
    style: dict[str, Any] | None = None,
    *,
    with_legend: bool = True,
):
    """Draw W_k bars + J line on ``ax_w`` (creates twin axis); return handles."""
    raw = dict(style or {})
    # backward-compatible aliases from shared STYLE
    if "j_linewidth" not in raw and "linewidth" in raw:
        raw["j_linewidth"] = raw["linewidth"]
    if "j_markersize" not in raw and "markersize" in raw:
        raw["j_markersize"] = raw["markersize"]
    if "j_markeredgewidth" not in raw and "markeredgewidth" in raw:
        raw["j_markeredgewidth"] = raw["markeredgewidth"]
    if "w_grid_alpha" not in raw and "grid_alpha" in raw:
        raw["w_grid_alpha"] = raw["grid_alpha"]
    if "w_grid_lw" not in raw and "grid_lw" in raw:
        raw["w_grid_lw"] = raw["grid_lw"]
    cfg = {**DEFAULT_STYLE, **raw}

    labels = ["A", "B", "C", "D", "E"]
    J = np.array([8.44, 8.86, 9.34, 9.94, 12.93])
    W1 = np.array([392, 243, 202, 187, 40])
    W2 = np.array([86494, 63909, 49150, 28628, 9840])
    W3 = np.array([11803546, 8984152, 6244196, 2825039, 1342440])
    w_colors = list(cfg["w_colors"])
    j_color = str(cfg["j_color"])

    ax_j = ax_w.twinx()
    ax_w.spines["top"].set_visible(False)
    ax_j.spines["top"].set_visible(False)
    ax_w.grid(
        axis="y", color="#D8D8D8", linestyle="--",
        linewidth=float(cfg["w_grid_lw"]), alpha=float(cfg["w_grid_alpha"]),
    )
    ax_w.set_axisbelow(True)

    x = np.arange(len(labels))
    w = float(cfg["bar_width"])
    bars = [
        ax_w.bar(
            x - w, W1, width=w, color=w_colors[0],
            edgecolor=str(cfg["bar_edgecolor"]),
            linewidth=float(cfg["bar_edgewidth"]),
            alpha=float(cfg["bar_alpha"]), label=r"$W_1$",
        ),
        ax_w.bar(
            x, W2, width=w, color=w_colors[1],
            edgecolor=str(cfg["bar_edgecolor"]),
            linewidth=float(cfg["bar_edgewidth"]),
            alpha=float(cfg["bar_alpha"]), label=r"$W_2$",
        ),
        ax_w.bar(
            x + w, W3, width=w, color=w_colors[2],
            edgecolor=str(cfg["bar_edgecolor"]),
            linewidth=float(cfg["bar_edgewidth"]),
            alpha=float(cfg["bar_alpha"]), label=r"$W_3$",
        ),
    ]
    ax_w.set_ylabel(r"Path count $W_k$")
    ax_w.set_xlabel(r"Trajectory ($C^\star=1$)")
    ax_w.set_xticks(x, labels)
    ax_w.set_yscale("log")
    ax_w.set_ylim(*cfg["w_ylim"])
    ax_w.set_yticks(list(cfg["w_yticks"]))

    line, = ax_j.plot(
        x, J, "o-", color=j_color,
        linewidth=float(cfg["j_linewidth"]),
        markersize=float(cfg["j_markersize"]),
        markerfacecolor=str(cfg["j_markerfacecolor"]),
        markeredgecolor=j_color,
        markeredgewidth=float(cfg["j_markeredgewidth"]),
        label=r"$J_{\mathrm{shgdp}}$",
        zorder=5,
    )
    ax_j.set_ylabel(r"$J_{\mathrm{shgdp}}$", color=j_color)
    ax_j.tick_params(axis="y", colors=j_color)
    ax_j.set_ylim(*cfg["j_ylim"])
    if cfg.get("title"):
        ax_w.set_title(str(cfg["title"]))

    handles = bars + [line]
    if with_legend:
        ax_w.legend(
            handles, [h.get_label() for h in handles],
            loc="upper center", ncol=int(cfg["legend_ncol"]), frameon=False,
            bbox_to_anchor=(0.5, float(cfg["legend_y"])), borderaxespad=0,
            handlelength=float(cfg["legend_handlelength"]),
            columnspacing=float(cfg["legend_columnspacing"]),
        )
    return handles, ax_j


def plot(out_stem: Path, style: dict[str, Any] | None = None) -> None:
    import matplotlib.pyplot as plt

    cfg = {**DEFAULT_STYLE, **(style or {})}
    _apply_fonts(cfg)
    fig, ax_w = plt.subplots(figsize=tuple(cfg["figsize"]))
    draw_hard_score(ax_w, cfg, with_legend=True)
    fig.subplots_adjust(
        left=float(cfg["left"]),
        right=float(cfg["right"]),
        top=float(cfg["top"]),
        bottom=float(cfg["bottom"]),
    )
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(
            out_stem.with_suffix(f".{ext}"),
            dpi=int(cfg["dpi"]),
            bbox_inches="tight",
            pad_inches=float(cfg["pad_inches"]),
        )
    plt.close(fig)
    print(f"wrote {out_stem}.{{pdf,png}}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    plot(Path(args.output))


if __name__ == "__main__":
    main()
