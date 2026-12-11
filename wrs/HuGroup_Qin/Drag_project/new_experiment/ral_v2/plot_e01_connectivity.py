"""E01: 3 lines (C* class); max-min bars over objects at each grasp-set size."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


SERIES = (
    ("cstar_0", r"$C^\star=0$", "#0072B2"),
    ("cstar_finite_pos", r"$0<C^\star<\infty$", "#009E73"),
    ("cstar_inf", r"$C^\star=\infty$", "#E41A1C"),
)
OBJECTS = (
    ("bottle", "Bottle"),
    ("bunny", "Bunny"),
    ("big_screwer", "Pentagon"),
    ("mug", "Mug"),
    ("pitcher", "Pitcher"),
)
SUBSETS = ("G10", "G20", "G40", "G80", "G120", "G160")

DEFAULT_STYLE: dict[str, Any] = {
    "figsize": (5.6, 3.6),
    "font_size": 14,
    "tick_size": 12,
    "legend_size": 12,
    "series_colors": ["#2166ac", "#7c4b69", "#d73027"],
    "linewidth": 2.2,
    "markersize": 7,
    "markeredgewidth": 0.9,
    "capsize": 4.0,
    "capthick": 1.6,
    "elinewidth": 1.6,
    "ecolor": "black",
    "ylim": (0.0, 100.0),
    "grid_alpha": 0.75,
    "grid_lw": 1.0,
    "legend_y": -0.18,
    "legend_ncol": 3,
    "bottom": 0.28,
    "left": 0.14,
    "right": 0.98,
    "top": 0.96,
    "dpi": 300,
    "pad_inches": 0.06,
    "title": "",
}


def _load_rates(summary: Path) -> dict[str, dict[str, float]]:
    blob = json.loads(summary.read_text(encoding="utf-8"))
    out = {}
    for subset in SUBSETS:
        blk = blob["by_subset"][subset]
        if "bucket_rate" in blk:
            rates = blk["bucket_rate"] or {}
            out[subset] = {
                k: 100.0 * float(rates.get(k, 0.0))
                for k, _, _ in SERIES
            }
            continue
        n = float(blob.get("n") or 0) or float(
            blk.get("zero", 0) + blk.get("mid", 0)
            + blk.get("fail", 0) + blk.get("endpoint_invalid", 0)
        )
        out[subset] = {
            "cstar_0": 100.0 * float(blk.get("zero", 0)) / n,
            "cstar_finite_pos": 100.0 * float(blk.get("mid", 0)) / n,
            "cstar_inf": 100.0 * float(
                blk.get("fail", 0) + blk.get("endpoint_invalid", 0)
            ) / n,
        }
    return out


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


def draw_connectivity(
    ax,
    summaries: dict[str, Path],
    style: dict[str, Any] | None = None,
    *,
    with_legend: bool = True,
):
    """Draw connectivity curves on ``ax``; return legend handles."""
    cfg = {**DEFAULT_STYLE, **(style or {})}
    rates_by_obj = {oid: _load_rates(summaries[oid]) for oid, _ in OBJECTS}
    x = np.arange(len(SUBSETS), dtype=np.float64)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(
        axis="y", color="#D8D8D8", linestyle="--",
        linewidth=float(cfg["grid_lw"]), alpha=float(cfg["grid_alpha"]),
    )
    ax.set_axisbelow(True)

    handles = []
    colors = list(cfg.get("series_colors") or [c for _k, _lab, c in SERIES])
    for (key, lab, _default_c), color in zip(SERIES, colors):
        means, yerr_lo, yerr_hi = [], [], []
        for s in SUBSETS:
            vals = np.asarray(
                [rates_by_obj[oid][s][key] for oid, _ in OBJECTS],
                dtype=np.float64,
            )
            m = float(vals.mean())
            means.append(m)
            yerr_lo.append(m - float(vals.min()))
            yerr_hi.append(float(vals.max()) - m)
        h = ax.errorbar(
            x, means, yerr=[yerr_lo, yerr_hi],
            color=color,
            ecolor=str(cfg.get("ecolor", "black")),
            linewidth=float(cfg["linewidth"]),
            marker="o",
            markersize=float(cfg["markersize"]),
            markerfacecolor=color,
            markeredgecolor="white",
            markeredgewidth=float(cfg["markeredgewidth"]),
            capsize=float(cfg["capsize"]),
            capthick=float(cfg["capthick"]),
            elinewidth=float(cfg["elinewidth"]),
            label=lab,
        )
        handles.append(h)

    ax.set_xticks(x, [rf"$\mathcal{{G}}_{{{s[1:]}}}$" for s in SUBSETS])
    ax.set_xlabel("Grasp set size")
    ax.set_ylabel("Rate (%)")
    ax.set_ylim(*cfg["ylim"])
    if cfg.get("title"):
        ax.set_title(str(cfg["title"]))
    if with_legend:
        ax.legend(
            frameon=False, loc="upper center", ncol=int(cfg["legend_ncol"]),
            bbox_to_anchor=(0.5, float(cfg["legend_y"])), borderaxespad=0,
            handlelength=1.6, columnspacing=1.2,
        )
    return handles


def plot(
    summaries: dict[str, Path],
    out_stem: Path,
    style: dict[str, Any] | None = None,
) -> None:
    import matplotlib.pyplot as plt

    cfg = {**DEFAULT_STYLE, **(style or {})}
    _apply_fonts(cfg)
    fig, ax = plt.subplots(figsize=tuple(cfg["figsize"]))
    draw_connectivity(ax, summaries, cfg, with_legend=True)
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
    ap.add_argument("--ral-root", default="ral_v2")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    root = Path(args.ral_root)
    summaries = {
        oid: root / oid / "results" / "RAL_E01_g10gate_v1" / "e01_summary.json"
        for oid, _ in OBJECTS
    }
    plot(summaries, Path(args.output))


if __name__ == "__main__":
    main()
