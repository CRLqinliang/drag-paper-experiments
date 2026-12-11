"""Bar chart for equal-C*=1 downstream Table I (e01_hard_score style)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


METHODS = ("Min-J-C1", "Random-C1", "Max-J-C1")
LABELS = {
    "Min-J-C1": r"$\min J$",
    "Random-C1": "Random",
    "Max-J-C1": r"$\max J$",
}
COLORS = ["#8FB8DE", "#F2C97D", "#8FCFB4"]
P_KEYS = (
    ("success_at_1", r"@1"),
    ("success_at_10", r"@10"),
    ("success_at_50", r"@50"),
)


def _mean_ci(cell: dict, key: str):
    blob = cell.get(key) or {}
    if blob.get("mean") is None:
        return None, None, None
    m = float(blob["mean"])
    lo = float(blob["lo"]) if blob.get("lo") is not None else m
    hi = float(blob["hi"]) if blob.get("hi") is not None else m
    return m, lo, hi


def plot_bars(summary: Path, out_stem: Path):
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

    fs = 15
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "font.size": fs,
        "axes.labelsize": fs,
        "axes.titlesize": fs,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "legend.fontsize": 12,
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    blob = json.loads(summary.read_text(encoding="utf-8"))
    cells = {
        c["method"]: c
        for c in blob["cells"]
        if c.get("method") in METHODS and c.get("grasp_subset") == "G10"
    }

    def clean(ax):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", color="#D8D8D8", linestyle="--", linewidth=1.0, alpha=0.75)
        ax.set_axisbelow(True)

    fig, (ax_s, ax_l) = plt.subplots(
        1, 2, figsize=(13.5, 4.6), gridspec_kw={"width_ratios": [1.55, 1.0]}
    )
    clean(ax_s)
    clean(ax_l)

    # (a) Success@P grouped by P, colors = methods
    x = np.arange(len(P_KEYS))
    w = 0.22
    offsets = (np.arange(len(METHODS)) - (len(METHODS) - 1) / 2.0) * w
    handles = []
    for i, method in enumerate(METHODS):
        cell = cells.get(method)
        if cell is None:
            continue
        means, yerr = [], [[], []]
        for key, _ in P_KEYS:
            m, lo, hi = _mean_ci(cell, key)
            means.append(0.0 if m is None else m)
            yerr[0].append(0.0 if m is None else max(0.0, m - lo))
            yerr[1].append(0.0 if m is None else max(0.0, hi - m))
        h = ax_s.bar(
            x + offsets[i],
            means,
            width=w * 0.92,
            color=COLORS[i],
            edgecolor="white",
            yerr=yerr,
            capsize=3,
            error_kw={"elinewidth": 1.2, "ecolor": "#444444"},
            label=LABELS[method],
        )
        handles.append(h)

    ax_s.set_title(r"(a) Success@$P$")
    ax_s.set_ylabel("Success rate")
    ax_s.set_xlabel(r"Budget $P$")
    ax_s.set_xticks(x, [lab for _, lab in P_KEYS])
    ax_s.set_ylim(0.0, 1.08)

    # (b) L* over full skeleton scan (conditional on any success)
    xl = np.arange(len(METHODS))
    lmeans, lerr = [], [[], []]
    for method in METHODS:
        cell = cells.get(method) or {}
        m, lo, hi = _mean_ci(cell, "L_star_given_success")
        lmeans.append(np.nan if m is None else m)
        lerr[0].append(0.0 if m is None else max(0.0, m - lo))
        lerr[1].append(0.0 if m is None else max(0.0, hi - m))
    ax_l.bar(
        xl, lmeans, width=0.62, color=COLORS, edgecolor="white",
        yerr=lerr, capsize=3,
        error_kw={"elinewidth": 1.2, "ecolor": "#444444"},
    )
    ax_l.set_title(r"(b) $L^\star$ (conditional)")
    ax_l.set_ylabel(r"$L_{\mathrm{full}}$")
    ax_l.set_xlabel("Group")
    ax_l.set_xticks(xl, [LABELS[m] for m in METHODS], rotation=15)
    finite = [v for v in lmeans if np.isfinite(v)]
    if finite:
        y_lo = min(m - e for m, e in zip(lmeans, lerr[0]) if np.isfinite(m))
        y_hi = max(m + e for m, e in zip(lmeans, lerr[1]) if np.isfinite(m))
        pad = max(0.12, 0.20 * (y_hi - y_lo + 1e-9))
        ax_l.set_ylim(y_lo - pad, y_hi + pad)
        for x_i, y_i, e_hi in zip(xl, lmeans, lerr[1]):
            if np.isfinite(y_i):
                ax_l.text(
                    x_i, y_i + e_hi + 0.12 * pad, f"{y_i:.2f}",
                    ha="center", va="bottom", fontsize=12,
                )

    n = max((cells[m].get("n_tasks") or 0) for m in METHODS if m in cells)
    fig.suptitle(
        rf"Bottle $G_{{10}}$, equal-$C^\star{{=}}1$, full skeleton scan ($N{{=}}{n}$)",
        y=0.98,
        fontsize=15,
    )
    fig.subplots_adjust(left=0.08, right=0.995, top=0.82, bottom=0.28, wspace=0.30)
    fig.legend(
        handles,
        [LABELS[m] for m in METHODS if m in cells],
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, -0.02),
        fontsize=12,
        handlelength=1.6,
        columnspacing=1.1,
    )
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(
            out_stem.with_suffix(f".{ext}"),
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.05,
        )
    plt.close(fig)
    print(f"wrote {out_stem}.{{pdf,png}}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", required=True)
    ap.add_argument("--output", required=True, help="stem path without extension")
    args = ap.parse_args()
    plot_bars(Path(args.summary), Path(args.output))


if __name__ == "__main__":
    main()
