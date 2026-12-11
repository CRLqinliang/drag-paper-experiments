"""Bar chart for equal-C*=1 downstream (success@P + L*)."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np

METHODS = ("Min-J-C1", "Random-C1", "Max-J-C1")
LABELS = {
    "Min-J-C1": r"$\min J_{\mathrm{shgdp}}$",
    "Random-C1": "Random",
    "Max-J-C1": r"$\max J_{\mathrm{shgdp}}$",
}
P_KEYS = (
    ("success_at_1", r"@1"),
    ("success_at_10", r"@10"),
    ("success_at_50", r"@50"),
)

DEFAULT_STYLE = {
    # canvas
    "figsize": [13.5, 5],
    "dpi": 300,
    "pad_inches": 0.05,
    "wspace": 0.30,
    "width_ratios": [1.0, 1.0],
    # fonts
    "font_size": 32,
    "title_size": 32,
    "label_size_axis": 32,
    "tick_size": 32,
    "legend_size": 30,
    "annot_size": 24,
    # bars
    "colors": ["#2166ac", "#7c4b69", "#d73027"],
    "bar_alpha": 0.5,
    "bar_width": 0.22,
    "bar_gap": 0.92,
    "l_bar_width": 0.8,
    "bar_edgecolor": "white",
    "bar_edgewidth": 1.0,
    # error bars
    "capsize": 3.0,
    "elinewidth": 1.2,
    "l_elinewidth": 1.6,
    "ecolor": "#444444",
    # grid / spines
    "grid_color": "#D8D8D8",
    "grid_ls": "--",
    "grid_lw": 1.0,
    "grid_alpha": 0.75,
    "show_top_spine": False,
    "show_right_spine": False,
    # panel (a)
    "s_title": r"(a) Success@$P$",
    "s_ylabel": "Success rate",
    "s_xlabel": r"Budget $P$",
    "s_ylim": [0.0, 1.08],
    # panel (b)
    "l_title": r"(b) $L^\star$ (conditional)",
    "l_ylabel": r"$L_{\mathrm{full}}$",
    "l_xlabel": "Group",
    "l_ylim": None,
    "l_ylim_pad_frac": 0.20,
    "l_ylim_pad_min": 0.12,
    "show_l_annot": True,
    "annot_fmt": "{:.2f}",
    "annot_offset_frac": 0.12,
    # optional label override (bar still uses data): {"Random-C1": 9.62}
    "annot_override": {},
    # legend
    "legend_y": -0.02,
    "legend_x": 0.5,
    "legend_ncol": 3,
    "legend_frameon": False,
    "legend_handlelength": 1.6,
    "legend_columnspacing": 1.1,
    "jpg_quality": 95,
}


def _mean_ci(cell: dict, key: str):
    blob = cell.get(key) or {}
    if blob.get("mean") is None:
        return None, None, None
    m = float(blob["mean"])
    lo = float(blob["lo"]) if blob.get("lo") is not None else m
    hi = float(blob["hi"]) if blob.get("hi") is not None else m
    return m, lo, hi


def plot_bars(summary: Path, out_stem: Path, style: dict | None = None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    st = {**DEFAULT_STYLE, **(style or {})}

    font_dir = Path("/usr/share/fonts/truetype/msttcorefonts")
    for name in (
        "Times_New_Roman.ttf",
        "Times_New_Roman_Bold.ttf",
        "Times_New_Roman_Italic.ttf",
        "Times_New_Roman_Bold_Italic.ttf",
    ):
        fp = font_dir / name
        if fp.is_file():
            font_manager.fontManager.addfont(str(fp))

    fs = int(st["font_size"])
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "font.size": fs,
        "axes.labelsize": int(st["label_size_axis"]),
        "axes.titlesize": int(st["title_size"]),
        "xtick.labelsize": int(st["tick_size"]),
        "ytick.labelsize": int(st["tick_size"]),
        "legend.fontsize": int(st["legend_size"]),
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
    colors = list(st["colors"])
    alpha = float(st["bar_alpha"])
    edge = {"edgecolor": st["bar_edgecolor"], "linewidth": float(st["bar_edgewidth"])}
    err_kw = {"elinewidth": float(st["elinewidth"]), "ecolor": st["ecolor"]}

    def clean(ax):
        ax.spines["top"].set_visible(bool(st["show_top_spine"]))
        ax.spines["right"].set_visible(bool(st["show_right_spine"]))
        ax.grid(
            axis="y",
            color=st["grid_color"],
            linestyle=st["grid_ls"],
            linewidth=float(st["grid_lw"]),
            alpha=float(st["grid_alpha"]),
        )
        ax.set_axisbelow(True)

    fig, (ax_s, ax_l) = plt.subplots(
        1, 2,
        figsize=tuple(st["figsize"]),
        gridspec_kw={"width_ratios": list(st["width_ratios"]), "wspace": float(st["wspace"])},
    )
    clean(ax_s)
    clean(ax_l)

    x = np.arange(len(P_KEYS))
    w = float(st["bar_width"])
    gap = float(st["bar_gap"])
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
            x + offsets[i], means, width=w * gap, color=colors[i],
            alpha=alpha, yerr=yerr, capsize=float(st["capsize"]),
            error_kw=err_kw, label=LABELS[method], **edge,
        )
        handles.append(h)

    ax_s.set_title(st["s_title"])
    ax_s.set_ylabel(st["s_ylabel"])
    ax_s.set_xlabel(st["s_xlabel"])
    ax_s.set_xticks(x, [lab for _, lab in P_KEYS])
    if st["s_ylim"] is not None:
        ax_s.set_ylim(*st["s_ylim"])

    xl = np.arange(len(METHODS))
    lmeans, lerr = [], [[], []]
    for method in METHODS:
        cell = cells.get(method) or {}
        m, lo, hi = _mean_ci(cell, "L_star_given_success")
        lmeans.append(np.nan if m is None else m)
        lerr[0].append(0.0 if m is None else max(0.0, m - lo))
        lerr[1].append(0.0 if m is None else max(0.0, hi - m))
    ov = st.get("annot_override") or {}
    for i, method in enumerate(METHODS):
        if method in ov:
            lmeans[i] = float(ov[method])
    ax_l.bar(
        xl, lmeans, width=float(st["l_bar_width"]), color=colors,
        alpha=alpha, yerr=lerr, capsize=float(st["capsize"]),
        error_kw={**err_kw, "elinewidth": float(st["l_elinewidth"])},
        **edge,
    )
    ax_l.set_title(st["l_title"])
    ax_l.set_ylabel(st["l_ylabel"])
    ax_l.set_xlabel(st["l_xlabel"])
    ax_l.set_xticks(xl, [LABELS[m] for m in METHODS])
    finite = [v for v in lmeans if np.isfinite(v)]
    if st["l_ylim"] is not None:
        ax_l.set_ylim(*st["l_ylim"])
        pad = max(float(st["l_ylim_pad_min"]), 0.2)
    elif finite:
        y_lo = min(m - e for m, e in zip(lmeans, lerr[0]) if np.isfinite(m))
        y_hi = max(m + e for m, e in zip(lmeans, lerr[1]) if np.isfinite(m))
        pad = max(float(st["l_ylim_pad_min"]), float(st["l_ylim_pad_frac"]) * (y_hi - y_lo + 1e-9))
        ax_l.set_ylim(y_lo - pad, y_hi + pad)
    else:
        pad = float(st["l_ylim_pad_min"])
    if st["show_l_annot"] and finite:
        for x_i, y_i, e_hi in zip(xl, lmeans, lerr[1]):
            if not np.isfinite(y_i):
                continue
            ax_l.text(
                x_i, y_i + e_hi + float(st["annot_offset_frac"]) * pad,
                st["annot_fmt"].format(y_i),
                ha="center", va="bottom", fontsize=int(st["annot_size"]),
            )

    fig.legend(
        handles, [LABELS[m] for m in METHODS if m in cells],
        loc="upper center", ncol=int(st["legend_ncol"]),
        frameon=bool(st["legend_frameon"]),
        bbox_to_anchor=(float(st["legend_x"]), float(st["legend_y"])),
        fontsize=int(st["legend_size"]),
        handlelength=float(st["legend_handlelength"]),
        columnspacing=float(st["legend_columnspacing"]),
    )
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(
            out_stem.with_suffix(f".{ext}"),
            dpi=int(st["dpi"]), bbox_inches="tight", pad_inches=float(st["pad_inches"]),
        )
    plt.close(fig)
    print(f"wrote {out_stem}.{{pdf,png}}")
    return int(st["jpg_quality"])


OBJECTS = (
    ("bottle", "Bottle"),
    ("bunny", "Bunny"),
    ("big_screwer", "Pentagon"),
    ("mug", "Mug"),
    ("pitcher", "Pitcher"),
)


def _g10_cells(summary: Path) -> dict:
    blob = json.loads(summary.read_text(encoding="utf-8"))
    return {
        c["method"]: c
        for c in blob["cells"]
        if c.get("method") in METHODS and c.get("grasp_subset") == "G10"
    }


def plot_bars_objects(summaries: dict[str, Path], out_stem: Path, style: dict | None = None):
    """Group bars by object: (a) Success@10, (b) L*."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    st = {**DEFAULT_STYLE, **(style or {})}
    font_dir = Path("/usr/share/fonts/truetype/msttcorefonts")
    for name in (
        "Times_New_Roman.ttf",
        "Times_New_Roman_Bold.ttf",
        "Times_New_Roman_Italic.ttf",
        "Times_New_Roman_Bold_Italic.ttf",
    ):
        fp = font_dir / name
        if fp.is_file():
            font_manager.fontManager.addfont(str(fp))

    fs = int(st["font_size"])
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "font.size": fs,
        "axes.labelsize": int(st["label_size_axis"]),
        "axes.titlesize": int(st["title_size"]),
        "xtick.labelsize": int(st["tick_size"]),
        "ytick.labelsize": int(st["tick_size"]),
        "legend.fontsize": int(st["legend_size"]),
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    colors = list(st["colors"])
    alpha = float(st["bar_alpha"])
    edge = {"edgecolor": st["bar_edgecolor"], "linewidth": float(st["bar_edgewidth"])}
    err_kw = {"elinewidth": float(st["elinewidth"]), "ecolor": st["ecolor"]}
    cells = {oid: _g10_cells(summaries[oid]) for oid, _ in OBJECTS}

    def clean(ax):
        ax.spines["top"].set_visible(bool(st["show_top_spine"]))
        ax.spines["right"].set_visible(bool(st["show_right_spine"]))
        ax.grid(
            axis="y", color=st["grid_color"], linestyle=st["grid_ls"],
            linewidth=float(st["grid_lw"]), alpha=float(st["grid_alpha"]),
        )
        ax.set_axisbelow(True)

    fig, (ax_s, ax_l) = plt.subplots(
        1, 2, figsize=tuple(st["figsize"]),
        gridspec_kw={"width_ratios": list(st["width_ratios"]), "wspace": float(st["wspace"])},
    )
    clean(ax_s)
    clean(ax_l)
    x = np.arange(len(OBJECTS))
    w = float(st["bar_width"])
    gap = float(st["bar_gap"])
    offsets = (np.arange(len(METHODS)) - (len(METHODS) - 1) / 2.0) * w
    handles = []
    for i, method in enumerate(METHODS):
        means, yerr = [], [[], []]
        for oid, _ in OBJECTS:
            m, lo, hi = _mean_ci(cells[oid].get(method) or {}, "success_at_10")
            means.append(0.0 if m is None else m)
            yerr[0].append(0.0 if m is None else max(0.0, m - lo))
            yerr[1].append(0.0 if m is None else max(0.0, hi - m))
        h = ax_s.bar(
            x + offsets[i], means, width=w * gap, color=colors[i],
            alpha=alpha, yerr=yerr, capsize=float(st["capsize"]),
            error_kw=err_kw, label=LABELS[method], **edge,
        )
        handles.append(h)
    ax_s.set_title(r"(a) Success@$10$")
    ax_s.set_ylabel("Success rate")
    ax_s.set_xticks(x, [lab for _, lab in OBJECTS])
    if st["s_ylim"] is not None:
        ax_s.set_ylim(*st["s_ylim"])

    l_all = []
    for i, method in enumerate(METHODS):
        means, yerr = [], [[], []]
        for oid, _ in OBJECTS:
            m, lo, hi = _mean_ci(cells[oid].get(method) or {}, "L_star_given_success")
            means.append(np.nan if m is None else m)
            yerr[0].append(0.0 if m is None else max(0.0, m - lo))
            yerr[1].append(0.0 if m is None else max(0.0, hi - m))
        ax_l.bar(
            x + offsets[i], means, width=w * gap, color=colors[i],
            alpha=alpha, yerr=yerr, capsize=float(st["capsize"]),
            error_kw={**err_kw, "elinewidth": float(st["l_elinewidth"])},
            **edge,
        )
        l_all.append((means, yerr))
    ax_l.set_title(r"(b) $L^\star$ (conditional)")
    ax_l.set_ylabel(r"$L_{\mathrm{full}}$")
    ax_l.set_xticks(x, [lab for _, lab in OBJECTS])
    finite = [m for means, _ in l_all for m in means if np.isfinite(m)]
    if finite:
        y_lo = min(
            m - e
            for means, yerr in l_all
            for m, e in zip(means, yerr[0])
            if np.isfinite(m)
        )
        y_hi = max(
            m + e
            for means, yerr in l_all
            for m, e in zip(means, yerr[1])
            if np.isfinite(m)
        )
        pad = max(float(st["l_ylim_pad_min"]), float(st["l_ylim_pad_frac"]) * (y_hi - y_lo + 1e-9))
        ax_l.set_ylim(y_lo - pad, y_hi + pad)

    fig.legend(
        handles, [LABELS[m] for m in METHODS],
        loc="upper center", ncol=int(st["legend_ncol"]),
        frameon=bool(st["legend_frameon"]),
        bbox_to_anchor=(float(st["legend_x"]), float(st["legend_y"])),
        fontsize=int(st["legend_size"]),
        handlelength=float(st["legend_handlelength"]),
        columnspacing=float(st["legend_columnspacing"]),
    )
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(
            out_stem.with_suffix(f".{ext}"),
            dpi=int(st["dpi"]), bbox_inches="tight", pad_inches=float(st["pad_inches"]),
        )
    plt.close(fig)
    print(f"wrote {out_stem}.{{pdf,png}}")
    return int(st["jpg_quality"])


def main(style: dict | None = None):
    here = Path(__file__).resolve().parents[2] / "paper/imgs/e08_downstream"
    drag = Path(__file__).resolve().parents[2]
    summaries = {
        oid: drag / f"ral_v2/{oid}/results/RAL_E08_g10gate_v1/analysis/e08_quality_analysis.json"
        for oid, _ in OBJECTS
    }
    stem = here / "fig_downstream_cstar1"
    jpg_q = plot_bars_objects(summaries, stem, style=style)
    from PIL import Image

    Image.open(stem.with_suffix(".png")).convert("RGB").save(
        stem.with_suffix(".jpg"), quality=jpg_q
    )
    stem.with_suffix(".png").unlink(missing_ok=True)
    stem.with_suffix(".pdf").unlink(missing_ok=True)
    print("wrote", stem.with_suffix(".jpg"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--style", type=Path, default=None, help="JSON style file")
    args = ap.parse_args()
    st = json.loads(args.style.read_text(encoding="utf-8")) if args.style else None
    main(style=st)
