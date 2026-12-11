"""Table I → figure: mean ± object range over Bottle/Bunny/Pentagon."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np

from new_experiment.ral_v2.campaign import CAMPAIGN

OBJECTS = ("Bottle", "Bunny", "Pentagon", "Mug", "Pitcher")
SCORE_KEYS = (
    "Random",
    r"$J_{\mathrm{pos}}$",
    r"$J_{\mathrm{esdp}}^{-\beta}$",
    r"$J_{\mathrm{best}}$",
    r"$J_{\mathrm{esdp}}$",
)
METRIC_KEYS = ("rho", "tau", "ap", "s10", "z10", "g10")

DATA = {
    "Bottle": {
        "Random": dict(rho=0.001, tau=0.001, ap=0.829, s10=0.999, z10=0.874, g10=5.209),
        r"$J_{\mathrm{pos}}$": dict(rho=0.493, tau=0.368, ap=0.989, s10=1.000, z10=0.892, g10=4.924),
        r"$J_{\mathrm{esdp}}^{-\beta}$": dict(rho=0.609, tau=0.465, ap=0.988, s10=1.000, z10=0.892, g10=4.951),
        r"$J_{\mathrm{best}}$": dict(rho=0.496, tau=0.379, ap=0.978, s10=1.000, z10=0.892, g10=4.943),
        r"$J_{\mathrm{esdp}}$": dict(rho=0.699, tau=0.547, ap=0.978, s10=1.000, z10=0.892, g10=4.914),
    },
    "Bunny": {
        "Random": dict(rho=0.001, tau=0.001, ap=0.821, s10=0.982, z10=0.832, g10=5.231),
        r"$J_{\mathrm{pos}}$": dict(rho=0.475, tau=0.349, ap=0.955, s10=1.000, z10=0.833, g10=5.195),
        r"$J_{\mathrm{esdp}}^{-\beta}$": dict(rho=0.609, tau=0.467, ap=0.939, s10=1.000, z10=0.861, g10=5.024),
        r"$J_{\mathrm{best}}$": dict(rho=0.486, tau=0.369, ap=0.931, s10=1.000, z10=0.861, g10=5.064),
        r"$J_{\mathrm{esdp}}$": dict(rho=0.706, tau=0.558, ap=0.944, s10=1.000, z10=0.861, g10=5.020),
    },
    "Pentagon": {
        "Random": dict(rho=-0.002, tau=-0.001, ap=0.777, s10=0.998, z10=0.843, g10=5.376),
        r"$J_{\mathrm{pos}}$": dict(rho=0.489, tau=0.368, ap=0.979, s10=1.000, z10=0.861, g10=5.148),
        r"$J_{\mathrm{esdp}}^{-\beta}$": dict(rho=0.489, tau=0.381, ap=0.963, s10=1.000, z10=0.861, g10=5.159),
        r"$J_{\mathrm{best}}$": dict(rho=0.531, tau=0.411, ap=0.975, s10=1.000, z10=0.861, g10=5.179),
        r"$J_{\mathrm{esdp}}$": dict(rho=0.698, tau=0.570, ap=0.975, s10=1.000, z10=0.861, g10=5.138),
    },
    "Mug": {
        "Random": dict(rho=0.004, tau=0.003, ap=0.838, s10=1.000, z10=0.824, g10=4.740),
        r"$J_{\mathrm{pos}}$": dict(rho=0.588, tau=0.434, ap=0.983, s10=1.000, z10=0.861, g10=4.422),
        r"$J_{\mathrm{esdp}}^{-\beta}$": dict(rho=0.704, tau=0.553, ap=0.978, s10=1.000, z10=0.861, g10=4.467),
        r"$J_{\mathrm{best}}$": dict(rho=0.557, tau=0.429, ap=0.975, s10=1.000, z10=0.861, g10=4.458),
        r"$J_{\mathrm{esdp}}$": dict(rho=0.798, tau=0.646, ap=0.977, s10=1.000, z10=0.861, g10=4.435),
    },
    "Pitcher": {
        "Random": dict(rho=0.002, tau=0.002, ap=0.704, s10=0.977, z10=0.644, g10=6.884),
        r"$J_{\mathrm{pos}}$": dict(rho=0.598, tau=0.461, ap=0.948, s10=1.000, z10=0.694, g10=6.159),
        r"$J_{\mathrm{esdp}}^{-\beta}$": dict(rho=0.612, tau=0.479, ap=0.953, s10=1.000, z10=0.722, g10=6.061),
        r"$J_{\mathrm{best}}$": dict(rho=0.559, tau=0.436, ap=0.932, s10=1.000, z10=0.750, g10=5.958),
        r"$J_{\mathrm{esdp}}$": dict(rho=0.740, tau=0.605, ap=0.953, s10=1.000, z10=0.750, g10=5.906),
    },
}

def load_flat_data() -> dict | None:
    from new_experiment.ral_v2.campaign import CAMPAIGN, summary_path
    from new_experiment.ral_v2.objects import DISPLAY_NAMES, OBJECT_IDS
    p = summary_path("e02_paper_rank_summary", CAMPAIGN)
    if not p.is_file():
        p = summary_path("e02_rank_summary", CAMPAIGN)
    if not p.is_file():
        return None
    blob = json.loads(p.read_text())
    if blob.get("campaign") != CAMPAIGN:
        return None
    key_map = {
        "j_pos": r"$J_{\mathrm{pos}}$",
        "j_esdp_without_beta": r"$J_{\mathrm{esdp}}^{-\beta}$",
        "j_best": r"$J_{\mathrm{best}}$",
        "j_esdp": r"$J_{\mathrm{esdp}}$",
    }
    out = {}
    for oid in OBJECT_IDS:
        g20 = ((blob.get("objects") or {}).get(oid) or {}).get("G20") or {}
        methods = g20.get("methods") or {}
        if not methods:
            continue
        row = {}
        for src, dst in key_map.items():
            m = methods.get(src) or {}
            row[dst] = dict(
                rho=m.get("rho_j", m.get("rho")),
                tau=m.get("tau_j", m.get("tau")),
                ap=m.get("ap"),
                s10=m.get("s10"),
                z10=m.get("z10"),
                g10=m.get("g10"),
            )
        out[DISPLAY_NAMES[oid]] = row
    return out or None


DEFAULT_STYLE = {
    # canvas
    "figsize": [13.5, 7.0],
    "dpi": 300,
    "pad_inches": 0.05,
    "wspace": 0.28,
    "hspace": 0.42,
    "nrows": 2,
    "ncols": 3,
    # which metrics / scores to show (order = plot order)
    "metrics": ["rho", "tau", "ap", "s10", "z10", "g10"],
    "metric_titles": {
        "rho": r"(a) Spearman $\rho$ $\uparrow$",
        "tau": r"(b) Kendall $\tau_b$ $\uparrow$",
        "ap": r"(c) AP $\uparrow$",
        "s10": r"(d) $S_{10}$ $\uparrow$",
        "z10": r"(e) $Z_{10}$ $\uparrow$",
        "g10": r"(f) $G_{10}$ $\downarrow$",
    },
    "scores": list(SCORE_KEYS),
    "score_labels": None,  # None = use scores; or list of legend/tick labels
    # fonts
    "font_size": 16,
    "title_size": 16,
    "tick_size": 12,
    "title_pad": 6.0,
    # bars
    "score_colors": ["#2166ac", "#455b91", "#6a5077", "#8e465c", "#b33b42", "#d73027"],
    "bar_alpha": 0.75,
    "bar_width": 0.62,
    "bar_edgecolor": "white",
    "bar_edgewidth": 0.8,
    # error bars (mean ± min–max over objects)
    "show_error": True,
    "capsize": 4.0,
    "elinewidth": 1.2,
    "ecolor": "black",
    "error_mode": "minmax",  # minmax | std
    # grid / spines
    "grid": True,
    "grid_axis": "y",
    "grid_color": "#D8D8D8",
    "grid_ls": "--",
    "grid_lw": 0.9,
    "grid_alpha": 0.75,
    "show_top_spine": False,
    "show_right_spine": False,
    "show_left_spine": True,
    "show_bottom_spine": True,
    "spine_lw": 1.0,
    "spine_color": "black",
    # ticks
    "show_xticklabels": False,
    "xtick_rotation": 0,
    "xtick_ha": "center",
    "hide_xticks": False,
    "ytick_length": 3.5,
    "xtick_length": 3.5,
    # highlight proposed method (last score by default)
    "highlight_esdp": False,
    "highlight_index": -1,
    "hatch": "///",
    "hatch_edgecolor": None,  # None = same as bar color
    # y limits
    "ylim_pad_frac": 0.12,
    "ylim_skip_random_for": ["rho", "tau"],  # auto-zoom ignore Random
    "ylim": {k: None for k in METRIC_KEYS},
    # panel labels (a)(b)...
    "panel_labels": False,
    "panel_label_fmt": "({})",
    "panel_label_x": 0.02,
    "panel_label_y": 0.98,
    "panel_label_size": None,  # None = title_size
    # legend
    "show_legend": True,
    "legend_size": 14,
    "legend_x": 0.5,
    "legend_y": -0.06,
    "legend_ncol": 6,
    "legend_frameon": False,
    "legend_handlelength": 1.4,
    "legend_columnspacing": 1.0,
    "legend_handletextpad": 0.4,
    "jpg_quality": 95,
}


def _agg(key: str, scores: list[str], mode: str):
    means, yerr = [], [[], []]
    for s in scores:
        vals = np.asarray([DATA[o][s][key] for o in OBJECTS], dtype=float)
        m = float(vals.mean())
        means.append(m)
        if mode == "std":
            sd = float(vals.std(ddof=0))
            yerr[0].append(sd)
            yerr[1].append(sd)
        else:
            yerr[0].append(m - float(vals.min()))
            yerr[1].append(float(vals.max()) - m)
    return means, yerr


def plot_surrogate(out_stem: Path, style: dict | None = None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    st = {**DEFAULT_STYLE, **(style or {})}
    if "ylim" in (style or {}) and isinstance(style["ylim"], dict):
        st["ylim"] = {**DEFAULT_STYLE["ylim"], **style["ylim"]}
    if "metric_titles" in (style or {}) and isinstance(style["metric_titles"], dict):
        st["metric_titles"] = {**DEFAULT_STYLE["metric_titles"], **style["metric_titles"]}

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
        "axes.titlesize": int(st["title_size"]),
        "xtick.labelsize": int(st["tick_size"]),
        "ytick.labelsize": int(st["tick_size"]),
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    metrics = list(st["metrics"])
    scores = list(st["scores"])
    titles = st["metric_titles"]
    labels = st["score_labels"] or scores
    colors = list(st["score_colors"])
    if len(colors) < len(scores):
        colors = (colors * ((len(scores) // len(colors)) + 1))[: len(scores)]

    nrows, ncols = int(st["nrows"]), int(st["ncols"])
    fig, axes = plt.subplots(nrows, ncols, figsize=tuple(st["figsize"]))
    axes = np.atleast_1d(axes).ravel()
    fig.subplots_adjust(wspace=float(st["wspace"]), hspace=float(st["hspace"]))
    x = np.arange(len(scores))
    err_kw = {"elinewidth": float(st["elinewidth"]), "ecolor": st["ecolor"]}
    ylim_map = dict(st.get("ylim") or {})
    hi = int(st["highlight_index"])
    if hi < 0:
        hi = len(scores) + hi

    for i, key in enumerate(metrics):
        ax = axes[i]
        for side, show in (
            ("top", st["show_top_spine"]),
            ("right", st["show_right_spine"]),
            ("left", st["show_left_spine"]),
            ("bottom", st["show_bottom_spine"]),
        ):
            ax.spines[side].set_visible(bool(show))
            if show:
                ax.spines[side].set_linewidth(float(st["spine_lw"]))
                ax.spines[side].set_color(st["spine_color"])
        if st["grid"]:
            ax.grid(
                axis=st["grid_axis"], color=st["grid_color"], linestyle=st["grid_ls"],
                linewidth=float(st["grid_lw"]), alpha=float(st["grid_alpha"]),
            )
        ax.set_axisbelow(True)
        means, yerr = _agg(key, scores, st["error_mode"])
        bar_kw = dict(
            width=float(st["bar_width"]), color=colors[: len(scores)],
            alpha=float(st["bar_alpha"]), edgecolor=st["bar_edgecolor"],
            linewidth=float(st["bar_edgewidth"]),
        )
        if st["show_error"]:
            bar_kw.update(yerr=yerr, capsize=float(st["capsize"]), error_kw=err_kw)
        bars = ax.bar(x, means, **bar_kw)
        if st["highlight_esdp"] and 0 <= hi < len(bars):
            bars[hi].set_hatch(st["hatch"])
            ec = st["hatch_edgecolor"] or colors[hi]
            bars[hi].set_edgecolor(ec)
        ax.set_title(titles.get(key, key), pad=float(st["title_pad"]))
        ax.set_xticks(x)
        ax.tick_params(axis="x", length=0.0 if st["hide_xticks"] else float(st["xtick_length"]))
        ax.tick_params(axis="y", length=float(st["ytick_length"]))
        if st.get("show_xticklabels", False):
            ax.set_xticklabels(
                labels, rotation=float(st["xtick_rotation"]), ha=st["xtick_ha"],
            )
        else:
            ax.set_xticklabels([])

        manual = ylim_map.get(key)
        if manual is not None:
            ax.set_ylim(*manual)
        else:
            lo = min(m - e for m, e in zip(means, yerr[0]))
            hi_y = max(m + e for m, e in zip(means, yerr[1]))
            skip = set(st.get("ylim_skip_random_for") or [])
            if key in skip and len(means) > 1 and max(means[1:]) > 0.2:
                lo = min(m - e for m, e in zip(means[1:], yerr[0][1:]))
            pad = float(st["ylim_pad_frac"]) * (hi_y - lo + 1e-9)
            ax.set_ylim(lo - pad, hi_y + pad)

        if st["panel_labels"]:
            lab = st["panel_label_fmt"].format(chr(ord("a") + i))
            psz = st["panel_label_size"] or st["title_size"]
            ax.text(
                float(st["panel_label_x"]), float(st["panel_label_y"]), lab,
                transform=ax.transAxes, ha="left", va="top",
                fontsize=int(psz), fontweight="bold",
            )

    for j in range(len(metrics), len(axes)):
        axes[j].set_visible(False)

    if st["show_legend"]:
        handles = []
        for i in range(len(scores)):
            hatch = st["hatch"] if (st["highlight_esdp"] and i == hi) else None
            ec = (st["hatch_edgecolor"] or colors[i]) if hatch else st["bar_edgecolor"]
            handles.append(
                plt.Rectangle(
                    (0, 0), 1, 1, facecolor=colors[i], alpha=float(st["bar_alpha"]),
                    edgecolor=ec, hatch=hatch,
                )
            )
        fig.legend(
            handles, labels, loc="upper center", ncol=int(st["legend_ncol"]),
            frameon=bool(st["legend_frameon"]),
            bbox_to_anchor=(float(st["legend_x"]), float(st["legend_y"])),
            fontsize=int(st["legend_size"]),
            handlelength=float(st["legend_handlelength"]),
            columnspacing=float(st["legend_columnspacing"]),
            handletextpad=float(st["legend_handletextpad"]),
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
    live = load_flat_data()
    if not live:
        print("skip: no paired_flat_v1 e02 summary")
        return
    DATA.clear()
    DATA.update(live)
    here = Path(__file__).resolve().parents[2] / "paper/imgs" / CAMPAIGN / "e02_surrogate"
    stem = here / "fig_surrogate_table"
    q = plot_surrogate(stem, style=style)
    from PIL import Image

    Image.open(stem.with_suffix(".png")).convert("RGB").save(
        stem.with_suffix(".jpg"), quality=q
    )
    stem.with_suffix(".png").unlink(missing_ok=True)
    stem.with_suffix(".pdf").unlink(missing_ok=True)
    print("wrote", stem.with_suffix(".jpg"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--style", type=Path, default=None)
    args = ap.parse_args()
    st = json.loads(args.style.read_text(encoding="utf-8")) if args.style else None
    main(style=st)
