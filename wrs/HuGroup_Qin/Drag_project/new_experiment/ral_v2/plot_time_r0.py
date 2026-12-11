"""Bottle Time-R0: refinement and repair, ESDP vs Hard. Seed min-max shade."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

from new_experiment.paths import DRAG_PROJECT_ROOT
from new_experiment.ral_v2.campaign import CAMPAIGN, opt_dir
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT

HS = (10, 30, 60, 110)
C_ESDP = "#C43C3C"
C_HARD = "#3A8FB7"


def _rows(base: Path):
    return [json.loads(l) for l in (base / "trials.jsonl").read_text().splitlines() if l.strip()]


def _curve(kind: str, method: str, split: str) -> dict:
    base = opt_dir("bottle", "G20", kind, CAMPAIGN)
    by = {s: {h: [] for h in HS} for s in (0, 1, 2)}
    rt = {s: {h: [] for h in HS} for s in (0, 1, 2)}
    for r in _rows(base):
        if r.get("method") != method or r.get("split") != split:
            continue
        p = base / (r.get("candidate_json") or "")
        if not p.is_file():
            continue
        b = json.loads(p.read_text())
        ch, cr = b.get("curve_h") or {}, b.get("curve_runtime") or {}
        ixh = {int(h): i for i, h in enumerate(ch.get("H") or [])}
        ixr = {int(h): i for i, h in enumerate(cr.get("H") or [])}
        if any(h not in ixh or h not in ixr for h in HS):
            continue
        s = int(r["seed"])
        for h in HS:
            by[s][h].append(float(ch["R0"][ixh[h]]))
            rt[s][h].append(float(cr["runtime_s"][ixr[h]]))
    r0s = {h: [float(np.mean(by[s][h])) for s in (0, 1, 2)] for h in HS}
    rts = {h: [float(np.mean(rt[s][h])) for s in (0, 1, 2)] for h in HS}
    return {
        "H": list(HS),
        "R0": [float(np.mean(r0s[h])) for h in HS],
        "R0_lo": [float(min(r0s[h])) for h in HS],
        "R0_hi": [float(max(r0s[h])) for h in HS],
        "runtime": [float(np.mean(rts[h])) for h in HS],
        "n_seed": 3,
    }


def _style():
    for name in ("Times_New_Roman.ttf", "Times_New_Roman_Bold.ttf"):
        p = Path("/usr/share/fonts/truetype/msttcorefonts") / name
        if p.is_file():
            font_manager.fontManager.addfont(str(p))
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8.5,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 6.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.6,
    })


def _line(ax, blob, color, label, ls="-", label_above=True):
    x = np.asarray([0, *blob["runtime"]], float)
    y = np.asarray([0, *blob["R0"]], float)
    lo = np.asarray([0, *blob["R0_lo"]], float)
    hi = np.asarray([0, *blob["R0_hi"]], float)
    ax.fill_between(x, lo, hi, color=color, alpha=0.18, lw=0, zorder=1)
    ax.plot(x, y, color=color, ls=ls, lw=1.25, zorder=2)
    ax.plot(x[1:], y[1:], "o", color=color, ms=3.5, label=label,
            markeredgecolor="white", markeredgewidth=0.35, zorder=3)
    dy = 6 if label_above else -9
    for h, xx, yy in zip(blob["H"], x[1:], y[1:]):
        ax.annotate(str(h), (xx, yy), textcoords="offset points",
                    xytext=(1, dy), fontsize=6.0, color=color,
                    weight="bold" if h == 10 else "normal")


def main():
    soft = _curve("refinement", "cma_j_esdp", "refinement_test")
    hard = _curve("refinement", "cma_hard", "refinement_test")
    rep = _curve("repair", "cma_j_esdp", "repair_test")
    rep_hard = _curve("repair", "cma_hard", "repair_test")
    blob = {"refine_esdp": soft, "refine_hard": hard, "repair_esdp": rep, "repair_hard": rep_hard}
    out = DRAG_PROJECT_ROOT / "paper" / "imgs" / "e03_time_r0"
    out.mkdir(parents=True, exist_ok=True)
    (out / "time_r0.json").write_text(json.dumps(blob, indent=2))
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.55), sharex=True, sharey=True)
    _line(axes[0], soft, C_ESDP, r"ESDP-CMA")
    _line(axes[0], hard, C_HARD, r"Hard CMA", ls="--", label_above=False)
    _line(axes[1], rep, C_ESDP, r"ESDP-CMA")
    _line(axes[1], rep_hard, C_HARD, r"Hard CMA", ls="--", label_above=False)
    for ax, title in zip(axes, (r"(a)  Refinement", r"(b)  Repair")):
        ax.set_title(title, loc="left", pad=1)
        ax.set_xlim(0, 290)
        ax.set_ylim(0, 0.60)
        ax.set_xticks([0, 100, 200])
        ax.set_yticks([0, 0.25, 0.50])
        ax.yaxis.grid(True, color="0.88", lw=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(length=2.5, width=0.5)
    axes[0].set_ylabel(r"$R_0$")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, loc="upper center", ncol=2,
               bbox_to_anchor=(0.5, 1.02), columnspacing=0.8,
               handlelength=1.1, handletextpad=0.25)
    fig.supxlabel(r"Mean $T_{\mathrm{opt}}$ (s)", y=0.01, fontsize=8)
    fig.subplots_adjust(left=0.13, right=0.99, bottom=0.25, top=0.80, wspace=0.14)
    fig.savefig(out / "time_r0.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out / "time_r0.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(json.dumps(blob, indent=2))


if __name__ == "__main__":
    main()
