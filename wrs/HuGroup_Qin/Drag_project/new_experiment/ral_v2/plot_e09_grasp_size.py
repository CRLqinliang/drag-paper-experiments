"""E09: grasp-set size, three panels (connectivity / rates / time)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT

OBJECTS = (("bottle", "Bottle"), ("bunny", "Bunny"), ("big_screwer", "Pentagon"))
SUBSETS = ("G10", "G20", "G30", "G40")
SIZES = (10, 20, 30, 40)
COLORS = {"bottle": "#1f77b4", "bunny": "#ff7f0e", "big_screwer": "#2ca02c"}
CONN = (
    ("in_zero", "out_zero", r"$C^\star=0$", "#0072B2"),
    ("in_mid", "out_mid", r"$0<C^\star<\infty$", "#009E73"),
    ("in_fail", "out_fail", r"$C^\star=\infty$", "#E41A1C"),
)


def _load(oid: str) -> dict | None:
    p = RAL_V2_ROOT / oid / "results" / "e09_grasp_size" / "e09_summary.json"
    if not p.is_file():
        return None
    return json.loads(p.read_text())


def _series(summaries: dict[str, dict], key: str) -> np.ndarray:
    rows = []
    for oid, _ in OBJECTS:
        blob = summaries.get(oid)
        if blob is None:
            continue
        rows.append([
            (blob["by_subset"].get(s) or {}).get(key)
            for s in SUBSETS
        ])
    return np.asarray(rows, dtype=np.float64)


def _mean_minmax(mat: np.ndarray):
    if mat.size == 0:
        return np.full(len(SUBSETS), np.nan), np.full(len(SUBSETS), np.nan), np.full(len(SUBSETS), np.nan)
    return mat.mean(0), mat.min(0), mat.max(0)


def plot(out_stem: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from PIL import Image

    for name in (
        "Times_New_Roman.ttf",
        "Times_New_Roman_Bold.ttf",
    ):
        p = Path("/usr/share/fonts/truetype/msttcorefonts") / name
        if p.is_file():
            font_manager.fontManager.addfont(str(p))
    plt.rcParams.update({
        "font.family": "Times New Roman",
        "mathtext.fontset": "stix",
        "font.size": 13,
        "axes.labelsize": 13,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    summaries = {oid: _load(oid) for oid, _ in OBJECTS}
    summaries = {k: v for k, v in summaries.items() if v is not None}
    x = np.asarray(SIZES, dtype=np.float64)
    fig, axs = plt.subplots(1, 3, figsize=(11.2, 3.6))

    ax = axs[0]
    for in_k, out_k, lab, color in CONN:
        yin, lo, hi = _mean_minmax(_series(summaries, in_k))
        yout, lo2, hi2 = _mean_minmax(_series(summaries, out_k))
        ax.plot(x, yin, ls="--", color=color, lw=2.0, marker="o", ms=5, label=lab + " in")
        ax.plot(x, yout, ls="-", color=color, lw=2.0, marker="s", ms=5, label=lab + " out")
    ax.set_title(r"(a) Connectivity")
    ax.set_xlabel(r"$|\mathcal{G}|$")
    ax.set_ylabel("Rate")
    ax.set_xticks(SIZES)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="best")

    ax = axs[1]
    for oid, lab in OBJECTS:
        blob = summaries.get(oid)
        if blob is None:
            continue
        rref = [blob["by_subset"].get(s, {}).get("R_ref") for s in SUBSETS]
        rrep = [blob["by_subset"].get(s, {}).get("R_repair") for s in SUBSETS]
        ax.plot(x, rref, color=COLORS[oid], lw=2.0, marker="o", ms=5, label=lab + r" $R_{\mathrm{ref}}$")
        ax.plot(x, rrep, color=COLORS[oid], lw=2.0, ls="--", marker="s", ms=5, label=lab + r" $R_{\mathrm{repair}}$")
    ax.set_title(r"(b) $R_{\mathrm{ref}}$, $R_{\mathrm{repair}}$")
    ax.set_xlabel(r"$|\mathcal{G}|$")
    ax.set_ylabel("Rate")
    ax.set_xticks(SIZES)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="best")

    ax = axs[2]
    for oid, lab in OBJECTS:
        blob = summaries.get(oid)
        if blob is None:
            continue
        t = [blob["by_subset"].get(s, {}).get("mean_opt_time_s") for s in SUBSETS]
        ax.plot(x, t, color=COLORS[oid], lw=2.0, marker="o", ms=5, label=lab)
    ax.set_title(r"(c) Conditional opt. time")
    ax.set_xlabel(r"$|\mathcal{G}|$")
    ax.set_ylabel("Mean opt. time (s)")
    ax.set_xticks(SIZES)
    ax.grid(True, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=9)

    fig.tight_layout()
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    Image.open(out_stem.with_suffix(".png")).convert("RGB").save(
        out_stem.with_suffix(".jpg"), quality=95,
    )
    out_stem.with_suffix(".png").unlink()
    print("wrote", out_stem.with_suffix(".jpg"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--output",
        default=str(Path("paper/imgs/e09_grasp_size/e09_grasp_size")),
    )
    args = ap.parse_args()
    plot(Path(args.output))


if __name__ == "__main__":
    main()
