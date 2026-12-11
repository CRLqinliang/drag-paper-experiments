"""ESDP-CMA main curves: 3 objects, refinement R0 and repair R_pass."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

OBJECTS = (("bottle", "Bottle"), ("bunny", "Bunny"), ("big_screwer", "Pentagon"))
COLORS = {"bottle": "#1f77b4", "bunny": "#ff7f0e", "big_screwer": "#2ca02c"}


def _e03(oid: str):
    p = Path(f"ral_v2/{oid}/results/RAL_E03_matched_v3/plots/fig1_curves.json")
    b = json.loads(p.read_text())
    m = b["methods"]["cma_j_esdp"]
    return np.asarray(b["B"]), np.asarray(m["R0"]), np.asarray(m["R0_lo"]), np.asarray(m["R0_hi"])


def main() -> None:
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from PIL import Image

    from new_experiment.ral_v2.plot_e04_repair import curves_b, _load_rows

    for _p in (
        "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf",
        "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Bold.ttf",
    ):
        if Path(_p).is_file():
            font_manager.fontManager.addfont(_p)
    plt.rcParams.update({
        "font.family": "Times New Roman", "mathtext.fontset": "stix",
        "font.size": 16, "axes.labelsize": 16, "pdf.fonttype": 42,
    })
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11.2, 4.2))
    for oid, lab in OBJECTS:
        B, y, lo, hi = _e03(oid)
        mask = B <= 1.02
        ax0.plot(B[mask], y[mask], color=COLORS[oid], lw=2.2, label=lab)
        ax0.fill_between(B[mask], lo[mask], hi[mask], color=COLORS[oid], alpha=0.15)
    ax0.set_xlabel(r"$B$")
    ax0.set_ylabel(r"$R_0$")
    ax0.set_title("(a) Refinement ESDP-CMA")
    ax0.set_xlim(0, 1)
    ax0.grid(True, alpha=0.3)
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)
    ax0.legend(frameon=False)

    for oid, lab in OBJECTS:
        results = Path(f"ral_v2/{oid}/results/RAL_E04_scalar")
        rows = _load_rows(results)
        grid, cur = curves_b(rows, results, ["cma_j_esdp"], "repair_test")
        c = cur["cma_j_esdp"]
        mask = grid <= 1.02
        ax1.plot(grid[mask], c["R_pass"][mask], color=COLORS[oid], lw=2.2, label=lab)
        ax1.fill_between(grid[mask], c["R_pass_lo"][mask], c["R_pass_hi"][mask], color=COLORS[oid], alpha=0.15)
    ax1.set_xlabel(r"$B$")
    ax1.set_ylabel(r"$R_{\mathrm{pass}}$")
    ax1.set_title("(b) Repair ESDP-CMA")
    ax1.set_xlim(0, 1)
    ax1.grid(True, alpha=0.3)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False)

    stem = Path("paper/imgs/e03_e04_main/e03_e04_main")
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    Image.open(stem.with_suffix(".png")).convert("RGB").save(stem.with_suffix(".jpg"), quality=95)
    stem.with_suffix(".png").unlink()
    print("wrote", stem.with_suffix(".jpg"))


if __name__ == "__main__":
    main()
