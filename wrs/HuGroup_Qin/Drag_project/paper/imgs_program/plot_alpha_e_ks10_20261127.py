"""Draw the audited 4:4:32 Top10 retrieval sweep as one single-column panel."""
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "ral_v2/alpha_e_new_ebm_g20_20261127/ks10_dense_grid_v1"
OUT = ROOT / "paper/imgs/alpha_e_ks10_dense_grid_20261127"
RECORD = ROOT / "paper/updates/20261127_alpha_e_ks10_only"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    complete = json.loads((STUDY / "COMPLETE.json").read_text())
    assert complete["all_seven_objects_complete"] and complete["n_jobs"] == 261
    for name in ("protocol.json", "summary.json", "VERIFIED.json"):
        assert sha(STUDY / name) == complete["exports"][name]
    summary = json.loads((STUDY / "summary.json").read_text())
    assert summary["n_tasks"] == 261 and summary["n_candidates"] == 8091
    assert summary["K_s"] == 10 and len(summary["objects"]) == 7
    alphas = np.array(summary["alphas"])
    assert alphas.tolist() == list(range(4, 33, 4))
    means = np.array([summary["macro"][str(a)]["s10"] for a in alphas])
    assert np.all((.82 <= means) & (means <= .83)), "Expand the axis to show all measured values"
    for font in Path("/usr/share/fonts/truetype/msttcorefonts").glob("Times_New_Roman*.ttf"):
        font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"],
        "mathtext.fontset": "stix", "font.size": 7, "axes.linewidth": .55,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(3.5, 1.05))
    ax = fig.add_axes([.15, .29, .82, .66])
    ax.plot(alphas, means, "-o", color="#3B6FA0", lw=1.1, ms=3, zorder=3)
    ax.axvline(32, color=".4", linestyle="--", lw=.7, zorder=2)
    ax.set(xlim=(2.5, 33.5), ylim=(.82, .83))
    ax.set_xticks(alphas, [f"{a:g}" for a in alphas])
    ax.set_yticks([.82, .825, .83])
    ax.set_xlabel(r"$\alpha_e$", fontsize=7, labelpad=.5)
    ax.set_ylabel(r"Top-10 hit rate $S_{10}$", fontsize=7, labelpad=2)
    ax.tick_params(length=2, width=.5, pad=1.5, labelsize=6.5)
    ax.grid(color=".88", linewidth=.5)
    ax.set_axisbelow(True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT.with_suffix("." + ext), dpi=300)
    plt.close(fig)
    RECORD.mkdir(exist_ok=True)
    (RECORD / "figure_data.json").write_text(json.dumps({
        "source_summary_sha256": sha(STUDY / "summary.json"),
        "source_verified_sha256": sha(STUDY / "VERIFIED.json"),
        "alphas": alphas.tolist(), "means": means.tolist(),
        "hits": [summary["macro"][str(a)]["hits"] for a in alphas],
        "n_tasks": 261, "n_candidates": 8091, "K_s": 10,
        "aggregation": "equal object weights", "ylim": [.82, .83],
        "error_bars_or_shading": False, "ceiling_line_or_label": False,
        "single_column": True, "script_sha256": sha(Path(__file__)),
        "pdf_sha256": sha(OUT.with_suffix(".pdf")), "png_sha256": sha(OUT.with_suffix(".png")),
    }, indent=2) + "\n")
    print(OUT.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
