"""Publication panels from the completed new-EBM fixed-pool alpha sweep.

Reads audited outputs only. Does not rerun inference or alter study results.
"""
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "ral_v2/alpha_e_new_ebm_g20_20261127"
OUT = ROOT / "paper/imgs/alpha_e_sensitivity_new_ebm_20261127"
RECORD = ROOT / "paper/updates/20261127_alpha_e_appendix"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    complete = json.loads((STUDY / "COMPLETE.json").read_text())
    assert complete["all_seven_objects_complete"]
    assert not complete["visual_review_pending"]
    for name in ("summary.json", "FINAL_AUDIT.json", "protocol.json"):
        assert sha(STUDY / name) == complete["exports"][name]
    summary = json.loads((STUDY / "summary.json").read_text())
    audit = json.loads((STUDY / "FINAL_AUDIT.json").read_text())
    assert summary["n_tasks"] == audit["n_pools"] == 261
    assert summary["n_candidates"] == 8091
    assert len(summary["objects"]) == 7
    assert audit["alpha32_rho_max_difference"] == 0
    alphas = np.asarray(summary["alphas"], dtype=float)
    assert alphas.tolist() == [4, 8, 16, 32, 64, 128, 256]
    for alpha in alphas[3:]:
        assert audit["counts"][str(alpha)]["top10_valid_hits"] == 217

    for font in Path("/usr/share/fonts/truetype/msttcorefonts").glob("Times_New_Roman*.ttf"):
        font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman"],
        "mathtext.fontset": "stix", "font.size": 14,
        "axes.titlesize": 14, "axes.labelsize": 14,
        "xtick.labelsize": 12, "ytick.labelsize": 12,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, axes = plt.subplots(1, 3, figsize=(7.12, 1.8), layout="constrained")
    panels = [
        ("rho_j", r"(a) Rank agreement", r"Spearman $\rho$", (.67, .815)),
        ("ap", "(b) AP", "AP", (.89, .966)),
        ("s10", "(c) Top-10", r"Hit rate $S_{10}$", (.82, .83)),
    ]
    data = {}
    for ax, (key, title, ylabel, limits) in zip(axes, panels):
        rows = [summary["macro"][str(a)] for a in alphas]
        mean = np.asarray([row[key] for row in rows])
        ci = np.asarray([row[key + "_ci95"] for row in rows])
        assert np.isfinite(mean).all() and np.isfinite(ci).all()
        assert np.all(ci[:, 0] <= mean) and np.all(mean <= ci[:, 1])
        if key != "s10":
            ax.fill_between(alphas, ci[:, 0], ci[:, 1], color="#3B6FA0", alpha=.17, linewidth=0)
        ax.plot(alphas, mean, "-o", color="#3B6FA0", lw=1.6, ms=4, zorder=3)
        ax.axvline(32, color=".35", linestyle="--", lw=1.1, zorder=2)
        if key == "s10":
            ceiling = summary["oracle_macro_ceilings"]["s10"]
            assert abs(mean[3] - ceiling) < 1e-12
        ax.set(xscale="log", xlabel=r"$\alpha_e$", ylabel=ylabel, title=title, ylim=limits)
        if key == "s10":
            ax.set_yticks([.82, .825, .83])
        ax.set_xticks(alphas, [f"{a:g}" for a in alphas])
        plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
        ax.minorticks_off()
        ax.grid(color=".88", linewidth=.55)
        ax.set_axisbelow(True)
        data[key] = {"mean": mean.tolist(), "ci95": ci.tolist(),
                     "ci_displayed": key != "s10", "ylim": list(limits)}
    for extension in ("pdf", "png"):
        fig.savefig(OUT.with_suffix("." + extension), dpi=300, bbox_inches="tight", pad_inches=.02)
    plt.close(fig)
    RECORD.mkdir(parents=True, exist_ok=True)
    (RECORD / "figure_data.json").write_text(json.dumps({
        "source": str(STUDY / "summary.json"),
        "source_sha256": sha(STUDY / "summary.json"),
        "source_audit_sha256": sha(STUDY / "FINAL_AUDIT.json"),
        "alphas": alphas.tolist(), "n_pools": 261, "n_candidates": 8091,
        "n_objects": 7, "means": "equal object weights",
        "layout": "Three horizontal panels in a single manuscript column. Native width 7.12 inches retained, typeset height approximately half of previous double-column figure.",
        "intervals": "5000 paired task-bootstrap resamples within each object",
        "interval_panels": ["rho_j", "ap"],
        "panels": data, "available_pool_ceiling": summary["oracle_macro_ceilings"]["s10"],
        "available_pool_ceiling_displayed": False,
        "plot_code_sha256": sha(Path(__file__)),
        "pdf_sha256": sha(OUT.with_suffix(".pdf")),
        "png_sha256": sha(OUT.with_suffix(".png")),
    }, indent=2) + "\n")
    print(OUT.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
