"""Reformat the audited dense-C0 heatmaps without rerunning the experiment."""
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "ral_v2/fig9_dense_c0_sensitivity_20261127"
OUT = ROOT / "paper/imgs/discretization_dense_c0_sensitivity_20261127"
RECORD = ROOT / "paper/updates/20261127_fig9_flat_yellow"
# Original published PDF: 249.472 x 98.3995 points. Keep width, halve height.
WIDTH_PT = 249.472
HEIGHT_PT = 98.3995 / 2


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    done = json.loads((STUDY / "COMPLETE.json").read_text())
    for name in ("summary.json", "protocol.json"):
        assert sha(STUDY / name) == done["exports"][name]
    summary = json.loads((STUDY / "summary.json").read_text())
    protocol = json.loads((STUDY / "protocol.json").read_text())
    verified = json.loads((STUDY / "VERIFIED.json").read_text())
    assert verified["summary_sha256"] == sha(STUDY / "summary.json")
    assert verified["all_sample_collisions_rechecked"]
    assert summary["n_tasks"] == 30 and summary["n_evaluations"] == 750
    assert summary["dense_reference_all_passed"]
    aa, tt = protocol["alpha"], protocol["tau_deg"]
    assert len(aa) == len(tt) == 5
    j0 = int(np.argmin(abs(np.asarray(aa) - 1)))
    i0 = int(np.argmin(abs(np.asarray(tt) - np.rad2deg(.3))))
    assert aa[j0] == 1 and tt[i0] == 17.5
    panels = []
    for key in ("R0", "mean_c_star"):
        panels.append(np.array([[next(row[key] for row in summary["grid"]
                                      if row["alpha"] == a and row["tau_joint_deg"] == t)
                                 for a in aa] for t in tt], dtype=float))

    for font in Path("/usr/share/fonts/truetype/msttcorefonts").glob("Times_New_Roman*.ttf"):
        font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"],
                         "mathtext.fontset": "stix", "font.size": 6,
                         "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.linewidth": .45})
    fig = plt.figure(figsize=(WIDTH_PT / 72, HEIGHT_PT / 72))
    for x0, z, title in zip((.09, .58), panels,
                            ("(a) Zero-release rate", r"(b) Mean $C^\star$")):
        ax = fig.add_axes([x0, .235, .325, .57])
        im = ax.imshow(z, origin="lower", aspect="auto", cmap="RdBu_r", alpha=.65,
                       vmin=0, vmax=1)
        ax.set_xticks(range(5), [f"{x:g}" for x in aa], fontsize=5.2)
        ax.set_yticks(range(5), [f"{x:g}" for x in tt], fontsize=5.2)
        ax.tick_params(length=1, pad=.5, width=.4)
        ax.set_xlabel(r"$\eta$", fontsize=6, labelpad=.1)
        ax.set_ylabel(r"$\Delta q_{\max}$ (deg)", fontsize=6, labelpad=.3)
        ax.set_title(title, fontsize=6.2, pad=1.5)
        for i in range(5):
            for j in range(5):
                label = "--" if not np.isfinite(z[i, j]) else f"{z[i, j]:.2f}"
                ax.text(j, i, label, ha="center", va="center", color="white", fontsize=5.2)
        ax.add_patch(Rectangle((j0 - .5, i0 - .5), 1, 1, fill=False,
                               edgecolor="#FFD400", linewidth=1.0, zorder=5))
        cax = fig.add_axes([x0 + .34, .235, .014, .57])
        bar = fig.colorbar(im, cax=cax, ticks=[0, .5, 1])
        bar.ax.tick_params(labelsize=5.2, length=1, pad=.7, width=.4)
        bar.outline.set_linewidth(.4)
    for ext in ("pdf", "png"):
        fig.savefig(OUT.with_suffix("." + ext), dpi=300)
    plt.close(fig)
    RECORD.mkdir(exist_ok=True)
    (RECORD / "figure9_data.json").write_text(json.dumps({
        "source_summary_sha256": sha(STUDY / "summary.json"),
        "source_protocol_sha256": sha(STUDY / "protocol.json"),
        "source_verified_sha256": sha(STUDY / "VERIFIED.json"),
        "grid_eta": aa, "grid_tau_deg": tt, "R0": panels[0].tolist(),
        "mean_c_star": panels[1].tolist(), "default_joint_step_rad": .3,
        "outlined_cell": {"column": j0, "row": i0, "eta": aa[j0],
                          "tau_deg": tt[i0], "meaning": "nearest grid cell to default"},
        "stars": False, "cell_value_color": "white", "border_color": "#FFD400",
        "original_size_pt": [WIDTH_PT, 2 * HEIGHT_PT],
        "new_size_pt": [WIDTH_PT, HEIGHT_PT],
        "script_sha256": sha(Path(__file__)), "pdf_sha256": sha(OUT.with_suffix(".pdf")),
        "png_sha256": sha(OUT.with_suffix(".png")),
    }, indent=2) + "\n")
    print(OUT.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
