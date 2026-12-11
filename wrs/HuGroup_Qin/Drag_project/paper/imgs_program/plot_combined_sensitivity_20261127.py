"""Two-row figure of the audited discretization and fixed-pool gate sweeps."""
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
DISCRETIZATION = ROOT / "ral_v2/fig9_dense_c0_sensitivity_20261127"
GATE = ROOT / "ral_v2/alpha_e_new_ebm_g20_20261127/ks10_dense_grid_v1"
OUT = ROOT / "paper/imgs/parameter_sensitivity_combined_20261127"
RECORD = ROOT / "paper/updates/20261127_combined_sensitivity"
WIDTH = 249.472 / 72
HEATMAP_HEIGHT = 98.3995 / 144
CURVE_HEIGHT = 1.05 / 2
GAP = .09
HEADER = .13
HEIGHT = CURVE_HEIGHT + GAP + HEATMAP_HEIGHT + HEADER
HEIGHT_SCALE = 1.25


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    heat_record = ROOT / "paper/updates/20261127_fig9_flat_yellow/figure9_data.json"
    gate_record = ROOT / "paper/updates/20261127_alpha_e_ks10_only/figure_data.json"
    source9, source10 = read(heat_record), read(gate_record)
    for source, study in [(source9, DISCRETIZATION), (source10, GATE)]:
        complete = read(study / "COMPLETE.json")
        assert sha(study / "summary.json") == source["source_summary_sha256"]
        assert sha(study / "summary.json") == complete["exports"]["summary.json"]
        assert sha(study / "VERIFIED.json") == source["source_verified_sha256"]
    summary9, summary10 = read(DISCRETIZATION / "summary.json"), read(GATE / "summary.json")
    metric_dir = GATE / "metrics_all_v1"
    metric_complete = read(metric_dir / "COMPLETE.json")
    for name, expected in metric_complete["exports"].items():
        assert sha(metric_dir / name) == expected
    metrics = read(metric_dir / "summary.json")
    aa, tt = source9["grid_eta"], source9["grid_tau_deg"]
    heatmaps = [np.asarray(source9[k], float) for k in ("R0", "mean_c_star")]
    for key, z in zip(("R0", "mean_c_star"), heatmaps):
        for i, tau in enumerate(tt):
            for j, eta in enumerate(aa):
                assert z[i, j] == next(row[key] for row in summary9["grid"]
                    if row["alpha"] == eta and row["tau_joint_deg"] == tau)
    alphas = np.asarray(source10["alphas"])
    means = np.asarray(source10["means"])
    assert alphas.tolist() == list(range(4, 33, 4))
    for alpha, mean in zip(alphas, means):
        assert mean == summary10["macro"][str(alpha)]["s10"]
    assert summary9["n_tasks"] == 30 and summary9["n_evaluations"] == 750
    assert summary10["n_tasks"] == 261 and summary10["K_s"] == 10
    assert metrics["alphas"] == alphas.tolist()
    assert [metrics["macro"][str(float(a))]["s10"] for a in alphas] == means.tolist()
    assert np.all((means >= .82) & (means <= .83))
    for font in Path("/usr/share/fonts/truetype/msttcorefonts").glob("Times_New_Roman*.ttf"):
        font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"],
        "mathtext.fontset": "stix", "font.size": 6, "axes.linewidth": .45,
        "pdf.fonttype": 42, "ps.fonttype": 42})
    fig = plt.figure(figsize=(WIDTH, HEIGHT * HEIGHT_SCALE))
    heat_base = CURVE_HEIGHT + GAP
    fig.text(.02, 1 - .02 / HEIGHT, "(a) Discretization sensitivity",
             fontsize=7, ha="left", va="top")
    j0, i0 = source9["outlined_cell"]["column"], source9["outlined_cell"]["row"]
    for x0, z, title in zip((.09, .58), heatmaps,
                            ("Zero-release rate", r"Mean $C^\star$")):
        ax = fig.add_axes([x0, (heat_base + .235 * HEATMAP_HEIGHT) / HEIGHT,
                           .325, .57 * HEATMAP_HEIGHT / HEIGHT])
        im = ax.imshow(z, origin="lower", aspect="auto", cmap="RdBu_r", alpha=.65,
                       vmin=0, vmax=1)
        ax.set_xticks(range(5), [f"{a:g}" for a in aa], fontsize=5.2)
        ax.set_yticks(range(5), [f"{t:g}" for t in tt], fontsize=5.2)
        ax.tick_params(length=1, pad=.5, width=.4)
        ax.set_xlabel(r"$\eta$", fontsize=6, labelpad=.1)
        ax.set_ylabel(r"$\Delta q_{\max}$ (deg)", fontsize=6, labelpad=.3)
        ax.set_title(title, fontsize=6.2, pad=1.5)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, f"{z[i, j]:.2f}", ha="center", va="center",
                        color="white", fontsize=5.2)
        ax.add_patch(Rectangle((j0 - .5, i0 - .5), 1, 1, fill=False,
                              edgecolor="#FFD400", linewidth=1, zorder=5))
        cax = fig.add_axes([x0 + .34, (heat_base + .235 * HEATMAP_HEIGHT) / HEIGHT,
                            .014, .57 * HEATMAP_HEIGHT / HEIGHT])
        bar = fig.colorbar(im, cax=cax, ticks=[0, .5, 1])
        bar.ax.tick_params(labelsize=5.2, length=1, pad=.7, width=.4)
        bar.outline.set_linewidth(.4)
    fig.text(.02, .515 / HEIGHT, "(b) Gate-sharpness sensitivity",
             fontsize=7, ha="left", va="top")
    metric_specs = [
        ("rho_j", r"$\rho$", (.69, .77), [.70, .73, .76], "#3B6FA0"),
        ("ap", "AP", (.918, .942), [.92, .93, .94], "#A85D39"),
        ("s10", r"$S_{10}$", (.82, .83), [.82, .825, .83], "#477C5B"),
    ]
    plotted = {}
    for x0, (key, label, ylim, yticks, color) in zip((.11, .44, .77), metric_specs):
        values = [metrics["macro"][str(float(a))][key] for a in alphas]
        plotted[key] = values
        ax = fig.add_axes([x0, .175 / HEIGHT, .205, .24 / HEIGHT])
        ax.plot(alphas, values, "-o", color=color, lw=.8, ms=1.8, zorder=3)
        ax.axvline(32, color=".4", linestyle="--", lw=.6, zorder=2)
        ax.set(xlim=(2.5, 33.5), ylim=ylim)
        ax.set_xticks(alphas, [f"{a:g}" for a in alphas])
        ax.set_yticks(yticks)
        ax.set_xlabel(r"$\alpha_e$", fontsize=6, labelpad=.1)
        ax.set_ylabel(label, fontsize=6, labelpad=.7)
        ax.tick_params(length=1, width=.45, pad=.6, labelsize=5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(color=".88", linewidth=.4)
        ax.set_axisbelow(True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT.with_suffix("." + ext), dpi=300)
    plt.close(fig)
    RECORD.mkdir(exist_ok=True)
    (RECORD / "figure_data.json").write_text(json.dumps({
        "heatmap_record_sha256": sha(heat_record), "gate_record_sha256": sha(gate_record),
        "discretization_summary_sha256": sha(DISCRETIZATION / "summary.json"),
        "gate_summary_sha256": sha(GATE / "summary.json"),
        "gate_metrics_summary_sha256": sha(metric_dir / "summary.json"),
        "gate_metrics_verified_sha256": sha(metric_dir / "VERIFIED.json"),
        "grid_eta": aa, "grid_tau_deg": tt, "R0": heatmaps[0].tolist(),
        "mean_c_star": heatmaps[1].tolist(), "alphas": alphas.tolist(),
        "s10": means.tolist(), "rho_j": plotted["rho_j"], "ap": plotted["ap"],
        "hits": source10["hits"], "n_defined_rho_ap": 217, "n_s10": 261,
        "layout": "2 rows, 1 column. (a) paired heatmaps, (b) three metric curves.",
        "single_column": True, "figure_width_in": WIDTH,
        "figure_height_in": HEIGHT * HEIGHT_SCALE,
        "height_scale": HEIGHT_SCALE, "font_sizes_unchanged": True,
        "heatmap_height_retained_in": HEATMAP_HEIGHT * HEIGHT_SCALE,
        "curve_block_height_in": CURVE_HEIGHT * HEIGHT_SCALE,
        "curve_block_height_ratio": .5,
        "outlined_cell": source9["outlined_cell"], "yellow_borders": True,
        "white_cell_values": True, "stars": False, "curve_ylim": [.82, .83],
        "curve_ylims": {key: list(ylim) for key, _, ylim, _, _ in metric_specs},
        "independent_metric_y_axes": True, "shared_alpha_grid": alphas.tolist(),
        "ceiling_line_or_label": False, "error_bars_or_shading": False,
        "script_sha256": sha(Path(__file__)), "pdf_sha256": sha(OUT.with_suffix(".pdf")),
        "png_sha256": sha(OUT.with_suffix(".png")),
    }, indent=2) + "\n")
    print(OUT.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
