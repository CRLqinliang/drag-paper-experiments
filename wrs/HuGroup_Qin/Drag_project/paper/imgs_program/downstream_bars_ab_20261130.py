"""Fig.8 panels a/b only, unchanged frozen new-EBM summary."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch
import numpy as np

HERE = Path(__file__).resolve().parent
SUMMARY = HERE.parents[0] / "updates/20261127_completed/downstream_summary.json"
PALE, SOLID, EDGE = "#D5E7F3", "#3A8FB7", "#2E7498"
A_METHODS = ("Min-J-C1", "Random-C1", "Max-J-C1")
A_LABELS = (r"$\min J$", "random", r"$\max J$")
B_POLICIES = ("Fix", "ESDP-Stay", "ESDP-Both")


def _yerr(values, mean):
    values = np.asarray(values, float)
    return [[mean - values.min()], [values.max() - mean]]


def _panel(ax):
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
    ax.yaxis.grid(True, color="0.88", lw=0.45)
    ax.set_axisbelow(True)
    ax.tick_params(length=2.0, width=0.5, pad=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _load():
    blob = json.loads(SUMMARY.read_text())
    objs = blob["objects"]
    assert len(objs) == 7, objs
    A = []
    for m, lab in zip(A_METHODS, A_LABELS):
        vals = []
        for oid in objs:
            block = blob["panel_a"][oid]
            assert int(block["n_tasks"]) == 30, (oid, block["n_tasks"])
            vals.append(float(block["methods"][m]["success_at_10"]))
        A.append((lab, vals, float(np.mean(vals))))
    B = []
    for pol in B_POLICIES:
        graph, plan = [], []
        for oid in objs:
            block = blob["panel_b"][oid]
            assert int(block["n_tasks"]) == 40, (oid, block["n_tasks"])
            p = block["policies"][pol]
            graph.append(float(p["graph_pass"]))
            plan.append(float(p["full_plan_success"]))
        B.append((pol, graph, float(np.mean(graph)), plan, float(np.mean(plan))))
    return A, B


def main():
    A, B = _load()
    for name in ("Times_New_Roman.ttf", "Times_New_Roman_Bold.ttf",
                 "Times_New_Roman_Italic.ttf", "Times_New_Roman_Bold_Italic.ttf"):
        p = Path("/usr/share/fonts/truetype/msttcorefonts") / name
        if p.is_file():
            font_manager.fontManager.addfont(str(p))
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times"],
        "mathtext.fontset": "stix",
        "font.size": 7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.6,
    })
    err = dict(elinewidth=0.55, ecolor="#3E5160", capthick=0.55)

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(3.5, 0.86),
        gridspec_kw={"width_ratios": [1.05, 1.2], "wspace": 0.28},
    )
    _panel(ax_a)
    _panel(ax_b)
    ax_a.set_ylabel("Rate")
    ax_b.tick_params(labelleft=False)

    x_a = np.arange(len(A))
    for i, (lab, values, mean) in enumerate(A):
        ax_a.bar(
            i, mean, 0.62, color=SOLID, edgecolor=EDGE, linewidth=0.35,
            yerr=_yerr(values, mean), capsize=1.8, error_kw=err, zorder=2,
        )
    ax_a.set_xlim(-0.55, len(A) - 0.45)
    ax_a.set_xticks(x_a, [a[0] for a in A], fontsize=6.0)

    x_b = np.arange(len(B))
    w = 0.34
    for i, (name, graph, gmean, plan, pmean) in enumerate(B):
        ax_b.bar(
            i - w / 2, gmean, w, color=PALE, edgecolor=EDGE, linewidth=0.4,
            yerr=_yerr(graph, gmean), capsize=1.5, error_kw=err, zorder=2,
        )
        ax_b.bar(
            i + w / 2, pmean, w, color=SOLID, edgecolor=EDGE, linewidth=0.35,
            yerr=_yerr(plan, pmean), capsize=1.5, error_kw=err, zorder=2,
        )
    ax_b.set_xlim(-0.55, len(B) - 0.45)
    ax_b.set_xticks(x_b, ["Fix", "ESDP-\nStay", "ESDP-\nBoth"], fontsize=6.0)
    for i, (name, graph, gmean, plan, pmean) in enumerate(B):
        if min(graph) == max(graph):
            ax_b.plot([i - w / 2 - 0.04, i - w / 2 + 0.04], [gmean, gmean],
                      color="#3E5160", lw=0.55, zorder=3)

    ax_a.set_title(r"(a) Success@10", loc="left", pad=1, fontsize=7.0)
    ax_b.set_title("(b)", loc="left", pad=1, fontsize=7.0)
    ax_b.legend(
        [Patch(facecolor=PALE, edgecolor=EDGE, linewidth=0.4),
         Patch(facecolor=SOLID, edgecolor=EDGE, linewidth=0.35)],
        ["graph", "plan"],
        frameon=False, loc="lower left", bbox_to_anchor=(0.16, 1.0),
        ncol=2, fontsize=5.8, handlelength=0.85, columnspacing=0.6,
        handletextpad=0.3, borderaxespad=0,
    )
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.24, top=0.84)
    out = HERE.parents[0] / "imgs" / "downstream_bars_ab_20261130"
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight", pad_inches=0.02)
    print(out.with_suffix(".pdf"))
    print("A means", [round(a[2], 3) for a in A])
    print("B graph/plan", [(round(b[2], 3), round(b[4], 3)) for b in B])


if __name__ == "__main__":
    main()
