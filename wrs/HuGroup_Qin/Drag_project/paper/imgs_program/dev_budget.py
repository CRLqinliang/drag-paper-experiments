"""Fig. 6 (e)-(h): deformation-budget curves for all seven objects.

Run from Drag_project with PYTHONPATH=<wrs>:<Drag_project>."""
import json, math
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from new_experiment.ral_v2.summarize_flat import (
    B_GRID, _audit, _blob, _is_p0, _selected, MAIN_METHOD,
)
from new_experiment.ral_v2.campaign import matching_rows, opt_dir

def _replay_maps():
    path = Path("ral_v2/fig6_ks10_time.jsonl")
    latest = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("method") == MAIN_METHOD and row.get("wall_y") == 0.88:
            latest[row["key"]] = row
    out = {}
    for row in latest.values():
        repl = {}
        for item in row.get("c_mismatch") or []:
            cid, c1 = (item[1], item[3]) if len(item) == 4 else (item[0], item[2])
            repl[str(cid)] = float(c1)
        out[(row["object_id"], row["kind"], row["task_id"], int(row["seed"]))] = repl
    return out


def _apply(verified, replay):
    if not replay:
        return verified
    out = []
    for cand in verified:
        cid = str(cand.get("candidate_id"))
        if cid not in replay:
            out.append(cand)
            continue
        updated = dict(cand)
        updated["c_star"] = replay[cid]
        if not math.isfinite(updated["c_star"]):
            updated["hard_pass"] = False
        out.append(updated)
    return out


REPLAY = _replay_maps()


def curves(oid, campaign, kinds):
    audit = _audit(oid)
    out = {}
    for kind in kinds:
        base = opt_dir(oid, "G20", kind, campaign)
        rows = [
            r for r in matching_rows(base / "trials.jsonl", campaign=campaign)
            if r.get("method") == MAIN_METHOD
        ]
        samples = []
        for r in rows:
            blob = _blob(base, r)
            if not blob:
                continue
            verified = _apply(
                blob.get("verified") or [],
                REPLAY.get((oid, kind, r.get("task_id"), int(r.get("seed", 0)))),
            )
            one = []
            for budget in B_GRID:
                selected = _selected(verified, float(budget))
                c_star = math.inf if selected is None else float(selected["c_star"])
                one.append({
                    "R_dec": float(c_star < float(r.get("initial_c_star", math.inf))),
                    "R_pass": float(math.isfinite(c_star)),
                    "R0": float(c_star == 0.0),
                })
            samples.append({"task_id": r.get("task_id"), "p0": _is_p0(audit, str(r.get("task_id"))), "curve": one})
        by = defaultdict(list)
        for s in samples:
            by[s["task_id"]].append(s)
        metrics = {"R_dec": [], "R_pass": [], "R0_P0": []}
        for bi in range(len(B_GRID)):
            for name in ("R_dec", "R_pass"):
                task_values = [float(np.mean([s["curve"][bi][name] for s in ts])) for ts in by.values()]
                metrics[name].append(float(np.mean(task_values)) if task_values else None)
            p0_values = [
                float(np.mean([s["curve"][bi]["R0"] for s in ts]))
                for ts in by.values() if ts[0]["p0"]
            ]
            metrics["R0_P0"].append(float(np.mean(p0_values)) if p0_values else None)
        out[kind] = metrics
        print(oid, kind, campaign, "tasks", len(by),
              "RpassLast", metrics["R_pass"][-1], "R0P0Last", metrics["R0_P0"][-1])
    return out

base = json.loads(Path("ral_v2/deviation_budget_paired_flat_v1.json").read_text())
repair_campaign = {
    "big_box": "paired_flat_v1_famgap",
    "long_bench": "paired_flat_v1_famgap",
}
for oid in ("big_box", "long_bench"):
    base["objects"][oid] = {
        **curves(oid, "paired_flat_v1_famgap", ("refinement",)),
        **curves(oid, repair_campaign[oid], ("repair",)),
    }

for name in ("Times_New_Roman.ttf", "Times_New_Roman_Bold.ttf"):
    p = Path("/usr/share/fonts/truetype/msttcorefonts") / name
    if p.is_file():
        font_manager.fontManager.addfont(str(p))
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times"],
    "mathtext.fontset": "stix", "font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.linewidth": 0.6,
})
objects = [
    ("bottle", "Bt", "#3A8FB7"),
    ("bunny", "Bn", "#E1A100"),
    ("big_screwer", "Pg", "#2E8B57"),
    ("mug", "Mg", "#D55E00"),
    ("pitcher", "Pt", "#7A68A6"),
    ("big_box", "Bx", "#111111"),
    ("long_bench", "Lb", "#8B4513"),
]
budget = [
    (0, "refinement", "R_dec", r"$R_{\mathrm{dec}}$"),
    (1, "refinement", "R0_P0", r"$R_0(\mathcal{A}_0)$"),
    (2, "repair", "R_pass", r"$R_{\mathrm{pass}}$"),
    (3, "repair", "R0_P0", r"$R_0(\mathcal{A}_0)$"),
]
B = base["B"]
xb = list(range(len(B)))
text_w, left_w = 7.16, 1.85
right_w, dev_h = text_w - left_w - 0.12, 0.93
fig = plt.figure(figsize=(right_w, dev_h))
axes = []
for c, kind, key, ylabel in budget:
    ax = fig.add_subplot(1, 4, c + 1)
    axes.append(ax)
    for oid, _lab, color in objects:
        y = base["objects"][oid][kind][key]
        ax.plot(xb, y, color=color, lw=1.15)
        ax.plot(xb, y, "o", color=color, ms=2.8, markeredgecolor="white", markeredgewidth=0.3)
    show = [0, 2, 4, 6, 8]
    ax.set_xticks(show)
    ax.set_xticklabels(["0" if B[i] == 0 else f"{B[i]:g}" for i in show], fontsize=6)
    ax.set_ylabel(ylabel, fontsize=7, labelpad=1)
    ax.set_xlabel(r"$B_{\mathrm{def}}$")
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.5, 1])
    ax.tick_params(axis="y", labelsize=6, length=2.5, width=0.5)
    ax.tick_params(axis="x", pad=1, length=2.5, width=0.5)
    ax.yaxis.grid(True, color="0.88", lw=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
fig.subplots_adjust(left=0.07, right=0.995, bottom=0.32, top=0.86, wspace=0.55)
fig.canvas.draw()
pos = [ax.get_position() for ax in axes]
for i, j, text in ((0, 1, r"(e)–(f)  Refinement"), (2, 3, r"(g)–(h)  Repair")):
    fig.text((pos[i].x0 + pos[j].x1) / 2, pos[i].y1 + 0.03, text, ha="center", va="bottom", fontsize=7)
handles = [
    Line2D([0], [0], color=color, marker="o", lw=1.15, ms=2.8,
           markeredgecolor="white", markeredgewidth=0.3, label=lab)
    for _oid, lab, color in objects
]
x_center = (pos[0].x0 + pos[3].x1) / 2
handlelength = 1.4
leg = None
renderer = fig.canvas.get_renderer()
for _ in range(8):
    if leg is not None:
        leg.remove()
    leg = fig.legend(
        handles=handles, frameon=False, loc="upper center", ncol=7,
        bbox_to_anchor=(x_center, 0.02),
        columnspacing=0.8, handlelength=handlelength, handletextpad=0.35, fontsize=6.5,
    )
    fig.canvas.draw()
    width = leg.get_window_extent(renderer).width / fig.get_window_extent(renderer).width
    if width >= 0.8:
        break
    per_unit = 7 * (6.5 / 72) / fig.get_figwidth()
    handlelength += (0.82 - width) / per_unit
print("legend width", round(width, 3), "handlelength", round(handlelength, 2))
fig.savefig("paper/imgs/dev_budget.jpg", dpi=300, bbox_inches="tight", pad_inches=0.02)
fig.savefig("paper/imgs/dev_budget.pdf", bbox_inches="tight", pad_inches=0.02)
print("wrote dev_budget")
