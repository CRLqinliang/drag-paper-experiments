import json, math
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.gridspec import GridSpec
from experiment.hard_check.branch_dp import _valid_q, family_indexed_Q
from experiment.pipelines.core.shared import real_pose_seq_from_se2_torch
from new_experiment.common.config import load_config
from new_experiment.common.pool_utils import make_repair_config
from new_experiment.core.bspline import resample_once
from new_experiment.core.repair_v2 import _collect_qlists
from new_experiment.experiments.cal_joint.e04_pareto_lib import ctrl_fingerprint
from new_experiment.paths import NEW_EXPERIMENT_ROOT
from new_experiment.ral_v2.attach_full40_masks import _load_robot_and_object
from new_experiment.ral_v2.grasp_manifest import load_grasp_manifest

B = [0.0, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2]
LABEL = {"bottle":"Bt","bunny":"Bn","big_screwer":"Pg","mug":"Mg","pitcher":"Pt"}
PANELS = [
    ("refinement", "mug", "d3549251", "(i)"),
    ("refinement", "bunny", "9a864230", "(j)"),
    ("refinement", "big_screwer", "8ca186e6", "(k)"),
    ("repair", "bottle", "48ab17d1", "(l)"),
    ("repair", "big_screwer", "c3b2366f", "(m)"),
    ("repair", "mug", "46234e89", "(n)"),
]

def select(verified, budget):
    cands = [
        c for c in verified
        if c.get("hard_pass") and math.isfinite(float(c.get("c_star", math.inf)))
        and math.isfinite(float(c.get("j_shgdp", math.inf)))
        and math.isfinite(float(c.get("j_dev", math.inf)))
        and float(c["j_dev"]) <= budget + 1e-12
    ]
    if not cands:
        return None
    return min(cands, key=lambda c: (float(c["c_star"]), float(c["j_shgdp"]), str(c["candidate_id"])))

def load_panel(kind, oid, prefix):
    rcfg = make_repair_config(load_config(NEW_EXPERIMENT_ROOT/"configs"/f"experiment_ral_v2_{oid}.yaml"))
    base = Path(f"ral_v2/{oid}/results/RAL_paired_paired_flat_v1_G20_{kind}")
    row = next(
        r for r in (json.loads(l) for l in (base/"trials.jsonl").read_text().splitlines() if l.strip())
        if r.get("method")=="cma_j_esdp" and int(r.get("seed",-1))==0 and str(r["task_id"]).startswith(prefix)
    )
    if kind == "repair":
        assert row["initial_c_star"] == float("inf")
    blob = json.loads((base/row["candidate_json"]).read_text())
    z = np.load(base/row["candidate_npz"])
    ctrls = z["soft_ctrl"]
    fp_i = {ctrl_fingerprint(c): i for i, c in enumerate(ctrls)}
    init = np.asarray(z["initial_se2"], float)
    se2 = {"tau0": init}
    cache = {}
    picks = []
    for b in B:
        sel = select(blob["verified"], b)
        if sel is None:
            picks.append((b, None, None)); continue
        cid = sel["candidate_id"]
        if cid not in se2:
            i = fp_i[sel["fingerprint"]]
            if i not in cache:
                cache[i] = np.asarray(resample_once(ctrls[i], **rcfg.resample_kwargs, degree=int(rcfg.degree)).se2, float)
            se2[cid] = cache[i]
        picks.append((b, se2[cid], float(sel["j_shgdp"])))
    c0 = float(row["initial_c_star"])
    last = select(blob["verified"], B[-1])
    cf = min(c0, float(last["c_star"])) if last is not None else c0
    return picks, init, row["task_id"], rcfg, (c0, cf)

loaded = []
for kind, oid, prefix, tag in PANELS:
    picks, init, tid, rcfg, cs = load_panel(kind, oid, prefix)
    loaded.append((kind, oid, tag, picks, init, tid, rcfg, cs))

envs = {}
broken = {}
for kind, oid, tag, picks, init, tid, rcfg, _ in loaded:
    if kind != "repair":
        continue
    print("IK", tag, flush=True)
    if oid not in envs:
        robot, obj, grasp_all, _, _, _ = _load_robot_and_object(oid)
        subset = list(load_grasp_manifest(oid)["G20_indices"])
        envs[oid] = (robot, obj, {i: grasp_all[g] for i, g in enumerate(subset)}, list(range(len(subset))))
    robot, obj, grasp_by_id, grasp_ids = envs[oid]
    bank = np.load(f"ral_v2/{oid}/paired_straight_bank_v1/{tid}.npz")
    pos0 = torch.as_tensor(bank["pos0"], dtype=torch.float32)
    rot0 = torch.as_tensor(bank["rot0"], dtype=torch.float32)
    pos_seq, rot_seq = real_pose_seq_from_se2_torch(torch.as_tensor(init, dtype=torch.float32), pos0, rot0)
    pos_np = pos_seq.detach().cpu().numpy().astype(np.float64)
    rot_np = rot_seq.detach().cpu().numpy().astype(np.float64)
    qdict = _collect_qlists(robot, obj, grasp_by_id, grasp_ids, pos_np, rot_np)
    bad = np.zeros(len(init), dtype=bool)
    for l in range(len(init)):
        ok = False
        for gid in grasp_ids:
            q = np.asarray(qdict[int(gid)]["Q"][l], dtype=np.float64)
            fam = family_indexed_Q(q, rcfg.family_joints)
            if any(_valid_q(fam[m]) for m in range(8)):
                ok = True
                break
        bad[l] = not ok
    broken[(oid, tid)] = bad
    print("  broken", int(bad.sum()), "/", len(init), flush=True)

for name in ("Times_New_Roman.ttf", "Times_New_Roman_Bold.ttf"):
    p = Path("/usr/share/fonts/truetype/msttcorefonts")/name
    if p.is_file():
        font_manager.fontManager.addfont(str(p))
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times"],
    "mathtext.fontset": "stix", "font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.linewidth": 0.6,
})
cmap = LinearSegmentedColormap.from_list("b", ["#2166AC", "#7FBF7B", "#1B7F3A"])
rank_norm = Normalize(vmin=0, vmax=len(B)-1)

def arrows(ax, se2, color, length):
    pts = se2[::max(1, len(se2)//7)]
    ax.quiver(pts[:,0], pts[:,1], length*np.cos(pts[:,2]), length*np.sin(pts[:,2]),
              angles="xy", scale_units="xy", scale=1,
              color=color, width=0.012, headwidth=5.5, headlength=7.5, headaxislength=6.5, zorder=3)


def cstar_text(c):
    return r"\infty" if math.isinf(c) else f"{c:g}"

fig = plt.figure(figsize=(5.19, 1.96))
gs = GridSpec(2, 6, figure=fig, height_ratios=[3.4, 0.85], hspace=0.62, wspace=0.72)
tops, bots = [], []
for i, (kind, oid, tag, picks, init, tid, rcfg, (c0, cf)) in enumerate(loaded):
    xy_all = np.vstack([init[:, :2]] + [p[:, :2] for _, p, _ in picks if p is not None])
    arrow_len = 0.13 * np.ptp(xy_all, axis=0).max()
    ax = fig.add_subplot(gs[0, i])
    bx = fig.add_subplot(gs[1, i])
    tops.append(ax); bots.append(bx)
    if kind == "repair":
        ax.plot(init[:,0], init[:,1], color="0.45", lw=0.9, zorder=1, solid_capstyle="round")
        bad = broken[(oid, tid)]
        if bad.any():
            ax.scatter(init[bad,0], init[bad,1], s=9, c="#C43C3C", zorder=5, linewidths=0)
    ends = init
    js = []
    for k, (b, path, j) in enumerate(picks):
        js.append(j)
        if path is None: continue
        col = cmap(rank_norm(k))
        ax.plot(path[:,0], path[:,1], color=col, lw=1.15, zorder=2+k, solid_capstyle="round")
        arrows(ax, path, col, arrow_len)
        ends = path
    ax.scatter([ends[0,0]], [ends[0,1]], s=12, c="k", zorder=6, linewidths=0)
    ax.scatter([ends[-1,0]], [ends[-1,1]], s=12, c="k", marker="s", zorder=6, linewidths=0)
    ax.set_aspect("equal", adjustable="datalim")
    name = "Refinement" if kind=="refinement" else "Repair"
    ax.set_title(f"{tag}  {name} {LABEL[oid]}", loc="left", pad=1, fontsize=7)
    ax.text(0.98, 0.98, rf"${cstar_text(c0)}\rightarrow{cstar_text(cf)}$", transform=ax.transAxes,
            ha="right", va="top", fontsize=6)
    ax.tick_params(length=2, width=0.45, labelsize=6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if i == 0:
        ax.set_ylabel(r"$y$", fontsize=7, labelpad=0)
    ax.set_xlabel(r"$x$", fontsize=7)
    finite = [(k, v) for k, v in enumerate(js) if v is not None]
    xs, ys = zip(*finite)
    bx.plot(xs, ys, color="0.35", lw=0.7, zorder=1)
    bx.scatter(xs, ys, c=[cmap(rank_norm(k)) for k in xs], s=10, zorder=2, edgecolors="white", linewidths=0.25)
    bx.set_xticks([0, 4, 8])
    bx.set_xticklabels(["0", "0.2", "3.2"], fontsize=6)
    bx.spines["top"].set_visible(False)
    bx.spines["right"].set_visible(False)
    bx.tick_params(length=2, width=0.45, labelsize=5.5, pad=1)
    bx.set_xlabel(r"$B_{\mathrm{def}}$", fontsize=6.5, labelpad=0)
    if i == 0:
        bx.set_ylabel(r"$J_{\mathrm{hgdp}}$", fontsize=7, labelpad=1)

fig.subplots_adjust(left=0.045, right=0.90, bottom=0.16, top=0.90)
fig.canvas.draw()
y0 = min(ax.get_position().y0 for ax in bots)
y1 = max(ax.get_position().y1 for ax in tops)
cax = fig.add_axes([0.925, y0, 0.012, y1 - y0])
sm = ScalarMappable(norm=rank_norm, cmap=cmap); sm.set_array([])
cb = fig.colorbar(sm, cax=cax)
cb.set_ticks([0, 4, 8])
cb.set_ticklabels(["0", "0.2", "3.2"])
cb.ax.tick_params(labelsize=6, length=2)
cb.set_label(r"$B_{\mathrm{def}}$", fontsize=7)
dest = Path("paper/imgs/b_traj_row")
fig.savefig(dest.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
fig.savefig(dest.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
print("wrote")
