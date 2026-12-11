"""Fig. 7 at the original page size: top 1x3 (R_dec, R_0, T_opt), bottom bars."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve()
PAPER = HERE.parents[1]
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

from pypdf import PageObject, PdfReader, PdfWriter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch
import numpy as np

from new_experiment.ral_v2.campaign import matching_rows, opt_dir
OUT = PAPER / "imgs" / "task_time_ks.pdf"
DATA_C = ROOT / "ral_v2" / "fig7_cd_ks3.jsonl"
DATA_KS3 = ROOT / "ral_v2" / "fig7_cd_ks3.jsonl"
DATA_KS5 = ROOT / "ral_v2" / "fig7_cd_ks5.jsonl"
DATA_KS10 = ROOT / "ral_v2" / "fig6_ks10_time.jsonl"

OIDS = ("bottle", "bunny", "big_screwer", "mug", "pitcher", "long_bench", "big_box")
ESDP = {
    ("big_box", "refinement"): "paired_flat_v1_famgap",
    ("long_bench", "refinement"): "paired_flat_v1_famgap",
}
KS = (1, 3, 5, 10)
DECREASED = (("1", "0"), ("2", "1"), ("2", "0"))
UNCHANGED = (("1", "1"), ("2", "2"))
GROUPS = DECREASED + UNCHANGED

# Match the previous composed Fig. 7 size.
PAGE_W, SRC_H = 216.139375, 166.7645
TOP_H = 60.0
AX_H = 1.5 * 0.5 * (0.47 * SRC_H)
C_LEFT, C_RIGHT, C_BOTTOM = 20.0, 6.0, 10.0
C_H = AX_H + 20.0
ROW_GAP = 0.0
PAGE_H = TOP_H + C_H + ROW_GAP

TAU0_PLAN, TAU0_EXEC = "#E07050", "#F3C2B0"
NEW_PROP, NEW_HARD, NEW_PLAN, NEW_EXEC = "#163A5C", "#3A6EA5", "#8AB0D4", "#C5D7E8"
WHISKER = "#303030"
LINE = "#000000"
BAND = "#B7D3EA"
GRID = "0.88"


def _style():
    for name in ("Times_New_Roman.ttf", "Times_New_Roman_Bold.ttf",
                 "Times_New_Roman_Italic.ttf", "Times_New_Roman_Bold_Italic.ttf"):
        p = Path("/usr/share/fonts/truetype/msttcorefonts") / name
        if p.is_file():
            font_manager.fontManager.addfont(str(p))
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times"],
        "mathtext.fontset": "stix",
        "font.size": 6.4,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.6,
        "text.usetex": True,
        "text.latex.preamble": r"\usepackage{mathptmx}",
    })


def _ok(draws):
    seq, arm = [], []
    for group in draws or []:
        for item in group:
            if item.get("ok"):
                seq.append(float(item["t_seq"]))
                arm.append(float(item["t_arm"]))
    if not seq:
        return None
    return float(np.mean(seq)), float(np.mean(arm))


def _bin(c) -> str:
    c = int(round(float(c)))
    return "3+" if c >= 3 else str(c)


def _select(cands):
    ok = []
    for c in cands:
        if not c.get("hard_pass"):
            continue
        cs = float(c.get("c_star", float("inf")))
        js = float(c.get("j_shgdp", float("inf")))
        if np.isfinite(cs) and np.isfinite(js):
            ok.append((cs, js, str(c.get("candidate_id")), cs))
    return None if not ok else min(ok)[3]


def _rates_vs_ks():
    per = {oid: {k: {"dec": [], "r0": []} for k in KS} for oid in OIDS}
    for oid in OIDS:
        camp = ESDP.get((oid, "refinement"), "paired_flat_v1")
        base = opt_dir(oid, "G20", "refinement", camp)
        by_task = defaultdict(lambda: {k: [] for k in KS})
        for r in matching_rows(base / "trials.jsonl", campaign=camp):
            if r.get("method") != "cma_j_esdp":
                continue
            blob = json.loads((base / r["candidate_json"]).read_text())
            verified = blob.get("verified") or []
            tau0 = [c for c in verified if c.get("candidate_id") == "tau0"]
            rest = [c for c in verified if c.get("candidate_id") != "tau0"]
            rest = sorted(rest, key=lambda c: int(c.get("H_index", 10**9)))
            rest = [c for c in rest if int(c.get("H_index", 1)) <= 10][:10]
            c0 = float(r.get("initial_c_star", float("inf")))
            for k in KS:
                cs = _select(tau0 + rest[:k])
                by_task[r["task_id"]][k].append((
                    0.0 if cs is None else float(cs < c0),
                    0.0 if cs is None else float(cs == 0.0),
                ))
        for samples in by_task.values():
            for k in KS:
                xs = samples[k]
                if not xs:
                    continue
                per[oid][k]["dec"].append(float(np.mean([a for a, _ in xs])))
                per[oid][k]["r0"].append(float(np.mean([b for _, b in xs])))
    out = {}
    for metric in ("dec", "r0"):
        means, los, his = [], [], []
        for k in KS:
            vals = [float(np.mean(per[oid][k][metric])) for oid in OIDS]
            means.append(float(np.mean(vals)))
            los.append(float(np.min(vals)))
            his.append(float(np.max(vals)))
        out[metric] = {"mean": means, "lo": los, "hi": his}
    return out


def _topt_vs_ks():
    ks3, ks5, f6 = {}, {}, {}
    for r in (json.loads(l) for l in DATA_KS3.read_text().splitlines() if l.strip()):
        if r.get("skip") or r.get("t_opt") is None:
            continue
        ks3[(r["object_id"], r["task_id"], int(r["seed"]))] = float(r["t_opt"])
    for r in (json.loads(l) for l in DATA_KS5.read_text().splitlines() if l.strip()):
        if r.get("skip") or r.get("t_opt") is None:
            continue
        ks5[(r["object_id"], r["task_id"], int(r["seed"]))] = float(r["t_opt"])
    for r in (json.loads(l) for l in DATA_KS10.read_text().splitlines() if l.strip()):
        if r.get("method") != "cma_j_esdp" or r.get("kind") != "refinement":
            continue
        f6[(r["object_id"], r["task_id"], int(r["seed"]))] = (
            float(r["proposal_s"]), float(r["runtime_s"]),
        )
    by_obj = {oid: {k: [] for k in KS} for oid in OIDS}
    for oid in OIDS:
        camp = ESDP.get((oid, "refinement"), "paired_flat_v1")
        base = opt_dir(oid, "G20", "refinement", camp)
        for r in matching_rows(base / "trials.jsonl", campaign=camp):
            if r.get("method") != "cma_j_esdp":
                continue
            key = (oid, r["task_id"], int(r["seed"]))
            if key not in f6:
                continue
            prop, t10 = f6[key]
            by_obj[oid][10].append(t10)
            if key in ks3:
                by_obj[oid][3].append(ks3[key])
            if key in ks5:
                by_obj[oid][5].append(ks5[key])
            if key not in ks3:
                continue
            blob = json.loads((base / r["candidate_json"]).read_text())
            rest = [c for c in (blob.get("verified") or []) if c.get("candidate_id") != "tau0"]
            rest = sorted(rest, key=lambda c: int(c.get("H_index", 10**9)))[:10]
            if len(rest) < 3 or rest[0].get("hard_runtime_s") is None:
                continue
            h = [float(c["hard_runtime_s"]) for c in rest]
            serial3 = max(h[:3])
            if serial3 < 1e-9:
                continue
            scale = (ks3[key] - prop) / serial3
            by_obj[oid][1].append(prop + h[0] * scale)
    means, los, his = [], [], []
    for k in KS:
        vals = [float(np.mean(by_obj[oid][k])) for oid in OIDS if by_obj[oid][k]]
        means.append(float(np.mean(vals)))
        los.append(float(np.min(vals)))
        his.append(float(np.max(vals)))
    return {"mean": means, "lo": los, "hi": his}


def _agg_mean(objs):
    means = []
    for oid in OIDS:
        xs = objs.get(oid)
        if xs:
            means.append(np.mean(xs, axis=0))
    m = np.vstack(means)
    # columns: tau0_plan, tau0_exec, proposal, hard, star_plan, star_exec
    t0 = m[:, 0] + m[:, 1]
    ts = m[:, 2] + m[:, 3] + m[:, 4] + m[:, 5]
    return {
        "n_obj": int(m.shape[0]),
        "n_trial": int(sum(len(v) for v in objs.values())),
        "mean": m.mean(axis=0),
        "total_lo": np.array([t0.min(), ts.min()]),
        "total_hi": np.array([t0.max(), ts.max()]),
    }


def _bar_stats():
    by = defaultdict(lambda: defaultdict(list))
    for line in DATA_C.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("skip") or r.get("executed_id") in (None, "tau0") or r.get("winner") is None:
            continue
        direct = _ok(r["tau0"]["draws"])
        opt = _ok(r["winner"]["draws"])
        if direct is None or opt is None:
            continue
        key = (_bin(r["tau0_c"]), _bin(r["executed_c"]))
        by[key][r["object_id"]].append((
            direct[0], direct[1],
            float(r.get("optimization_preverification_s") or r["proposal_s"]),
            float(r["t_opt"]) - float(r.get("optimization_preverification_s") or r["proposal_s"]),
            opt[0] + float(r.get("downstream_verification_s", 0.0)), opt[1],
        ))
    return {k: _agg_mean(objs) for k, objs in by.items()}


def _down_ok(r):
    d = _ok((r.get("tau0") or {}).get("draws")) is not None
    if r.get("executed_id") == "tau0":
        o = _ok(r["tau0"]["draws"]) is not None
    elif r.get("winner") is not None:
        o = _ok(r["winner"]["draws"]) is not None
    else:
        o = False
    return d, o


def _outcome_stats():
    """Panel (d): separate successful fallback from selected-trajectory success."""
    by = {oid: {"rescue": 0, "both": 0, "fallback": 0, "tau0": 0, "star": 0, "n": 0} for oid in OIDS}
    for line in DATA_C.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("skip"):
            continue
        oid = r["object_id"]
        if oid not in by:
            continue
        d, o = _down_ok(r)
        by[oid]["n"] += 1
        by[oid]["tau0"] += int(d)
        by[oid]["star"] += int(o)
        if d and o:
            by[oid]["fallback" if r.get("fallback") else "both"] += 1
        elif (not d) and o:
            by[oid]["rescue"] += 1
    rows = []
    for oid in OIDS:
        n = by[oid]["n"]
        rows.append([
            by[oid]["tau0"] / n,
            by[oid]["both"] / n,
            by[oid]["rescue"] / n,
            by[oid]["star"] / n,
            by[oid]["fallback"] / n,
        ])
    m = np.asarray(rows, float)
    return {
        "tau0": {"mean": float(m[:, 0].mean()), "lo": float(m[:, 0].min()), "hi": float(m[:, 0].max())},
        "both": {"mean": float(m[:, 1].mean()), "lo": float(m[:, 1].min()), "hi": float(m[:, 1].max())},
        "rescue": {"mean": float(m[:, 2].mean()), "lo": float(m[:, 2].min()), "hi": float(m[:, 2].max())},
        "star": {"mean": float(m[:, 3].mean()), "lo": float(m[:, 3].min()), "hi": float(m[:, 3].max())},
        "selected": {"mean": float((m[:, 3] - m[:, 4]).mean()),
                     "lo": float((m[:, 3] - m[:, 4]).min()),
                     "hi": float((m[:, 3] - m[:, 4]).max())},
        "fallback": {"mean": float(m[:, 4].mean()), "lo": float(m[:, 4].min()), "hi": float(m[:, 4].max())},
        "n_trial": int(sum(by[oid]["n"] for oid in OIDS)),
    }


def _line(ax, xs, d, ylabel, title, ylim, yticks):
    y, lo, hi = d["mean"], d["lo"], d["hi"]
    ax.fill_between(xs, lo, hi, color=BAND, alpha=0.55, lw=0, zorder=1)
    ax.plot(xs, y, color=LINE, lw=1.15, zorder=2)
    ax.plot(xs, y, "o", color=LINE, ms=3.0, markeredgecolor="white", markeredgewidth=0.35, zorder=3)
    ax.set_title(title, loc="left", pad=0.5, fontsize=7)
    ax.set_ylabel(ylabel, fontsize=6.5, labelpad=0.5)
    ax.set_xlabel(r"$K_s$", fontsize=6.5, labelpad=1.0)
    ax.set_xticks(list(xs))
    ax.set_xlim(0.2, 11.0)
    ax.set_ylim(*ylim)
    ax.set_yticks(yticks)
    ax.yaxis.grid(True, color=GRID, lw=0.45, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(length=2.0, width=0.5, pad=0.8, labelsize=5.8)


def _top_panel(rates, topt) -> Path:
    _style()
    fig = plt.figure(figsize=(PAGE_W / 72, TOP_H / 72))
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(1, 3, wspace=0.48, left=0.09, right=0.985, top=0.90, bottom=0.36)
    xs = np.asarray(KS, float)
    specs = (
        (rates["dec"], r"$R_{\mathrm{dec}}$", "(a)", (0.0, 1.0), [0.0, 0.5, 1.0]),
        (rates["r0"], r"$R_0$", "(b)", (0.0, 1.0), [0.0, 0.5, 1.0]),
        (topt, r"$T_{\mathrm{opt}}$ (s)", "(c)", (0.0, 15.0), [0, 5, 10, 15]),
    )
    for i, (d, ylab, title, ylim, yticks) in enumerate(specs):
        _line(fig.add_subplot(gs[0, i]), xs, d, ylab, title, ylim, yticks)
    path = Path("/tmp/task_time_top.pdf")
    fig.savefig(path, facecolor="white", edgecolor="none")
    plt.close(fig)
    return path


BOTH_C, RESCUE_C, FALLBACK_C = "#4070A0", "#2F6B4F", "#D48B43"


def _bottom_panel(stats, outcomes) -> Path:
    _style()
    fig = plt.figure(figsize=(PAGE_W / 72, C_H / 72))
    fig.patch.set_facecolor("white")
    # (d) success left; (e) time bars right (gap for Time ylabel/ticks)
    d_left = C_LEFT / PAGE_W
    d_w = 0.235
    e_left, e_w = 0.46, 0.525
    ax_e = fig.add_axes([d_left, C_BOTTOM / C_H, d_w, AX_H / C_H])
    ax = fig.add_axes([e_left, C_BOTTOM / C_H, e_w, AX_H / C_H])
    labels = [g for g in GROUPS if g in stats]
    x = np.arange(len(labels), dtype=float)
    w = 0.34
    err = dict(elinewidth=0.5, ecolor=WHISKER, capthick=0.5, capsize=1.3)

    # (d) show the selected trajectory and the fallback strategy separately.
    t0, both, rescue, star = (
        outcomes["tau0"], outcomes["both"], outcomes["rescue"], outcomes["star"],
    )
    ax_e.bar(0.0, t0["mean"], 0.6, color="0.6", edgecolor="none", zorder=2)
    for dx in (1.0, 2.0):
        ax_e.bar(dx, both["mean"], 0.6, color=BOTH_C, edgecolor="none", zorder=2,
                 label="both ok" if dx == 2.0 else None)
        ax_e.bar(dx, rescue["mean"], 0.6, bottom=both["mean"], color=RESCUE_C,
                 edgecolor="none", zorder=2, label="rescue" if dx == 2.0 else None)
    ax_e.bar(2.0, outcomes["fallback"]["mean"], 0.6,
             bottom=both["mean"] + rescue["mean"], color=FALLBACK_C,
             edgecolor="none", zorder=2, label=r"fallback")
    for dx, h, lo, hi in (
        (0.0, t0["mean"], t0["lo"], t0["hi"]),
        (1.0, outcomes["selected"]["mean"], outcomes["selected"]["lo"], outcomes["selected"]["hi"]),
        (2.0, star["mean"], star["lo"], star["hi"]),
    ):
        ax_e.text(dx, hi + 0.025, f"{100 * h:.1f}\\%", ha="center", va="bottom", fontsize=4.7)
        if hi - lo < 1e-6:
            continue
        ax_e.errorbar(dx, h, yerr=[[h - lo], [hi - h]], fmt="none", **err, zorder=3)
    ax_e.set_xlim(-0.5, 2.5)
    ax_e.set_ylim(0, 1.0)
    ax_e.set_yticks([0, 0.5, 1.0])
    ax_e.set_xticks([0.0, 1.0, 2.0], [r"$\tau^{0}$", r"$\tau^{\star}$", "+fallback"], fontsize=4.7)
    ax_e.set_ylabel(r"Success", labelpad=1)
    ax_e.set_title("(d)", loc="left", pad=2, fontsize=7)
    ax_e.tick_params(length=2.0, width=0.5, pad=1)
    ax_e.spines["top"].set_visible(False)
    ax_e.spines["right"].set_visible(False)
    ax_e.yaxis.grid(True, color=GRID, lw=0.45, zorder=0)
    ax_e.set_axisbelow(True)
    ax_e.legend(
        frameon=False, loc="lower left", bbox_to_anchor=(0.15, 1.0),
        ncol=3, fontsize=4.5, columnspacing=0.4,
        handlelength=0.6, handletextpad=0.2, borderaxespad=0,
    )

    for i, b in enumerate(labels):
        s = stats[b]
        t0p, t0e, prop, hard, sp, se = s["mean"]
        xi = x[i]
        ax.bar(xi - w / 2, t0p, w, color=TAU0_PLAN, edgecolor="none", zorder=2)
        ax.bar(xi - w / 2, t0e, w, bottom=t0p, color=TAU0_EXEC, edgecolor="none", zorder=2)
        ax.bar(xi + w / 2, prop, w, color=NEW_PROP, edgecolor="none", zorder=2)
        ax.bar(xi + w / 2, hard, w, bottom=prop, color=NEW_HARD, edgecolor="none", zorder=2)
        ax.bar(xi + w / 2, sp, w, bottom=prop + hard, color=NEW_PLAN, edgecolor="none", zorder=2)
        ax.bar(xi + w / 2, se, w, bottom=prop + hard + sp, color=NEW_EXEC, edgecolor="none", zorder=2)
        for dx, height, lo, hi in (
            (xi - w / 2, t0p + t0e, s["total_lo"][0], s["total_hi"][0]),
            (xi + w / 2, prop + hard + sp + se, s["total_lo"][1], s["total_hi"][1]),
        ):
            if hi - lo < 1e-6:
                continue
            ax.errorbar(dx, height, yerr=[[height - lo], [hi - height]], fmt="none", **err, zorder=3)
    ax.set_xlim(x[0] - 0.55, x[-1] + 0.55)
    ax.set_ylim(0, 60)
    ax.set_yticks([0, 20, 40])
    ax.set_xticks(x, [rf"$C^{{\star}}:{a}\textrm{{-}}{b}$" for a, b in labels], fontsize=5.0)
    ax.set_ylabel(r"Time (s)", labelpad=2)
    ax.yaxis.set_label_coords(-0.16, 0.5)
    ax.set_title("(e)", loc="left", pad=2, fontsize=7)
    ax.tick_params(axis="y", length=2.0, width=0.5, pad=1.5)
    ax.tick_params(axis="x", length=2.0, width=0.5, pad=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    kw = dict(
        frameon=False, fontsize=5.2, handlelength=0.8,
        handletextpad=0.25, labelspacing=0.25, borderaxespad=0.1,
        loc="upper left",
    )
    leg0 = ax.legend(
        [Patch(facecolor=TAU0_PLAN, edgecolor="none"),
         Patch(facecolor=TAU0_EXEC, edgecolor="none")],
        [r"$\tau^{0}$ $T_{\rm plan}$", r"$\tau^{0}$ $T_{\rm exec}$"],
        bbox_to_anchor=(0.0, 1.0), **kw,
    )
    ax.add_artist(leg0)
    leg1 = ax.legend(
        [Patch(facecolor=NEW_PROP, edgecolor="none"),
         Patch(facecolor=NEW_HARD, edgecolor="none")],
        [r"$\tau^{\star}$ $T_{\rm prop}$", r"$\tau^{\star}$ $T_{\rm ver}$"],
        bbox_to_anchor=(0.40, 1.0), **kw,
    )
    ax.add_artist(leg1)
    ax.legend(
        [Patch(facecolor=NEW_PLAN, edgecolor="none"),
         Patch(facecolor=NEW_EXEC, edgecolor="none")],
        [r"$\tau^{\star}$ $T_{\rm plan}$", r"$\tau^{\star}$ $T_{\rm exec}$"],
        bbox_to_anchor=(0.74, 1.0), **kw,
    )

    path = Path("/tmp/task_time_bottom.pdf")
    fig.savefig(path, facecolor="white", edgecolor="none")
    plt.close(fig)
    return path


def _compose(top: Path, bottom: Path) -> None:
    out = PageObject.create_blank_page(width=PAGE_W, height=PAGE_H)
    top_page = PdfReader(str(top)).pages[0]
    bot_page = PdfReader(str(bottom)).pages[0]
    # bottom at y=0, top shifted up by C_H + ROW_GAP
    from pypdf import Transformation
    out.merge_page(bot_page)
    out.merge_transformed_page(top_page, Transformation().translate(0, C_H + ROW_GAP))
    writer = PdfWriter()
    writer.add_page(out)
    with OUT.open("wb") as f:
        writer.write(f)


def main():
    rates = _rates_vs_ks()
    topt = _topt_vs_ks()
    bars = _bar_stats()
    outcomes = _outcome_stats()
    print("R_dec", [round(v, 3) for v in rates["dec"]["mean"]])
    print("R0   ", [round(v, 3) for v in rates["r0"]["mean"]])
    print("Topt ", [round(v, 2) for v in topt["mean"]])
    print(
        "outcomes tau0/star",
        round(outcomes["tau0"]["mean"], 3),
        round(outcomes["star"]["mean"], 3),
        "both/rescue/fallback",
        round(outcomes["both"]["mean"], 3),
        round(outcomes["rescue"]["mean"], 3),
        round(outcomes["fallback"]["mean"], 3),
        "n", outcomes["n_trial"],
    )
    _compose(_top_panel(rates, topt), _bottom_panel(bars, outcomes))
    print(OUT, "size_pt", round(PAGE_W, 2), round(PAGE_H, 2))


if __name__ == "__main__":
    main()
