"""Fig. 6 (a)-(d): ESDP-CMA versus HGDP-CMA.

ESDP uses the latest finished campaign. HGDP does not use the EBM and stays
on paired_flat_v1. Repair panels include Bx.

Run from Drag_project with PYTHONPATH=<wrs>:<Drag_project>.
"""
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D

from new_experiment.ral_v2.campaign import matching_rows, opt_dir
from new_experiment.ral_v2.retime_fig6 import _latest, ks_times
from new_experiment.ral_v2.summarize_flat import (
    HARD_METHOD,
    MAIN_METHOD,
    _blob,
    _style_rate_ax,
)

OIDS = ("bottle", "bunny", "big_screwer", "mug", "pitcher", "long_bench", "big_box")
WALL = {"long_bench", "big_box"}
HGDP_KS = (10, 30, 60, 110)
ESDP_COLOR = "#006400"
ESDP = {
    ("big_box", "refinement"): "paired_flat_v1_famgap",
    ("big_box", "repair"): "paired_flat_v1_famgap",
    ("long_bench", "refinement"): "paired_flat_v1_famgap",
    ("long_bench", "repair"): "paired_flat_v1_famgap",
}


def _campaign(oid, kind, method):
    if method == MAIN_METHOD:
        return ESDP.get((oid, kind), "paired_flat_v1")
    return "paired_flat_v1"


def _rates(verified, c0, ks):
    """Lexmin over τ0 plus the first h verified proposals."""
    n = max(0, len(verified) - 1)
    c0 = float("inf") if c0 is None else float(c0)
    r0, dec, pas = [], [], []
    for h in ks:
        best = None
        sel = None
        for c in verified[:1 + min(int(h), n)]:
            if not c.get("hard_pass"):
                continue
            cs = float(c.get("c_star", float("inf")))
            js = float(c.get("j_shgdp", float("inf")))
            if not (np.isfinite(cs) and np.isfinite(js)):
                continue
            key = (cs, js, str(c.get("candidate_id")))
            if best is None or key < best:
                best, sel = key, cs
        r0.append(0.0 if sel is None else float(sel == 0.0))
        dec.append(0.0 if sel is None else float(sel < c0))
        pas.append(0.0 if sel is None else 1.0)
    return r0, dec, pas


def _replay(row):
    out = {}
    for item in row.get("c_mismatch") or []:
        cid, c1 = (item[1], item[3]) if len(item) == 4 else (item[0], item[2])
        out[str(cid)] = float(c1)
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
        if not np.isfinite(updated["c_star"]):
            updated["hard_pass"] = False
        out.append(updated)
    return out


def _one(oid, kind, method, times, replays, ks):
    campaign = _campaign(oid, kind, method)
    base = opt_dir(oid, "G20", kind, campaign)
    rows = [
        r for r in matching_rows(base / "trials.jsonl", campaign=campaign)
        if r.get("method") == method
    ]
    by_task = defaultdict(list)
    for r in rows:
        key = f"{oid}:{kind}:{method}:{r['task_id']}:{int(r['seed'])}"
        got = times.get(key)
        if got is None or any(k not in got for k in ks):
            continue
        blob = _blob(base, r)
        if blob is None:
            continue
        verified = _apply(blob.get("verified_anytime") or blob.get("verified") or [], replays.get(key))
        r0, dec, pas = _rates(verified, r.get("initial_c_star"), ks)
        by_task[r["task_id"]].append((r0, [got[k] for k in ks], dec, pas))
    tasks = {
        task_id: {
            "R0": [float(v) for v in np.mean([s[0] for s in samples], axis=0)],
            "R_dec": [float(v) for v in np.mean([s[2] for s in samples], axis=0)],
            "R_pass": [float(v) for v in np.mean([s[3] for s in samples], axis=0)],
            "runtime": [float(v) for v in np.mean([s[1] for s in samples], axis=0)],
        }
        for task_id, samples in by_task.items()
    }
    return {"campaign": campaign, "n_tasks": len(by_task), "tasks": tasks}


def _prefix(wave_s, wave_n, targets):
    out = {}
    acc_n = 0
    acc_t = 0.0
    for dt, n in zip(wave_s, wave_n):
        acc_n += int(n)
        acc_t += float(dt)
        for k in targets:
            if k not in out and acc_n >= k:
                out[k] = acc_t
    return out


def _budgets(row):
    oid = row.get("object_id")
    if oid not in OIDS or (oid in WALL and row.get("wall_y") != 0.88):
        return {}
    if row.get("method") == MAIN_METHOD:
        got = ks_times(row)
        return {10: got[10]} if 10 in got else {}
    if row.get("wave_s"):
        return _prefix(row["wave_s"], row["wave_n"], HGDP_KS)
    return {}


def build():
    times, replays = {}, {}
    for key, row in _latest().items():
        got = _budgets(row)
        if not got:
            continue
        times[key] = got
        replays[key] = _replay(row)
    objects = {}
    for oid in OIDS:
        objects[oid] = {}
        for kind in ("refinement", "repair"):
            es = _one(oid, kind, MAIN_METHOD, times, replays, (10,))
            hd = _one(oid, kind, HARD_METHOD, times, replays, HGDP_KS)
            objects[oid][kind] = {MAIN_METHOD: es, HARD_METHOD: hd}
            print(
                f"{oid:12} {kind:11} esdp={es['campaign']} n={es['n_tasks']} "
                f"hard n={hd['n_tasks']}"
            )
    return {"objects": objects}


def _object_mean(blob, kind, method, metric):
    xs, ys = [], []
    for oid, obj in blob["objects"].items():
        tasks = ((obj.get(kind) or {}).get(method) or {}).get("tasks") or {}
        if len(tasks) < 8:
            continue
        xs.append(np.mean([t["runtime"] for t in tasks.values()], axis=0))
        ys.append(np.mean([t[metric] for t in tasks.values()], axis=0))
    if len(xs) < len(OIDS):
        return None
    x = np.asarray(xs, float)
    y = np.asarray(ys, float)
    return {
        "runtime": [float(v) for v in x.mean(0)],
        metric: [float(v) for v in y.mean(0)],
        metric + "_lo": [float(v) for v in y.min(0)],
        metric + "_hi": [float(v) for v in y.max(0)],
    }


def plot(blob):
    for name in ("Times_New_Roman.ttf", "Times_New_Roman_Bold.ttf"):
        p = Path("/usr/share/fonts/truetype/msttcorefonts") / name
        if p.is_file():
            font_manager.fontManager.addfont(str(p))
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.6,
    })
    anytime = (
        ("refinement", "R_dec", r"$R_{\mathrm{dec}}$", r"(a)  Refinement"),
        ("refinement", "R0", r"$R_0$", r"(b)  Refinement"),
        ("repair", "R_pass", r"$R_{\mathrm{pass}}$", r"(c)  Repair"),
        ("repair", "R0", r"$R_0$", r"(d)  Repair"),
    )
    fig = plt.figure(figsize=(1.85, 2.62))
    axes = []
    paired_rows = []
    for c, (kind, metric, ylabel, title) in enumerate(anytime):
        ax = fig.add_subplot(4, 1, c + 1)
        axes.append(ax)
        panel = {}
        for method in (MAIN_METHOD, HARD_METHOD):
            panel[method] = _object_mean(blob, kind, method, metric)
        paired_rows.append(panel[MAIN_METHOD] and panel[HARD_METHOD])
        print(kind, metric, "tasks",
              {oid: (
                  len(((blob["objects"][oid].get(kind) or {}).get(MAIN_METHOD) or {}).get("tasks") or {}),
                  len(((blob["objects"][oid].get(kind) or {}).get(HARD_METHOD) or {}).get("tasks") or {}),
              ) for oid in OIDS})
        for method, color, ls in (
            (MAIN_METHOD, ESDP_COLOR, "-"),
            (HARD_METHOD, "#3A8FB7", "--"),
        ):
            d = panel[method] or {}
            x, y = d.get("runtime") or [], d.get(metric) or []
            lo, hi = d.get(metric + "_lo") or [], d.get(metric + "_hi") or []
            print(" ", method, "y", [round(v, 3) for v in y], "x", [round(v, 1) for v in x],
                  "lo", [round(v, 3) for v in lo], "hi", [round(v, 3) for v in hi])
            if not x or any(v is None for v in list(x) + list(y) + list(lo) + list(hi)):
                continue
            ax.fill_between([0, *x], [0, *lo], [0, *hi], color=color, alpha=0.35, lw=0)
            ax.plot([0, *x], [0, *y], color=color, ls=ls, lw=1.25)
            ax.plot(x, y, "o", color=color, ms=3.5, markeredgecolor="white", markeredgewidth=0.35)
        ax.set_title(title, loc="left", fontsize=7, pad=0.5)
        ax.set_ylabel(ylabel, fontsize=7, labelpad=1)
        if c == 3:
            ax.set_xlabel(r"Mean $T_{\mathrm{opt}}$ (s)", fontsize=6.5, labelpad=0.5)
        ax.tick_params(axis="x", labelsize=6, pad=0.4)
        _style_rate_ax(ax)
    fig.subplots_adjust(left=0.23, right=0.98, bottom=0.10, top=0.98, hspace=0.70)
    fig.canvas.draw()
    pos = axes[-1].get_position()
    inv = fig.transFigure.inverted()
    y_leg = axes[-1].xaxis.get_label().get_window_extent(fig.canvas.get_renderer()).transformed(inv).y0 - 0.004
    fig.legend(
        handles=[
            Line2D([0], [0], color=ESDP_COLOR, ls="-", marker="o", lw=1.25, ms=3.5,
                   markeredgecolor="white", markeredgewidth=0.35, label="ESDP-CMA"),
            Line2D([0], [0], color="#3A8FB7", ls="--", marker="o", lw=1.25, ms=3.5,
                   markeredgecolor="white", markeredgewidth=0.35, label="HGDP-CMA"),
        ],
        frameon=False, loc="upper center", ncol=2,
        bbox_to_anchor=((pos.x0 + pos.x1) / 2, y_leg),
        handlelength=1.5, handletextpad=0.25, fontsize=6.5, columnspacing=0.6,
    )
    if any(p is None for p in paired_rows):
        plt.close(fig)
        print("Ks timings are not complete; figure not written")
        return
    fig.savefig("paper/imgs/anytime_cost.jpg", dpi=300, bbox_inches="tight", pad_inches=0.02)
    fig.savefig("paper/imgs/anytime_cost.pdf", bbox_inches="tight", pad_inches=0.02)
    print("wrote anytime_cost")


if __name__ == "__main__":
    plot(build())
