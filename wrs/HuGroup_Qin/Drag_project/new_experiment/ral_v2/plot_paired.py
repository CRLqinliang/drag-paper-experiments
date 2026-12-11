"""Paired_v1 figures. Old N=50 images stay untouched."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from new_experiment.paths import DRAG_PROJECT_ROOT
from new_experiment.ral_v2 import CONNECTIVITY_SUBSETS, GRASP_SUBSETS, PAIRED_PROTOCOL
from new_experiment.ral_v2.atomic_io import write_json_atomic
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT
from new_experiment.ral_v2.objects import DISPLAY_NAMES, OBJECT_IDS


def _json(path: Path):
    return json.loads(path.read_text()) if path.is_file() else None


def _e01(fig: Path):
    rates = {s: {"zero": [], "mid": [], "fail": []} for s in CONNECTIVITY_SUBSETS}
    have = False
    for oid in OBJECT_IDS:
        d = _json(RAL_V2_ROOT / oid / "results" / "RAL_E01_paired_v1" / "e01_summary.json")
        if not d:
            continue
        have = True
        for s, c in (d.get("by_subset") or {}).items():
            n = max(1, sum(c.values()))
            rates[s]["zero"].append(c.get("zero", 0) / n)
            rates[s]["mid"].append(c.get("mid", 0) / n)
            rates[s]["fail"].append((c.get("fail", 0) + c.get("endpoint_invalid", 0)) / n)
    if not have:
        return False
    xs = np.arange(len(CONNECTIVITY_SUBSETS))
    figp, ax = plt.subplots(figsize=(6.2, 2.8))
    for key, col in (("zero", "#2ca02c"), ("mid", "#ff7f0e"), ("fail", "#d62728")):
        mu = [float(np.mean(rates[s][key])) if rates[s][key] else np.nan for s in CONNECTIVITY_SUBSETS]
        lo = [float(np.min(rates[s][key])) if rates[s][key] else np.nan for s in CONNECTIVITY_SUBSETS]
        hi = [float(np.max(rates[s][key])) if rates[s][key] else np.nan for s in CONNECTIVITY_SUBSETS]
        ax.plot(xs, mu, "-o", color=col, label=key, ms=4)
        ax.fill_between(xs, lo, hi, color=col, alpha=0.15)
    ax.set_xticks(xs, CONNECTIVITY_SUBSETS)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=8)
    ax.set_ylabel("rate")
    figp.tight_layout()
    figp.savefig(fig / "e01_connectivity.jpg", dpi=200)
    plt.close(figp)
    return True


def _e02(fig: Path):
    d = _json(RAL_V2_ROOT / "e02_rank_summary_paired_v1.json")
    if not d:
        return False
    methods = ["j_pos", "j_esdp_without_beta", "j_best", "j_esdp"]
    figp, ax = plt.subplots(figsize=(6.2, 2.8))
    x = np.arange(len(OBJECT_IDS))
    w = 0.15
    for i, m in enumerate(methods):
        ys = []
        for oid in OBJECT_IDS:
            blk = ((d.get("objects") or {}).get(oid) or {}).get("G20") or {}
            ys.append(((blk.get("methods") or {}).get(m) or {}).get("rho_j", np.nan))
        ax.bar(x + (i - 1.5) * w, ys, w, label=m)
    ax.set_xticks(x, [DISPLAY_NAMES[o] for o in OBJECT_IDS], rotation=15)
    ax.set_ylabel(r"Spearman $\rho$")
    ax.legend(frameon=False, fontsize=7, ncol=3)
    figp.tight_layout()
    figp.savefig(fig / "e02_surrogate.jpg", dpi=200)
    plt.close(figp)
    return True


def _opt(fig: Path):
    d = _json(RAL_V2_ROOT / "paired_v1_summary.json")
    if not d or d.get("status") != "complete":
        return False
    figp, ax = plt.subplots(figsize=(6.2, 2.8))
    x = np.arange(len(OBJECT_IDS))
    w = 0.22
    for i, sub in enumerate(GRASP_SUBSETS):
        ys = []
        for oid in OBJECT_IDS:
            blk = ((d.get("objects") or {}).get(oid) or {}).get("opt", {}).get(sub, {})
            r0 = blk.get("R0_overall")
            ys.append(r0[0] if isinstance(r0, list) else np.nan)
        ax.bar(x + (i - 1) * w, ys, w, label=sub)
    ax.set_xticks(x, [DISPLAY_NAMES[o] for o in OBJECT_IDS], rotation=15)
    ax.set_ylabel(r"$R_0$")
    ax.legend(frameon=False, fontsize=8)
    figp.tight_layout()
    figp.savefig(fig / "e03_e04_paired.jpg", dpi=200)
    plt.close(figp)
    return True


def _policies(fig: Path):
    d = _json(RAL_V2_ROOT / "full_plan_policies_summary_v1.json")
    if not d or not d.get("n_total"):
        return False
    from new_experiment.ral_v2.connectivity_policies import CELLS, POLICIES
    figp, axes = plt.subplots(2, 2, figsize=(7.2, 5.2), sharey=True)
    x = np.arange(len(POLICIES))
    for ax, cell in zip(axes.ravel(), CELLS):
        ys, lo, hi = [], [], []
        for p in POLICIES:
            vals = []
            for oid in OBJECT_IDS:
                m = (((d.get("objects") or {}).get(oid) or {}).get("cells") or {}).get(cell, {}).get(p, {})
                suc = m.get("full_plan_success")
                if suc:
                    vals.append(suc[0])
            if vals:
                ys.append(float(np.mean(vals)))
                lo.append(float(np.min(vals)))
                hi.append(float(np.max(vals)))
            else:
                ys.append(np.nan); lo.append(np.nan); hi.append(np.nan)
        ax.bar(x, ys, color=["#7f7f7f", "#1f77b4", "#2ca02c"])
        ax.errorbar(x, ys, yerr=[np.array(ys) - np.array(lo), np.array(hi) - np.array(ys)], fmt="none", ecolor="k")
        ax.set_xticks(x, ["fixed", "path", "hybrid"], fontsize=8)
        ax.set_title(cell, fontsize=9)
        ax.set_ylim(0, 1)
    axes[0, 0].set_ylabel("full-plan success")
    figp.tight_layout()
    figp.savefig(fig / "full_plan_policies.jpg", dpi=200)
    plt.close(figp)
    return True


def main():
    summary = _json(RAL_V2_ROOT / "paired_v1_summary.json") or {}
    fig = DRAG_PROJECT_ROOT / "paper" / "imgs" / "paired_v1"
    fig.mkdir(parents=True, exist_ok=True)
    wrote = {
        "e01": _e01(fig),
        "e02": _e02(fig),
        "opt": _opt(fig),
        "policies": _policies(fig),
    }
    write_json_atomic(fig / "README_NOT_REPORTED.json", {
        "protocol": PAIRED_PROTOCOL,
        "status": summary.get("status", "not_reported"),
        "figures": wrote,
        "note": "Old N=50 figures stay in paper/imgs as pressure-test only.",
    })
    print("wrote", fig, wrote)


if __name__ == "__main__":
    main()
