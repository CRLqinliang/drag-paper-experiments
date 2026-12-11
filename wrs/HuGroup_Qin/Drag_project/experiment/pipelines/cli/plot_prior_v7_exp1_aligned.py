"""Improved Exp.1 figure: paired low-vs-high gap + F_K concentration.

Motivation: averaging strata with different minimum release cost C* onto one
absolute-k axis, then showing marginal per-group CIs, makes the "low-J_shgdp
paths are wider at k=C*" property hard to read (between-task variance
dominates and the marginal CIs overlap). This two-panel figure instead reports
only the two quantities that most directly support the paper's claim:

  (A) the PAIRED difference dQ = Q_low - Q_high, computed within each
      (task, C*) stratum at k = C* and k = C*+1, together with its
      stratum-bootstrap CI and the low>high win-rate; and
  (B) the cumulative F_K concentration curve, showing that supported mass is
      driven by a small number of low-release levels.

Reads the frozen common pool (test_pools.json). Read-only; writes figures into
exp1_utility/.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiment.protocol_v2.prior_v7_spectrum import _tertile_labels, pi_m

OFFSETS = (0, 1)
COLORS = {"low": "#1a7a40", "mid": "#4a9f8a", "high": "#1f5fa8"}
LABELS = {
    "low": r"low $J_{\mathrm{shgdp}}$",
    "mid": r"mid $J_{\mathrm{shgdp}}$",
    "high": r"high $J_{\mathrm{shgdp}}$",
}


def _q_at(pi: np.ndarray, log_s_by_k, k: int) -> float:
    if k < 0 or k >= len(pi) or k >= len(log_s_by_k):
        return float("nan")
    denom = float(pi[k])
    if denom <= 1e-30:
        return float("nan")
    lv = float(log_s_by_k[k])
    s = math.exp(lv) if math.isfinite(lv) else 0.0
    return s / denom


def _f_k(log_s_by_k, k_max: int, log_s_h: float) -> np.ndarray:
    s = np.zeros(k_max + 1)
    for k in range(k_max + 1):
        if k < len(log_s_by_k):
            lv = float(log_s_by_k[k])
            s[k] = math.exp(lv) if math.isfinite(lv) else 0.0
    total = math.exp(log_s_h) if math.isfinite(log_s_h) else float(s.sum())
    if total <= 0:
        return np.full(k_max + 1, np.nan)
    return np.cumsum(s) / total


def _load_strata(pools_path: Path):
    blob = json.loads(pools_path.read_text(encoding="utf-8"))
    strata: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for task in blob:
        tid = str(task["task_id"])
        for e in task.get("pool") or []:
            if not e.get("hard_pass"):
                continue
            j = float(e.get("j_shgdp", float("inf")))
            if not math.isfinite(j):
                continue
            n_rg, n_sw = e.get("n_rg_star"), e.get("n_sw_star")
            if n_rg is None or n_sw is None:
                continue
            c = int(n_rg) + int(n_sw)
            strata[(tid, c)].append({
                "task_id": tid,
                "j": j,
                "c": c,
                "log_s_by_k": e["log_s_h_by_k"],
                "log_s_h": float(e.get("log_s_h", float("-inf"))),
            })
    return strata


def _bootstrap_curve(per_task_vals: dict[str, list[float]], n_boot=2000, seed=0):
    """Task-level bootstrap of the mean of per-entry values."""
    tids = list(per_task_vals.keys())
    if not tids:
        return float("nan"), (float("nan"), float("nan"))
    flat = [v for vs in per_task_vals.values() for v in vs]
    point = float(np.mean(flat)) if flat else float("nan")
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        pick = rng.choice(tids, size=len(tids), replace=True)
        vals = [v for tid in pick for v in per_task_vals[tid]]
        if vals:
            boots.append(np.mean(vals))
    if not boots:
        return point, (float("nan"), float("nan"))
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return point, (float(lo), float(hi))


def build(pools_path: Path, min_stratum_n: int = 5):
    strata = _load_strata(pools_path)
    pi = np.asarray(pi_m(0.5, 0.5, 80), dtype=float)
    k_max = 5

    # F_K per-entry, group -> task -> list of F_K arrays
    fk: dict[str, dict[str, list[np.ndarray]]] = {
        g: defaultdict(list) for g in ("low", "mid", "high")
    }
    # Paired within-stratum group means at each offset
    pairs: dict[int, list[tuple[float, float]]] = {d: [] for d in OFFSETS}
    n_strata = 0

    for (tid, c), rows in strata.items():
        if len(rows) < min_stratum_n:
            continue
        n_strata += 1
        labels = _tertile_labels([r["j"] for r in rows])
        buck: dict[str, list[dict]] = defaultdict(list)
        for lab, r in zip(labels, rows):
            buck[lab].append(r)
            fk[lab][tid].append(_f_k(r["log_s_by_k"], k_max, r["log_s_h"]))

        def gmean(lab: str, d: int) -> float:
            vs = [_q_at(pi, r["log_s_by_k"], r["c"] + d) for r in buck[lab]]
            vs = [v for v in vs if not math.isnan(v)]
            return float(np.mean(vs)) if vs else float("nan")

        for d in OFFSETS:
            ql, qh = gmean("low", d), gmean("high", d)
            if not (math.isnan(ql) or math.isnan(qh)):
                pairs[d].append((ql, qh))

    return fk, pairs, n_strata, k_max


def _winrate(pairs, seed=0, n_boot=3000):
    a = np.array([p[0] for p in pairs])
    b = np.array([p[1] for p in pairs])
    diff = a - b
    rng = np.random.default_rng(seed)
    n = len(diff)
    wb, db = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        wb.append(np.mean(a[idx] > b[idx]))
        db.append(np.mean(diff[idx]))
    return {
        "n": n,
        "win_rate": float(np.mean(a > b)),
        "win_ci": [float(x) for x in np.quantile(wb, [0.025, 0.975])],
        "mean_diff": float(np.mean(diff)),
        "diff_ci": [float(x) for x in np.quantile(db, [0.025, 0.975])],
        "diffs": diff,
    }


def plot(fk, pairs, n_strata, k_max, out_dir: Path):
    fs = 15
    with plt.rc_context({
        "font.family": "serif", "font.size": fs, "mathtext.fontset": "stix",
    }):
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

        # -------- Panel A: paired low-vs-high difference --------
        # Discrete categories only: every stratum point shares the exact x
        # of k=C* or k=C*+1 (no horizontal jitter).
        ax = axes[0]
        stats = {d: _winrate(pairs[d]) for d in (0, 1)}
        positions = [0, 1]
        y_floor = 1e-6
        for pos, d in zip(positions, (0, 1)):
            diffs = np.clip(stats[d]["diffs"], y_floor, None)
            # Exact categorical x; use vertical tick markers so marker width
            # does not look like horizontal jitter.
            ax.plot(
                np.full(len(diffs), pos), diffs,
                linestyle="None", marker="|", markersize=10,
                markeredgewidth=1.2, color=COLORS["low"], alpha=0.55,
                zorder=3,
            )
            md = stats[d]["mean_diff"]
            lo, hi = stats[d]["diff_ci"]
            ax.errorbar(
                pos, md, yerr=[[md - max(lo, y_floor)], [hi - md]],
                fmt="s", color="#b3452c", ms=9, capsize=6, lw=2, zorder=4,
            )
            wr = stats[d]["win_rate"]
            ax.annotate(
                f"{int(round(wr * len(stats[d]['diffs'])))}/{len(stats[d]['diffs'])} low$>$high",
                xy=(pos, 0.97), xycoords=("data", "axes fraction"),
                ha="center", va="top", fontsize=10.5, color="#b3452c",
            )
        ax.axhline(y_floor, color="k", lw=1.0, ls="--", alpha=0.5)
        ax.set_yscale("log")
        ax.set_ylim(y_floor * 0.7, 2e-2)
        ax.set_xticks(positions)
        ax.set_xticklabels([r"$k=C^\star$", r"$k=C^\star{+}1$"])
        ax.set_xlim(-0.5, 1.5)
        ax.set_ylabel(r"paired $\Delta Q = Q_{\mathrm{low}}-Q_{\mathrm{high}}$")
        ax.set_title("(A) Within-stratum paired gap")
        ax.grid(True, ls=":", alpha=0.35, axis="y")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # -------- Panel B: cumulative concentration F_K --------
        ax = axes[1]
        ks = np.arange(k_max + 1)
        markers = {"low": "o", "mid": "s", "high": "^"}
        for g in ("low", "mid", "high"):
            per_task = {tid: [np.nanmean(np.vstack(arrs), axis=0)]
                        for tid, arrs in fk[g].items() if arrs}
            means, los, his = [], [], []
            for k in range(k_max + 1):
                d = {tid: [v[0][k]] for tid, v in per_task.items()}
                pt, (lo, hi) = _bootstrap_curve(d)
                means.append(pt)
                los.append(lo)
                his.append(hi)
            ax.plot(ks, means, marker=markers[g], ls="-", lw=2.0, ms=6,
                     color=COLORS[g], label=LABELS[g], alpha=0.9)
            ax.fill_between(ks, los, his, color=COLORS[g], alpha=0.10)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xticks(ks)
        ax.set_xlabel(r"release level $k$")
        ax.set_ylabel(r"$F_K$ (cumulative supported mass)")
        ax.set_title("(B) Low-release concentration")
        ax.grid(True, ls=":", alpha=0.35)
        ax.legend(frameon=False, fontsize=12, loc="lower right")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        fig.suptitle(
            f"Exp.1 $J_{{\\mathrm{{shgdp}}}}$ path-width evidence "
            f"($n_{{\\mathrm{{strata}}}}={n_strata}$, task/stratum bootstrap 95\\% CI)",
            fontsize=13, y=1.02,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        out = out_dir / "exp1_aligned_spectrum"
        fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")
        fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
        plt.close(fig)
    return out.with_suffix(".png"), stats


def main() -> None:
    p = argparse.ArgumentParser(description="Exp.1 C*-aligned width figure")
    p.add_argument(
        "--pools",
        default="experiment/results/paper/prior_v7/common_pool/test_pools.json",
    )
    p.add_argument("--out_dir", default="experiment/results/paper/prior_v7/exp1_utility")
    p.add_argument("--min_stratum_n", type=int, default=5)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fk, pairs, n_strata, k_max = build(Path(args.pools), args.min_stratum_n)
    png, stats = plot(fk, pairs, n_strata, k_max, out_dir)
    report = {
        "n_strata": n_strata,
        "figure": str(png),
        "paired": {
            f"d={d}": {k: v for k, v in s.items() if k != "diffs"}
            for d, s in stats.items()
        },
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
