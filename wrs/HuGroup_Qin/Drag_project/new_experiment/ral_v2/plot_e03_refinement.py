"""RAL-E03 plots: three dual-panel figures + efficiency summary."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from new_experiment.common.bootstrap import parent_cluster_bootstrap
from new_experiment.common.results_io import load_json, write_json
from new_experiment.experiments.cal_joint.e04_pareto_lib import select_under_budget
from new_experiment.paths import ensure_pythonpath
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT

ensure_pythonpath()

from matplotlib import font_manager
for _p in (
    "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf",
    "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Bold.ttf",
    "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Italic.ttf",
    "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Bold_Italic.ttf",
):
    font_manager.fontManager.addfont(_p)
plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

FIG1 = [
    "cma_j_pos",
    "cma_j_esdp_without_beta",
    "cma_j_best",
    "cma_j_esdp",
]
FIG2 = [
    "cma_j_esdp",
    "gd_j_esdp",
    "langevin_j_esdp",
    "random_j_esdp",
]
FIG3 = ["cma_j_esdp", "cma_hard"]
DPI = 300
FS = 15
LW = 2.2
plt.rcParams.update({
    "font.size": FS,
    "axes.labelsize": FS,
    "axes.titlesize": FS,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 12,
    "lines.linewidth": LW,
    "axes.linewidth": 1.2,
})
LABELS = {
    "cma_j_pos": r"$J_{\rm pos}$ / CMA",
    "cma_j_esdp_without_beta": r"$J_{\rm esdp}^{-\beta}$ / CMA",
    "cma_j_best": r"$J_{\rm best}$ / CMA",
    "cma_j_sum": r"$J_{\rm sum}$ / CMA",
    "cma_j_esdp": r"$J_{\rm esdp}$ / CMA",
    "gd_j_esdp": r"$J_{\rm esdp}$ / GD",
    "langevin_j_esdp": r"$J_{\rm esdp}$ / Langevin",
    "random_j_esdp": r"$J_{\rm esdp}$ / Random",
    "cma_hard": r"lex$(C^\star,J_{\rm shgdp})$ / CMA",
}
COLORS = {
    "cma_j_esdp": "#d62728",
    "cma_j_pos": "#1f77b4",
    "cma_j_esdp_without_beta": "#ff7f0e",
    "cma_j_best": "#2ca02c",
    "cma_j_sum": "#9467bd",
    "gd_j_esdp": "#e377c2",
    "langevin_j_esdp": "#8c564b",
    "random_j_esdp": "#7f7f7f",
    "cma_hard": "#17becf",
}


def _load_rows(results: Path) -> list[dict]:
    p = results / "trials.jsonl"
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    for r in rows:
        if r.get("method") == "cma_hard_lex":
            r["method"] = "cma_hard"
    return rows


def _cstar_change_summary(rows: list[dict], results: Path, methods: list[str], split: str) -> dict:
    out = {}
    for m in methods:
        sub = [r for r in rows if r["method"] == m and r["split"] == split]
        if not sub:
            out[m] = None
            continue
        imp = unch = wors = r0 = 0
        cs = []
        for r in sub:
            verified = _verified(r, results)
            sel = select_under_budget(verified, float("inf"))
            c0 = float(r["initial_c_star"])
            if sel is None:
                c1 = c0
            else:
                c1 = float(sel["c_star"])
            cs.append(c1)
            if c1 == 0.0:
                r0 += 1
            if c1 < c0:
                imp += 1
            elif c1 == c0:
                unch += 1
            else:
                wors += 1
        n = len(sub)
        out[m] = {
            "n": n,
            "R0": r0 / n,
            "improved": imp / n,
            "unchanged": unch / n,
            "worsened": wors / n,
            "mean_c_star": float(np.mean(cs)) if cs else None,
        }
    return out


_BLOB_CACHE: dict[str, dict] = {}


def _clear_blob_cache() -> None:
    _BLOB_CACHE.clear()


def _candidate_blob(results: Path, candidate_json: str) -> dict:
    key = str((results / candidate_json).resolve())
    if key not in _BLOB_CACHE:
        _BLOB_CACHE[key] = load_json(results / candidate_json)
    return _BLOB_CACHE[key]


def _verified(row: dict, results: Path) -> list[dict]:
    return list(_candidate_blob(results, row["candidate_json"]).get("verified") or [])


def freeze_b_grid(rows: list[dict], results: Path, methods: list[str], split: str = "refinement_calibration") -> np.ndarray:
    """Common deviation-budget grid from calibration hard-pass J_dev values."""
    all_b = {0.0}
    for r in rows:
        if r["split"] != split or r["method"] not in methods:
            continue
        for c in _verified(r, results):
            if bool(c.get("hard_pass")) and np.isfinite(float(c["j_dev"])):
                all_b.add(float(c["j_dev"]))
    return np.asarray(sorted(all_b), dtype=np.float64)


def _curves_b(
    rows: list[dict],
    methods: list[str],
    results: Path,
    split: str | None,
    grid: np.ndarray | None = None,
):
    by = defaultdict(list)
    for r in rows:
        if split and r["split"] != split:
            continue
        if r["method"] in methods:
            by[r["method"]].append(r)
    trial = {}
    all_b = {0.0}
    for m, sub in by.items():
        for r in sub:
            verified = _verified(r, results)
            key = (m, r["task_id"], int(r["seed"]))
            trial[key] = {
                "parent_id": r["task_id"],
                "verified": verified,
                "c0": float(r["initial_c_star"]),
                "j0": float(r["initial_j_shgdp"]),
            }
            for c in verified:
                if bool(c.get("hard_pass")) and np.isfinite(float(c["j_dev"])):
                    all_b.add(float(c["j_dev"]))
    if grid is None:
        grid = np.asarray(sorted(all_b), dtype=np.float64)
    else:
        grid = np.asarray(grid, dtype=np.float64)
    out = {}
    for m in methods:
        keys = [k for k in trial if k[0] == m]
        if not keys:
            out[m] = None
            continue
        r0_mat, dj_mat, parents = [], [], []
        for key in keys:
            t = trial[key]
            parents.append(t["parent_id"])
            r0_row, dj_row = [], []
            for b in grid:
                sel = select_under_budget(t["verified"], float(b))
                if sel is None:
                    r0_row.append(0.0)
                    dj_row.append(np.nan)
                else:
                    r0_row.append(1.0 if float(sel["c_star"]) == 0.0 else 0.0)
                    if float(sel["c_star"]) == float(t["c0"]) and float(t["c0"]) > 0.0:
                        dj_row.append(float(t["j0"]) - float(sel["j_shgdp"]))
                    else:
                        dj_row.append(np.nan)
            r0_mat.append(r0_row)
            dj_mat.append(dj_row)
        r0 = np.asarray(r0_mat)
        dj = np.asarray(dj_mat)
        lo, hi = [], []
        for j in range(grid.size):
            boot = parent_cluster_bootstrap(parents, r0[:, j].tolist(), seed=j, n_boot=500)
            lo.append(boot["lo"])
            hi.append(boot["hi"])
        out[m] = {
            "R0": np.mean(r0, axis=0),
            "R0_lo": np.asarray(lo),
            "R0_hi": np.asarray(hi),
            "neg_dj": np.nanmean(dj, axis=0),
            "n_tie": np.sum(np.isfinite(dj), axis=0),
        }
    return grid, out


def _hard_runtime_curve(row: dict, blob: dict, hs: list[int]) -> list[float]:
    cr = blob.get("curve_runtime") or {}
    if cr.get("H") and cr.get("runtime_s"):
        idx = {int(h): i for i, h in enumerate(cr["H"])}
        if all(h in idx for h in hs):
            return [float(cr["runtime_s"][idx[h]]) for h in hs]
    n_hard = max(1, int(row.get("n_hard") or 110))
    total = float(row.get("hard_runtime_s") or row.get("runtime_s") or 0.0)
    return [total * (float(min(h, n_hard)) / float(n_hard)) for h in hs]


def _soft_runtime_curve(row: dict, blob: dict, hs: list[int]) -> list[float]:
    cr = blob.get("curve_runtime") or {}
    if cr.get("H") and cr.get("runtime_s"):
        idx = {int(h): i for i, h in enumerate(cr["H"])}
        if all(h in idx for h in hs):
            return [float(cr["runtime_s"][idx[h]]) for h in hs]
    base = float(row.get("proposal_runtime_s", 0.0)) + float(row.get("shortlist_runtime_s", 0.0))
    hard10 = float(row.get("hard_runtime_s") or 0.0)
    n_hard = max(1, int(row.get("n_hard") or 10))
    return [base + hard10 * (float(min(h, n_hard)) / float(n_hard)) for h in hs]


def _curves_h(rows: list[dict], results: Path, split: str | None):
    hs = [10, 30, 60, 110]
    out = {"H": hs, "methods": {}}
    for method in FIG3:
        sub = [r for r in rows if r["method"] == method and (not split or r["split"] == split)]
        if not sub:
            out["methods"][method] = None
            continue
        r0_mat, dj_mat, n_tie_mat, rt_mat, parents = [], [], [], [], []
        for r in sub:
            blob = _candidate_blob(results, r["candidate_json"])
            ch = blob.get("curve_h") or {}
            if not ch.get("H"):
                continue
            idx = {int(h): i for i, h in enumerate(ch["H"])}
            r0_mat.append([float(ch["R0"][idx[h]]) for h in hs])
            dj_mat.append([float(ch["neg_delta_j_tie"][idx[h]]) for h in hs])
            n_tie_mat.append([int(ch["n_tie"][idx[h]]) for h in hs])
            if method == "cma_hard":
                rt_mat.append(_hard_runtime_curve(r, blob, hs))
            else:
                rt_mat.append(_soft_runtime_curve(r, blob, hs))
            parents.append(r["task_id"])
        if not r0_mat:
            out["methods"][method] = None
            continue
        r0 = np.asarray(r0_mat)
        dj = np.asarray(dj_mat)
        rt = np.asarray(rt_mat)
        lo, hi = [], []
        for j in range(len(hs)):
            boot = parent_cluster_bootstrap(parents, r0[:, j].tolist(), seed=j, n_boot=500)
            lo.append(boot["lo"])
            hi.append(boot["hi"])
        out["methods"][method] = {
            "R0": np.mean(r0, axis=0).tolist(),
            "R0_lo": lo,
            "R0_hi": hi,
            "neg_dj": np.nanmean(dj, axis=0).tolist(),
            "n_tie": np.sum(np.asarray(n_tie_mat), axis=0).tolist(),
            "runtime_s": np.mean(rt, axis=0).tolist(),
        }
    return out


def _bottom_legends(fig, axes, handles, labels, style_handles):
    fig.tight_layout()
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_fig = fig.transFigure.inverted()
    y_lab = min(
        ax.xaxis.get_label().get_window_extent(renderer).transformed(to_fig).y0
        for ax in axes
    )
    kw = dict(
        fontsize=12, frameon=False, handletextpad=0.35, handlelength=2.0,
        borderaxespad=0.0, borderpad=0.1,
    )
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, y_lab),
        ncol=max(1, len(handles)), columnspacing=1.05, **kw,
    )
    row_h = 1.55 * (FS / 72.0) / fig.get_size_inches()[1]
    fig.legend(
        style_handles, [h.get_label() for h in style_handles],
        loc="upper center", bbox_to_anchor=(0.5, y_lab - row_h),
        ncol=2, columnspacing=1.6, **kw,
    )


def _style_handles():
    from matplotlib.lines import Line2D
    return [
        Line2D([0], [0], color="k", ls="-", lw=LW, label=r"$\Delta J_{\rm shgdp}$"),
        Line2D([0], [0], color="k", ls="--", lw=LW, label=r"$r_B$"),
    ]


def _dual(path: Path, grid, curves, methods, xlabel):
    n_m = sum(1 for m in methods if curves.get(m) is not None)
    fig, axes = plt.subplots(1, 2, figsize=(13.5 if n_m >= 5 else 12.0, 4.8))
    handles, labels = [], []
    for m in methods:
        c = curves.get(m)
        if c is None:
            continue
        color = COLORS.get(m)
        h, = axes[0].plot(grid, c["R0"], color=color, lw=LW)
        axes[0].fill_between(grid, c["R0_lo"], c["R0_hi"], alpha=0.15, color=color)
        axes[1].plot(grid, c["neg_dj"], color=color, lw=LW)
        axes[1].plot(grid, c["n_tie"] / max(1, np.max(c["n_tie"])), ls="--", alpha=0.7, color=color, lw=LW)
        handles.append(h)
        labels.append(LABELS.get(m, m))
    axes[0].set_ylabel(r"$R_0$")
    axes[1].set_ylabel(r"$\Delta J_{\rm shgdp}$")
    for ax in axes:
        ax.set_xlabel(xlabel, labelpad=4)
        ax.tick_params(axis="both", pad=4)
        ax.grid(True, alpha=0.3)
    _bottom_legends(fig, axes, handles, labels, _style_handles())
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(path.with_suffix(".png"), dpi=DPI, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def _triple(path: Path, ch: dict):
    """ESDP vs Hard: R0 and tie-ΔJ vs mean runtime; polylines start at (0,0).

    Soft-CMA uses only the matched shortlist point H=10. Hard CMA shows H=10/30/60/110.
    """
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    hs = [int(h) for h in ch["H"]]
    handles, labels = [], []
    for m in FIG3:
        c = ch["methods"].get(m)
        if c is None:
            continue
        color = COLORS.get(m)
        rt = np.asarray(c["runtime_s"], dtype=np.float64)
        r0 = np.asarray(c["R0"], dtype=np.float64)
        r0_lo = np.asarray(c["R0_lo"], dtype=np.float64)
        r0_hi = np.asarray(c["R0_hi"], dtype=np.float64)
        dj = np.asarray(c["neg_dj"], dtype=np.float64)
        n_tie = np.asarray(c["n_tie"], dtype=np.float64)
        if m == "cma_j_esdp":
            i = hs.index(10)
            idx = [i]
        else:
            idx = list(range(len(hs)))
        x = np.concatenate([[0.0], rt[idx]])
        y_r0 = np.concatenate([[0.0], r0[idx]])
        y_dj = np.concatenate([[0.0], dj[idx]])
        nt = n_tie[idx]
        y_nt = np.concatenate([[0.0], nt / max(1.0, float(np.max(nt)))])
        h, = axes[0].plot(x, y_r0, color=color, lw=LW)
        axes[0].plot(rt[idx], r0[idx], marker="o", color=color, lw=0, ms=8)
        if len(idx) > 1:
            axes[0].fill_between(rt[idx], r0_lo[idx], r0_hi[idx], alpha=0.15, color=color)
        else:
            axes[0].errorbar(
                rt[idx[0]], r0[idx[0]],
                yerr=[[r0[idx[0]] - r0_lo[idx[0]]], [r0_hi[idx[0]] - r0[idx[0]]]],
                fmt="none", ecolor=color, alpha=0.5, capsize=3, elinewidth=LW * 0.7,
            )
        axes[1].plot(x, y_dj, color=color, lw=LW)
        axes[1].plot(rt[idx], dj[idx], marker="o", color=color, lw=0, ms=8)
        axes[1].plot(x, y_nt, ls="--", alpha=0.7, color=color, lw=LW)
        for j in idx:
            for ax, y in ((axes[0], r0[j]), (axes[1], dj[j])):
                ax.annotate(
                    str(hs[j]),
                    (rt[j], y),
                    textcoords="offset points",
                    xytext=(6, 6),
                    fontsize=FS - 2,
                    color=color,
                )
        handles.append(h)
        labels.append(LABELS.get(m, m))
    axes[0].set_ylabel(r"$R_0$")
    axes[1].set_ylabel(r"$\Delta J_{\rm shgdp}$")
    for ax in axes:
        ax.set_xlabel(r"mean runtime (s)", labelpad=4)
        ax.set_xlim(left=0.0)
        ax.set_ylim(bottom=0.0)
        ax.tick_params(axis="both", pad=4)
        ax.grid(True, alpha=0.3)
    _bottom_legends(fig, axes, handles, labels, _style_handles())
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(path.with_suffix(".png"), dpi=DPI, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def efficiency_summary(rows: list[dict]) -> dict:
    by = defaultdict(list)
    for r in rows:
        by[r["method"]].append(r)
    out = {}
    for m, sub in by.items():
        r0 = float(np.mean([1.0 if r.get("zero_release") else 0.0 for r in sub]))
        mean_rt = float(np.mean([r["runtime_s"] for r in sub]))
        mean_prop = float(np.mean([r.get("proposal_runtime_s", np.nan) for r in sub]))
        mean_short = float(np.mean([r.get("shortlist_runtime_s", np.nan) for r in sub]))
        mean_hard = float(np.mean([r.get("hard_runtime_s", np.nan) for r in sub]))
        mean_hgdp = float(np.mean([r["n_hgdp"] for r in sub]))
        out[m] = {
            "n": len(sub),
            "mean_soft": float(np.mean([r["n_soft"] for r in sub])),
            "mean_hgdp": mean_hgdp,
            "mean_hard": float(np.mean([r["n_hard"] for r in sub])),
            "mean_soft_forward": float(np.mean([r.get("n_soft_forward", np.nan) for r in sub])),
            "mean_soft_backward": float(np.mean([r.get("n_soft_backward", np.nan) for r in sub])),
            "mean_waypoints": float(np.mean([r.get("mean_waypoints", np.nan) for r in sub])),
            "mean_proposal_runtime_s": mean_prop,
            "mean_shortlist_runtime_s": mean_short,
            "mean_hard_runtime_s": mean_hard,
            "mean_runtime_s": mean_rt,
            "R0": r0,
            "R0_per_runtime_s": r0 / mean_rt if mean_rt > 0 else float("nan"),
            "R0_per_hgdp": r0 / mean_hgdp if mean_hgdp > 0 else float("nan"),
        }
    proposed = "cma_j_esdp"
    if proposed in by:
        prop_map = {(r["task_id"], int(r["seed"])): r for r in by[proposed]}
        for base in ("langevin_j_esdp", "random_j_esdp", "cma_hard"):
            if base not in by:
                continue
            d_r0, d_rt, d_prop = [], [], []
            for r in by[base]:
                p = prop_map.get((r["task_id"], int(r["seed"])))
                if p is None:
                    continue
                d_r0.append(float(bool(p.get("zero_release"))) - float(bool(r.get("zero_release"))))
                d_rt.append(float(p["runtime_s"]) - float(r["runtime_s"]))
                d_prop.append(
                    float(p.get("proposal_runtime_s", np.nan)) - float(r.get("proposal_runtime_s", np.nan))
                )
            out[f"paired_{proposed}_minus_{base}"] = {
                "n": len(d_r0),
                "mean_delta_R0": float(np.mean(d_r0)) if d_r0 else float("nan"),
                "mean_delta_runtime_s": float(np.mean(d_rt)) if d_rt else float("nan"),
                "mean_delta_proposal_runtime_s": float(np.nanmean(d_prop)) if d_prop else float("nan"),
            }
    return out


def _curves_from_json(blob: dict, methods: list[str]):
    grid = np.asarray(blob["B"], dtype=np.float64)
    out = {}
    for m in methods:
        c = blob["methods"].get(m)
        if c is None:
            out[m] = None
            continue
        out[m] = {
            "R0": np.asarray(c["R0"], dtype=np.float64),
            "R0_lo": np.asarray(c["R0_lo"], dtype=np.float64),
            "R0_hi": np.asarray(c["R0_hi"], dtype=np.float64),
            "neg_dj": np.asarray(c["neg_dj"], dtype=np.float64),
            "n_tie": np.asarray(c["n_tie"], dtype=np.float64),
        }
    return grid, out


def redraw_from_cache(plots_dir: Path, out_dir: Path | None = None) -> Path:
    """Redraw figures from cached curve JSON. Same numbers as last plot_object run."""
    plots_dir = Path(plots_dir)
    out_dir = Path(out_dir) if out_dir else plots_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    g1, c1 = _curves_from_json(load_json(plots_dir / "fig1_curves.json"), FIG1)
    _dual(out_dir / "fig1_objectives", g1, c1, FIG1, r"$B$")
    g2, c2 = _curves_from_json(load_json(plots_dir / "fig2_curves.json"), FIG2)
    _dual(out_dir / "fig2_search", g2, c2, FIG2, r"$B$")
    _triple(out_dir / "fig3_hard_cma", load_json(plots_dir / "fig3_curves.json"))
    print("redraw", out_dir)
    return out_dir


def plot_object(object_id: str, results: Path | None = None, split: str = "refinement_test") -> Path:
    results = Path(results) if results else RAL_V2_ROOT / object_id / "results" / "RAL_E03_matched_v3"
    _clear_blob_cache()
    rows = _load_rows(results)
    out = results / "plots"
    out.mkdir(parents=True, exist_ok=True)
    cal_methods = sorted(set(FIG1 + FIG2))
    grid = freeze_b_grid(rows, results, cal_methods, split="refinement_calibration")
    if grid.size <= 1:
        grid = freeze_b_grid(rows, results, cal_methods, split=split)
    write_json(out / "b_grid.json", {"B": grid.tolist(), "source_split": "refinement_calibration"})

    g1, c1 = _curves_b(rows, FIG1, results, split, grid=grid)
    _dual(out / "fig1_objectives", g1, c1, FIG1, r"$B$")
    write_json(out / "fig1_curves.json", {
        "B": g1.tolist(),
        "methods": {m: None if c1[m] is None else {
            "R0": c1[m]["R0"].tolist(),
            "R0_lo": c1[m]["R0_lo"].tolist(),
            "R0_hi": c1[m]["R0_hi"].tolist(),
            "neg_dj": c1[m]["neg_dj"].tolist(),
            "n_tie": c1[m]["n_tie"].tolist(),
        } for m in FIG1},
    })

    g2, c2 = _curves_b(rows, FIG2, results, split, grid=grid)
    _dual(out / "fig2_search", g2, c2, FIG2, r"$B$")
    write_json(out / "fig2_curves.json", {
        "B": g2.tolist(),
        "methods": {m: None if c2[m] is None else {
            "R0": c2[m]["R0"].tolist(),
            "R0_lo": c2[m]["R0_lo"].tolist(),
            "R0_hi": c2[m]["R0_hi"].tolist(),
            "neg_dj": c2[m]["neg_dj"].tolist(),
            "n_tie": c2[m]["n_tie"].tolist(),
        } for m in FIG2},
    })

    ch = _curves_h(rows, results, split)
    _triple(out / "fig3_hard_cma", ch)
    write_json(out / "fig3_curves.json", ch)

    eff = efficiency_summary([r for r in rows if (not split or r["split"] == split)])
    write_json(out / "efficiency_summary.json", eff)
    write_json(
        out / "cstar_change_summary.json",
        _cstar_change_summary(rows, results, sorted(set(FIG1 + FIG2 + FIG3)), split),
    )
    print("wrote", out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--object-id", required=True)
    ap.add_argument("--results", default="")
    ap.add_argument("--split", default="refinement_test")
    args = ap.parse_args()
    plot_object(args.object_id, Path(args.results) if args.results else None, split=args.split)


if __name__ == "__main__":
    main()
