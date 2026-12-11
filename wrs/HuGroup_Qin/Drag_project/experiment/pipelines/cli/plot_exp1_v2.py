"""Generate Exp.1 figures and LaTeX table from ``run_exp1_v2`` outputs.

Reads ``exp1_v2_summary.json`` (+ optional ``exp1_v2_pools.json`` for
scatter/per-task plots) and writes paper-ready artifacts into the same
output directory.

Usage:
    python -m experiment.pipelines.cli.plot_exp1_v2 \\
        --out_dir experiment/results/paper/exp1_v2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiment.protocol_v2 import exp1_metrics as m
from experiment.protocol_v2.exp1_metrics import PoolEntry
from experiment.protocol_v2.exp1_v2 import Exp1TaskResult

_METHODS = (
    "random", "ebm_only", "ebm_softdp_no_beta", "ebm_softdp", "btl_only",
    "sdp_plus_pose", "sdp_plus_pose_plus_btl", "full_pr",
)
_METHOD_LABELS = {
    "random": "Random",
    "ebm_only": r"$J_{\rm pos}$",
    "ebm_softdp": r"$J_{\rm esdp}$",
    "ebm_softdp_no_beta": r"$J_{\rm esdp}^{-\beta}$",
    "btl_only": r"$J_{\rm btl}$",
    "bal_only": r"$J_{\rm bal}$",
    "sdp_plus_pose": r"$J_{\rm esdp}+J_{\rm pos}$",
    "sdp_plus_pose_plus_btl": r"$J_{\rm esdp}+J_{\rm pos}+J_{\rm btl}$",
    "sdp_plus_pose_plus_bal": r"$J_{\rm esdp}+J_{\rm pos}+J_{\rm bal}$",
    "full_pr": r"$J_{\rm pr}$",
}
_METHOD_COLORS = {
    "random": "#9e9e9e",
    "ebm_only": "#e15759",
    "ebm_softdp": "#4e79a7",
    "ebm_softdp_no_beta": "#a0cbe8",
    "btl_only": "#f28e2b",
    "bal_only": "#76b7b2",
    "sdp_plus_pose": "#59a14f",
    "sdp_plus_pose_plus_btl": "#edc948",
    "sdp_plus_pose_plus_bal": "#ff9da7",
    "full_pr": "#b07aa1",
}
_SCATTER_METHODS = ("ebm_softdp", "sdp_plus_pose_plus_btl", "sdp_plus_pose", "full_pr")
# Paper surrogate validation: J_pos, grasp-only SoftDP, family-aware SoftDP, sum.
_PAPER_TABLE_METHODS = ("ebm_only", "ebm_softdp_no_beta", "ebm_softdp", "sdp_plus_pose")
# Fig.3 also includes Random as a screening baseline.
_PAPER_TOPK_METHODS = ("random", "ebm_only", "ebm_softdp_no_beta", "ebm_softdp", "sdp_plus_pose")
_K_LIST = (1, 3, 5, 10, 15, 20)


# Larger canvas so size-32 labels/ticks fit without clipping.
_PAPER_FIGSIZE = (16.5, 5.6)  # wide enough for 5-entry top legend
_PAPER_FIGSIZE_4 = (18.5, 5.6)  # Fig.2 with grasp-only ablation panel
_PAPER_LABEL_FS = 32
_PAPER_TICK_FS = 32
_PAPER_TITLE_FS = 40  # Fig.2 panel titles / Fig.3 legend (above axes)
_PAPER_INSET_FS = 28  # Fig.2 ρ/κ boxes (slightly smaller for 4-panel)


def _register_times_new_roman() -> None:
    """Ensure msttcorefonts Times New Roman is visible to Matplotlib."""
    from matplotlib import font_manager

    candidates = (
        Path("/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf"),
        Path("/usr/share/fonts/truetype/msttcorefonts/times.ttf"),
        Path("/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Italic.ttf"),
        Path("/usr/share/fonts/truetype/msttcorefonts/timesi.ttf"),
        Path("/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Bold.ttf"),
        Path("/usr/share/fonts/truetype/msttcorefonts/timesbd.ttf"),
        Path("/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Bold_Italic.ttf"),
        Path("/usr/share/fonts/truetype/msttcorefonts/timesbi.ttf"),
    )
    for path in candidates:
        if path.is_file():
            try:
                font_manager.fontManager.addfont(str(path))
            except (RuntimeError, ValueError, OSError):
                pass


def _paper_serif_family() -> str:
    """Prefer Times New Roman; fall back to a Times-metric clone if missing."""
    from matplotlib import font_manager

    _register_times_new_roman()
    for name in (
        "Times New Roman",
        "Times",
        "Nimbus Roman",
        "Nimbus Roman No9 L",
        "Liberation Serif",
    ):
        try:
            font_manager.findfont(
                font_manager.FontProperties(family=name),
                fallback_to_default=False,
            )
            return name
        except Exception:
            continue
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in (
        "Times New Roman",
        "Times",
        "Nimbus Roman",
        "Nimbus Roman No9 L",
        "Liberation Serif",
    ):
        if name in available:
            return name
    return "DejaVu Serif"


def _paper_rc(fs: int = 18, *, usetex: bool = False) -> dict[str, Any]:
    serif = _paper_serif_family()
    rc: dict[str, Any] = {
        "font.family": "serif",
        "font.serif": [serif, "Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
        "font.size": fs,
        "axes.labelsize": fs,
        "axes.titlesize": fs,
        "xtick.labelsize": _PAPER_TICK_FS,
        "ytick.labelsize": _PAPER_TICK_FS,
        "legend.fontsize": fs - 4,
        "figure.titlesize": fs,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
    if usetex:
        rc.update({
            "text.usetex": True,
            "text.latex.preamble": r"\usepackage{amsmath}\usepackage{times}",
        })
    else:
        # Match Fig.1 (path spectrum): STIX mathtext for upright \mathrm
        # subscripts and TeX-like italics; body text stays Times.
        rc.update({
            "text.usetex": False,
            "mathtext.fontset": "stix",
        })
    return rc


def _paper_usetex_available() -> bool:
    """Prefer real LaTeX rendering when a TeX engine is installed."""
    import io

    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    try:
        with plt.rc_context(_paper_rc(10, usetex=True)):
            fig = Figure()
            FigureCanvasAgg(fig)
            fig.text(0.5, 0.5, r"$J_{\mathrm{pos}}$")
            fig.savefig(io.BytesIO(), format="png", dpi=40)
            plt.close(fig)
        return True
    except Exception:
        return False


def _apply_axis_fonts(ax, *, serif: str, label_fs: int, tick_fs: int) -> None:
    ax.tick_params(axis="both", labelsize=tick_fs)
    for tick in ax.get_xticklabels() + ax.get_yticklabels():
        tick.set_fontname(serif)
    ax.xaxis.label.set_fontname(serif)
    ax.yaxis.label.set_fontname(serif)
    ax.xaxis.label.set_fontsize(label_fs)
    ax.yaxis.label.set_fontsize(label_fs)


def _load_summary(out_dir: Path) -> dict[str, Any]:
    path = out_dir / "exp1_v2_summary.json"
    if not path.exists():
        raise FileNotFoundError(f"missing {path}; run run_exp1_v2 first")
    return json.loads(path.read_text(encoding="utf-8"))


def _inject_btl_only(tasks: list[Exp1TaskResult], summary: dict[str, Any]) -> list[Exp1TaskResult]:
    """Recover raw ``J_btl`` for older pools that only stored combined scores.

    Newer runs already write ``btl_only``. For older pools,
    ``z_btl = (J_esdp+J_pos+J_btl) - (J_esdp+J_pos)`` under the frozen
    calibration scale, so ``J_btl = z_btl * s_btl + mean_btl``.

    Grasp-only ablation pools omit BTL entirely; leave them unchanged so
    paper Fig.2/Fig.3 can still be regenerated from those outputs.
    """
    frozen = summary.get("frozen_scale") or {}
    mean_btl = float(frozen.get("mean_j_btl", 0.0))
    std_btl = float(frozen.get("std_j_btl", 1.0))
    out: list[Exp1TaskResult] = []
    for task in tasks:
        pool = []
        for e in task.pool:
            scores = dict(e.scores)
            if "btl_only" not in scores:
                if "sdp_plus_pose_plus_btl" in scores and "sdp_plus_pose" in scores:
                    z_btl = float(scores["sdp_plus_pose_plus_btl"] - scores["sdp_plus_pose"])
                    scores["btl_only"] = z_btl * std_btl + mean_btl
                # else: ablation / slim pools without BTL — keep as-is
            pool.append(PoolEntry(
                proposal_id=e.proposal_id,
                scores=scores,
                j_shgdp=e.j_shgdp,
                hard_pass=e.hard_pass,
                n_rg_bar=e.n_rg_bar,
                n_sw_bar=e.n_sw_bar,
                n_rg_star=e.n_rg_star,
                n_sw_star=e.n_sw_star,
                log_n_paths_by_k=e.log_n_paths_by_k,
                log_n_paths_total=e.log_n_paths_total,
                log_t_l=e.log_t_l,
                family_critical=e.family_critical,
                source=e.source,
            ))
        out.append(Exp1TaskResult(
            task_id=task.task_id,
            initial_hard_pass=task.initial_hard_pass,
            pool=pool,
        ))
    return out


def _method_metrics(tasks: list[Exp1TaskResult], method: str) -> dict[str, Any]:
    from experiment.protocol_v2.stats import bootstrap_ci

    all_pool = [e for r in tasks for e in r.pool]
    rhos, taus = [], []
    for r in tasks:
        if not r.pool:
            continue
        rho, tau = m.rank_correlation(r.pool, method)
        if rho is not None:
            rhos.append(rho)
        if tau is not None:
            taus.append(tau)
    sweeps = [m.k_sweep(r.pool, method, _K_LIST) for r in tasks if r.pool]
    h_k_mean = [float(np.nanmean([s["H_K"][ki] for s in sweeps])) for ki in range(len(_K_LIST))] if sweeps else [float("nan")] * len(_K_LIST)
    s_k_mean = [float(np.nanmean([s["S_K"][ki] for s in sweeps])) for ki in range(len(_K_LIST))] if sweeps else [float("nan")] * len(_K_LIST)
    g_k_finite = [
        [s["G_K"][ki] for s in sweeps if np.isfinite(s["G_K"][ki])]
        for ki in range(len(_K_LIST))
    ]
    g_k_mean = [float(np.mean(vals)) if vals else float("nan") for vals in g_k_finite]
    auroc, ap = m.hard_pass_auroc_ap(all_pool, method)
    rho_point, rho_ci = bootstrap_ci(rhos)
    tau_point, tau_ci = bootstrap_ci(taus)
    return {
        "spearman_rho_mean": rho_point,
        "spearman_rho_ci95": list(rho_ci) if rho_ci is not None else [float("nan"), float("nan")],
        "kendall_tau_mean": tau_point,
        "kendall_tau_ci95": list(tau_ci) if tau_ci is not None else [float("nan"), float("nan")],
        "n_tasks_with_rank_corr": len(rhos),
        "hard_pass_auroc": auroc, "hard_pass_ap": ap,
        "k_list": list(_K_LIST), "H_K_mean": h_k_mean, "S_K_mean": s_k_mean, "G_K_mean": g_k_mean,
    }


def _ensure_paper_methods(summary: dict[str, Any], tasks: list[Exp1TaskResult]) -> dict[str, Any]:
    methods = dict(summary.get("methods", {}))
    # Always refresh paper Fig.2/3 methods from pools so k_list tracks _K_LIST.
    refresh = set(_PAPER_TOPK_METHODS) | {
        "btl_only", "bal_only", "sdp_plus_pose_plus_bal",
    }
    for method in (
        "ebm_only", "ebm_softdp", "ebm_softdp_no_beta",
        "btl_only", "bal_only", "sdp_plus_pose", "sdp_plus_pose_plus_bal", "random",
    ):
        if method not in methods or method in refresh:
            if tasks and all(method in e.scores for r in tasks for e in r.pool):
                methods[method] = _method_metrics(tasks, method)
    out = dict(summary)
    out["methods"] = methods
    return out


def _load_tasks(out_dir: Path) -> list[Exp1TaskResult]:
    path = out_dir / "exp1_v2_pools.json"
    if not path.exists():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [
        Exp1TaskResult(
            task_id=r["task_id"],
            initial_hard_pass=r["initial_hard_pass"],
            pool=[PoolEntry(**e) for e in r["pool"]],
        )
        for r in raw
    ]


def _k_index(summary: dict[str, Any], k: int) -> int:
    k_list = summary["methods"][_METHODS[1]]["k_list"]
    return k_list.index(k)


def write_k_sweep_plot(out_dir: Path, summary: dict[str, Any]) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for method in _METHODS:
        if method == "random":
            continue
        s = summary["methods"][method]
        ks = s["k_list"]
        label = _METHOD_LABELS[method]
        color = _METHOD_COLORS[method]
        for key, ax in zip(("H_K_mean", "S_K_mean", "G_K_mean"), axes):
            ys = s[key]
            ax.plot(ks, ys, marker="o", label=label, color=color, markersize=4, linewidth=1.5)
    axes[0].set_ylabel(r"$H_K$")
    axes[1].set_ylabel(r"$S_K$")
    axes[2].set_ylabel(r"$G_K$ ($J_{\rm shgdp}$)")
    for ax in axes:
        ax.set_xlabel("K")
        ax.set_xticks(summary["methods"]["ebm_softdp"]["k_list"])
        ax.grid(True, ls=":", alpha=0.4)
    axes[0].legend(fontsize=7, ncol=2)
    fig.suptitle("Exp.1 Top-$K$ metrics vs budget $K$", fontsize=11)
    fig.tight_layout()
    out = out_dir / "exp1_k_sweep.png"
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


def write_rho_tau_ci_plot(out_dir: Path, summary: dict[str, Any]) -> Path:
    methods = [m for m in _METHODS if m != "random"]
    labels = [_METHOD_LABELS[m] for m in methods]
    rhos = [summary["methods"][m]["spearman_rho_mean"] for m in methods]
    rho_lo = [summary["methods"][m]["spearman_rho_ci95"][0] for m in methods]
    rho_hi = [summary["methods"][m]["spearman_rho_ci95"][1] for m in methods]
    taus = [summary["methods"][m]["kendall_tau_mean"] for m in methods]
    tau_lo = [summary["methods"][m]["kendall_tau_ci95"][0] for m in methods]
    tau_hi = [summary["methods"][m]["kendall_tau_ci95"][1] for m in methods]

    x = np.arange(len(methods))
    w = 0.35
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(x - w / 2, rhos, w, yerr=[np.array(rhos) - np.array(rho_lo), np.array(rho_hi) - np.array(rhos)],
           capsize=3, label=r"Spearman $\rho$", color="#4e79a7", alpha=0.85)
    ax.bar(x + w / 2, taus, w, yerr=[np.array(taus) - np.array(tau_lo), np.array(tau_hi) - np.array(taus)],
           capsize=3, label=r"Kendall $\kappa$", color="#f28e2b", alpha=0.85)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylim(-0.2, 1.05)
    ax.set_ylabel("Rank correlation with $J_{\\rm shgdp}$")
    ax.set_title("Exp.1 consistency (bootstrap 95% CI over tasks)")
    ax.legend()
    ax.grid(True, axis="y", ls=":", alpha=0.4)
    fig.tight_layout()
    out = out_dir / "exp1_rho_tau_ci.png"
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


def write_scatter_grid(out_dir: Path, tasks: list[Exp1TaskResult]) -> Path | None:
    if not tasks:
        return None
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    for ax, method in zip(axes.flatten(), _SCATTER_METHODS):
        xs, ys = [], []
        for task in tasks:
            for e in task.pool:
                if not e.hard_pass:
                    continue
                xs.append(e.scores[method])
                ys.append(e.j_shgdp)
        xs = np.asarray(xs, dtype=np.float64)
        ys = np.asarray(ys, dtype=np.float64)
        ax.scatter(xs, ys, s=10, alpha=0.35, color=_METHOD_COLORS[method])
        if xs.size >= 2:
            order = np.argsort(xs)
            z = np.polyfit(xs[order], ys[order], 1)
            xx = np.linspace(xs.min(), xs.max(), 50)
            ax.plot(xx, np.poly1d(z)(xx), color="k", lw=1, alpha=0.6)
        ax.set_xlabel(f"score ({_METHOD_LABELS[method]})")
        ax.set_ylabel(r"$J_{\rm shgdp}$")
        ax.set_title(_METHOD_LABELS[method])
        ax.grid(True, ls=":", alpha=0.35)
    fig.suptitle("Hard-pass proposals: surrogate score vs $J_{\\rm shgdp}$ (all tasks)", fontsize=11)
    fig.tight_layout()
    out = out_dir / "exp1_scatter_grid.png"
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


def write_per_task_rho_plot(out_dir: Path, tasks: list[Exp1TaskResult]) -> Path | None:
    if not tasks:
        return None
    methods = [m for m in _METHODS if m != "random"]
    task_ids = [t.task_id.replace("simple_", "s").replace("_a", "/a").replace("_s0.0100", "") for t in tasks]
    mat = np.full((len(tasks), len(methods)), np.nan)
    for i, task in enumerate(tasks):
        for j, method in enumerate(methods):
            rho, _ = m.rank_correlation(task.pool, method)
            if rho is not None:
                mat[i, j] = rho

    fig, ax = plt.subplots(figsize=(8, max(5, 0.25 * len(tasks) + 2)))
    im = ax.imshow(mat, aspect="auto", cmap="RdYlGn", vmin=-0.2, vmax=1.0)
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels([_METHOD_LABELS[m] for m in methods], rotation=25, ha="right")
    ax.set_yticks(range(len(task_ids)))
    ax.set_yticklabels(task_ids, fontsize=7)
    ax.set_title("Per-task Spearman $\\rho$ (hard-pass proposals only)")
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    fig.tight_layout()
    out = out_dir / "exp1_per_task_rho.png"
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


def write_gk_bar_at_k(out_dir: Path, summary: dict[str, Any], k: int = 3) -> Path:
    methods = [m for m in _METHODS if m != "random"]
    ki = _k_index(summary, k)
    g_vals = []
    for method in methods:
        g = summary["methods"][method]["G_K_mean"][ki]
        g_vals.append(g if np.isfinite(g) else np.nan)
    fig, ax = plt.subplots(figsize=(8, 4))
    colors = [_METHOD_COLORS[m] for m in methods]
    ax.bar(range(len(methods)), g_vals, color=colors, alpha=0.85)
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels([_METHOD_LABELS[m] for m in methods], rotation=20, ha="right")
    ax.set_ylabel(r"$G_K = \min J_{\rm shgdp}$ among top-$K$ hard-pass")
    ax.set_title(f"Exp.1 best verified score at $K={k}$ (lower is better)")
    ax.grid(True, axis="y", ls=":", alpha=0.4)
    fig.tight_layout()
    out = out_dir / f"exp1_gk_at_k{k}.png"
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


def write_surrogate_verifier_tex(out_dir: Path, summary: dict[str, Any], k: int = 3) -> Path:
    ki = _k_index(summary, k)
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Consistency with $J_{\rm shgdp}$ on the common proposal pool "
        f"($K={k}$, bootstrap 95\\% CIs over tasks).}}",
        r"\label{tab:surrogate_verifier_exp}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.2pt}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"\textbf{Score}",
        r"& $\boldsymbol{\rho}$ $\uparrow$",
        r"& $\boldsymbol{\kappa}$ $\uparrow$",
        r"& $\boldsymbol{H_K}$ $\uparrow$",
        r"& $\boldsymbol{S_K}$ $\uparrow$",
        r"& $\boldsymbol{G_K}$ $\downarrow$",
        r"& AP $\uparrow$ \\",
        r"\midrule",
    ]
    for key in _METHODS:
        if key not in summary.get("methods", {}):
            continue
        s = summary["methods"][key]
        disp = _METHOD_LABELS[key]
        if key == "random":
            lines.append(f"{disp} & -- & -- & -- & -- & -- & -- \\\\")
            continue
        rho = s["spearman_rho_mean"]
        rho_ci = s["spearman_rho_ci95"]
        tau = s["kendall_tau_mean"]
        tau_ci = s["kendall_tau_ci95"]
        h_k = s["H_K_mean"][ki]
        s_k = s["S_K_mean"][ki]
        g_k = s["G_K_mean"][ki]
        ap = s["hard_pass_ap"]
        lines.append(
            f"{disp} & {rho:.3f} [{rho_ci[0]:.3f}, {rho_ci[1]:.3f}]"
            f" & {tau:.3f} [{tau_ci[0]:.3f}, {tau_ci[1]:.3f}]"
            f" & {h_k:.3f} & {s_k:.3f} & {g_k:.1f} & {ap:.3f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"]
    out = out_dir / "surrogate_verifier.tex"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def write_j_shgdp_vs_release_counts_plot(out_dir: Path) -> Path | None:
    """Connectivity width + $J_shgdp$ on hard-pass proposals.

    Left: mean log path-count histogram by release level
    $k=N_{\rm rg}+N_{\rm sw}$ (connectivity width).  Right: $J_{\rm shgdp}$
    vs total width $\log|\mathcal Z|$ with within-task Spearman.
    Falls back to the older $N^*$ grouping plot if width fields are absent.
    """
    import csv
    import json
    from collections import defaultdict

    try:
        from scipy.stats import spearmanr
    except ImportError:
        spearmanr = None

    csv_path = out_dir / "exp1_j_shgdp_feasible_with_counts.csv"
    if not csv_path.exists():
        return None
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    if not rows:
        return None

    def _spearman(x: np.ndarray, y: np.ndarray) -> float:
        if spearmanr is not None:
            return float(spearmanr(x, y).statistic)
        rx = np.argsort(np.argsort(x)).astype(np.float64)
        ry = np.argsort(np.argsort(y)).astype(np.float64)
        return float(np.corrcoef(rx, ry)[0, 1])

    has_width = (
        "log_n_paths_by_k" in rows[0]
        and rows[0].get("log_n_paths_by_k") not in (None, "", "null", "None")
    )
    if not has_width:
        return _write_legacy_nstar_plot(out_dir, rows, _spearman)

    parsed: list[dict] = []
    for r in rows:
        raw = r.get("log_n_paths_by_k")
        try:
            by_k = json.loads(raw) if isinstance(raw, str) else raw
        except json.JSONDecodeError:
            continue
        if not by_k:
            continue
        log_tot = r.get("log_n_paths_total")
        if log_tot in (None, "", "null"):
            continue
        log_tot_f = float(log_tot)
        if not np.isfinite(log_tot_f):
            continue
        parsed.append({
            "task_id": r["task_id"],
            "j_shgdp": float(r["j_shgdp"]),
            "log_n_paths_by_k": [float(v) for v in by_k],
            "log_n_paths_total": log_tot_f,
            "n_star_total": int(float(r["n_rg_star"]) + float(r["n_sw_star"])),
        })
    if not parsed:
        return _write_legacy_nstar_plot(out_dir, rows, _spearman)

    # --- Left: mean log-count profile over k (low-k focus) ---
    max_k = max(len(p["log_n_paths_by_k"]) for p in parsed)
    profiles = np.full((len(parsed), max_k), np.nan, dtype=np.float64)
    for i, p in enumerate(parsed):
        arr = np.asarray(p["log_n_paths_by_k"], dtype=np.float64)
        m = np.isfinite(arr)
        profiles[i, : arr.size][m] = arr[m]

    # Show levels with enough support; cap display at k<=20 for readability.
    keep = [k for k in range(min(max_k, 21)) if np.isfinite(profiles[:, k]).sum() >= 5]
    if not keep:
        keep = list(range(min(8, max_k)))

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.7))
    ax0, ax1 = axes

    med, q25, q75 = [], [], []
    for k in keep:
        col = profiles[:, k]
        finite = col[np.isfinite(col)]
        med.append(float(np.median(finite)) if finite.size else np.nan)
        q25.append(float(np.quantile(finite, 0.25)) if finite.size else np.nan)
        q75.append(float(np.quantile(finite, 0.75)) if finite.size else np.nan)
        rng = np.random.default_rng(k + 1)
        xs = k + rng.normal(0.0, 0.08, size=finite.shape[0])
        ax0.scatter(xs, finite, s=8, alpha=0.18, c="#4e79a7", edgecolors="none", zorder=2)
    ax0.fill_between(keep, q25, q75, color="#59a14f", alpha=0.25, label="IQR", zorder=3)
    ax0.plot(keep, med, "k-o", ms=4.5, lw=1.4, label="median", zorder=4)
    ax0.set_xticks(keep[:: max(1, len(keep) // 10)])
    ax0.set_xlabel(r"release level $k=N_{\mathrm{rg}}+N_{\mathrm{sw}}$")
    ax0.set_ylabel(r"$\log W_k=\log\#\{z:N_{\mathrm{rg}}+N_{\mathrm{sw}}=k\}$")
    ax0.set_title("Connectivity width by release level")
    ax0.legend(fontsize=7, frameon=False, loc="upper left")
    ax0.grid(True, ls=":", alpha=0.35)
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)

    # --- Right: J vs low-cost width log(W_0+W_1) ---
    # Total |Z| is dominated by high-k combinatorial paths; J_shgdp is a
    # soft mass that emphasizes low-cost paths, so we correlate against the
    # low-release width instead of log|Z|.
    def _log_low_width(by_k: list[float], k_max: int = 1) -> float:
        vals = [v for k, v in enumerate(by_k) if k <= k_max and np.isfinite(v)]
        if not vals:
            return float("nan")
        return float(np.logaddexp.reduce(np.asarray(vals, dtype=np.float64)))

    j_all = np.array([p["j_shgdp"] for p in parsed], dtype=np.float64)
    w_all = np.array(
        [_log_low_width(p["log_n_paths_by_k"], 1) for p in parsed], dtype=np.float64,
    )
    m = np.isfinite(w_all)
    ax1.scatter(w_all[m], j_all[m], s=14, alpha=0.35, c="#4e79a7", edgecolors="none", zorder=2)

    by_task: dict[str, list[dict]] = defaultdict(list)
    for p in parsed:
        by_task[p["task_id"]].append(p)
    task_rhos: list[float] = []
    for rr in by_task.values():
        if len(rr) < 2:
            continue
        j_t = np.array([x["j_shgdp"] for x in rr], dtype=np.float64)
        w_t = np.array([_log_low_width(x["log_n_paths_by_k"], 1) for x in rr], dtype=np.float64)
        m_t = np.isfinite(w_t)
        if m_t.sum() < 2 or len(set(np.round(w_t[m_t], 6).tolist())) < 2:
            continue
        rho = _spearman(j_t[m_t], w_t[m_t])
        if np.isfinite(rho):
            task_rhos.append(rho)
    task_rhos_arr = np.asarray(task_rhos, dtype=np.float64)
    mean_rho = float(task_rhos_arr.mean()) if task_rhos_arr.size else float("nan")
    rng = np.random.default_rng(0)
    if task_rhos_arr.size >= 2:
        boot = np.array([
            np.mean(rng.choice(task_rhos_arr, size=task_rhos_arr.size, replace=True))
            for _ in range(5000)
        ])
        ci_lo, ci_hi = float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))
    else:
        ci_lo = ci_hi = float("nan")

    ax1.set_xlabel(r"$\log(W_0+W_1)$ (paths with at most 1 release)")
    ax1.set_ylabel(r"$J_{\mathrm{shgdp}}$")
    title = (
        r"Within-task Spearman $\rho\!\left(J,\log(W_0{+}W_1)\right)$: "
        + rf"mean ${mean_rho:.2f}$"
    )
    if np.isfinite(ci_lo):
        title += rf" $[{ci_lo:.2f},{ci_hi:.2f}]$"
    ax1.set_title(title)
    ax1.grid(True, ls=":", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    fig.suptitle(
        r"Hard-pass proposals: connectivity width and $J_{\mathrm{shgdp}}$",
        y=1.02, fontsize=11,
    )
    fig.tight_layout()
    out = out_dir / "exp1_j_shgdp_vs_release_counts.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    return out


def _write_legacy_nstar_plot(out_dir: Path, rows: list[dict], _spearman) -> Path | None:
    """Fallback when path-width fields are not yet backfilled."""
    from collections import defaultdict

    j_all = np.array([float(r["j_shgdp"]) for r in rows], dtype=np.float64)
    tot_all = np.array(
        [float(r["n_rg_star"]) + float(r["n_sw_star"]) for r in rows], dtype=np.float64,
    )
    by_task: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        by_task[r["task_id"]].append(r)
    task_rhos: list[float] = []
    for rr in by_task.values():
        j_t = np.array([float(r["j_shgdp"]) for r in rr], dtype=np.float64)
        t_t = np.array(
            [float(r["n_rg_star"]) + float(r["n_sw_star"]) for r in rr], dtype=np.float64,
        )
        if len(set(t_t.tolist())) < 2:
            continue
        rho = _spearman(j_t, t_t)
        if np.isfinite(rho):
            task_rhos.append(rho)
    task_rhos_arr = np.asarray(task_rhos, dtype=np.float64)
    mean_rho = float(task_rhos_arr.mean()) if task_rhos_arr.size else float("nan")
    rng = np.random.default_rng(0)
    if task_rhos_arr.size >= 2:
        boot = np.array([
            np.mean(rng.choice(task_rhos_arr, size=task_rhos_arr.size, replace=True))
            for _ in range(5000)
        ])
        ci_lo, ci_hi = float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))
    else:
        ci_lo = ci_hi = float("nan")

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.6), gridspec_kw={"width_ratios": [1.35, 1.0]})
    ax0, ax1 = axes
    levels = sorted(int(v) for v in np.unique(tot_all.astype(int)))
    data = [j_all[tot_all.astype(int) == lv] for lv in levels]
    positions = np.arange(len(levels))
    parts = ax0.violinplot(data, positions=positions, widths=0.75, showmeans=False, showmedians=False)
    for body in parts["bodies"]:
        body.set_facecolor("#59a14f")
        body.set_alpha(0.35)
        body.set_edgecolor("#59a14f")
    ax0.boxplot(
        data, positions=positions, widths=0.28, patch_artist=True,
        showfliers=False, medianprops=dict(color="k", linewidth=1.2),
        boxprops=dict(facecolor="white", edgecolor="#333333", linewidth=0.9),
        whiskerprops=dict(color="#333333", linewidth=0.9),
        capprops=dict(color="#333333", linewidth=0.9),
    )
    jitter_rng = np.random.default_rng(1)
    ymax = float(np.max(j_all)) * 1.05
    ax0.set_ylim(0.0, ymax)
    for pos, ys in zip(positions, data):
        xs = pos + jitter_rng.normal(0.0, 0.06, size=ys.shape[0])
        ax0.scatter(xs, ys, s=10, alpha=0.25, c="#4e79a7", edgecolors="none", zorder=3)
        ax0.text(pos, ymax * 0.98, f"$n$={len(ys)}", ha="center", va="top", fontsize=7)
    ax0.set_xticks(positions)
    ax0.set_xticklabels([str(lv) for lv in levels])
    ax0.set_xlabel(r"$N_{\mathrm{rg}}^{\ast}+N_{\mathrm{sw}}^{\ast}$")
    ax0.set_ylabel(r"$J_{\mathrm{shgdp}}$")
    ax0.set_title(r"Grouped by representative-path release count")
    ax0.grid(True, axis="y", ls=":", alpha=0.35)
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)

    if task_rhos_arr.size:
        ax1.axvline(0.0, color="k", lw=0.6, alpha=0.5)
        ax1.axvspan(ci_lo, ci_hi, color="#59a14f", alpha=0.18, label="task-bootstrap 95% CI")
        ax1.axvline(mean_rho, color="#e15759", lw=1.6, label=rf"mean $\rho={mean_rho:.2f}$")
        ax1.scatter(task_rhos_arr, np.arange(task_rhos_arr.size), s=22, c="#4e79a7", alpha=0.8, edgecolors="none")
        ax1.set_xlim(-1.0, 1.0)
        ax1.set_yticks([])
        ax1.set_xlabel(
            r"Within-task Spearman $\rho\!\left(J_{\mathrm{shgdp}},\,N_{\mathrm{rg}}^{\ast}{+}N_{\mathrm{sw}}^{\ast}\right)$"
        )
        ax1.set_title(rf"{task_rhos_arr.size} tasks with varying counts")
        ax1.legend(fontsize=7, loc="lower right", frameon=False)
        ax1.grid(True, axis="x", ls=":", alpha=0.35)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)

    fig.suptitle(
        r"Hard-pass proposals: $J_{\mathrm{shgdp}}$ vs representative-path release cost",
        y=1.02, fontsize=11,
    )
    fig.tight_layout()
    out = out_dir / "exp1_j_shgdp_vs_release_counts.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    return out


def _load_release_count_rows(out_dir: Path) -> list[dict[str, str]]:
    import csv

    csv_path = out_dir / "exp1_j_shgdp_feasible_with_counts.csv"
    if not csv_path.exists():
        return []
    return list(csv.DictReader(csv_path.open(encoding="utf-8")))


def _spearman_tie_aware(x: np.ndarray, y: np.ndarray) -> float:
    try:
        from scipy.stats import spearmanr

        return float(spearmanr(x, y).statistic)
    except Exception:
        rx = np.argsort(np.argsort(x)).astype(np.float64)
        ry = np.argsort(np.argsort(y)).astype(np.float64)
        return float(np.corrcoef(rx, ry)[0, 1])


def _load_width_proposals(out_dir: Path) -> list[dict]:
    """Hard-pass proposals with path-width histograms (CSV or pools JSON)."""
    import csv
    import json

    rows = _load_release_count_rows(out_dir)
    if rows and "log_n_paths_by_k" in rows[0]:
        parsed = []
        for r in rows:
            raw = r.get("log_n_paths_by_k")
            if raw in (None, "", "null", "None"):
                continue
            try:
                by_k = [float(v) for v in json.loads(raw)]
            except Exception:
                continue
            if not by_k:
                continue
            log_tl = r.get("log_t_l")
            parsed.append({
                "task_id": r["task_id"],
                "j_shgdp": float(r["j_shgdp"]),
                "log_n_paths_by_k": by_k,
                "log_t_l": float(log_tl) if log_tl not in (None, "", "null") else None,
                "log_n_paths_total": (
                    float(r["log_n_paths_total"])
                    if r.get("log_n_paths_total") not in (None, "", "null")
                    else None
                ),
            })
        if parsed:
            return parsed

    pools_path = out_dir / "exp1_v2_pools_with_counts.json"
    if not pools_path.exists():
        return []
    parsed = []
    for task in json.loads(pools_path.read_text(encoding="utf-8")):
        tid = task["task_id"]
        for e in task.get("pool", []):
            if not e.get("hard_pass"):
                continue
            by_k = e.get("log_n_paths_by_k")
            if not by_k:
                continue
            parsed.append({
                "task_id": tid,
                "j_shgdp": float(e["j_shgdp"]),
                "log_n_paths_by_k": [float(v) for v in by_k],
                "log_t_l": float(e["log_t_l"]) if e.get("log_t_l") is not None else None,
                "log_n_paths_total": (
                    float(e["log_n_paths_total"])
                    if e.get("log_n_paths_total") is not None
                    else None
                ),
            })
    return parsed


def _infer_log_t_l(j_shgdp: float, log_w_by_k: list[float], t_h: float, mu: float) -> float:
    """Recover ``log|T_L|`` from ``J_shgdp`` and the path histogram."""
    terms = []
    for k, log_w in enumerate(log_w_by_k):
        if np.isfinite(log_w):
            terms.append(log_w - float(mu) * float(k) / float(t_h))
    if not terms:
        return float("nan")
    log_zh = float(np.logaddexp.reduce(np.asarray(terms, dtype=np.float64)))
    return log_zh + float(j_shgdp) / float(t_h)


def write_path_spectrum_plot(
    out_dir: Path,
    *,
    mu: float = 1.0,
    t_h: float = 0.5,
    max_k: int = 5,
    n_quintiles: int = 5,
) -> Path | None:
    """Two-panel path-spectrum view of ``J_shgdp``.

    Left: mean finite spectrum term
    ``phi_k = log(W_k/|T_L|) - k/t_h`` (conditional on ``W_k > 0``).
    Right: width existence rate ``Pr(W_k > 0)`` in the same quintiles,
    so trajectories with no ``k``-release path are not dropped from view.

    Within each task, hard-pass proposals are split into equal-size
    ``J_shgdp`` quintiles (0--20% best ... 80--100% worst).
    """
    from collections import defaultdict

    parsed = _load_width_proposals(out_dir)
    if not parsed:
        return None

    def _spectrum(p: dict) -> np.ndarray:
        by_k = p["log_n_paths_by_k"]
        log_tl = p["log_t_l"]
        if log_tl is None or not np.isfinite(log_tl):
            log_tl = _infer_log_t_l(p["j_shgdp"], by_k, t_h, mu)
        # Preserve the release-level index.  A non-finite log W_k means that
        # this proposal has no path at level k; leave that entry as NaN rather
        # than compacting later finite levels toward k=0.
        terms = np.full(max_k + 1, np.nan, dtype=np.float64)
        for k, log_w in enumerate(by_k):
            if k > max_k:
                break
            if not np.isfinite(log_w):
                continue
            terms[k] = (
                float(log_w) - float(log_tl) - float(mu) * float(k) / float(t_h)
            )
        return terms

    by_task: dict[str, list[dict]] = defaultdict(list)
    for p in parsed:
        by_task[p["task_id"]].append(p)

    groups: dict[int, list[np.ndarray]] = {q: [] for q in range(n_quintiles)}
    for rr in by_task.values():
        passed = sorted(rr, key=lambda x: x["j_shgdp"])
        if len(passed) < n_quintiles:
            continue
        edges = np.linspace(0, len(passed), n_quintiles + 1, dtype=int)
        for q in range(n_quintiles):
            for p in passed[edges[q] : edges[q + 1]]:
                arr = _spectrum(p)
                if arr.size:
                    groups[q].append(arr)

    if any(not groups[q] for q in range(n_quintiles)):
        return None

    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap

    base_colors = ["#1a7a40", "#2f8f5b", "#4a9f8a", "#3a8fc4", "#1f5fa8"]
    cmap = LinearSegmentedColormap.from_list("j_quintile_gb", base_colors)
    colors = [cmap(q / (n_quintiles - 1)) for q in range(n_quintiles)]
    cbar_tick_labels = [f"{20 * q}%" for q in range(n_quintiles + 1)]

    fs = 20
    with plt.rc_context({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman No9 L", "DejaVu Serif"],
        "font.size": fs,
        "axes.labelsize": fs,
        "axes.titlesize": fs,
        "xtick.labelsize": fs,
        "ytick.labelsize": fs,
        "legend.fontsize": fs,
        "figure.titlesize": fs,
        "mathtext.fontset": "stix",
    }):
        ks = np.arange(max_k + 1)
        fig, axes = plt.subplots(1, 2, figsize=(12.8, 3.9))

        for q in range(n_quintiles):
            mats = np.full((len(groups[q]), max_k + 1), np.nan, dtype=np.float64)
            for i, arr in enumerate(groups[q]):
                mats[i] = arr
            mean_phi = np.nanmean(mats, axis=0)
            exist = np.mean(np.isfinite(mats), axis=0)
            m = np.isfinite(mean_phi)
            axes[0].plot(
                ks[m],
                mean_phi[m],
                "o-",
                lw=3.0,
                ms=10,
                color=colors[q],
            )
            axes[1].plot(
                ks,
                exist,
                "o-",
                lw=3.0,
                ms=10,
                color=colors[q],
            )

        axes[0].set_ylabel(r"$\phi_k=\log(W_k/|\mathcal{T}_L|)-k/t_h$")
        axes[0].set_title(r"Mean $\phi_k$ given $W_k>0$")
        axes[1].set_ylabel(r"$\Pr(W_k>0)$")
        axes[1].set_title(r"Width existence rate")
        axes[1].set_ylim(-0.02, 1.02)
        for ax in axes:
            ax.set_xticks(ks)
            ax.set_xlabel(r"release level $k=N_{\mathrm{rg}}+N_{\mathrm{sw}}$")
            ax.grid(True, ls=":", alpha=0.35)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        listed = ListedColormap(colors)
        norm = BoundaryNorm(np.arange(n_quintiles + 1), n_quintiles)
        sm = ScalarMappable(cmap=listed, norm=norm)
        sm.set_array([])
        fig.tight_layout(rect=(0.0, 0.0, 0.86, 1.0))
        cbar = fig.colorbar(
            sm,
            ax=axes,
            orientation="vertical",
            fraction=0.04,
            pad=0.03,
            aspect=22,
            ticks=np.arange(n_quintiles + 1),
        )
        cbar.ax.set_yticklabels(cbar_tick_labels)
        cbar.set_label(r"ascending $J_{\mathrm{shgdp}}$ rank")
        out = out_dir / "exp1_j_path_spectrum.png"
        fig.savefig(out, dpi=200, bbox_inches="tight")
        fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
        plt.close(fig)
    return out


def write_quality_release_cost_plot(out_dir: Path) -> Path | None:
    """Quality view: J_shgdp vs representative-path release cost."""
    from collections import defaultdict

    rows = _load_release_count_rows(out_dir)
    if not rows:
        return None

    j_all = np.array([float(r["j_shgdp"]) for r in rows], dtype=np.float64)
    n_all = np.array(
        [float(r["n_rg_star"]) + float(r["n_sw_star"]) for r in rows], dtype=np.float64,
    )

    by_task: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        by_task[r["task_id"]].append(r)
    task_rhos: list[float] = []
    for rr in by_task.values():
        j_t = np.array([float(r["j_shgdp"]) for r in rr], dtype=np.float64)
        n_t = np.array(
            [float(r["n_rg_star"]) + float(r["n_sw_star"]) for r in rr], dtype=np.float64,
        )
        if len(set(n_t.tolist())) < 2:
            continue
        rho = _spearman_tie_aware(j_t, n_t)
        if np.isfinite(rho):
            task_rhos.append(rho)
    rhos = np.asarray(task_rhos, dtype=np.float64)
    mean_rho = float(rhos.mean()) if rhos.size else float("nan")
    if rhos.size >= 2:
        rng = np.random.default_rng(0)
        boot = np.array([
            np.mean(rng.choice(rhos, size=rhos.size, replace=True))
            for _ in range(5000)
        ])
        ci_lo, ci_hi = float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))
    else:
        ci_lo = ci_hi = float("nan")

    levels = sorted(int(v) for v in np.unique(n_all.astype(int)))
    data = [j_all[n_all.astype(int) == lv] for lv in levels]
    positions = np.arange(len(levels))

    fig, ax = plt.subplots(1, 1, figsize=(5.2, 3.6))
    parts = ax.violinplot(data, positions=positions, widths=0.75, showmeans=False, showmedians=False)
    for body in parts["bodies"]:
        body.set_facecolor("#59a14f")
        body.set_alpha(0.32)
        body.set_edgecolor("#59a14f")
    ax.boxplot(
        data, positions=positions, widths=0.28, patch_artist=True,
        showfliers=False, medianprops=dict(color="k", linewidth=1.2),
        boxprops=dict(facecolor="white", edgecolor="#333333", linewidth=0.9),
        whiskerprops=dict(color="#333333", linewidth=0.9),
        capprops=dict(color="#333333", linewidth=0.9),
    )
    rng = np.random.default_rng(1)
    ymax = float(np.max(j_all)) * 1.07
    ax.set_ylim(0.0, ymax)
    for pos, ys in zip(positions, data):
        xs = pos + rng.normal(0.0, 0.06, size=ys.shape[0])
        ax.scatter(xs, ys, s=10, alpha=0.23, c="#4e79a7", edgecolors="none", zorder=3)
        ax.text(pos, ymax * 0.98, f"$n$={len(ys)}", ha="center", va="top", fontsize=7)
    ax.set_xticks(positions)
    ax.set_xticklabels([str(lv) for lv in levels])
    ax.set_xlabel(r"representative release cost $N_{\mathrm{rg}}^{\ast}+N_{\mathrm{sw}}^{\ast}$")
    ax.set_ylabel(r"$J_{\mathrm{shgdp}}$")
    title = rf"Quality component: mean within-task $\rho={mean_rho:.2f}$"
    if np.isfinite(ci_lo):
        title += rf" $[{ci_lo:.2f},{ci_hi:.2f}]$"
    ax.set_title(title)
    ax.grid(True, axis="y", ls=":", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    out = out_dir / "exp1_j_quality_release_cost.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    return out


def write_width_budget_plot(out_dir: Path, max_budget: int = 5) -> Path | None:
    """Width view: low-J vs high-J cumulative valid-path counts by budget."""
    import json

    rows = _load_release_count_rows(out_dir)
    if not rows or "log_n_paths_by_k" not in rows[0]:
        return None

    parsed = []
    for r in rows:
        raw = r.get("log_n_paths_by_k")
        if raw in (None, "", "null", "None"):
            continue
        try:
            by_k = [float(v) for v in json.loads(raw)]
        except Exception:
            continue
        parsed.append({
            "task_id": r["task_id"],
            "j_shgdp": float(r["j_shgdp"]),
            "log_n_paths_by_k": by_k,
        })
    if not parsed:
        return None

    def _cum_log_counts(by_k: list[float]) -> np.ndarray:
        vals = []
        acc = float("-inf")
        for k in range(max_budget + 1):
            if k < len(by_k) and np.isfinite(by_k[k]):
                acc = float(np.logaddexp(acc, by_k[k]))
            vals.append(acc)
        return np.asarray(vals, dtype=np.float64)

    from collections import defaultdict

    by_task: dict[str, list[dict]] = defaultdict(list)
    for p in parsed:
        by_task[p["task_id"]].append(p)

    groups: dict[str, list[np.ndarray]] = {"low": [], "high": []}
    for rr in by_task.values():
        passed = sorted(rr, key=lambda x: x["j_shgdp"])
        if len(passed) < 3:
            continue
        n = max(1, len(passed) // 3)
        for label, subset in (("low", passed[:n]), ("high", passed[-n:])):
            for p in subset:
                prof = _cum_log_counts(p["log_n_paths_by_k"])
                if np.isfinite(prof).any():
                    groups[label].append(prof)
    if not groups["low"] or not groups["high"]:
        return None

    budgets = np.arange(max_budget + 1)
    fig, ax = plt.subplots(1, 1, figsize=(5.6, 3.6))
    styles = {
        "low": ("Low $J_{\\mathrm{shgdp}}$ (best third)", "#4e79a7"),
        "high": ("High $J_{\\mathrm{shgdp}}$ (worst third)", "#e15759"),
    }
    for label in ("low", "high"):
        arr = np.vstack(groups[label])
        arr = np.where(np.isfinite(arr), arr, np.nan)
        med = np.nanmedian(arr, axis=0)
        q25 = np.nanquantile(arr, 0.25, axis=0)
        q75 = np.nanquantile(arr, 0.75, axis=0)
        legend, color = styles[label]
        ax.plot(budgets, med, "o-", lw=1.6, ms=4.5, color=color, label=legend)
        ax.fill_between(budgets, q25, q75, color=color, alpha=0.18)

    ax.set_xlabel(r"release budget $K$ in $N_{\mathrm{rg}}+N_{\mathrm{sw}}\leq K$")
    ax.set_ylabel(r"$\log W_{\leq K}$")
    ax.set_title("Width component: valid paths under release budget")
    ax.set_xticks(budgets)
    ax.grid(True, ls=":", alpha=0.35)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    out = out_dir / "exp1_j_width_budget.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    return out


def write_paper_surrogate_scatter(
    out_dir: Path,
    tasks: list[Exp1TaskResult],
    summary: dict[str, Any] | None = None,
) -> Path | None:
    """Paper Fig.2: ``J_pos``, grasp-only SoftDP, family-aware SoftDP, and
    ``J_esdp+J_pos`` vs ``J_shgdp``.

    Annotates each panel with rank correlations ``ρ`` / ``κ``
    (mean and bootstrap 95% CI over tasks).
    Falls back to the 3-panel layout when ``ebm_softdp_no_beta`` is absent.
    """
    if not tasks:
        return None
    if summary is None:
        summary = _load_summary(out_dir)
    methods = tuple(
        m for m in _PAPER_TABLE_METHODS
        if m in summary.get("methods", {})
        and all(m in e.scores for r in tasks for e in r.pool)
    )
    if not methods:
        return None
    usetex = _paper_usetex_available()
    serif = _paper_serif_family()
    title_labels = {
        "ebm_only": r"$J_{\mathrm{pos}}$",
        "ebm_softdp_no_beta": r"$J_{\mathrm{esdp}}^{-\beta}$",
        "ebm_softdp": r"$J_{\mathrm{esdp}}$",
        "sdp_plus_pose": r"$J_{\mathrm{esdp}}+J_{\mathrm{pos}}$",
    }
    figsize = _PAPER_FIGSIZE_4 if len(methods) >= 4 else _PAPER_FIGSIZE
    with plt.rc_context(_paper_rc(_PAPER_LABEL_FS, usetex=usetex)):
        fig, axes = plt.subplots(1, len(methods), figsize=figsize, sharey=True)
        if len(methods) == 1:
            axes = [axes]
        for ax, method in zip(axes, methods):
            xs, ys = [], []
            for task in tasks:
                for e in task.pool:
                    if not e.hard_pass:
                        continue
                    xs.append(e.scores[method])
                    ys.append(e.j_shgdp)
            xs = np.asarray(xs, dtype=np.float64)
            ys = np.asarray(ys, dtype=np.float64)
            ax.scatter(xs, ys, s=42, alpha=0.40, color=_METHOD_COLORS[method], edgecolors="none")
            s = summary["methods"][method]
            rho = float(s["spearman_rho_mean"])
            tau = float(s["kendall_tau_mean"])
            ax.text(
                0.04, 0.96,
                rf"$\rho={rho:.3f}$" + "\n" + rf"$\kappa={tau:.3f}$",
                transform=ax.transAxes,
                va="top", ha="left",
                fontsize=_PAPER_INSET_FS,
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="0.75", alpha=0.92),
            )
            ax.set_xlabel(r"$\mathrm{score}$", fontsize=_PAPER_LABEL_FS)
            ax.text(
                0.5, 1.04, title_labels[method],
                transform=ax.transAxes, ha="center", va="bottom",
                fontsize=_PAPER_TITLE_FS,
            )
            _apply_axis_fonts(ax, serif=serif, label_fs=_PAPER_LABEL_FS, tick_fs=_PAPER_TICK_FS)
            ax.grid(True, ls=":", alpha=0.35)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
        axes[0].set_ylabel(r"$J_{\mathrm{shgdp}}$", fontsize=_PAPER_LABEL_FS)
        _apply_axis_fonts(axes[0], serif=serif, label_fs=_PAPER_LABEL_FS, tick_fs=_PAPER_TICK_FS)
        # Shared y-axis: drop redundant tick labels so panels can sit closer.
        for ax in axes[1:]:
            ax.tick_params(axis="y", labelleft=False)
        # Fixed canvas (no tight crop) so Fig.2/Fig.3 share identical pixel size.
        left = 0.08 if len(methods) >= 4 else 0.10
        fig.subplots_adjust(top=0.74, wspace=0.08, left=left, right=0.995, bottom=0.22)
        out = out_dir / "exp2_surrogate_scatter.png"
        fig.savefig(out, dpi=200)
        fig.savefig(out.with_suffix(".pdf"), dpi=200)
        plt.close(fig)
    return out


def write_paper_topk_sweep(out_dir: Path, summary: dict[str, Any]) -> Path:
    """Paper Fig.3: ``H_K`` / ``G_K`` vs budget ``K`` for Table I methods.

    No numeric callouts (those live in Fig.2 / Table I). Legend is placed
    outside the axes so it does not occlude the curves.
    """
    usetex = _paper_usetex_available()
    serif = _paper_serif_family()
    topk_labels = {
        "random": r"$\mathrm{Random}$",
        "ebm_only": r"$J_{\mathrm{pos}}$",
        "ebm_softdp_no_beta": r"$J_{\mathrm{esdp}}^{-\beta}$",
        "ebm_softdp": r"$J_{\mathrm{esdp}}$",
        "sdp_plus_pose": r"$J_{\mathrm{esdp}}+J_{\mathrm{pos}}$",
    }
    methods = tuple(m for m in _PAPER_TOPK_METHODS if m in summary.get("methods", {}))
    with plt.rc_context(_paper_rc(_PAPER_LABEL_FS, usetex=usetex)):
        fig, axes = plt.subplots(1, 2, figsize=_PAPER_FIGSIZE)
        handles = []
        labels = []
        for method in methods:
            s = summary["methods"][method]
            ks = s["k_list"]
            label = topk_labels[method]
            color = _METHOD_COLORS[method]
            (h0,) = axes[0].plot(ks, s["H_K_mean"], "o-", label=label, color=color, ms=9, lw=3.2)
            axes[1].plot(ks, s["G_K_mean"], "o-", label=label, color=color, ms=9, lw=3.2)
            handles.append(h0)
            labels.append(label)

        axes[0].set_ylabel(r"$H_K\!\uparrow$", fontsize=_PAPER_LABEL_FS)
        axes[1].set_ylabel(r"$G_K\,(J_{\mathrm{shgdp}})\!\downarrow$", fontsize=_PAPER_LABEL_FS)
        g_vals = np.asarray(
            [summary["methods"][m]["G_K_mean"] for m in methods],
            dtype=np.float64,
        ).ravel()
        g_vals = g_vals[np.isfinite(g_vals)]
        if g_vals.size:
            g_lo, g_hi = float(g_vals.min()), float(g_vals.max())
            pad = max(2.0, 0.08 * (g_hi - g_lo + 1e-9))
            axes[1].set_ylim(g_lo - pad, g_hi + pad)
        axes[0].set_ylim(0.85, 1.005)
        for ax in axes:
            ax.set_xlabel(r"HG-DP budget $K$", fontsize=_PAPER_LABEL_FS)
            ax.set_xticks(summary["methods"]["ebm_softdp"]["k_list"])
            _apply_axis_fonts(ax, serif=serif, label_fs=_PAPER_LABEL_FS, tick_fs=_PAPER_TICK_FS)
            ax.grid(True, ls=":", alpha=0.35)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
        ncol = min(len(methods), 5)
        legend_fs = _PAPER_TITLE_FS - 2 if len(methods) >= 5 else _PAPER_TITLE_FS
        fig.legend(
            handles, labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.98),
            ncol=ncol,
            frameon=False,
            fontsize=legend_fs,
            columnspacing=1.0,
            handlelength=1.5,
            borderaxespad=0.0,
        )
        fig.subplots_adjust(top=0.74, wspace=0.28, left=0.10, right=0.995, bottom=0.22)
        out = out_dir / "exp2_topk_sweep.png"
        fig.savefig(out, dpi=200)
        fig.savefig(out.with_suffix(".pdf"), dpi=200)
        plt.close(fig)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Plot Exp.1 results from run_exp1_v2 outputs")
    p.add_argument("--out_dir", default="experiment/results/paper/exp1_v2")
    p.add_argument("--k", type=int, default=3, help="K for table / G_K bar chart")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    summary = _load_summary(out_dir)
    tasks = _inject_btl_only(_load_tasks(out_dir), summary)
    summary = _ensure_paper_methods(summary, tasks)

    outputs = [
        write_k_sweep_plot(out_dir, summary),
        write_rho_tau_ci_plot(out_dir, summary),
        write_gk_bar_at_k(out_dir, summary, k=args.k),
        write_surrogate_verifier_tex(out_dir, summary, k=args.k),
    ]
    scatter = write_scatter_grid(out_dir, tasks)
    if scatter:
        outputs.append(scatter)
    per_task = write_per_task_rho_plot(out_dir, tasks)
    if per_task:
        outputs.append(per_task)
    spectrum = write_path_spectrum_plot(out_dir)
    if spectrum:
        outputs.append(spectrum)
    paper_scatter = write_paper_surrogate_scatter(out_dir, tasks, summary)
    if paper_scatter:
        outputs.append(paper_scatter)
    outputs.append(write_paper_topk_sweep(out_dir, summary))

    print("[plot_exp1_v2] wrote:")
    for path in outputs:
        print(f"  {path}")


if __name__ == "__main__":
    main()
