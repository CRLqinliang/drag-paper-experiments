"""Export paper experiment results to LaTeX fragments (j_shgdp_v1 protocol).

Rewritten per the paper-method-alignment plan Sec. 8: every column name now
matches ``main.tex`` exactly (``J_shgdp``, ``H_K``, ``S_K``, ``C_K``/``B_K``,
``R_K``/``I_K``, delta-C/delta-J, ``N_rg``/``N_sw``); the retired
``C_min``-as-primary-key / top-P ``J_hg`` / ``Enrich@K`` columns are gone.
Every mean is reported with a bootstrap confidence interval (paper Setup
paragraph: "Results are reported per object and in aggregate with bootstrap
confidence intervals.").
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiment.protocol_v2.stats import bootstrap_ci  # re-exported for callers


def _fmt(v: Any, nd: int = 3) -> str:
    if v is None:
        return "--"
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not np.isfinite(fv):
        return r"$\infty$" if fv > 0 else "--"
    return f"{fv:.{nd}f}"


def _fmt_ci(mean: Any, ci: tuple[float, float] | None, nd: int = 3) -> str:
    """``mean [lo, hi]`` bootstrap CI cell, or a bare mean if no CI is given."""
    m = _fmt(mean, nd)
    if ci is None or m in ("--", r"$\infty$"):
        return m
    lo, hi = ci
    return f"{m} [{_fmt(lo, nd)}, {_fmt(hi, nd)}]"


def _pick_summary(job_blob: dict[str, Any], case_type: str, mname: str) -> dict[str, Any] | None:
    summary = job_blob.get("summary") or job_blob
    if isinstance(summary, dict) and f"{case_type}/{mname}" in summary:
        return summary[f"{case_type}/{mname}"]
    if isinstance(summary, dict):
        for k, v in summary.items():
            if k.endswith(f"/{mname}") and (case_type in k or case_type == "all"):
                return v
    return None


# ---------------------------------------------------------------------------
# Exp.1: tab:surrogate_verifier_exp
# ---------------------------------------------------------------------------

def write_table_surrogate_verifier(out_dir: Path, result: dict[str, Any] | None = None) -> None:
    """Exp.1: ``tab:surrogate_verifier_exp`` -- rho/kappa/H_K/S_K/C_K/B_K
    against the all-path soft score ``J_shgdp`` on a common proposal pool.
    """
    if result is None:
        p = out_dir / "consistency_summary.json"
        if not p.exists():
            return
        with open(p, encoding="utf-8") as f:
            result = json.load(f)
    rows = result.get("ranking_methods") or {}
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Common-pool ranking against HG-DP. Every score ranks the "
        r"SAME proposal pool (random perturbations + every compared "
        r"optimizer's output); $\rho$/$\kappa$ are computed only on "
        r"hard-passed proposals against the lexicographic hard rank "
        r"induced by $(C_{\min}, J_{\rm hg})$. Bootstrap 95\% CIs over tasks.}",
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
        r"& $\boldsymbol{C_K}$ $\downarrow$",
        r"& $\boldsymbol{B_K}$ $\downarrow$ \\",
        r"\midrule",
    ]
    display = {
        "random": "Random",
        "ebm_only": r"$J_{\rm pos}$",
        "ebm_softdp": r"$J_{\rm esdp}$",
        "sdp_plus_pose": r"$J_{\rm esdp}+J_{\rm pos}$",
        "sdp_plus_pose_plus_btl": r"$J_{\rm esdp}+J_{\rm pos}+J_{\rm btl}$",
        "full_pr": r"$J_{\rm pr}$",
    }
    for key in ("random", "ebm_only", "ebm_softdp", "sdp_plus_pose", "sdp_plus_pose_plus_btl", "full_pr"):
        s = rows.get(key) or {}
        rho_s = "--" if key == "random" else _fmt(s.get("spearman_rho"))
        kap_s = "--" if key == "random" else _fmt(s.get("kendall_tau"))
        h_k = _fmt_ci(s.get("H_K"), s.get("H_K_ci"))
        s_k = _fmt_ci(s.get("S_K"), s.get("S_K_ci"))
        c_k = _fmt_ci(s.get("C_K"), s.get("C_K_ci"))
        b_k = _fmt_ci(s.get("G_K"), s.get("G_K_ci"))
        lines.append(f"{display.get(key, key)} & {rho_s} & {kap_s} & {h_k} & {s_k} & {c_k} & {b_k} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"]
    (out_dir / "surrogate_verifier.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_exp1_k_sweep_plot(out_dir: Path, result: dict[str, Any] | None = None) -> None:
    """K-sweep curves for H_K / S_K / G_K, required by main.tex Sec.
    "Exp.~1" ("Curves of H_K, S_K, and B_K against K...")."""
    if result is None:
        p = out_dir / "consistency_summary.json"
        if not p.exists():
            return
        with open(p, encoding="utf-8") as f:
            result = json.load(f)
    curves = result.get("k_sweep") or {}
    if not curves:
        return
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for key, ax, ylabel in (("H_K", axes[0], "H_K"), ("S_K", axes[1], "S_K"), ("G_K", axes[2], "G_K (J_shgdp)")):
        for method, series in curves.items():
            ks = series.get("k_list") or []
            ys = series.get(key) or []
            if ks and ys:
                ax.plot(ks, ys, marker="o", label=method, markersize=3)
        ax.set_xlabel("K")
        ax.set_ylabel(ylabel)
        ax.grid(True, ls=":", alpha=0.4)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / "exp1_k_sweep.png", dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Exp.2: tab:four_case_exp
# ---------------------------------------------------------------------------

def write_table_b(out_dir: Path, master: dict[str, Any]) -> None:
    """Exp.2: ``tab:four_case_exp``."""
    blob = master.get("table_b_four_case", {})
    jobs = blob.get("jobs", {})
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Four operating cases. Quality is ordered by $(C_{\min}, J_{\rm hg})$; "
        r"$\Delta J<0$ indicates improved verified path mass. Bootstrap 95\% CIs over tasks.}",
        r"\label{tab:four_case_exp}",
        r"\scriptsize",
        r"\begin{tabular}{llccccccccc}",
        r"\toprule",
        r"Initial & Preference & $H_K$ & $R_K/I_K$ & $C_K$ & $B_K$ & "
        r"$\Delta C$ & $\Delta J$ & $N_{\rm rg}$ & $N_{\rm sw}$ & Dev. \\",
        r"\midrule",
    ]
    for case_type, pref in (
        ("feasible", "preserve"), ("feasible", "connectivity"),
        ("infeasible", "preserve"), ("infeasible", "connectivity"),
    ):
        jb = jobs.get(f"{case_type}_{pref}", {})
        s = _pick_summary(jb, case_type, "proposed") or {}
        is_feasible = case_type == "feasible"
        dc = _fmt(s.get("delta_C")) if is_feasible else "N/A"
        dj = _fmt(s.get("delta_J")) if is_feasible else "N/A"
        r_or_i = _fmt(s.get("R_K")) if not is_feasible else _fmt(s.get("I_K"))
        lines.append(
            f"{case_type} & {pref} & {_fmt(s.get('H_K'))} & {r_or_i} & "
            f"{_fmt(s.get('C_K'))} & {_fmt(s.get('G_K'))} & {dc} & {dj} & "
            f"{_fmt(s.get('N_rg_star'))} & {_fmt(s.get('N_sw_star'))} & {_fmt(s.get('Dev'))} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (out_dir / "table_b_four_case.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Appendix: tab:ablation_exp (component + optimizer ablation)
# ---------------------------------------------------------------------------

_ABLATION_DISPLAY = {
    "random_proposal": "Random proposals",
    "abl_pos_only": r"Local $J_{\rm pos}$",
    "abl_1dp": r"One-stage $J_{\rm 1dp}$",
    "abl_sdp_only": r"Two-stage $J_{\rm esdp}$",
    "abl_no_btl": r"w/o $J_{\rm btl}$",
    "abl_no_dev": r"w/o $J_{\rm dev}$",
    "abl_no_geom": r"w/o $J_{\rm geo}$",
    "proposed_adam": "Full + Adam",
    "proposed": r"\textbf{Full + Langevin}",
}

_ABLATION_ORDER = (
    "random_proposal", "abl_pos_only", "abl_1dp", "abl_sdp_only",
    "abl_no_btl", "abl_no_dev", "abl_no_geom", "proposed_adam", "proposed",
)


def write_table_c(out_dir: Path, master: dict[str, Any]) -> None:
    """Appendix: ``tab:ablation_exp`` -- component and optimizer ablation
    under a FIXED intermediate operating point (not any four-case BO preset).
    """
    blob = master.get("table_c_ablation", {})
    jobs = blob.get("jobs", {})
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Component and optimizer ablation under equal budgets "
        r"(fixed intermediate operating point, paired proposal seeds).}",
        r"\label{tab:ablation_exp}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"\textbf{Variant} & $H_K$ & $R_K$ & $I_K$ & $C_K$ & $B_K$ & Dev. & Time \\",
        r"\midrule",
    ]
    for mname in _ABLATION_ORDER:
        jb = jobs.get(mname, {})
        s_all = _pick_summary(jb, "all", mname) or {}
        disp = _ABLATION_DISPLAY.get(mname, mname)
        row = f"{disp} & {_fmt(s_all.get('H_K'))} & {_fmt(s_all.get('R_K'))} & {_fmt(s_all.get('I_K'))}"
        row += f" & {_fmt(s_all.get('C_K'))} & {_fmt(s_all.get('G_K'))} & {_fmt(s_all.get('Dev'))}"
        row += f" & {_fmt(s_all.get('total_time_sec'))} \\\\"
        lines.append(row)
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (out_dir / "table_c_ablation.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_paper_latex_tables(out_dir: Path, master: dict[str, Any] | None = None) -> None:
    out_dir = Path(out_dir)
    if master is None:
        p = out_dir / "paper_tables_master.json"
        if not p.exists():
            return
        with open(p, encoding="utf-8") as f:
            master = json.load(f)
    write_table_b(out_dir, master)
    write_table_c(out_dir, master)
    cons_path = out_dir / "consistency_summary.json"
    if cons_path.exists():
        write_table_surrogate_verifier(out_dir)
        write_exp1_k_sweep_plot(out_dir)
