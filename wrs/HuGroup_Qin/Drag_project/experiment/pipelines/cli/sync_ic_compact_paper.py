"""Sync compact IC raw-recovery results into paper/main.tex marker blocks."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def _fmt(x, nd=3):
    try:
        v = float(x)
    except Exception:
        return "TBD"
    if not (v < 1e8):
        return "TBD"
    if abs(v - round(v)) < 1e-9 and abs(v) >= 1:
        return str(int(round(v)))
    return f"{v:.{nd}f}"


def _frac(r: float, n: int) -> str:
    k = int(round(float(r) * n))
    return f"{k}/{n}"


def _replace_block(tex: str, begin: str, end: str, body: str) -> str:
    pattern = re.escape(begin) + r".*?" + re.escape(end)
    repl = begin + "\n" + body.rstrip() + "\n" + end
    if begin not in tex:
        raise SystemExit(f"missing marker {begin}")
    # Callable repl avoids re.sub interpreting LaTeX backslashes as escapes.
    return re.sub(pattern, lambda _m: repl, tex, count=1, flags=re.S)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out_root", default="experiment/results/paper/bo_ic/ic_repair_compact_v2_raw")
    p.add_argument("--tex", default="paper/main.tex")
    p.add_argument("--dry_run", action="store_true")
    args = p.parse_args(argv)

    out_root = Path(args.out_root)
    tex_path = Path(args.tex)
    tex = tex_path.read_text(encoding="utf-8")

    abl_path = out_root / "surrogate_ablation" / "surrogate_ablation.json"
    knee_path = out_root / "final_knee.json"
    hold_path = out_root / "holdout_summary.json"
    pareto_path = out_root / "weight_search" / "stage2_pareto.json"
    stage2_path = out_root / "weight_search" / "stage2_union_results.json"
    cmp_path = out_root / "cmp_sweep" / "cmp_sweep.json"

    if not (abl_path.exists() and knee_path.exists() and hold_path.exists()):
        raise SystemExit("need surrogate + final_knee + holdout_summary before paper sync")

    abl = json.loads(abl_path.read_text(encoding="utf-8"))
    knee = json.loads(knee_path.read_text(encoding="utf-8"))
    hold = json.loads(hold_path.read_text(encoding="utf-8"))
    bp = knee["best_params"]
    winner = knee["winner_arm_id"]
    hold_mean = hold["mean"]
    cal_mean = knee["metrics"]

    # --- Stage-2 table ---
    stage2_rows = ["-- & -- & -- & -- & TBD & TBD & TBD & TBD \\\\"]
    if stage2_path.exists() and pareto_path.exists():
        s2 = json.loads(stage2_path.read_text(encoding="utf-8"))
        par = json.loads(pareto_path.read_text(encoding="utf-8"))
        gated = set(par.get("gated_config_ids") or [])
        front = set(par.get("pareto_config_ids") or [])
        kid = par.get("knee_config_id")
        stage2_rows = []
        for r in s2["results"]:
            m = r["metrics"]
            pr = r["params"]
            tag = "gated"
            if r["config_id"] == kid:
                tag = r"\textbf{knee}"
            elif r["config_id"] in front:
                tag = "Pareto"
            elif r["config_id"] not in gated:
                tag = "out"
            stage2_rows.append(
                f"{_fmt(pr['lambda_sdp'], 2)} & {_fmt(pr.get('lambda_pos', 0), 2)} & "
                f"{_fmt(pr['lambda_dev'], 3)} & {_fmt(pr['noise_std'], 2)} & "
                f"{_frac(m['R_raw'], m['n_tasks'])} & "
                f"{_fmt(m['mean_j_shgdp_rec'], 1)} & "
                f"{_fmt(m['mean_j_dev_rec'], 3)} & {tag} \\\\"
            )

    stage2_table = r"""\begin{table}[t]
\centering
\begin{threeparttable}
\caption{Union-shell Stage-2 re-score ($N{=}30$, progressive union repair, $R_{\rm raw}$ gate).}
\label{tab:ic_stage2_configs}
\setlength{\tabcolsep}{3pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}rrrrccc c}
\toprule
$\lambda_{\rm esdp}$ & $\lambda_{\rm pos}$ & $\lambda_{\rm dev}$ & $\sigma$
& $R_{\rm raw}$ & $\bar{\widetilde J}$ & $\bar{\widetilde D}$ & knee/Pareto \\
\midrule
""" + "\n".join(stage2_rows) + r"""
\bottomrule
\end{tabular*}
\begin{tablenotes}[flushleft]\footnotesize
\item Configs satisfy Eq.~\eqref{eq:recovery_gate} relative to $R_{\rm raw}^{\max}$.
Axes are raw-recovered means; self-intersection is diagnostic only.
\end{tablenotes}
\end{threeparttable}
\end{table}"""

    knee_line = (
        f"Three-term knee & {_fmt(bp['lambda_sdp'], 2)} & {_fmt(bp.get('lambda_pos', 0), 2)} & "
        f"{_fmt(bp['lambda_dev'], 3)} & {_fmt(bp.get('lambda_cmp', 0), 3)} & "
        f"{_fmt(bp['noise_std'], 2)} \\\\"
    )
    knee_table = r"""\begin{table}[t]
\centering
\caption{Frozen IC operating weights (union-shell utopia knee).}
\label{tab:ic_knee_weights}
\begin{tabular}{lrrrrr}
\toprule
\textbf{Setting}
& $\lambda_{\rm esdp}$
& $\lambda_{\rm pos}$
& $\lambda_{\rm dev}$
& $\lambda_{\rm cmp}$
& $\sigma$ \\
\midrule
""" + knee_line + r"""
Final (if $J_{\rm cmp}$ adopted) & -- & -- & -- & -- & -- \\
\bottomrule
\end{tabular}
\end{table}"""

    bo_table = r"""\begin{table}[h]
\centering
\caption{IC knee / final proposal-generation parameters.}
\label{tab:bo_weights}
\begin{tabular}{lrrrrr}
\toprule
\textbf{Setting}
& $\lambda_{\rm esdp}$
& $\lambda_{\rm pos}$
& $\lambda_{\rm dev}$
& $\lambda_{\rm cmp}$
& $\sigma$ \\
\midrule
""" + knee_line + r"""
Final (optional $J_{\rm cmp}$) & -- & -- & -- & -- & -- \\
\bottomrule
\end{tabular}
\end{table}"""

    # CMP table from screen rows if available.
    cmp_rows = [
        f"$\\lambda_{{\\rm cmp}}{{=}}{_fmt(lam, 3)}$ & TBD & TBD & TBD & TBD \\\\"
        for lam in (0.0, 0.025, 0.05, 0.1, 0.2, 0.25, 0.5)
    ]
    if cmp_path.exists():
        cmp = json.loads(cmp_path.read_text(encoding="utf-8"))
        by_lam = {
            float(r["params"]["lambda_cmp"]): r
            for r in cmp.get("screen", {}).get("rows", [])
        }
        cmp_rows = []
        for lam in (0.0, 0.025, 0.05, 0.1, 0.2, 0.25, 0.5):
            r = by_lam.get(lam)
            if r is None:
                cmp_rows.append(
                    f"$\\lambda_{{\\rm cmp}}{{=}}{_fmt(lam, 3)}$ & TBD & TBD & TBD & TBD \\\\"
                )
            else:
                m = r  # already flattened in screen rows
                cmp_rows.append(
                    f"$\\lambda_{{\\rm cmp}}{{=}}{_fmt(lam, 3)}$ & "
                    f"{_fmt(m['R_raw'], 3)} & {_fmt(m['mean_j_cmp_raw'], 3)} & "
                    f"{_fmt(m['mean_j_shgdp_raw'], 1)} & {_fmt(m['mean_j_dev_raw'], 3)} \\\\"
                )

    cmp_table = r"""\begin{table}[t]
\centering
\begin{threeparttable}
\caption{Post-hoc $J_{\rm cmp}$ sweep with frozen CP knee (8-task screen).}
\label{tab:ic_cmp_diagnostic}
\setlength{\tabcolsep}{4pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcccc}
\toprule
\textbf{Setting}
& $R_{\rm raw}$ $\uparrow$
& mean $J_{\rm cmp}$ $\downarrow$
& $\bar{\widetilde J}$ $\downarrow$
& $\bar{\widetilde D}$ $\downarrow$ \\
\midrule
""" + "\n".join(cmp_rows) + r"""
\bottomrule
\end{tabular*}
\end{threeparttable}
\end{table}"""

    winner_tex = winner.replace("_", r"\_")
    summary = (
        "Fair surrogate tune on the primary $13$-task panel selects "
        "\\texttt{" + winner_tex + "} "
        "under $R_{\\rm raw}$ (both arms use $J_{\\rm pos}$; "
        "$\\lambda_{\\rm dev}{=}\\lambda_{\\rm cmp}{=}0$). "
        "Compact CP search under the same shell, gated on $R_{\\rm raw}$, freezes knee "
        "$(\\lambda_{\\rm esdp},\\lambda_{\\rm pos},\\lambda_{\\rm dev},\\lambda_{\\rm cmp},\\sigma)="
        f"({_fmt(bp['lambda_sdp'], 2)},{_fmt(bp.get('lambda_pos', 0), 2)},{_fmt(bp['lambda_dev'], 3)},"
        f"{_fmt(bp.get('lambda_cmp', 0), 3)},{_fmt(bp['noise_std'], 2)})$ "
        f"with calibration mean $R_{{\\rm raw}}={_fmt(cal_mean['R_raw'], 3)}$ "
        f"(diagnostic $R_{{\\rm clean}}={_fmt(cal_mean['R_clean'], 3)}$) and holdout mean "
        f"$R_{{\\rm raw}}={_fmt(hold_mean['R_raw'], 3)}$. "
        "Self-intersection remains diagnostic only and does not redraw the CP front.\n"
    )

    # Optional surrogate ablation table insert before Conclusion if missing.
    arm_rows = []
    for arm in abl["arms"]:
        m = arm["metrics"]
        mark = r"\textbf{winner}" if arm["arm_id"] == winner else ""
        arm_id_tex = str(arm["arm_id"]).replace("_", r"\_")
        arm_rows.append(
            arm_id_tex
            + " & "
            + _frac(m["R_raw"], m["n_tasks"])
            + " & "
            + _fmt(m["mean_j_shgdp_raw"], 1)
            + " & "
            + _fmt(m["mean_j_dev_raw"], 3)
            + " & "
            + _fmt(m["self_intersect_rate"], 2)
            + " & "
            + mark
            + r" \\"
        )

    tex2 = tex
    tex2 = _replace_block(tex2, "% BEGIN_IC_STAGE2_TABLE", "% END_IC_STAGE2_TABLE", stage2_table)
    tex2 = _replace_block(tex2, "% BEGIN_IC_KNEE_TABLE", "% END_IC_KNEE_TABLE", knee_table)
    tex2 = _replace_block(tex2, "% BEGIN_IC_CMP_TABLE", "% END_IC_CMP_TABLE", cmp_table)
    tex2 = _replace_block(tex2, "% BEGIN_IC_BO_WEIGHTS_TABLE", "% END_IC_BO_WEIGHTS_TABLE", bo_table)
    tex2 = _replace_block(tex2, "% BEGIN_IC_RECOVERY_RATES", "% END_IC_RECOVERY_RATES", summary)

    if r"\label{tab:ic_surrogate_ablation}" not in tex2:
        abl_tex = r"""
\begin{table}[t]
\centering
\begin{threeparttable}
\caption{Fair surrogate tune on the primary 13-task panel (seed 0, Union shell; $\lambda_{\rm dev}{=}\lambda_{\rm cmp}{=}0$).}
\label{tab:ic_surrogate_ablation}
\setlength{\tabcolsep}{3pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lccccc}
\toprule
arm & $R_{\rm raw}$ & $\bar J_{\rm shgdp}$ & $\bar J_{\rm dev}$ & SI & note \\
\midrule
""" + "\n".join(arm_rows) + r"""
\bottomrule
\end{tabular*}
\end{threeparttable}
\end{table}
"""
        tex2 = tex2.replace(r"\section{Conclusion}", abl_tex + "\n\\section{Conclusion}")

    if args.dry_run:
        print(summary)
        print("--- stage2 rows ---")
        print("\n".join(stage2_rows[:8]))
        return 0

    tex_path.write_text(tex2, encoding="utf-8")
    print(f"[sync_ic_compact_paper] updated {tex_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
