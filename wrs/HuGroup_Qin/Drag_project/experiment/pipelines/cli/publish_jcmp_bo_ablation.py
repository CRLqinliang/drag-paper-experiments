#!/usr/bin/env python3
"""Fill paper BO-weight / ablation tables from v5 winners + ablation summary."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def _fmt(x: float | None, digits: int = 3) -> str:
    if x is None:
        return "--"
    if abs(x) >= 10:
        return f"{x:.2f}"
    return f"{x:.{digits}g}"


def _load_best(bo_dir: Path, case: str) -> dict:
    path = bo_dir / case / f"{case}_best.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _weights_row(case_label: str, best: dict | None, fixed_dev: str | None = None, fixed_cmp: str | None = None) -> str:
    if best is None:
        return f"{case_label} & -- & -- & -- & -- & -- \\\\"
    p = best["best_params"]
    lam_esdp = float(p.get("lambda_sdp", p.get("lambda_esdp", float("nan"))))
    lam_pos = float(p["lambda_pos"])
    lam_dev = fixed_dev if fixed_dev is not None else _fmt(float(p.get("lambda_dev", 0.0)))
    lam_cmp = fixed_cmp if fixed_cmp is not None else _fmt(float(p.get("lambda_cmp", 0.0)))
    sigma = _fmt(float(p["noise_std"]))
    return (
        f"{case_label} & {_fmt(lam_esdp)} & {_fmt(lam_pos)} & {lam_dev} "
        f"& {lam_cmp} & {sigma} \\\\"
    )


def _ablation_rows(summary: dict) -> str:
    order = [
        ("fp_full", "FP-full"),
        ("fp_no_dev", r"FP w/o $J_{\rm dev}$"),
        ("fc_full", "FC-full"),
        ("fc_no_cmp", r"FC w/o $J_{\rm cmp}$"),
    ]
    lines = []
    for key, label in order:
        row = summary.get(key, {})
        lines.append(
            f"{label} & {_fmt(row.get('hard_pass_rate'))} & {_fmt(row.get('improve_rate'))} "
            f"& {_fmt(row.get('j_shgdp'))} & {_fmt(row.get('dev'))} "
            f"& {_fmt(row.get('j_cmp'))} & {_fmt(row.get('xy_turn_ratio'))} "
            f"& {_fmt(row.get('self_x_rate'))} \\\\"
        )
    return "\n".join(lines)


def _replace_table_body(tex: str, label: str, new_body: str) -> str:
    """Replace tabular body between \\midrule and \\bottomrule for a labeled table."""
    # Find \label{label} then the following tabular's midrule/bottomrule.
    pat = re.compile(
        rf"(\\label\{{{re.escape(label)}\}}.*?\\midrule\n)(.*?)(\\bottomrule)",
        re.DOTALL,
    )
    m = pat.search(tex)
    if not m:
        raise SystemExit(f"could not locate table body for {label}")
    return tex[: m.start(2)] + new_body + "\n" + tex[m.start(3) :]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--paper", default="paper/main.tex")
    ap.add_argument("--bo_dir", default="experiment/results/paper/bo_v5_cmp")
    ap.add_argument(
        "--ablation_summary",
        default="experiment/results/paper/figures/exp2_optimization/ablation_dev_cmp/ablation_dev_cmp_summary.json",
    )
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    bo_dir = Path(args.bo_dir)
    fp = _load_best(bo_dir, "feasible_preserve") if (bo_dir / "feasible_preserve" / "feasible_preserve_best.json").exists() else None
    fc = _load_best(bo_dir, "feasible_connectivity") if (bo_dir / "feasible_connectivity" / "feasible_connectivity_best.json").exists() else None

    bo_body = "\n".join([
        _weights_row("FP", fp, fixed_cmp="$0$"),
        _weights_row("FC", fc, fixed_dev="$0$"),
        "IP & -- & -- & -- & -- & -- \\\\",
        "IC & -- & -- & -- & -- & -- \\\\",
    ])

    tex = Path(args.paper).read_text(encoding="utf-8")
    tex2 = _replace_table_body(tex, "tab:bo_weights", bo_body)

    abl_path = Path(args.ablation_summary)
    if abl_path.exists():
        summary = json.loads(abl_path.read_text(encoding="utf-8"))
        # Ensure ablation table exists or update if present.
        if "tab:ablation_dev_cmp" in tex2:
            tex2 = _replace_table_body(tex2, "tab:ablation_dev_cmp", _ablation_rows(summary))
        else:
            block = r"""
\begin{table}[t]
\centering
\begin{threeparttable}
\caption{Paired ablation of $J_{\rm dev}$ (FP) and $J_{\rm cmp}$ (FC) at frozen BO winners.}
\label{tab:ablation_dev_cmp}
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lccccccc}
\toprule
\textbf{Condition}
& $H_K$ $\uparrow$
& $I_K$ $\uparrow$
& $\bar J_{\rm shgdp}$ $\downarrow$
& $\overline{D}_{\rm BS}$ $\downarrow$
& $\overline{J}_{\rm cmp}$ $\downarrow$
& $\overline{T}/\overline{T}^0$ $\downarrow$
& self-X $\downarrow$ \\
\midrule
""" + _ablation_rows(summary) + r"""
\bottomrule
\end{tabular}
\begin{tablenotes}
\footnotesize
\item[Note] Task-mean over five held-out feasible tasks after averaging five paired optimizer seeds. FP compares full vs.\ $\lambda_{\rm dev}=0$; FC compares full vs.\ $\lambda_{\rm cmp}=0$ with all other BO winner parameters frozen.
\end{tablenotes}
\end{threeparttable}
\end{table}
"""
            # Insert after the BO weights discussion paragraph if possible.
            anchor = "This isolates whether $J_{\\rm dev}$ is necessary"
            idx = tex2.find(anchor)
            if idx < 0:
                tex2 = tex2 + "\n" + block + "\n"
            else:
                # Insert after the paragraph containing the anchor.
                end = tex2.find("\n\n", idx)
                if end < 0:
                    end = idx
                tex2 = tex2[:end] + "\n" + block + tex2[end:]

    if args.write:
        Path(args.paper).write_text(tex2, encoding="utf-8")
        print(f"[publish] wrote {args.paper}")
    else:
        print(bo_body)
        if abl_path.exists():
            print("--- ablation ---")
            print(_ablation_rows(json.loads(abl_path.read_text(encoding="utf-8"))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
