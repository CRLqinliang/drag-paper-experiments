"""Core experiment: hard-graph-verified local trajectory repair (paper/main.tex).

Central protocol (paper Algorithm 1 / Sec. "Hard-Graph-Verified Local
Trajectory Repair"): for each trajectory, diagnose the repair region R,
generate S Langevin proposals ranked by the learned objective J_prop^R, keep
only the top-K, and hard-check exactly those K against Full-DP (HG-DP). The
hard-check-passed subset Psi_K^+ is the only source of feasibility and
verified soft-Full-DP score J_sFDP.

Compared methods (``CORE_EXP_METHODS``): see ``method_registry.py`` -- flagship
``proposed`` is global B-spline control-point optimization (paper default).

Metrics (paper Sec. "Evaluation metrics"):
    HCP@K, Rec@K, J_sFDP^{best@K}, Imp@K, Delta J_sFDP^{best@K}, Dev.,
    Nrg, Nsw, Delta Len., roughness, learned-vs-hard rank agreement.

Usage:
    from experiment.pipelines.experiments.core_exp import run_core_experiment
    out = run_core_experiment(cfg, max_traj=100)

CLI:
    python -m experiment.pipelines.cli.run_core_exp --config ... --max_traj 3
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from experiment.lib.core.schemas import ExperimentConfig
from experiment.lib.io.result_paths import make_result_layout, run_tag
from experiment.pipelines.experiments.bo_common import BORunner, weights_for_method
from experiment.pipelines.experiments.method_registry import METHOD_DISPLAY
from experiment.pipelines.experiments.repair_common import CORE_REPAIR_METHODS

CORE_EXP_METHODS: tuple[str, ...] = CORE_REPAIR_METHODS
_SENTINEL = 10 ** 9


def _safe_float(v: Any) -> float | None:
    if v is None:
        return None
    vf = float(v)
    return None if not np.isfinite(vf) else vf


def _mean(xs: Sequence[float]) -> float | None:
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


_RG_SW_SENTINEL = 10 ** 9


def _finite_rg_sw(rg: Any, sw: Any) -> tuple[int, int] | None:
    if rg is None or sw is None:
        return None
    rg_i, sw_i = int(rg), int(round(float(sw)))
    if rg_i >= _RG_SW_SENTINEL or sw_i >= _RG_SW_SENTINEL or rg_i < 0 or sw_i < 0:
        return None
    return rg_i, sw_i


def _rg_sw_label(rg: int, sw: int) -> str:
    return f"rg{rg}_sw{sw}"


def _rg_sw_row_fields(r: dict[str, Any], *, init_feasible: bool) -> dict[str, Any]:
    """Extract initial / output hard (N_rg, N_sw) for summary tables."""
    ini = _finite_rg_sw(r.get("n_rg_initial"), r.get("n_sw_initial"))
    if ini is None and init_feasible:
        ini = _finite_rg_sw(r.get("N_rg"), r.get("N_sw"))
    final_ok = bool(r.get("final_feasible", r.get("hard_success", init_feasible)))
    out = _finite_rg_sw(r.get("N_rg"), r.get("N_sw")) if final_ok else None
    best = _finite_rg_sw(r.get("n_rg_best_passed"), r.get("n_sw_best_passed"))
    return {
        "n_rg_initial": ini[0] if ini else None,
        "n_sw_initial": ini[1] if ini else None,
        "n_rg_output": out[0] if out else None,
        "n_sw_output": out[1] if out else None,
        "n_rg_best_passed": best[0] if best else None,
        "n_sw_best_passed": best[1] if best else None,
        "final_feasible": final_ok,
    }


def _compute_rg_sw_joint_table(rows: list[dict[str, Any]], *, which: str) -> dict[str, Any]:
    """Joint histogram of hard (N_rg, N_sw). ``which`` is ``initial`` or ``output``."""
    counts: dict[str, int] = {}
    not_feasible = 0
    for r in rows:
        if which == "initial":
            pair = _finite_rg_sw(r.get("n_rg_initial"), r.get("n_sw_initial"))
        elif which == "best_passed":
            pair = _finite_rg_sw(r.get("n_rg_best_passed"), r.get("n_sw_best_passed"))
            if pair is None:
                not_feasible += 1
                continue
        else:
            if not r.get("final_feasible"):
                not_feasible += 1
                continue
            pair = _finite_rg_sw(r.get("n_rg_output"), r.get("n_sw_output"))
        if pair is None:
            not_feasible += 1
            continue
        label = _rg_sw_label(*pair)
        counts[label] = counts.get(label, 0) + 1
    n = len(rows)
    feasible_n = n - not_feasible
    clean = counts.get("rg0_sw0", 0)
    return {
        "N": n,
        "not_feasible": not_feasible,
        "counts": dict(sorted(counts.items())),
        "clean_rate": float(clean / n) if n else None,
        "clean_rate_feasible": float(clean / feasible_n) if feasible_n else None,
    }


def _print_rg_sw_joint_table(summary_entry: dict[str, Any], *, title: str) -> None:
    for which, label in (("initial", "initial"), ("best_passed", "best-passed@K"), ("output", "final output")):
        block = summary_entry.get(f"rg_sw@{which}")
        if not block:
            continue
        print(f"\n  [{title}] (rg,sw) joint @ {label}  N={block['N']}  not_feasible={block['not_feasible']}"
              f"  clean_rate={_fmt(block.get('clean_rate'))}")
        counts = block.get("counts") or {}
        if not counts:
            print("    (empty)")
            continue
        rg_max = max(int(k.split("_")[0][2:]) for k in counts)
        sw_max = max(int(k.split("_")[1][2:]) for k in counts)
        rg_max = min(max(rg_max, 2), 3)
        sw_max = min(max(sw_max, 2), 3)
        header = "        " + "".join(f"sw={j:>3}" for j in range(sw_max + 1))
        print(header)
        for i in range(rg_max + 1):
            row = f"  rg={i}  "
            for j in range(sw_max + 1):
                row += f"{counts.get(_rg_sw_label(i, j), 0):>7}"
            print(row)


# ---------------------------------------------------------------------------
# Build result rows
# ---------------------------------------------------------------------------

def _build_result_rows(
    bundled: dict[str, dict[str, Any]],
    seed: int,
    methods: Sequence[str],
) -> list[dict[str, Any]]:
    """Convert bundled pipeline output into flat per-(trajectory, method) rows."""
    rows: list[dict[str, Any]] = []
    for mname in methods:
        pack = bundled.get(mname)
        if pack is None:
            continue
        for r in pack.get("per_trajectory", []):
            if r.get("skipped"):
                continue
            tid = str(r.get("trajectory_id", ""))
            init_feasible = bool(r.get("initial_feasible", False))
            case_type = "infeasible" if not init_feasible else "feasible"
            # j_shgdp_v1 methods (e.g. "proposed_v2") report J_shgdp in
            # "J_sFDP_best_passed" (see repair_common._run_v2_proposed_method),
            # but "J_sFDP_initial" always comes from the LEGACY verifier call
            # shared across every method. Mixing the two scales when
            # computing delta_J would be wrong, so a proposed_v2 row's own
            # "j_shgdp_initial" (same scale as its "J_sFDP_best_passed") is
            # used as the initial reference instead, when present.
            init_j_sfdp = _safe_float(r.get("j_shgdp_initial", r.get("J_sFDP_initial")))

            if mname == "initial":
                rg_sw = _rg_sw_row_fields(r, init_feasible=init_feasible)
                rows.append({
                    "trajectory_id": tid, "method": mname, "case_type": case_type,
                    "initial_feasible": init_feasible,
                    "num_proposals": 0, "top_k": 0, "num_passed": 0, "hcp_at_k": None,
                    "initial_J_sFDP": init_j_sfdp,
                    "J_sFDP_best_passed": init_j_sfdp if init_feasible else None,
                    "D_dev_best_passed": 0.0,
                    "delta_J_sFDP_best": 0.0 if init_feasible else None,
                    "delta_len": 0.0,
                    "roughness": None,
                    "learned_vs_hard_rank_agreement": None,
                    "recovered": None,
                    "improved_flag": None,
                    "num_full_dp_calls": 1,
                    "total_runtime": float(r.get("time_total", 0.0)),
                    "seed": seed,
                    **rg_sw,
                })
                continue

            num_proposals = int(r.get("num_proposals", 0))
            top_k = int(r.get("top_k", 0))
            num_passed = int(r.get("num_passed", 0))
            hcp_at_k = _safe_float(r.get("hcp_at_k"))
            j_best_passed = _safe_float(r.get("J_sFDP_best_passed"))
            d_dev = r.get("D_dev_best_passed")
            d_dev = float(d_dev) if d_dev is not None else None

            recovered = bool(num_passed > 0)
            improved_flag = bool(
                num_passed > 0 and j_best_passed is not None and init_j_sfdp is not None
                and j_best_passed < init_j_sfdp
            )
            delta_j = (
                j_best_passed - init_j_sfdp
                if (num_passed > 0 and j_best_passed is not None and init_j_sfdp is not None)
                else None
            )

            rows.append({
                "trajectory_id": tid,
                "method": mname,
                "case_type": case_type,
                "initial_feasible": init_feasible,
                "num_proposals": num_proposals,
                "top_k": top_k,
                "num_passed": num_passed,
                "hcp_at_k": hcp_at_k,
                "initial_J_sFDP": init_j_sfdp,
                "J_sFDP_best_passed": j_best_passed,
                "D_dev_best_passed": d_dev,
                "delta_J_sFDP_best": delta_j,
                "delta_len": r.get("delta_len"),
                "roughness": r.get("roughness"),
                "learned_vs_hard_rank_agreement": r.get("learned_vs_hard_rank_agreement"),
                "recovered": recovered,
                "improved_flag": improved_flag,
                "num_full_dp_calls": top_k,
                "optimizer_runtime": float(r.get("time_ebm_opt", 0.0)),
                "full_dp_runtime": float(
                    r.get("time_dp", r.get("time_dp_seconds", 0.0) or 0.0)
                    + r.get("time_hard", r.get("time_hard_seconds", 0.0) or 0.0)
                ),
                "total_runtime": float(r.get("time_total", 0.0)),
                "seed": seed,
                **_rg_sw_row_fields(r, init_feasible=init_feasible),
            })
    return rows


def _build_diagnostics_rows(
    bundled: dict[str, dict[str, Any]],
    methods: Sequence[str],
) -> list[dict[str, Any]]:
    """Per-(trajectory, method) objective-term diagnostics: Top-K proposal
    records with the raw/weighted J_prop^R term breakdown (see
    family_softdp.run_inner_family_softdp_optimization) plus the agreement
    between the learned ranking and the hard-verified J_sFDP outcome.

    Not part of the paper CSV/summary; written separately so objective
    weights can be debugged without touching the reported metrics.
    """
    rows: list[dict[str, Any]] = []
    for mname in methods:
        pack = bundled.get(mname)
        if pack is None or mname == "initial":
            continue
        for r in pack.get("per_trajectory", []):
            if r.get("skipped"):
                continue
            rows.append({
                "trajectory_id": str(r.get("trajectory_id", "")),
                "method": mname,
                "initial_feasible": bool(r.get("initial_feasible", False)),
                "num_proposals": r.get("num_proposals"),
                "top_k": r.get("top_k"),
                "num_passed": r.get("num_passed"),
                "learned_vs_hard_rank_agreement": r.get("learned_vs_hard_rank_agreement"),
                "topk_records": r.get("topk_records") or [],
            })
    return rows


# ---------------------------------------------------------------------------
# Summary computation
# ---------------------------------------------------------------------------

def _compute_summary(
    rows: list[dict[str, Any]],
    methods: Sequence[str],
) -> dict[str, Any]:
    """Aggregate rows by (case_type, method) into the paper's Top-K metrics."""
    case_types = ["infeasible", "feasible", "all"]
    summary: dict[str, Any] = {}

    for ct in case_types:
        for mname in methods:
            subset = [
                r for r in rows
                if r["method"] == mname and (ct == "all" or r["case_type"] == ct)
            ]
            if not subset:
                continue
            key = f"{ct}/{mname}"
            n = len(subset)
            subset_infeas = [r for r in subset if r["case_type"] == "infeasible"]
            subset_feas = [r for r in subset if r["case_type"] == "feasible"]
            passed = [r for r in subset if r["num_passed"] > 0]

            summary[key] = {
                "case_type": ct,
                "method": mname,
                "N": n,
                "init_feas_rate": _mean([float(r["initial_feasible"]) for r in subset]),
                "HCP@K": _mean([r["hcp_at_k"] for r in subset]),
                "Rec@K": (
                    _mean([float(r["recovered"]) for r in subset_infeas if r["recovered"] is not None])
                    if subset_infeas else None
                ),
                "J_sFDP_best@K": (
                    _mean([r["J_sFDP_best_passed"] for r in subset_infeas if r["num_passed"] > 0])
                    if subset_infeas else None
                ),
                "Imp@K": (
                    _mean([float(r["improved_flag"]) for r in subset_feas if r["improved_flag"] is not None])
                    if subset_feas else None
                ),
                "delta_J_sFDP_best@K": (
                    _mean([r["delta_J_sFDP_best"] for r in subset_feas])
                    if subset_feas else None
                ),
                "Dev.": _mean([r["D_dev_best_passed"] for r in passed]),
                "mean_Nrg@best": _mean([float(r["n_rg_best_passed"]) for r in passed if r.get("n_rg_best_passed") is not None]),
                "mean_Nsw@best": _mean([float(r["n_sw_best_passed"]) for r in passed if r.get("n_sw_best_passed") is not None]),
                "Delta Len.": _mean([r["delta_len"] for r in passed]),
                "roughness": _mean([r["roughness"] for r in passed]),
                "learned_vs_hard_rank_agreement": _mean([r["learned_vs_hard_rank_agreement"] for r in subset]),
                "mean_num_proposals": _mean([float(r["num_proposals"]) for r in subset]),
                "mean_top_k": _mean([float(r["top_k"]) for r in subset]),
                "mean_full_dp_calls": _mean([float(r["num_full_dp_calls"]) for r in subset]),
                "mean_runtime": _mean([r["total_runtime"] for r in subset]),
                "rg_sw@initial": _compute_rg_sw_joint_table(subset, which="initial"),
                "rg_sw@best_passed": _compute_rg_sw_joint_table(subset, which="best_passed"),
                "rg_sw@output": _compute_rg_sw_joint_table(subset, which="output"),
            }
    return summary


# ---------------------------------------------------------------------------
# Output writers
# ---------------------------------------------------------------------------

_CSV_FIELDS = [
    "trajectory_id", "case_type", "method",
    "initial_feasible", "num_proposals", "top_k", "num_passed",
    "hcp_at_k", "initial_J_sFDP", "J_sFDP_best_passed",
    "delta_J_sFDP_best", "D_dev_best_passed", "delta_len", "roughness",
    "learned_vs_hard_rank_agreement",
    "n_rg_initial", "n_sw_initial", "n_rg_best_passed", "n_sw_best_passed",
    "n_rg_output", "n_sw_output", "final_feasible",
    "recovered", "improved_flag",
    "num_full_dp_calls", "optimizer_runtime", "full_dp_runtime",
    "total_runtime", "seed",
]


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=_CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _write_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")


def _write_summary_json(summary: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)


_METHOD_DISPLAY: dict[str, str] = dict(METHOD_DISPLAY)
_METHOD_DISPLAY.setdefault("initial", "Initial (no-opt)")


def _fmt(v: float | None, fmt: str = ".3f") -> str:
    if v is None:
        return "--"
    return format(v, fmt)


def _write_latex(summary: dict[str, Any], methods: Sequence[str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Hard-graph-verified local repair and refinement.}",
        r"\label{tab:main_full_dp_optimization}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"\multirow{2}{*}{\textbf{Method}}"
        r" & \multicolumn{3}{c}{\textbf{Initially infeasible}}"
        r" & \multicolumn{3}{c}{\textbf{Initially feasible}}"
        r" & \multirow{2}{*}{\textbf{Dev.} $\downarrow$} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r" & \textbf{HCP@K} $\uparrow$"
        r" & \textbf{Rec@K} $\uparrow$"
        r" & $\boldsymbol{J_{\rm sFDP}^{\rm best@K}}$ $\downarrow$"
        r" & \textbf{HCP@K} $\uparrow$"
        r" & \textbf{Imp@K} $\uparrow$"
        r" & $\boldsymbol{\Delta J_{\rm sFDP}^{\rm best@K}}$ $\downarrow$"
        r" & \\",
        r"\midrule",
    ]
    for mname in methods:
        if mname == "initial":
            continue
        s_inf = summary.get(f"infeasible/{mname}")
        s_fea = summary.get(f"feasible/{mname}")
        s_all = summary.get(f"all/{mname}")
        if s_inf is None and s_fea is None:
            continue
        method_label = _METHOD_DISPLAY.get(mname, mname)
        line = (
            f"{method_label}"
            f" & {_fmt(s_inf['HCP@K']) if s_inf else '--'}"
            f" & {_fmt(s_inf['Rec@K']) if s_inf else '--'}"
            f" & {_fmt(s_inf['J_sFDP_best@K']) if s_inf else '--'}"
            f" & {_fmt(s_fea['HCP@K']) if s_fea else '--'}"
            f" & {_fmt(s_fea['Imp@K']) if s_fea else '--'}"
            f" & {_fmt(s_fea['delta_J_sFDP_best@K']) if s_fea else '--'}"
            f" & {_fmt(s_all['Dev.']) if s_all else '--'}"
            r" \\"
        )
        lines.append(line)
    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _print_summary_table(summary: dict[str, Any], methods: Sequence[str]) -> None:
    col_w = 12
    method_w = 28
    for ct in ("infeasible", "feasible"):
        print(f"\n=== case_type={ct} ===")
        if ct == "infeasible":
            header = f"{'Method':<{method_w}} {'N':>{col_w}} {'HCP@K':>{col_w}} {'Rec@K':>{col_w}} {'J_sFDP@K':>{col_w}} {'Dev.':>{col_w}} {'Time(s)':>{col_w}}"
        else:
            header = f"{'Method':<{method_w}} {'N':>{col_w}} {'HCP@K':>{col_w}} {'Imp@K':>{col_w}} {'dJ_sFDP@K':>{col_w}} {'Dev.':>{col_w}} {'Time(s)':>{col_w}}"
        print(header)
        print("-" * len(header))
        for mname in methods:
            s = summary.get(f"{ct}/{mname}")
            if s is None:
                continue
            disp = _METHOD_DISPLAY.get(mname, mname)
            if ct == "infeasible":
                print(
                    f"{disp:<{method_w}} {s['N']:>{col_w}} {_fmt(s['HCP@K']):>{col_w}}"
                    f" {_fmt(s['Rec@K']):>{col_w}} {_fmt(s['J_sFDP_best@K']):>{col_w}}"
                    f" {_fmt(s['Dev.']):>{col_w}} {_fmt(s['mean_runtime'], '.2f'):>{col_w}}"
                )
            else:
                print(
                    f"{disp:<{method_w}} {s['N']:>{col_w}} {_fmt(s['HCP@K']):>{col_w}}"
                    f" {_fmt(s['Imp@K']):>{col_w}} {_fmt(s['delta_J_sFDP_best@K']):>{col_w}}"
                    f" {_fmt(s['Dev.']):>{col_w}} {_fmt(s['mean_runtime'], '.2f'):>{col_w}}"
                )
            _print_rg_sw_joint_table(s, title=disp)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_core_experiment(
    cfg: ExperimentConfig,
    *,
    methods: Sequence[str] | None = None,
    precomputed: str | None = None,
    max_traj: int | None = None,
    seed: int = 0,
    config_path: str | None = None,
    family_aware_checkpoint: str | None = None,
    lambda_sw: float | None = None,
    output_dir: str | None = None,
    persist: bool = True,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run the core experiment: Top-K learned proposal filtering + Full-DP verification.

    Args:
        cfg:                     ExperimentConfig loaded from JSON.
        methods:                 Subset of CORE_EXP_METHODS to run.
        precomputed:             Path to trajectory cache (overrides cfg).
        max_traj:                Limit number of trajectories.
        seed:                    Random seed.
        config_path:             Config file path for logging.
        family_aware_checkpoint: Path to FamilyAwareEBM checkpoint.
        lambda_sw:               IK-family switch penalty (default = lambda_m/2).
        output_dir:              Override output directory.
        persist:                 Whether to write summary/artifacts to disk.

    Returns:
        dict with keys: core_summary, core_rows, results_csv, run_dir, ...
    """
    ex = dict(cfg.extra) if cfg.extra else {}

    fa_ckpt = (
        family_aware_checkpoint
        or str(ex.get("family_aware_checkpoint") or "").strip()
        or None
    )
    if methods is None:
        methods_str = str(ex.get("core_exp_methods") or "").strip()
        want = tuple(x.strip() for x in methods_str.split(",") if x.strip()) if methods_str else CORE_EXP_METHODS
    else:
        want = tuple(methods)

    if "initial" not in want:
        want = ("initial",) + tuple(want)

    pre_p = (
        precomputed
        or str(getattr(cfg, "exp1_precomputed_path", "") or "").strip()
        or str(ex.get("exp1_precomputed_path") or "").strip()
    )
    if not pre_p:
        raise SystemExit("precomputed trajectory cache path required")

    t_total = time.perf_counter()
    runner = BORunner(cfg, pre_p, family_aware_checkpoint=fa_ckpt)
    tids = runner.all_trajectory_ids()
    if max_traj is not None and int(max_traj) > 0:
        tids = tids[: int(max_traj)]

    bundled: dict[str, dict[str, Any]] = {}
    for mname in want:
        w = weights_for_method(mname, weights_path=kwargs.get("weights_path"))
        bundled[mname] = {"per_trajectory": runner.run_on_set(mname, tids, w)}
    elapsed = time.perf_counter() - t_total

    layout = make_result_layout(cfg.exp_root)
    pipeline_out: dict[str, Any] = {
        "experiment": "core_experiment",
        "layout": layout,
        "bundled_by_method_canonical_key": bundled,
        "trajectory_ids": tids,
        "methods": list(want),
    }

    rows = _build_result_rows(bundled, seed, want)
    summary = _compute_summary(rows, want)
    diagnostics_rows = _build_diagnostics_rows(bundled, want)

    tag = run_tag("core_exp")
    out_dir = Path(output_dir) if output_dir else Path(str(layout.runs)) / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "results.csv"
    jsonl_path = out_dir / "results.jsonl"
    summary_path = out_dir / "summary.json"
    latex_path = out_dir / "table.tex"
    diagnostics_path = out_dir / "objective_diagnostics.jsonl"

    _write_csv(rows, csv_path)
    _write_jsonl(rows, jsonl_path)
    _write_jsonl(diagnostics_rows, diagnostics_path)
    _write_summary_json(
        {"core_experiment": summary, "pipeline": pipeline_out.get("experiment"), "elapsed_total": elapsed},
        summary_path,
    )
    _write_latex(summary, want, latex_path)

    _print_summary_table(summary, want)

    print(f"\nResults written to: {out_dir}")
    print(f"  {csv_path.name}  ({len(rows)} rows)")
    print(f"  {summary_path.name}")
    print(f"  {latex_path.name}")
    print(f"  {diagnostics_path.name}  ({len(diagnostics_rows)} rows)")

    out = {
        **pipeline_out,
        "core_summary": summary,
        "core_rows": rows,
        "results_csv": str(csv_path),
        "results_jsonl": str(jsonl_path),
        "summary_json": str(summary_path),
        "table_tex": str(latex_path),
        "objective_diagnostics_jsonl": str(diagnostics_path),
        "run_dir": str(out_dir),
        "tag": tag,
        "elapsed_total": elapsed,
        "methods_run": list(want),
    }

    if persist:
        from experiment.lib.io.data_storage import save_json
        cfg_json_path = out_dir / "config.json"
        artifacts_json_path = out_dir / "artifacts.json"
        save_json(cfg.to_json_dict(), cfg_json_path)
        save_json({
            "experiment": "core_experiment",
            "run_id": tag,
            "config_path": config_path,
            "results_csv": str(csv_path),
            "summary_json": str(summary_path),
            "methods": list(want),
        }, artifacts_json_path)

    return out
