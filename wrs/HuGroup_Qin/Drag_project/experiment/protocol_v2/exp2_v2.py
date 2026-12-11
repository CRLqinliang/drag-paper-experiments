"""Exp.2 four-case held-out evaluation driver (protocol_v2).

Builds disjoint test sets (excluding BO calibration IDs), runs
``repair_trajectory_v2`` with frozen per-case BO weights, and aggregates
``exp2_metrics`` for ``tab:four_case_exp``.
"""
from __future__ import annotations

import json
import random
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiment.protocol_v2.bspline import j_len
from experiment.protocol_v2.exp2_metrics import TaskCaseOutcome, aggregate_case
from experiment.protocol_v2.repair_v2 import RepairConfig, RepairOutput, repair_trajectory_v2

_CASES = (
    "feasible_preserve",
    "feasible_connectivity",
    "infeasible_preserve",
    "infeasible_connectivity",
)


def initial_status_feasible(tr_row: dict) -> bool:
    """Same split label as ``run_bo_v2._select_tasks`` (legacy full_dp success)."""
    return bool((tr_row.get("full_dp") or {}).get("success", False))


def ids_for_split(trs_by_id: dict[str, dict], want_feasible: bool) -> list[str]:
    return [
        tid for tid, tr in trs_by_id.items()
        if initial_status_feasible(tr) == want_feasible
    ]


def select_calibration_ids(
    trs_by_id: dict[str, dict],
    case: str,
    n_cal: int,
    seed: int,
) -> list[str]:
    want_feasible = case.startswith("feasible")
    pool = ids_for_split(trs_by_id, want_feasible)
    rng = random.Random(seed)
    rng.shuffle(pool)
    return pool[:n_cal]


def select_test_ids(
    trs_by_id: dict[str, dict],
    case: str,
    *,
    n_cal: int,
    n_test: int,
    seed: int,
) -> tuple[list[str], list[str]]:
    """Return ``(calibration_ids, test_ids)`` disjoint within the case split."""
    want_feasible = case.startswith("feasible")
    pool = ids_for_split(trs_by_id, want_feasible)
    rng = random.Random(seed)
    rng.shuffle(pool)
    cal = pool[:n_cal]
    cal_set = set(cal)
    test_pool = [tid for tid in pool if tid not in cal_set]
    test = test_pool[:n_test]
    return cal, test


def preference_for_case(case: str) -> str:
    return "preserve" if case.endswith("preserve") else "connectivity"


def _path_length(se2: np.ndarray) -> float:
    p = torch.as_tensor(se2, dtype=torch.float64)
    return float(j_len(p).item())


def repair_output_to_outcome(
    task_id: str,
    out: RepairOutput,
    *,
    proposal_time_sec: float | None = None,
    total_time_sec: float | None = None,
) -> TaskCaseOutcome:
    sel = out.selection
    if not sel.ok or sel.selected is None:
        return TaskCaseOutcome(
            task_id=task_id,
            initial_hard_pass=out.initial_hard_pass,
            initial_j_shgdp=out.initial_result.j_shgdp,
            selection_ok=False,
            selected_hard_pass=False,
            selected_j_shgdp=float("inf"),
            dev=float("inf"),
            proposal_time_sec=proposal_time_sec,
            total_time_sec=total_time_sec,
        )

    selected = sel.selected
    if selected.is_initial or selected.candidate_id == "tau0":
        hres = out.initial_result
        dev = 0.0
    else:
        idx = int(selected.candidate_id[1:])
        hres = out.topk_results[idx]
        dev = out.topk_dev[idx]

    delta_len = None
    if out.selected_se2 is not None and out.initial_se2 is not None:
        delta_len = _path_length(out.selected_se2) - _path_length(out.initial_se2)

    return TaskCaseOutcome(
        task_id=task_id,
        initial_hard_pass=out.initial_hard_pass,
        initial_j_shgdp=out.initial_result.j_shgdp,
        selection_ok=True,
        selected_hard_pass=hres.hard_pass,
        selected_j_shgdp=hres.j_shgdp,
        dev=dev,
        n_rg_star=hres.n_rg_star,
        n_sw_star=hres.n_sw_star,
        n_rg_bar=hres.n_rg_bar,
        n_sw_bar=hres.n_sw_bar,
        proposal_time_sec=proposal_time_sec,
        total_time_sec=total_time_sec,
        delta_len=delta_len,
    )


def evaluate_task(
    robot: Any,
    obj_cmodel: Any,
    grasp_by_id: dict,
    grasp_ids: list[int],
    initial_se2: np.ndarray,
    pos0: torch.Tensor,
    rot0: torch.Tensor,
    fa_rt: Any,
    grasp_feat_cpu: torch.Tensor,
    h_e: float,
    t_e: float,
    case: str,
    base_cfg: RepairConfig,
    weights,
    noise_std: float,
) -> TaskCaseOutcome:
    cfg = replace(base_cfg, weights=weights, noise_std=noise_std)
    t0 = time.perf_counter()
    out = repair_trajectory_v2(
        robot, obj_cmodel, grasp_by_id, grasp_ids, initial_se2,
        pos0, rot0, fa_rt, grasp_feat_cpu, h_e, t_e,
        preference_for_case(case), cfg,
    )
    elapsed = time.perf_counter() - t0
    return repair_output_to_outcome(
        task_id="",
        out=out,
        total_time_sec=elapsed,
    )


def summarize_case(case: str, outcomes: list[TaskCaseOutcome]) -> dict[str, Any]:
    row = aggregate_case(case, outcomes)
    row["preference"] = preference_for_case(case)
    row["initial_status"] = "feasible" if case.startswith("feasible") else "infeasible"
    return row


def write_four_case_tex(summary: dict[str, Any], out_path: Path) -> None:
    """Write ``tab:four_case_exp`` fragment matching ``main.tex`` columns."""

    def fmt(v: Any, nd: int = 1) -> str:
        if v is None:
            return "--"
        try:
            fv = float(v)
        except (TypeError, ValueError):
            return str(v)
        if not np.isfinite(fv):
            return r"$\infty$" if fv > 0 else "--"
        return f"{fv:.{nd}f}"

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Four-case evaluation. Quality is ordered by $J_{\rm shgdp}$.}",
        r"\label{tab:four_case_exp}",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{llccccccccc}",
        r"\toprule",
        r"\textbf{Initial} & \textbf{Preference} & $\boldsymbol{H_K}$ $\uparrow$",
        r"& $\boldsymbol{R_K/I_K}$ $\uparrow$ & $\boldsymbol{J_{\rm shgdp}}$ $\downarrow$",
        r"& $\boldsymbol{\Delta J}$ $\downarrow$ & $\boldsymbol{\bar N_{\rm rg}}$ $\downarrow$",
        r"& $\boldsymbol{\bar N_{\rm sw}}$ $\downarrow$",
        r"& $\boldsymbol{N_{\rm rg}^*/N_{\rm sw}^*}$ $\downarrow$ & \textbf{Dev.} $\downarrow$",
        r"& $\boldsymbol{\Delta {\rm len.}}$ $\downarrow$ \\",
        r"\midrule",
    ]
    display = {
        "feasible_preserve": ("Quasi-feasible", "Preserve"),
        "feasible_connectivity": ("Quasi-feasible", "Connectivity"),
        "infeasible_preserve": ("Quasi-infeasible", "Preserve"),
        "infeasible_connectivity": ("Quasi-infeasible", "Connectivity"),
    }
    for case in _CASES:
        row = summary.get("cases", {}).get(case, {})
        init, pref = display[case]
        is_feas = case.startswith("feasible")
        r_or_i = fmt(row.get("I_K")) if is_feas else fmt(row.get("R_K"))
        delta_j = fmt(row.get("delta_J")) if is_feas else "N/A"
        n_star = (
            f"{fmt(row.get('N_rg_star'), 2)}/{fmt(row.get('N_sw_star'), 2)}"
            if row.get("N_rg_star") is not None
            else "--/--"
        )
        lines.append(
            f"{init} & {pref} & {fmt(row.get('H_K'), 3)} & {r_or_i} & "
            f"{fmt(row.get('G_K'), 1)} & {delta_j} & "
            f"{fmt(row.get('N_rg_bar'), 2)} & {fmt(row.get('N_sw_bar'), 2)} & "
            f"{n_star} & {fmt(row.get('Dev'), 3)} & {fmt(row.get('delta_len'), 3)} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def dump_task_outcomes(outcomes: list[TaskCaseOutcome]) -> list[dict]:
    return [
        {
            "task_id": o.task_id,
            "initial_hard_pass": o.initial_hard_pass,
            "initial_j_shgdp": o.initial_j_shgdp,
            "selection_ok": o.selection_ok,
            "selected_hard_pass": o.selected_hard_pass,
            "selected_j_shgdp": o.selected_j_shgdp,
            "dev": o.dev,
            "n_rg_star": o.n_rg_star,
            "n_sw_star": o.n_sw_star,
            "n_rg_bar": o.n_rg_bar,
            "n_sw_bar": o.n_sw_bar,
            "delta_len": o.delta_len,
            "total_time_sec": o.total_time_sec,
        }
        for o in outcomes
    ]


def load_task_outcomes(rows: list[dict]) -> list[TaskCaseOutcome]:
    return [
        TaskCaseOutcome(
            task_id=r["task_id"],
            initial_hard_pass=bool(r["initial_hard_pass"]),
            initial_j_shgdp=float(r["initial_j_shgdp"]),
            selection_ok=bool(r["selection_ok"]),
            selected_hard_pass=bool(r["selected_hard_pass"]),
            selected_j_shgdp=float(r["selected_j_shgdp"]),
            dev=float(r["dev"]),
            n_rg_star=r.get("n_rg_star"),
            n_sw_star=r.get("n_sw_star"),
            n_rg_bar=r.get("n_rg_bar"),
            n_sw_bar=r.get("n_sw_bar"),
            delta_len=r.get("delta_len"),
            total_time_sec=r.get("total_time_sec"),
        )
        for r in rows
    ]
