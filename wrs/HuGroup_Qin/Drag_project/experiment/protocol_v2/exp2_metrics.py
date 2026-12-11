"""Exp.2 four-operating-case metrics (paper/main.tex Sec. "Exp.~2: Four
Operating Cases"; plan Sec. 7).

Like ``exp1_metrics.py``, this is a pure-numeric aggregation layer over
already-computed per-task outcomes (initial ``(hard_pass, j_shgdp)`` +
selected-trajectory ``(hard_pass, j_shgdp, dev, n_rg_star, n_sw_star,
n_rg_bar, n_sw_bar)``); it has no WRS/EBM/BO dependency.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class TaskCaseOutcome:
    """One task's outcome for one (initial_status, preference) case."""

    task_id: str
    initial_hard_pass: bool
    initial_j_shgdp: float               # +inf if initial did not hard-pass
    selection_ok: bool                    # False -> typed selection failure
    selected_hard_pass: bool
    selected_j_shgdp: float
    dev: float
    n_rg_star: int | None = None
    n_sw_star: int | None = None
    n_rg_bar: float | None = None
    n_sw_bar: float | None = None
    proposal_time_sec: float | None = None
    hard_check_time_sec: float | None = None
    total_time_sec: float | None = None
    delta_len: float | None = None
    j_cmp: float | None = None
    xy_length: float | None = None
    xy_turn: float | None = None
    xy_length0: float | None = None
    xy_turn0: float | None = None
    self_intersects: bool | None = None
    seed: int | None = None
    ablation_id: str | None = None


def h_k_from_outcomes(outcomes: Sequence[TaskCaseOutcome]) -> float:
    """``H_K`` here is the fraction of tasks whose SELECTED trajectory
    hard-passed (paper: "The initial trajectory is included only in final
    selection, not in H_K or R_K"), i.e. excludes tau^0 from the count.
    """
    if not outcomes:
        return float("nan")
    passed = sum(1 for o in outcomes if o.selection_ok and o.selected_hard_pass)
    return float(passed) / float(len(outcomes))


def recovery_rate(outcomes: Sequence[TaskCaseOutcome]) -> float:
    """``R_K`` on D_i: fraction of initially-infeasible tasks with at least
    one hard-valid proposal in top-K (i.e. selection succeeded)."""
    infeasible = [o for o in outcomes if not o.initial_hard_pass]
    if not infeasible:
        return float("nan")
    recovered = sum(1 for o in infeasible if o.selection_ok and o.selected_hard_pass)
    return float(recovered) / float(len(infeasible))


def improvement_rate(outcomes: Sequence[TaskCaseOutcome]) -> float:
    """``I_K`` on D_f: fraction where ``h(selected) <_lex h(initial)``,
    ``h(tau) = (C_min(tau), J_hg(tau))`` collapsed under j_shgdp_v1 to a
    single scalar ``J_shgdp`` comparison (lower is better).
    """
    feasible = [o for o in outcomes if o.initial_hard_pass]
    if not feasible:
        return float("nan")
    improved = sum(
        1 for o in feasible
        if o.selection_ok and o.selected_hard_pass and o.selected_j_shgdp < o.initial_j_shgdp
    )
    return float(improved) / float(len(feasible))


def delta_j(outcomes: Sequence[TaskCaseOutcome]) -> list[float]:
    """Per-task ``Delta J = J_shgdp(selected) - J_shgdp(initial)`` for
    initially-feasible, successfully-selected tasks only (paper: "For
    feasible initial paths, we also report Delta J"; conditional means must
    report their sample count -- see ``aggregate_case``).
    """
    return [
        o.selected_j_shgdp - o.initial_j_shgdp
        for o in outcomes
        if o.initial_hard_pass and o.selection_ok and o.selected_hard_pass
        and np.isfinite(o.selected_j_shgdp) and np.isfinite(o.initial_j_shgdp)
    ]


def _conditional_mean(values: list[float | None]) -> tuple[float | None, int]:
    finite = [v for v in values if v is not None and np.isfinite(v)]
    if not finite:
        return None, 0
    return float(np.mean(finite)), len(finite)


def aggregate_case(
    case: str,  # "feasible_preserve" | "feasible_connectivity" | "infeasible_preserve" | "infeasible_connectivity"
    outcomes: Sequence[TaskCaseOutcome],
) -> dict:
    """Build the full ``tab:four_case_exp`` row for one case, including
    conditional-mean sample counts (plan: "条件质量均值排除失败并报告 N").

    Outcomes whose runtime ``initial_hard_pass`` disagrees with the case label
    (e.g. legacy ``full_dp`` split vs current HG-DP) are dropped before
    aggregation so feasible-case means are not contaminated by repair tasks.
    """
    is_feasible = case.startswith("feasible")
    outcomes = [
        o for o in outcomes
        if bool(o.initial_hard_pass) == is_feasible
    ]
    successful = [o for o in outcomes if o.selection_ok and o.selected_hard_pass]

    dev_mean, dev_n = _conditional_mean([o.dev for o in successful])
    nrg_mean, nrg_n = _conditional_mean([float(o.n_rg_star) if o.n_rg_star is not None else None for o in successful])
    nsw_mean, nsw_n = _conditional_mean([float(o.n_sw_star) if o.n_sw_star is not None else None for o in successful])
    nrg_bar_mean, _ = _conditional_mean([o.n_rg_bar for o in successful])
    nsw_bar_mean, _ = _conditional_mean([o.n_sw_bar for o in successful])
    g_k_mean, g_k_n = _conditional_mean([o.selected_j_shgdp if o.selected_hard_pass else None for o in successful])
    delta_len_mean, delta_len_n = _conditional_mean([o.delta_len for o in successful if o.initial_hard_pass])
    total_time_mean, _ = _conditional_mean([o.total_time_sec for o in outcomes])

    row = {
        "case": case,
        "N": len(outcomes),
        "H_K": h_k_from_outcomes(outcomes),
        "G_K": g_k_mean, "G_K_n": g_k_n,
        "Dev": dev_mean, "Dev_n": dev_n,
        "N_rg_star": nrg_mean, "N_rg_star_n": nrg_n,
        "N_sw_star": nsw_mean, "N_sw_star_n": nsw_n,
        "N_rg_bar": nrg_bar_mean,
        "N_sw_bar": nsw_bar_mean,
        "delta_len": delta_len_mean, "delta_len_n": delta_len_n,
        "total_time_sec": total_time_mean,
    }
    if is_feasible:
        row["I_K"] = improvement_rate(outcomes)
        dj = delta_j(outcomes)
        row["delta_J"], row["delta_J_n"] = _conditional_mean(dj)
        row["R_K"] = None
    else:
        row["R_K"] = recovery_rate(outcomes)
        row["I_K"] = None
        row["delta_J"], row["delta_J_n"] = None, 0
    return row
