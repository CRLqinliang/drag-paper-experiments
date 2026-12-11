"""Toy tests for Exp.2 four-case metrics (plan Sec. 7). Pure numpy.

Run directly: ``python3 experiment/protocol_v2/test_exp2_metrics.py``.
"""
from __future__ import annotations

import sys

import numpy as np

from experiment.protocol_v2.exp2_metrics import (
    TaskCaseOutcome,
    aggregate_case,
    delta_j,
    h_k_from_outcomes,
    improvement_rate,
    recovery_rate,
)


def test_recovery_rate_only_over_infeasible():
    outcomes = [
        TaskCaseOutcome("t0", initial_hard_pass=False, initial_j_shgdp=float("inf"),
                         selection_ok=True, selected_hard_pass=True, selected_j_shgdp=1.0, dev=0.5),
        TaskCaseOutcome("t1", initial_hard_pass=False, initial_j_shgdp=float("inf"),
                         selection_ok=False, selected_hard_pass=False, selected_j_shgdp=float("inf"), dev=float("inf")),
        TaskCaseOutcome("t2", initial_hard_pass=True, initial_j_shgdp=0.3,  # feasible, should be excluded from R_K
                         selection_ok=True, selected_hard_pass=True, selected_j_shgdp=0.2, dev=0.0),
    ]
    r_k = recovery_rate(outcomes)
    assert abs(r_k - 0.5) < 1e-9, f"expected 1/2 infeasible tasks recovered, got {r_k}"
    print("PASS  test_recovery_rate_only_over_infeasible")


def test_improvement_rate_requires_strict_improvement():
    outcomes = [
        TaskCaseOutcome("t0", initial_hard_pass=True, initial_j_shgdp=1.0,
                         selection_ok=True, selected_hard_pass=True, selected_j_shgdp=0.5, dev=0.1),  # improved
        TaskCaseOutcome("t1", initial_hard_pass=True, initial_j_shgdp=1.0,
                         selection_ok=True, selected_hard_pass=True, selected_j_shgdp=1.5, dev=0.1),  # worse
        TaskCaseOutcome("t2", initial_hard_pass=True, initial_j_shgdp=1.0,
                         selection_ok=False, selected_hard_pass=False, selected_j_shgdp=float("inf"), dev=float("inf")),
    ]
    i_k = improvement_rate(outcomes)
    assert abs(i_k - (1.0 / 3.0)) < 1e-9, f"expected 1/3, got {i_k}"
    print("PASS  test_improvement_rate_requires_strict_improvement")


def test_delta_j_only_successful_feasible():
    outcomes = [
        TaskCaseOutcome("t0", initial_hard_pass=True, initial_j_shgdp=2.0,
                         selection_ok=True, selected_hard_pass=True, selected_j_shgdp=1.0, dev=0.1),
        TaskCaseOutcome("t1", initial_hard_pass=False, initial_j_shgdp=float("inf"),
                         selection_ok=True, selected_hard_pass=True, selected_j_shgdp=0.5, dev=0.2),  # infeasible, excluded
    ]
    dj = delta_j(outcomes)
    assert dj == [-1.0]
    print("PASS  test_delta_j_only_successful_feasible")


def test_h_k_excludes_selection_failures():
    outcomes = [
        TaskCaseOutcome("t0", initial_hard_pass=True, initial_j_shgdp=1.0,
                         selection_ok=True, selected_hard_pass=True, selected_j_shgdp=0.9, dev=0.1),
        TaskCaseOutcome("t1", initial_hard_pass=True, initial_j_shgdp=1.0,
                         selection_ok=False, selected_hard_pass=False, selected_j_shgdp=float("inf"), dev=float("inf")),
    ]
    assert abs(h_k_from_outcomes(outcomes) - 0.5) < 1e-9
    print("PASS  test_h_k_excludes_selection_failures")


def test_aggregate_case_feasible_reports_i_k_not_r_k():
    outcomes = [
        TaskCaseOutcome("t0", initial_hard_pass=True, initial_j_shgdp=1.0,
                         selection_ok=True, selected_hard_pass=True, selected_j_shgdp=0.5, dev=0.1,
                         n_rg_star=1, n_sw_star=0, total_time_sec=2.0),
    ]
    row = aggregate_case("feasible_preserve", outcomes)
    assert row["R_K"] is None
    assert row["I_K"] == 1.0
    assert row["delta_J"] is not None and abs(row["delta_J"] - (-0.5)) < 1e-9
    assert row["N_rg_star"] == 1.0
    assert row["N_rg_star_n"] == 1
    print("PASS  test_aggregate_case_feasible_reports_i_k_not_r_k")


def test_aggregate_case_infeasible_reports_r_k_not_i_k():
    outcomes = [
        TaskCaseOutcome("t0", initial_hard_pass=False, initial_j_shgdp=float("inf"),
                         selection_ok=True, selected_hard_pass=True, selected_j_shgdp=0.5, dev=0.3),
    ]
    row = aggregate_case("infeasible_preserve", outcomes)
    assert row["I_K"] is None
    assert row["R_K"] == 1.0
    assert row["delta_J"] is None
    print("PASS  test_aggregate_case_infeasible_reports_r_k_not_i_k")


def test_conditional_means_report_sample_count():
    outcomes = [
        TaskCaseOutcome("t0", initial_hard_pass=False, initial_j_shgdp=float("inf"),
                         selection_ok=True, selected_hard_pass=True, selected_j_shgdp=0.5, dev=0.3, n_rg_star=2),
        TaskCaseOutcome("t1", initial_hard_pass=False, initial_j_shgdp=float("inf"),
                         selection_ok=False, selected_hard_pass=False, selected_j_shgdp=float("inf"), dev=float("inf")),
    ]
    row = aggregate_case("infeasible_connectivity", outcomes)
    # Only t0 succeeded, so conditional means must be computed over N=1, not N=2.
    assert row["Dev_n"] == 1
    assert row["N_rg_star_n"] == 1
    print("PASS  test_conditional_means_report_sample_count")


_ALL_TESTS = [
    test_recovery_rate_only_over_infeasible,
    test_improvement_rate_requires_strict_improvement,
    test_delta_j_only_successful_feasible,
    test_h_k_excludes_selection_failures,
    test_aggregate_case_feasible_reports_i_k_not_r_k,
    test_aggregate_case_infeasible_reports_r_k_not_i_k,
    test_conditional_means_report_sample_count,
]

if __name__ == "__main__":
    passed, failed = 0, 0
    for fn in _ALL_TESTS:
        try:
            fn()
            passed += 1
        except Exception as e:  # noqa: BLE001
            print(f"FAIL  {fn.__name__}: {e}")
            import traceback

            traceback.print_exc()
            failed += 1
    print(f"\n{'=' * 40}")
    print(f"Passed: {passed}/{passed + failed}")
    if failed:
        sys.exit(1)
