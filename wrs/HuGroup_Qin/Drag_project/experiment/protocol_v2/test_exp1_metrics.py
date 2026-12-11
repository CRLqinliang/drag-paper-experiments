"""Toy tests for Exp.1 pool metrics (plan Sec. 6). Pure numpy -- no WRS/EBM.

Run directly: ``python3 experiment/protocol_v2/test_exp1_metrics.py``.
"""
from __future__ import annotations

import sys

import numpy as np

from experiment.protocol_v2.exp1_metrics import (
    PoolEntry,
    g_k,
    h_k,
    hard_pass_auroc_ap,
    hard_rank,
    k_sweep,
    rank_correlation,
    s_k_indicator,
)
from experiment.protocol_v2.stats import bootstrap_ci


def _make_pool(n: int, seed: int = 0) -> list[PoolEntry]:
    """A pool where a "good" score correlates well with J_shgdp and hard
    pass, and a "bad" (random) score does not.
    """
    rng = np.random.default_rng(seed)
    pool = []
    for i in range(n):
        j = float(rng.uniform(0.0, 5.0))
        hard_pass = j < 4.0  # most but not all pass
        j_shgdp = j if hard_pass else float("inf")
        good_score = j + rng.normal(0, 0.05)  # tightly tracks J_shgdp
        bad_score = float(rng.uniform(0.0, 5.0))  # unrelated
        pool.append(PoolEntry(
            proposal_id=f"p{i}",
            scores={"good": good_score, "bad": bad_score},
            j_shgdp=j_shgdp,
            hard_pass=hard_pass,
        ))
    return pool


def test_h_k_higher_for_good_score():
    pool = _make_pool(200, seed=1)
    h_good = h_k(pool, "good", k=20)
    h_bad = h_k(pool, "bad", k=20)
    assert h_good >= h_bad, f"good score should have >= hard-pass rate in top-K: {h_good} vs {h_bad}"
    print("PASS  test_h_k_higher_for_good_score")


def test_s_k_indicator_true_if_any_pass():
    pool = [
        PoolEntry("p0", {"m": 0.1}, j_shgdp=float("inf"), hard_pass=False),
        PoolEntry("p1", {"m": 0.2}, j_shgdp=1.0, hard_pass=True),
    ]
    assert s_k_indicator(pool, "m", k=2) is True
    # Top-1 by score (lowest score wins) is p0, which does NOT hard-pass.
    assert s_k_indicator(pool, "m", k=1) is False
    print("PASS  test_s_k_indicator_true_if_any_pass")


def test_g_k_is_min_j_shgdp_among_hard_passed_topk():
    pool = [
        PoolEntry("p0", {"m": 0.1}, j_shgdp=2.0, hard_pass=True),
        PoolEntry("p1", {"m": 0.2}, j_shgdp=0.5, hard_pass=True),
        PoolEntry("p2", {"m": 0.3}, j_shgdp=float("inf"), hard_pass=False),
    ]
    assert abs(g_k(pool, "m", k=3) - 0.5) < 1e-9
    assert abs(g_k(pool, "m", k=1) - 2.0) < 1e-9  # top-1 by score is only p0
    print("PASS  test_g_k_is_min_j_shgdp_among_hard_passed_topk")


def test_g_k_inf_when_nothing_passes_in_topk():
    pool = [PoolEntry("p0", {"m": 0.1}, j_shgdp=float("inf"), hard_pass=False)]
    assert g_k(pool, "m", k=1) == float("inf")
    print("PASS  test_g_k_inf_when_nothing_passes_in_topk")


def test_hard_rank_only_defined_for_passed():
    pool = [
        PoolEntry("p0", {"m": 0}, j_shgdp=2.0, hard_pass=True),
        PoolEntry("p1", {"m": 0}, j_shgdp=float("inf"), hard_pass=False),
        PoolEntry("p2", {"m": 0}, j_shgdp=0.5, hard_pass=True),
    ]
    ranks = hard_rank(pool)
    assert np.isnan(ranks[1])
    assert ranks[2] < ranks[0], "p2 has lower J_shgdp, so should get a better (smaller) rank"
    print("PASS  test_hard_rank_only_defined_for_passed")


def test_rank_correlation_good_score_higher_than_random():
    pool = _make_pool(300, seed=2)
    rho_good, tau_good = rank_correlation(pool, "good")
    rho_bad, tau_bad = rank_correlation(pool, "bad")
    if rho_good is None or rho_bad is None:
        print("SKIP  test_rank_correlation_good_score_higher_than_random (scipy unavailable)")
        return
    assert rho_good > rho_bad, f"good score should correlate more strongly with hard rank: {rho_good} vs {rho_bad}"
    print("PASS  test_rank_correlation_good_score_higher_than_random")


def test_hard_pass_auroc_higher_for_good_score():
    pool = _make_pool(300, seed=3)
    auroc_good, ap_good = hard_pass_auroc_ap(pool, "good")
    auroc_bad, ap_bad = hard_pass_auroc_ap(pool, "bad")
    if auroc_good is None or auroc_bad is None:
        print("SKIP  test_hard_pass_auroc_higher_for_good_score (sklearn unavailable)")
        return
    assert auroc_good > auroc_bad
    print("PASS  test_hard_pass_auroc_higher_for_good_score")


def test_k_sweep_shapes():
    pool = _make_pool(50, seed=4)
    result = k_sweep(pool, "good", k_list=[1, 5, 10, 20])
    assert len(result["H_K"]) == 4
    assert len(result["S_K"]) == 4
    assert len(result["G_K"]) == 4
    print("PASS  test_k_sweep_shapes")


def test_bootstrap_ci_contains_point_estimate():
    values = list(np.random.default_rng(5).normal(1.0, 0.3, size=40))
    point, ci = bootstrap_ci(values, n_boot=500, seed=0)
    assert ci is not None
    lo, hi = ci
    assert lo <= point <= hi
    print("PASS  test_bootstrap_ci_contains_point_estimate")


def test_bootstrap_ci_handles_all_nonfinite():
    point, ci = bootstrap_ci([float("inf"), float("inf")], n_boot=100)
    assert np.isnan(point)
    assert ci is None
    print("PASS  test_bootstrap_ci_handles_all_nonfinite")


_ALL_TESTS = [
    test_h_k_higher_for_good_score,
    test_s_k_indicator_true_if_any_pass,
    test_g_k_is_min_j_shgdp_among_hard_passed_topk,
    test_g_k_inf_when_nothing_passes_in_topk,
    test_hard_rank_only_defined_for_passed,
    test_rank_correlation_good_score_higher_than_random,
    test_hard_pass_auroc_higher_for_good_score,
    test_k_sweep_shapes,
    test_bootstrap_ci_contains_point_estimate,
    test_bootstrap_ci_handles_all_nonfinite,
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
