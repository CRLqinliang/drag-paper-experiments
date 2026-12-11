"""Protocol / unit tests for SoftDP gap validation (no WRS)."""
from __future__ import annotations

import math

import numpy as np
import torch

from new_experiment.common.endpoint_identity import assert_disjoint_parent_sets, endpoint_hash
from new_experiment.core.mode_index import ModeIndex
from new_experiment.core.proposal import ComponentScales, ProposalWeights, compute_j_pr, compute_j_pr_batch
from new_experiment.core.softdp import (
    bottleneck_term,
    local_cost_normalized,
    pointwise_term,
    two_stage_softdp_fast_hard_masked,
)
from new_experiment.core.transition_prior import DEFAULT_LAMBDA_RG, DEFAULT_LAMBDA_SW, prior_lambdas
from new_experiment.experiments.e02_surrogate_gap_validation.metrics import (
    auroc_ap,
    ece,
    f1_at_threshold,
    rank_corr,
)


def test_parent_split_disjoint():
    p0 = np.array([0.1, 0.2, 0.0])
    g0 = np.array([0.3, 0.4, 1.0])
    p1 = np.array([0.1, 0.2, 0.1])
    g1 = np.array([0.3, 0.4, 1.0])
    a = endpoint_hash(p0, g0)
    b = endpoint_hash(p1, g1)
    assert a != b
    assert_disjoint_parent_sets(("cal", {a}), ("test", {b}))


def test_protocol_lambdas_and_temps():
    assert abs(DEFAULT_LAMBDA_RG - 0.125) < 1e-12
    assert abs(DEFAULT_LAMBDA_SW - 0.125) < 1e-12
    assert prior_lambdas(0.25) == (0.125, 0.125)
    w = ProposalWeights(lambda_sdp=1.0, lambda_pos=1.0, lambda_btl=0.0, lambda_dev=0.0)
    assert w.t_s == 1.0 and w.t_p == 1.0


def test_sigma_only_scaling_no_mean():
    scales = ComponentScales(scale_sdp=2.0, scale_pos=4.0, mean_sdp=100.0, mean_pos=50.0)
    # Identity local cost -> finite scores; verify normalization ignores means.
    L, U = 3, 4
    c = torch.zeros(L, U, dtype=torch.float64)
    mi = ModeIndex(num_grasps=2, num_families=2)
    A = torch.zeros(U, U, dtype=torch.float64)
    p_bar = torch.zeros(L, 3, dtype=torch.float64)
    ctrl0 = torch.zeros(5, 3, dtype=torch.float64)
    delta = torch.zeros(3, 3, dtype=torch.float64)
    s = np.linspace(0, 1, L)
    weights = ProposalWeights(lambda_sdp=1.0, lambda_pos=1.0, lambda_btl=0.0, lambda_dev=0.0)
    j, terms = compute_j_pr(
        p_bar, s, lambda _: c, A, ctrl0, delta, weights,
        scales=scales, mode_index=mi, lambda_rg=0.125, lambda_sw=0.125,
    )
    assert math.isfinite(float(j))
    assert abs(terms.j_sdp_n - terms.j_sdp / 2.0) < 1e-9
    assert abs(terms.j_pos_n - terms.j_pos / 4.0) < 1e-9


def test_compute_j_pr_batch_one_cost_forward():
    L0, L1, U = 3, 5, 4
    mi = ModeIndex(num_grasps=2, num_families=2)
    A = torch.zeros(U, U, dtype=torch.float64)
    ctrl0 = torch.zeros(5, 3, dtype=torch.float64)
    weights = ProposalWeights(lambda_sdp=1.0, lambda_pos=0.0, lambda_btl=0.0, lambda_dev=0.0)
    n_calls = {"n": 0}

    def cost_batch(p_bars):
        n_calls["n"] += 1
        return [torch.zeros(p.shape[0], U, dtype=torch.float64) for p in p_bars]

    def local_cost_fn(p_bar):
        raise AssertionError("single-traj cost should not be used")

    local_cost_fn.cost_batch = cost_batch
    p_bars = [
        torch.zeros(L0, 3, dtype=torch.float64),
        torch.zeros(L1, 3, dtype=torch.float64),
    ]
    s_list = [np.linspace(0, 1, L0), np.linspace(0, 1, L1)]
    deltas = [torch.zeros(3, 3, dtype=torch.float64), torch.zeros(3, 3, dtype=torch.float64)]
    out = compute_j_pr_batch(
        p_bars, s_list, local_cost_fn, A, ctrl0, deltas, weights,
        mode_index=mi, lambda_rg=0.125, lambda_sw=0.125,
    )
    assert n_calls["n"] == 1
    assert len(out) == 2
    assert math.isfinite(float(out[0][0])) and math.isfinite(float(out[1][0]))


def test_hard_mask_exact_limit_recovers_mass():
    """Zero costs + full masks: SoftDP equals -log supported prior mass shape check."""
    L_plus_1, K, B = 4, 2, 2
    U = K * B
    mi = ModeIndex(num_grasps=K, num_families=B)
    valid = torch.ones(L_plus_1, U, dtype=torch.bool)
    drag = torch.ones(L_plus_1 - 1, U, dtype=torch.bool)
    # Block all paths through mode 0 after layer 0.
    valid[1:, 0] = False
    drag[:, 0] = False
    c_bar = torch.zeros(L_plus_1, U, dtype=torch.float64)
    j, _ = two_stage_softdp_fast_hard_masked(
        c_bar, mi, 0.125, 0.125, 1.0,
        valid=valid, drag_valid=drag, edge_fail_only=False,
    )
    assert math.isfinite(float(j.item()))
    # No valid path: all invalid.
    valid0 = torch.zeros_like(valid)
    drag0 = torch.zeros_like(drag)
    j_inf, _ = two_stage_softdp_fast_hard_masked(
        c_bar, mi, 0.125, 0.125, 1.0,
        valid=valid0, drag_valid=drag0, edge_fail_only=False,
    )
    assert not math.isfinite(float(j_inf.item()))


def test_local_cost_norm_divides_by_waypoints():
    c = torch.ones(5, 3, dtype=torch.float64)
    c_bar = local_cost_normalized(c, 5)
    assert torch.allclose(c_bar, torch.full_like(c, 1.0 / 5.0))


def test_bottleneck_is_length_invariant_and_focuses_worst():
    q_short = torch.tensor([2.0, 2.0], dtype=torch.float64)
    q_long = torch.full((20,), 2.0, dtype=torch.float64)
    assert abs(float(bottleneck_term(q_short, 1.0)) - 2.0) < 1e-12
    assert abs(float(bottleneck_term(q_long, 1.0)) - 2.0) < 1e-12
    q = torch.tensor([0.0, 0.0, 4.0], dtype=torch.float64)
    assert float(bottleneck_term(q, 1.0)) > float(pointwise_term(q))


def test_metrics_smoke():
    y = np.array([1, 1, 0, 0], dtype=np.float64)
    p = np.array([0.9, 0.8, 0.2, 0.1], dtype=np.float64)
    auroc, ap = auroc_ap(-np.log(p), y)  # lower score better in helper -> use -log
    assert auroc > 0.9
    assert f1_at_threshold(p, y) > 0.9
    assert 0.0 <= ece(p, y) <= 1.0
    rho, kappa = rank_corr(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.5, 2.8]))
    assert rho > 0.5 and kappa > 0.0


if __name__ == "__main__":
    test_parent_split_disjoint()
    test_protocol_lambdas_and_temps()
    test_sigma_only_scaling_no_mean()
    test_hard_mask_exact_limit_recovers_mass()
    test_local_cost_norm_divides_by_waypoints()
    test_bottleneck_is_length_invariant_and_focuses_worst()
    test_metrics_smoke()
    print("ok")
