"""Unit tests for Exp.1 β counterfactual ranking ablation."""
from __future__ import annotations

import numpy as np
import torch

from experiment.protocol_v2.exp1_beta_counterfactual import (
    CounterfactualRow,
    LocalFamilyPairRow,
    aggregate_counterfactual,
    aggregate_local_family_ranking,
    best_constant_family_cost,
    build_local_family_pair_rows,
    check_reconstruction_match,
    coarse_prefilter_indices,
    constant_family_modes,
    contrast_score,
    decode_representative_path,
    family_sets_for_grasp,
    is_family_critical,
    margin_from_costs,
    margin_score,
    path_conditioned_cost_hard,
)
from experiment.protocol_v2.mode_index import ModeIndex


def _mi(K: int = 2, B: int = 4) -> ModeIndex:
    return ModeIndex(num_grasps=K, num_families=B)


def test_broadcast_constant_family_costs_identical():
    """Grasp-only broadcast: all constant-family counterfactuals tie."""
    mi = _mi(K=1, B=4)
    L = 4
    U = 4
    c = np.zeros((L, U), dtype=np.float64)
    c[:, 0] = 0.2  # grasp 0, all families same row in broadcast scenario
    for m in range(4):
        c[:, mi.mode_of(0, m)] = 0.2
    costs = []
    for m in range(4):
        modes = constant_family_modes(0, m, L, mi)
        costs.append(path_conditioned_cost_hard(c, modes, (), 0.0, 0.0, mi))
    assert max(costs) - min(costs) < 1e-12


def test_decode_switch_layers_and_fixed_grasp():
    mi = _mi(K=2, B=2)
    # grasp 0 fixed; switch at layer 1 from family 0 to 1
    u0 = mi.mode_of(0, 0)
    u1 = mi.mode_of(0, 1)
    modes = [u0, u1, u1, u1]
    dec = decode_representative_path(modes, mi)
    assert dec is not None
    assert dec.grasp_id == 0
    assert dec.n_sw == 1
    assert dec.n_rg == 0
    assert len(dec.switch_layers) == 1
    assert dec.switch_layers[0].layer == 1


def test_coarse_prefilter_indices():
    pool = [
        {"hard_pass": True, "n_rg_star": 0, "n_sw_star": 1},
        {"hard_pass": True, "n_rg_star": 0, "n_sw_star": 0},
        {"hard_pass": False, "n_rg_star": 0, "n_sw_star": 2},
        {"hard_pass": True, "n_rg_star": 1, "n_sw_star": 1},
    ]
    assert coarse_prefilter_indices(pool) == [0]


def test_family_intersection_filter():
    mi = _mi(K=1, B=3)
    valid = torch.zeros((3, 3), dtype=torch.bool)
    # layer0: families {0,1}; layer1: {1,2}; layer2: {0,2} -> intersection empty
    valid[0, mi.mode_of(0, 0)] = True
    valid[0, mi.mode_of(0, 1)] = True
    valid[1, mi.mode_of(0, 1)] = True
    valid[1, mi.mode_of(0, 2)] = True
    valid[2, mi.mode_of(0, 0)] = True
    valid[2, mi.mode_of(0, 2)] = True
    fs = family_sets_for_grasp(valid, mi, 0)
    ok, reason = is_family_critical(fs)
    assert ok and reason == "ok"

    # Add family 1 at all layers -> nonempty intersection
    valid[2, mi.mode_of(0, 1)] = True
    fs2 = family_sets_for_grasp(valid, mi, 0)
    ok2, reason2 = is_family_critical(fs2)
    assert not ok2 and reason2 == "nonempty_global_family_intersection"


def test_path_cost_switch_post_action_term():
    mi = _mi(K=1, B=2)
    L = 3
    U = 2
    c = np.zeros((L, U), dtype=np.float64)
    c[1, mi.mode_of(0, 1)] = 2.0  # post-action at switch layer
    u0, u1 = mi.mode_of(0, 0), mi.mode_of(0, 1)
    modes = [u0, u1, u1]
    from experiment.protocol_v2.exp1_beta_counterfactual import SwitchLayer
    sw = (SwitchLayer(layer=1, incoming_mode=u0, post_action_mode=u1),)
    cost = path_conditioned_cost_hard(c, modes, sw, mu_rg=1.0, mu_sw=0.5, mode_index=mi)
    # incoming: c[0,u0]=0, c[1,u1]=2, c[2,u1]=0; post at l=1 adds c[1,u1]=2; mu_sw=0.5
    expected = (0.0 + 2.0 + 2.0 + 0.0) / 3.0 + 0.5
    assert abs(cost - expected) < 1e-9


def test_margin_and_half_credit_ties():
    assert margin_score(0.1) == 1.0
    assert margin_score(0.0) == 0.5
    assert margin_score(-0.1) == 0.0
    assert margin_from_costs(3.0, 3.0) == 0.0


def test_check_reconstruction_match():
    saved = {
        "hard_pass": True,
        "n_rg_star": 0,
        "n_sw_star": 1,
        "scores": {"ebm_softdp": 100.0},
    }
    ok, issues = check_reconstruction_match(saved, 100.0, 0, 1, True)
    assert ok
    ok2, issues2 = check_reconstruction_match(saved, 120.0, 0, 1, True)
    assert not ok2


def test_hard_limit_path_cost_manual():
    """Sanity-check hard path cost on a fixed switch sequence."""
    K, B, L = 1, 2, 3
    mi = ModeIndex(num_grasps=K, num_families=B)
    c = torch.tensor(
        [[0.1, 0.5], [0.2, 0.1], [0.3, 0.4]],
        dtype=torch.float64,
    )
    modes = [mi.mode_of(0, 0), mi.mode_of(0, 1), mi.mode_of(0, 1)]
    from experiment.protocol_v2.exp1_beta_counterfactual import SwitchLayer
    sw = (SwitchLayer(layer=1, incoming_mode=modes[0], post_action_mode=modes[1]),)
    hard = path_conditioned_cost_hard(c.numpy(), modes, sw, 1.0, 0.5, mi)
    local = (0.1 + 0.1 + 0.1 + 0.4) / 3.0  # incoming + post at l=1
    expected = local + 0.5
    assert abs(hard - expected) < 1e-9


def test_aggregate_counterfactual_bootstrap_smoke():
    rows = [
        CounterfactualRow(
            task_id="t1", proposal_id="p0", stratum="primary", seed=0, L=3, traj_length=1.0,
            grasp_id=0, n_rg_star=0, n_sw_star=1, family_intersection_size=0,
            switch_layers=[1], incoming_families=[0], post_action_families=[1],
            best_const_family_plus=0, best_const_family_no=0, const_broadcast_tie_no=True,
            c_valid_plus=1.0, c_valid_no=1.2, c_const_plus=0.5, c_const_no=0.4,
            m_plus=-0.5, m_no=-0.8, delta_m=0.3, j_shgdp=10.0, reconstruction_ok=True,
        ),
        CounterfactualRow(
            task_id="t2", proposal_id="p1", stratum="primary", seed=0, L=3, traj_length=1.0,
            grasp_id=0, n_rg_star=0, n_sw_star=2, family_intersection_size=0,
            switch_layers=[1, 2], incoming_families=[0, 1], post_action_families=[1, 0],
            best_const_family_plus=1, best_const_family_no=1, const_broadcast_tie_no=True,
            c_valid_plus=2.0, c_valid_no=2.5, c_const_plus=1.0, c_const_no=1.0,
            m_plus=-1.0, m_no=-1.5, delta_m=0.5, j_shgdp=12.0, reconstruction_ok=True,
        ),
    ]
    agg = aggregate_counterfactual(rows)
    assert agg["n"] == 2
    assert agg["n_tasks"] == 2
    assert "A_cf_plus" in agg
    assert "delta_A_cf" in agg
    assert agg["P_delta_M_gt0"]["trajectory_frac"] == 1.0
    assert agg["delta_M_median"] == 0.4


def test_contrast_score_half_credit():
    assert contrast_score(0.01) == 1.0
    assert contrast_score(0.0) == 0.5
    assert contrast_score(-0.01) == 0.0


def test_build_local_family_pair_rows():
    mi = _mi(K=1, B=3)
    valid = torch.zeros((2, 3), dtype=torch.bool)
    valid[0, mi.mode_of(0, 0)] = True
    valid[0, mi.mode_of(0, 1)] = True
    valid[1, mi.mode_of(0, 1)] = True
    valid[1, mi.mode_of(0, 2)] = True
    fs = family_sets_for_grasp(valid, mi, 0)
    L = 2
    U = 3
    c_plus = np.array([[0.1, 0.5, 0.9], [0.2, 0.3, 0.4]], dtype=np.float64)
    c_no = np.ones((L, U), dtype=np.float64) * 0.5  # broadcast grasp-only
    rows = build_local_family_pair_rows(
        c_plus=c_plus, c_no=c_no, fsets=fs, mode_index=mi,
        task_id="t0", proposal_id="p0", stratum="primary",
    )
    assert len(rows) > 0
    # layer 0: valid {0,1}, invalid {2} -> 2 pairs
    layer0 = [r for r in rows if r.waypoint_layer == 0]
    assert len(layer0) == 2
    for r in layer0:
        assert r.d_beta_plus == r.cost_invalid_plus - r.cost_valid_plus


def test_hierarchical_local_ranking_not_pair_dominated():
    """Task means must average trajectory means, not raw pair counts."""
    mi = _mi(K=1, B=3)
    valid = torch.zeros((2, 3), dtype=torch.bool)
    valid[0, mi.mode_of(0, 0)] = True
    valid[0, mi.mode_of(0, 1)] = True
    valid[1, mi.mode_of(0, 1)] = True
    valid[1, mi.mode_of(0, 2)] = True
    fs = family_sets_for_grasp(valid, mi, 0)
    c_plus = np.array([[0.0, 1.0, 2.0], [0.0, 0.5, 1.0]], dtype=np.float64)
    c_no = np.ones((2, 3)) * 0.5

    rows_a = build_local_family_pair_rows(
        c_plus=c_plus, c_no=c_no, fsets=fs, mode_index=mi,
        task_id="t1", proposal_id="pA", stratum="primary",
    )
    # trajectory B: all contrasts negative at layer 0
    c_plus_bad = np.array([[2.0, 1.0, 0.0], [1.0, 0.5, 0.0]], dtype=np.float64)
    rows_b = build_local_family_pair_rows(
        c_plus=c_plus_bad, c_no=c_no, fsets=fs, mode_index=mi,
        task_id="t1", proposal_id="pB", stratum="primary",
    )
    agg = aggregate_local_family_ranking(rows_a + rows_b)
    assert agg["n_trajectories"] == 2
    assert agg["n_tasks"] == 1
    traj_means = list(agg["per_trajectory_mean_D_beta"].values())
    assert len(traj_means) == 2
    # task mean D_beta is average of trajectory means, not all pairs
    task_d = agg["per_task"]["t1"]["mean_D_beta"]
    assert abs(task_d - float(np.mean(traj_means))) < 1e-9


def test_grasp_only_local_baseline_near_half():
    """Broadcast grasp-only costs yield ~0.5 local A_beta_pg."""
    mi = _mi(K=1, B=4)
    valid = torch.zeros((2, 4), dtype=torch.bool)
    # family-critical: layer0 {0,1}, layer1 {1,2} -> invalid sets nonempty
    valid[0, mi.mode_of(0, 0)] = True
    valid[0, mi.mode_of(0, 1)] = True
    valid[1, mi.mode_of(0, 1)] = True
    valid[1, mi.mode_of(0, 2)] = True
    fs = family_sets_for_grasp(valid, mi, 0)
    c_no = np.ones((2, 4)) * 0.42
    c_plus = np.array([[0.1, 0.2, 0.3, 0.4], [0.4, 0.3, 0.2, 0.1]], dtype=np.float64)
    rows = build_local_family_pair_rows(
        c_plus=c_plus, c_no=c_no, fsets=fs, mode_index=mi,
        task_id="t0", proposal_id="p0", stratum="primary",
    )
    agg = aggregate_local_family_ranking(rows)
    a_no = agg["A_beta_pg_no"]["mean"]
    assert a_no is not None
    assert abs(a_no - 0.5) < 0.01


def test_best_constant_family_excludes_when_valid_constant_exists():
    mi = _mi(K=1, B=2)
    L = 3
    U = 2
    c = np.zeros((L, U), dtype=np.float64)
    c[:, mi.mode_of(0, 0)] = 0.1
    c[:, mi.mode_of(0, 1)] = 0.9
    cost, fam, tie = best_constant_family_cost(c, 0, L, mi, broadcast_tie=False)
    assert fam == 0
    assert cost < 0.2
    assert not tie


def test_delta_m_and_delta_a_cf():
    rows = [
        CounterfactualRow(
            task_id="t1", proposal_id="p0", stratum="primary", seed=0, L=3, traj_length=1.0,
            grasp_id=0, n_rg_star=0, n_sw_star=1, family_intersection_size=0,
            switch_layers=[1], incoming_families=[0], post_action_families=[1],
            best_const_family_plus=0, best_const_family_no=0, const_broadcast_tie_no=True,
            c_valid_plus=1.0, c_valid_no=1.0, c_const_plus=0.8, c_const_no=1.2,
            m_plus=-0.2, m_no=0.2, delta_m=-0.4, j_shgdp=10.0, reconstruction_ok=True,
        ),
        CounterfactualRow(
            task_id="t1", proposal_id="p1", stratum="primary", seed=0, L=3, traj_length=1.0,
            grasp_id=0, n_rg_star=0, n_sw_star=1, family_intersection_size=0,
            switch_layers=[1], incoming_families=[0], post_action_families=[1],
            best_const_family_plus=0, best_const_family_no=0, const_broadcast_tie_no=True,
            c_valid_plus=1.0, c_valid_no=1.0, c_const_plus=0.5, c_const_no=1.0,
            m_plus=-0.5, m_no=-1.0, delta_m=0.5, j_shgdp=10.0, reconstruction_ok=True,
        ),
    ]
    agg = aggregate_counterfactual(rows)
    assert agg["P_delta_M_gt0"]["trajectory_frac"] == 0.5
    assert agg["delta_A_cf"]["n_tasks"] == 1
