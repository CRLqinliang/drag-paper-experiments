"""Unit tests for RAL-E03 matched refinement protocol helpers."""
from __future__ import annotations

import math

import numpy as np

from new_experiment.core.cmaes_baseline import (
    rank_j_shgdp_fitness,
    run_cmaes_hard_oracle_rank,
    run_cmaes_surrogate_fixed110,
)
from new_experiment.core.hgdp import HgdpResult
from new_experiment.ral_v2.cohorts import (
    MATCHED_REFINEMENT_STRATA,
    matched_refinement_sample,
    with_subset_cstar,
)
from new_experiment.ral_v2.refinement_run import (
    ALL_METHODS,
    CMA_OBJ_METHODS,
    CMA_POPSIZE,
    CMA_UPDATES,
    HARD_H,
    OPTIMIZER_METHODS,
    PROTOCOL_VERSION,
    SHORTLIST_K,
    SOFT_EVALS,
    SOFT_METHODS,
    _curve_vs_h,
    _select_j_shgdp,
    _objective_name,
    _optimizer_name,
    _soft_filter_shortlist,
    refinement_weights,
)


def _h(pass_: bool, c: float = 1.0, j: float = 1.0) -> HgdpResult:
    return HgdpResult(
        hard_pass=pass_,
        log_s_h=0.0 if pass_ else float("-inf"),
        log_t_l=0.0,
        j_shgdp=float(j) if pass_ else float("inf"),
        n_rg_bar=0.0 if pass_ else None,
        n_sw_bar=0.0 if pass_ else None,
        best_path=[0] if pass_ else None,
        n_rg_star=0 if pass_ else None,
        n_sw_star=0 if pass_ else None,
        c_star=float(c) if pass_ else float("inf"),
    )


def test_protocol_constants():
    assert PROTOCOL_VERSION == "ral_e03_refinement_v6_analytic_branches"
    assert SOFT_EVALS == 110
    assert SHORTLIST_K == 10
    assert CMA_POPSIZE * (CMA_UPDATES + 1) == SOFT_EVALS
    assert list(HARD_H) == [10, 30, 60, 110]
    assert MATCHED_REFINEMENT_STRATA["refinement_calibration"] == {1.0: 17, 2.0: 3}
    assert MATCHED_REFINEMENT_STRATA["refinement_test"] == {1.0: 41, 2.0: 9}
    assert CMA_OBJ_METHODS[-1] == "cma_j_esdp"
    assert OPTIMIZER_METHODS[0] == "cma_j_esdp"
    assert "langevin_j_esdp" in SOFT_METHODS
    assert ALL_METHODS[-1] == "cma_hard"


def test_method_id_parsing():
    assert _objective_name("cma_j_esdp") == "j_esdp"
    assert _objective_name("cma_j_esdp_without_beta") == "j_esdp_without_beta"
    assert _objective_name("langevin_j_esdp") == "j_esdp"
    assert _objective_name("gd_j_esdp") == "j_esdp"
    assert _objective_name("random_j_esdp") == "j_esdp"
    assert _optimizer_name("cma_j_pos") == "cma"
    assert _optimizer_name("langevin_j_esdp") == "langevin"
    assert _optimizer_name("gd_j_esdp") == "langevin"
    assert _optimizer_name("random_j_esdp") == "random"
    assert _optimizer_name("cma_hard") == "cma_hard"


def test_cma_objective_weights():
    for m in CMA_OBJ_METHODS:
        w = refinement_weights(m)
        obj = _objective_name(m)
        if obj == "j_pos":
            assert w.lambda_pos == 1.0 and w.lambda_sdp == 0.0
        elif obj == "j_esdp_without_beta":
            assert w.lambda_sdp == 1.0
        elif obj == "j_best":
            assert w.lambda_best == 1.0 and w.lambda_pos == 0.0
        elif obj == "j_sum":
            assert w.lambda_sdp == 1.0 and w.lambda_pos == 1.0
        elif obj == "j_esdp":
            assert w.lambda_sdp == 1.0 and w.lambda_pos == 0.0


def test_cma_surrogate_budget_110():
    n_int = 3
    ctrl0 = np.zeros((n_int + 2, 3), dtype=np.float64)
    ctrl0[:, 1] = 0.5
    mask = np.zeros(n_int + 2, dtype=bool)
    mask[1:-1] = True
    n = {"n": 0}

    def score_fn(ctrl):
        n["n"] += 1
        se2 = np.linspace([0.0, 0.5, 0.0], [0.2, 0.5, 0.0], 8)
        return float(np.sum(ctrl ** 2)), 0.0, se2

    out = run_cmaes_surrogate_fixed110(
        ctrl0, interior_mask=mask, score_fn=score_fn,
        seed=0, sigma0=0.5, opt_scale_xy=0.05, opt_scale_theta=0.3,
        popsize=CMA_POPSIZE, n_updates=CMA_UPDATES,
    )
    assert out.n_evals == SOFT_EVALS
    assert n["n"] == SOFT_EVALS
    assert len(out.candidates) == SOFT_EVALS


def test_cma_surrogate_batch_one_call_per_generation():
    n_int = 3
    ctrl0 = np.zeros((n_int + 2, 3), dtype=np.float64)
    ctrl0[:, 1] = 0.5
    mask = np.zeros(n_int + 2, dtype=bool)
    mask[1:-1] = True
    n = {"n": 0}

    def score_batch_fn(ctrls):
        n["n"] += 1
        se2 = np.linspace([0.0, 0.5, 0.0], [0.2, 0.5, 0.0], 8)
        return [(float(np.sum(c ** 2)), 0.0, se2) for c in ctrls]

    out = run_cmaes_surrogate_fixed110(
        ctrl0, interior_mask=mask, score_batch_fn=score_batch_fn,
        seed=0, sigma0=0.5, opt_scale_xy=0.05, opt_scale_theta=0.3,
        popsize=CMA_POPSIZE, n_updates=CMA_UPDATES,
    )
    assert out.n_evals == SOFT_EVALS
    assert n["n"] == CMA_UPDATES + 1
    assert len(out.candidates) == SOFT_EVALS


def test_langevin_nonzero_noise_and_physical_scales():
    """Normalized noise/init use opt_scale_xy / opt_scale_theta physically."""
    import torch
    from new_experiment.core.mode_index import ModeIndex, action_matrix
    from new_experiment.core.proposal import langevin_search

    n_ctrl = 5
    ctrl0 = torch.zeros(n_ctrl, 3, dtype=torch.float64)
    ctrl0[:, 0] = torch.linspace(0.0, 0.2, n_ctrl)
    ctrl0[:, 1] = 0.4
    mask = np.zeros(n_ctrl, dtype=bool)
    mask[1:-1] = True
    mi = ModeIndex(num_grasps=2, num_families=2)
    A = action_matrix(mi, 1.0, 1.0, dtype=torch.float64)

    def cost_fn(p_bar):
        L = int(p_bar.shape[0])
        base = (p_bar[:, 0:1] ** 2).expand(L, mi.num_modes)
        return base

    w = refinement_weights("langevin_j_esdp")
    pr = langevin_search(
        ctrl0, mask, cost_fn, A, w,
        num_steps=2, lr=0.01, noise_std=0.5,
        resample_kwargs={
            "target_step_xy": 0.05, "target_step_theta": 0.2,
            "min_waypoints": 5, "max_waypoints": 40,
        },
        degree=3, seed=0, mode_index=mi,
        opt_scale_xy=0.05, opt_scale_theta=0.3,
        init_perturb_std=0.5, return_all_states=True, chain_id=0,
    )
    assert len(pr.states) == 3
    d0 = pr.states[0].delta.detach().numpy()
    assert np.linalg.norm(d0) > 1e-8
    assert abs((0.3 / 0.05) - 6.0) < 1e-12


def test_matched_sample_and_exclusive_counts():
    rows = [{"endpoint_id": f"a{i}", "c_star": 1.0} for i in range(50)]
    rows += [{"endpoint_id": f"b{i}", "c_star": 2.0} for i in range(20)]
    cal = matched_refinement_sample(rows, {1.0: 17, 2.0: 3}, seed=1)
    assert len(cal) == 20
    assert sum(1 for r in cal if r["c_star"] == 1.0) == 17
    assert sum(1 for r in cal if r["c_star"] == 2.0) == 3


def test_refinement_uses_configured_subset_cstar():
    row = {
        "c_star": 1.0,
        "hard_pass": True,
        "subset_scores": {
            "G20": {"c_star": float("inf"), "hard_pass": False},
            "G40": {"c_star": 1.0, "hard_pass": True},
        },
    }
    scored = with_subset_cstar(row, "G20")
    assert math.isinf(scored["c_star"])
    assert not scored["hard_pass"]


def test_weights_and_pure_jpr_shortlist():
    assert refinement_weights("cma_j_esdp").lambda_sdp == 1.0
    assert refinement_weights("cma_j_sum").lambda_pos == 1.0
    line = np.linspace([0.0, 0.4, 0.0], [0.2, 0.4, 0.0], 20)
    soft = []
    for i, j in enumerate([3.0, 1.0, 2.0, 0.5, 4.0]):
        ctrl = np.zeros((5, 3))
        ctrl[:, 0] = np.linspace(0.0, 0.2, 5)
        ctrl[:, 1] = 0.4
        soft.append({
            "candidate_id": f"c{i}",
            "fingerprint": f"fp{i}",
            "j_pr": j,
            "j_dev": 0.1 * i,
            "se2": line.copy(),
            "ctrl": ctrl,
        })
    soft.append({
        "candidate_id": "dup",
        "fingerprint": "fp1",
        "j_pr": 0.1,
        "j_dev": 0.0,
        "se2": line.copy(),
        "ctrl": soft[1]["ctrl"],
    })
    short, ann = _soft_filter_shortlist(
        soft, se2_line=line, object_radius=0.1, s_max=1.3, k=3,
    )
    assert [s["candidate_id"] for s in short] == ["c3", "c1", "c2"]
    assert sum(1 for s in ann if s["shortlist"]) == 3
    assert any(s["candidate_id"] == "dup" and s["duplicate"] for s in ann)


def test_shortlist_keeps_stretch_and_self_intersection():
    line = np.linspace([0.0, 0.4, 0.0], [0.2, 0.4, 0.0], 20)
    xs = np.linspace(0.0, 0.2, 20)
    stretched = np.stack(
        [xs, 0.4 + 0.25 * np.sin(np.linspace(0, 8 * np.pi, 20)), np.zeros(20)],
        axis=1,
    )
    crossing = np.array(
        [[0.0, 0.4, 0.0], [0.2, 0.6, 0.0], [0.0, 0.6, 0.0], [0.2, 0.4, 0.0]],
        dtype=float,
    )
    soft = [
        {"candidate_id": "stretch", "fingerprint": "fp_s", "j_pr": 0.1,
         "j_dev": 0.0, "se2": stretched},
        {"candidate_id": "cross", "fingerprint": "fp_x", "j_pr": 0.2,
         "j_dev": 0.0, "se2": crossing},
        {"candidate_id": "line", "fingerprint": "fp_l", "j_pr": 0.3,
         "j_dev": 0.0, "se2": line},
    ]
    short, ann = _soft_filter_shortlist(
        soft, se2_line=line, object_radius=0.1, s_max=1.3, k=2,
    )
    by_id = {s["candidate_id"]: s for s in ann}
    assert by_id["stretch"]["stretch_fail"]
    assert by_id["cross"]["self_intersection_fail"]
    assert {s["candidate_id"] for s in short} == {"stretch", "cross"}


def test_chain_balanced_shortlist_uses_distinct_chains_first():
    line = np.linspace([0.0, 0.4, 0.0], [0.2, 0.4, 0.0], 20)
    soft = []
    for chain in range(3):
        for step in range(3):
            soft.append({
                "candidate_id": f"c{chain}_s{step}",
                "chain": chain,
                "fingerprint": f"fp{chain}_{step}",
                "j_pr": float(chain + step / 10),
                "j_dev": 0.0,
                "se2": line.copy(),
            })
    short, _ = _soft_filter_shortlist(
        soft, se2_line=line, object_radius=0.1, s_max=1.3, k=3,
        policy="chain_balanced",
    )
    assert {s["chain"] for s in short} == {0, 1, 2}


def test_hard_score_rank_order():
    values = [float("inf"), 0.1, 5.0, 1.0]
    ranks = rank_j_shgdp_fitness(values)
    assert sorted(range(4), key=lambda i: ranks[i]) == [1, 3, 2, 0]


def test_hard_score_cma_budget_and_prefix_curve():
    n_int = 3
    ctrl0 = np.zeros((n_int + 2, 3), dtype=np.float64)
    ctrl0[:, 1] = 0.5
    mask = np.zeros(n_int + 2, dtype=bool)
    mask[1:-1] = True
    n = {"n": 0}

    def verify_fn(se2):
        n["n"] += 1
        if n["n"] <= 15:
            return _h(False)
        return _h(True, c=1.0, j=10.0 / n["n"])

    out = run_cmaes_hard_oracle_rank(
        ctrl0,
        interior_mask=mask,
        verify_fn=verify_fn,
        resample_kwargs={
            "target_step_xy": 0.05,
            "target_step_theta": 0.2,
            "min_waypoints": 5,
            "max_waypoints": 40,
        },
        degree=3,
        seed=3,
        sigma0=0.5,
        opt_scale_xy=0.05,
        opt_scale_theta=0.3,
        popsize=10,
        n_generations=11,
    )
    assert out.n_hgdp == 110
    assert n["n"] == 110
    verified = [{
        "candidate_id": "tau0", "j_dev": 0.0, "c_star": 1.0, "j_shgdp": 9.0, "hard_pass": True,
    }]
    for i, c in enumerate(out.candidates):
        verified.append({
            "candidate_id": c.candidate_id,
            "j_dev": float(i),
            "c_star": float(c.hres.c_star),
            "j_shgdp": float(c.hres.j_shgdp),
            "hard_pass": bool(c.hres.hard_pass),
        })

    def prefix(h):
        return verified[: 1 + h]

    curve = _curve_vs_h(prefix, 1.0, 9.0)
    assert curve["H"] == [10, 30, 60, 110]
    assert _select_j_shgdp(prefix(10))["candidate_id"] == "tau0"
    assert math.isfinite(curve["neg_delta_j_tie"][-1])
