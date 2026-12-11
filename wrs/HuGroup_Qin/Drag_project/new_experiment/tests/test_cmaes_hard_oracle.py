"""Unit tests for J_shgdp-only hard-oracle CMA (no WRS)."""
from __future__ import annotations

import math

import numpy as np

from new_experiment.core.cmaes_baseline import (
    j_shgdp_fitness,
    lex_hard_key,
    rank_j_shgdp_fitness,
    rank_lex_fitness,
    run_cmaes_hard_oracle_rank,
    sigma0_e05_from_scales_plan,
)
from new_experiment.core.hgdp import HgdpResult


def _h(pass_: bool, j: float = 1.0, c: float = 0.0) -> HgdpResult:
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


def test_j_shgdp_fitness_and_ranks():
    assert j_shgdp_fitness(_h(False)) == float("inf")
    assert j_shgdp_fitness(_h(True, j=3.5, c=99.0)) == 3.5
    assert lex_hard_key(_h(True, j=10.0, c=0.0)) == (0.0, 10.0)
    ranks = rank_j_shgdp_fitness([5.0, float("inf"), 1.0, float("inf"), 2.0])
    assert ranks == [2.0, 3.0, 0.0, 3.0, 1.0]
    assert rank_j_shgdp_fitness([float("inf"), float("inf")]) == [0.0, 0.0]
    lex = rank_lex_fitness([(2.0, 0.1), (float("inf"), float("inf")), (0.0, 10.0)])
    assert lex == [1.0, 2.0, 0.0]


def test_sigma0_e05_formula():
    plan = ((1.0, 3), (2.0, 3), (3.0, 4))
    # sqrt((3*1 + 3*4 + 4*9)/10) = sqrt(5.1)
    got = sigma0_e05_from_scales_plan(plan, rms_scale=1.5, base_sigma=0.3)
    assert abs(got - 0.3 * 1.5 * math.sqrt(5.1)) < 1e-12


def test_hard_oracle_budget_and_all_inf_no_update():
    n_int = 3
    ctrl0 = np.zeros((n_int + 2, 3), dtype=np.float64)
    ctrl0[:, 1] = 0.5
    mask = np.zeros(n_int + 2, dtype=bool)
    mask[1:-1] = True
    n_calls = {"n": 0}

    def verify_fn(se2):
        n_calls["n"] += 1
        return _h(False), {"broken_segments": ()}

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
        seed=1,
        sigma0=0.3,
        opt_scale_xy=0.05,
        opt_scale_theta=0.3,
        j_dev_fn=lambda ctrl: float(np.sum((ctrl[mask] - ctrl0[mask]) ** 2)),
        popsize=10,
        n_generations=11,
    )
    assert out.n_hgdp == 110
    assert n_calls["n"] == 110
    assert len(out.candidates) == 110
    assert out.n_all_inf_generations == 11
    assert out.n_updates == 0
    assert all(not c.finite and c.j_shgdp_fitness == float("inf") for c in out.candidates)
    assert all(c.anatomy == {"broken_segments": ()} for c in out.candidates)
    assert [c.candidate_id for c in out.candidates[:2]] == ["cma_hard_g0_0", "cma_hard_g0_1"]


def test_hard_oracle_ranks_prefer_lower_c_star():
    n_int = 3
    ctrl0 = np.zeros((n_int + 2, 3), dtype=np.float64)
    ctrl0[:, 1] = 0.5
    mask = np.zeros(n_int + 2, dtype=bool)
    mask[1:-1] = True
    seen = []

    def verify_fn(se2):
        # Alternate: low J_shgdp with huge C* vs high J_shgdp with tiny C*.
        i = len(seen)
        if i % 2 == 0:
            h = _h(True, j=0.1, c=100.0)
        else:
            h = _h(True, j=10.0, c=0.0)
        seen.append(h)
        return h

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
        seed=2,
        sigma0=0.2,
        opt_scale_xy=0.05,
        opt_scale_theta=0.3,
        popsize=4,
        n_generations=3,
    )
    assert out.n_hgdp == 12
    assert out.n_updates == 3
    assert out.n_all_inf_generations == 0
    assert all(c.j_shgdp_fitness == c.hres.j_shgdp for c in out.candidates)
    assert all(c.hres.c_star in (0.0, 100.0) for c in out.candidates)
    assert all(lex_hard_key(c.hres)[0] == c.hres.c_star for c in out.candidates)


def test_hard_oracle_verify_many_one_call_per_generation():
    n_int = 3
    ctrl0 = np.zeros((n_int + 2, 3), dtype=np.float64)
    ctrl0[:, 1] = 0.5
    mask = np.zeros(n_int + 2, dtype=bool)
    mask[1:-1] = True
    sizes = []

    def verify_fn(se2):
        raise RuntimeError("verify_fn should not run when verify_many_fn is set")

    def verify_many(se2s):
        sizes.append(len(se2s))
        return [_h(True, j=1.0, c=0.0) for _ in se2s]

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
        sigma0=0.2,
        opt_scale_xy=0.05,
        opt_scale_theta=0.3,
        verify_many_fn=verify_many,
        popsize=4,
        n_generations=3,
    )
    assert sizes == [4, 4, 4]
    assert out.n_hgdp == 12
    assert out.n_updates == 3
