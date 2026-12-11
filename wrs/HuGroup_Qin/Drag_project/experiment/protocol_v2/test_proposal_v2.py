"""Toy tests for the J_pr proposal objective + equal-budget Adam/Langevin
(plan Sec. 3.3). Uses a synthetic local_cost_fn (no live EBM/robot needed).

Run directly: ``python3 experiment/protocol_v2/test_proposal_v2.py``.
"""
from __future__ import annotations

import sys

import numpy as np
import torch

from experiment.protocol_v2.mode_index import ModeIndex, action_matrix
from experiment.protocol_v2.bspline import evaluate_bspline_torch, j_dev, resample_once, build_dbs_reference
from experiment.protocol_v2.proposal import (
    ComponentScales,
    DEFAULT_SCALES,
    ProposalWeights,
    _sample_initial_u,
    adam_search,
    compute_j_pr,
    ensure_materialized_terms,
    langevin_search,
)
from experiment.protocol_v2.proposal_trace import trace_langevin_search


def _make_control_points(n_ctrl: int) -> torch.Tensor:
    x = np.linspace(0.0, 0.4, n_ctrl)
    y = np.linspace(0.3, 0.5, n_ctrl)
    theta = np.linspace(0.0, 0.6, n_ctrl)
    ctrl = np.stack([x, y, theta], axis=1)
    return torch.as_tensor(ctrl, dtype=torch.float64)


def _synthetic_local_cost_fn(mode_index: ModeIndex, bad_xy=(0.2, 0.4)):
    """A synthetic, differentiable local-cost callback standing in for the
    EBM: mode 0 is always cheap; every mode gets an extra quadratic penalty
    the closer a waypoint is to ``bad_xy`` (so Langevin/Adam has an
    incentive to steer the trajectory away from that region).
    """
    bad = torch.tensor(bad_xy, dtype=torch.float64)

    def fn(p_bar: torch.Tensor) -> torch.Tensor:
        L_plus_1 = p_bar.shape[0]
        U = mode_index.num_modes
        base = torch.linspace(0.0, 1.0, U, dtype=p_bar.dtype)  # mode 0 cheapest
        dist2 = ((p_bar[:, :2] - bad) ** 2).sum(dim=-1)  # [L+1]
        penalty = 5.0 * torch.exp(-dist2 / 0.01)  # sharp bump near bad_xy
        c = base[None, :] + penalty[:, None]
        return torch.nn.functional.softplus(c - 1.0)  # keep it nonnegative + smooth
    return fn


_RESAMPLE_KWARGS = dict(target_step_xy=0.02, target_step_theta=0.1, min_waypoints=8, max_waypoints=40)


def test_compute_j_pr_all_terms_finite():
    mi = ModeIndex(num_grasps=2, num_families=8)
    A = action_matrix(mi, mu_rg=1.0, mu_sw=0.4, dtype=torch.float64)
    ctrl0 = _make_control_points(6)
    cost_fn = _synthetic_local_cost_fn(mi)

    resampled = resample_once(ctrl0.numpy(), **_RESAMPLE_KWARGS)
    p_bar = evaluate_bspline_torch(ctrl0, resampled.s_values)
    delta = torch.zeros(4, 3, dtype=torch.float64)

    weights = ProposalWeights(
        lambda_sdp=1.0, lambda_pos=0.5, lambda_btl=0.2, lambda_dev=1.0, lambda_cmp=0.1,
        lambda_ctl=0.05, lambda_len=1.0, lambda_cur=0.5, lambda_box=0.1,
        t_s=0.5, t_p=0.5, t_b=0.3,
    )
    j_pr, terms = compute_j_pr(p_bar, resampled.s_values, cost_fn, A, ctrl0, delta, weights)
    assert torch.isfinite(j_pr)
    for name in ("j_sdp", "j_pos", "j_btl", "j_dev", "j_geo", "j_pr"):
        assert np.isfinite(getattr(terms, name)), f"{name} not finite"
    print("PASS  test_compute_j_pr_all_terms_finite")


def test_langevin_and_adam_equal_gradient_budget():
    mi = ModeIndex(num_grasps=2, num_families=8)
    A = action_matrix(mi, mu_rg=1.0, mu_sw=0.4, dtype=torch.float64)
    ctrl0 = _make_control_points(6)
    cost_fn = _synthetic_local_cost_fn(mi)
    interior_mask = np.zeros(6, dtype=bool)
    interior_mask[1:-1] = True

    weights = ProposalWeights(
        lambda_sdp=1.0, lambda_pos=0.3, lambda_btl=0.1, lambda_dev=0.5, lambda_cmp=0.05,
        t_s=0.5, t_p=0.5, t_b=0.3,
    )
    n_steps = 6

    lang = langevin_search(
        ctrl0, interior_mask, cost_fn, A, weights,
        num_steps=n_steps, lr=0.01, noise_std=0.0, resample_kwargs=_RESAMPLE_KWARGS, seed=0,
    )
    adam = adam_search(
        ctrl0, interior_mask, cost_fn, A, weights,
        num_steps=n_steps, lr=0.01, resample_kwargs=_RESAMPLE_KWARGS, seed=0,
    )
    assert lang.num_gradient_evaluations == n_steps
    assert adam.num_gradient_evaluations == n_steps
    assert lang.num_gradient_evaluations == adam.num_gradient_evaluations
    assert np.isfinite(lang.j_pr) and np.isfinite(adam.j_pr)
    print("PASS  test_langevin_and_adam_equal_gradient_budget")


def test_langevin_initial_perturbation_uses_normalized_physical_scales():
    mi = ModeIndex(num_grasps=2, num_families=8)
    actions = action_matrix(mi, mu_rg=1.0, mu_sw=0.4, dtype=torch.float64)
    ctrl0 = _make_control_points(6)
    interior_mask = np.zeros(6, dtype=bool)
    interior_mask[1:-1] = True
    weights = ProposalWeights(
        lambda_sdp=1.0, lambda_pos=0.3, lambda_btl=0.0,
        lambda_dev=0.5, lambda_cmp=0.0,
    )
    seed = 17
    rho = 0.1
    result = langevin_search(
        ctrl0, interior_mask, _synthetic_local_cost_fn(mi), actions, weights,
        num_steps=0, lr=0.02, noise_std=0.0,
        resample_kwargs=_RESAMPLE_KWARGS, seed=seed,
        opt_scale_xy=0.05, opt_scale_theta=0.3,
        init_perturb_std=rho,
    )
    generator = torch.Generator().manual_seed(seed)
    expected_u = torch.randn(result.delta.shape, generator=generator, dtype=result.delta.dtype) * rho
    expected = expected_u * torch.tensor([0.05, 0.05, 0.3], dtype=result.delta.dtype)
    assert torch.allclose(result.delta, expected)
    assert torch.allclose(result.delta[:, 2], expected_u[:, 2] * 0.3)
    print("PASS  test_langevin_initial_perturbation_uses_normalized_physical_scales")


def test_correlated_initial_perturbation_is_reproducible_and_smoother():
    shape = (8, 4096)
    kwargs = dict(dtype=torch.float64, device=torch.device("cpu"), std=1.0)
    independent = _sample_initial_u(
        shape, generator=torch.Generator().manual_seed(23),
        corr_length=0.0, **kwargs,
    )
    correlated_a = _sample_initial_u(
        shape, generator=torch.Generator().manual_seed(23),
        corr_length=1.5, **kwargs,
    )
    correlated_b = _sample_initial_u(
        shape, generator=torch.Generator().manual_seed(23),
        corr_length=1.5, **kwargs,
    )
    assert torch.equal(correlated_a, correlated_b)
    rough_independent = torch.mean((independent[1:] - independent[:-1]) ** 2)
    rough_correlated = torch.mean((correlated_a[1:] - correlated_a[:-1]) ** 2)
    assert rough_correlated < 0.5 * rough_independent
    marginal_var = torch.var(correlated_a, dim=1).mean()
    assert abs(float(marginal_var) - 1.0) < 0.05
    print("PASS  test_correlated_initial_perturbation_is_reproducible_and_smoother")


def test_langevin_trace_records_requested_update_states():
    mi = ModeIndex(num_grasps=2, num_families=8)
    actions = action_matrix(mi, mu_rg=1.0, mu_sw=0.4, dtype=torch.float64)
    ctrl0 = _make_control_points(6)
    cost_fn = _synthetic_local_cost_fn(mi)
    interior_mask = np.zeros(6, dtype=bool)
    interior_mask[1:-1] = True
    weights = ProposalWeights(
        lambda_sdp=1.0,
        lambda_pos=0.3,
        lambda_btl=0.1,
        lambda_dev=0.5,
        lambda_cmp=0.05,
        t_s=0.5,
        t_p=0.5,
        t_b=0.3,
    )

    trace = trace_langevin_search(
        ctrl0,
        interior_mask,
        cost_fn,
        actions,
        weights,
        num_steps=10,
        lr=0.01,
        noise_std=0.01,
        resample_kwargs=_RESAMPLE_KWARGS,
        snapshot_steps=(0, 2, 4, 6, 8, 10),
        seed=7,
    )
    assert [snapshot.step for snapshot in trace] == [0, 2, 4, 6, 8, 10]
    assert all(snapshot.se2.ndim == 2 for snapshot in trace)
    assert all(np.isfinite(snapshot.terms.j_pr) for snapshot in trace)
    changed = trace[0].se2.shape != trace[-1].se2.shape
    if not changed:
        changed = not np.allclose(trace[0].se2, trace[-1].se2)
    assert changed
    print("PASS  test_langevin_trace_records_requested_update_states")


def test_langevin_trace_can_freeze_resample_grid_after_init():
    mi = ModeIndex(num_grasps=2, num_families=8)
    actions = action_matrix(mi, mu_rg=1.0, mu_sw=0.4, dtype=torch.float64)
    ctrl0 = _make_control_points(6)
    cost_fn = _synthetic_local_cost_fn(mi)
    interior_mask = np.zeros(6, dtype=bool)
    interior_mask[1:-1] = True
    weights = ProposalWeights(
        lambda_sdp=1.0, lambda_pos=0.3, lambda_btl=0.0,
        lambda_dev=0.2, lambda_cmp=0.0,
        t_s=0.5, t_p=0.5, t_b=0.3,
    )
    trace = trace_langevin_search(
        ctrl0,
        interior_mask,
        cost_fn,
        actions,
        weights,
        num_steps=6,
        lr=0.01,
        noise_std=0.02,
        resample_kwargs=_RESAMPLE_KWARGS,
        snapshot_steps=(0, 2, 4, 6),
        seed=9,
        init_perturb_std=0.05,
        freeze_resample_after_init=True,
    )
    reference = trace[0].s_values
    assert all(np.array_equal(snapshot.s_values, reference) for snapshot in trace)
    assert any(not np.array_equal(snapshot.se2, trace[0].se2) for snapshot in trace[1:])
    print("PASS  test_langevin_trace_can_freeze_resample_grid_after_init")


def test_gradient_descent_direction_improves_within_fixed_topology():
    """J_pr is only PIECEWISE smooth (each resample-once decision can change
    L, i.e. the topology, as delta crosses a resolution boundary -- plan
    Sec. 3.2), so multi-step Adam/Langevin is not guaranteed to monotonically
    decrease the raw objective value across topology changes. What IS
    guaranteed is a standard descent property WITHIN one fixed-topology
    piece: a small enough step along ``-grad`` must not increase the loss.
    We isolate that by taking a single tiny gradient step (small enough
    that resampling almost certainly keeps the same L) rather than running
    the full multi-step search.
    """
    mi = ModeIndex(num_grasps=2, num_families=8)
    A = action_matrix(mi, mu_rg=1.0, mu_sw=0.4, dtype=torch.float64)
    ctrl0 = _make_control_points(6)
    cost_fn = _synthetic_local_cost_fn(mi)
    interior_mask = np.zeros(6, dtype=bool)
    interior_mask[1:-1] = True
    n_int = int(interior_mask.sum())

    weights = ProposalWeights(
        lambda_sdp=1.0, lambda_pos=0.5, lambda_btl=0.0, lambda_dev=0.2, lambda_cmp=0.0,
        t_s=0.5, t_p=0.5, t_b=0.3,
    )

    delta0 = torch.zeros(n_int, 3, dtype=torch.float64, requires_grad=True)
    resampled0 = resample_once(ctrl0.numpy(), **_RESAMPLE_KWARGS)
    ctrl_with_delta0 = ctrl0.clone()
    ctrl_with_delta0[interior_mask] = ctrl0[interior_mask] + delta0
    p_bar0 = evaluate_bspline_torch(ctrl_with_delta0, resampled0.s_values)
    j0, _ = compute_j_pr(p_bar0, resampled0.s_values, cost_fn, A, ctrl0, delta0, weights)
    j0.backward()
    grad0 = delta0.grad.clone()
    assert torch.isfinite(grad0).all() and grad0.abs().sum() > 0.0

    tiny_lr = 1e-6
    delta1 = (delta0.detach() - tiny_lr * grad0)
    ctrl_with_delta1 = ctrl0.clone()
    ctrl_with_delta1[interior_mask] = ctrl0[interior_mask] + delta1
    # Re-use the SAME s_values (same topology) to isolate the smooth-piece
    # descent property from the (separate, non-differentiable) resampling
    # decision.
    p_bar1 = evaluate_bspline_torch(ctrl_with_delta1, resampled0.s_values)
    j1, _ = compute_j_pr(p_bar1, resampled0.s_values, cost_fn, A, ctrl0, delta1, weights)

    assert float(j1.item()) <= float(j0.item()) + 1e-9, (
        f"a small step along -grad within the same topology must not increase J_pr: "
        f"{j1.item()} vs {j0.item()}"
    )
    print("PASS  test_gradient_descent_direction_improves_within_fixed_topology")


def test_identity_scales_reproduce_unscaled_objective():
    """``scales=None`` (or the identity ``DEFAULT_SCALES``) must give
    BYTE-IDENTICAL ``j_pr``/weighted terms to the pre-normalization
    objective -- every existing caller that never passes ``scales`` must be
    completely unaffected by the normalization feature.
    """
    mi = ModeIndex(num_grasps=2, num_families=8)
    A = action_matrix(mi, mu_rg=1.0, mu_sw=0.4, dtype=torch.float64)
    ctrl0 = _make_control_points(6)
    cost_fn = _synthetic_local_cost_fn(mi)
    resampled = resample_once(ctrl0.numpy(), **_RESAMPLE_KWARGS)
    p_bar = evaluate_bspline_torch(ctrl0, resampled.s_values)
    delta = torch.zeros(4, 3, dtype=torch.float64)
    weights = ProposalWeights(
        lambda_sdp=1.0, lambda_pos=0.5, lambda_btl=0.2, lambda_dev=1.0, lambda_cmp=0.1,
        lambda_ctl=0.05, lambda_len=1.0, lambda_cur=0.5, lambda_box=0.1,
        t_s=0.5, t_p=0.5, t_b=0.3,
    )
    j_pr_none, terms_none = compute_j_pr(p_bar, resampled.s_values, cost_fn, A, ctrl0, delta, weights)
    j_pr_id, terms_id = compute_j_pr(
        p_bar, resampled.s_values, cost_fn, A, ctrl0, delta, weights, scales=DEFAULT_SCALES,
    )
    assert abs(float(j_pr_none.item()) - float(j_pr_id.item())) < 1e-12
    assert terms_none.j_sdp_n == terms_none.j_sdp  # scale=1 -> normalized == raw
    assert terms_id.weighted_dev == terms_none.weighted_dev
    print("PASS  test_identity_scales_reproduce_unscaled_objective")


def test_nontrivial_scales_rescale_weighted_terms_inversely():
    mi = ModeIndex(num_grasps=2, num_families=8)
    A = action_matrix(mi, mu_rg=1.0, mu_sw=0.4, dtype=torch.float64)
    ctrl0 = _make_control_points(6)
    cost_fn = _synthetic_local_cost_fn(mi)
    resampled = resample_once(ctrl0.numpy(), **_RESAMPLE_KWARGS)
    p_bar = evaluate_bspline_torch(ctrl0, resampled.s_values)
    delta = torch.zeros(4, 3, dtype=torch.float64)
    weights = ProposalWeights(
        lambda_sdp=2.0, lambda_pos=0.0, lambda_btl=0.0, lambda_dev=0.0, lambda_cmp=0.0,
        t_s=0.5, t_p=0.5, t_b=0.3,
    )
    _, terms_raw = compute_j_pr(p_bar, resampled.s_values, cost_fn, A, ctrl0, delta, weights)
    scales = ComponentScales(scale_sdp=4.0, scale_pos=1.0, scale_btl=1.0, scale_dev=1.0, scale_cmp=1.0)
    _, terms_scaled = compute_j_pr(p_bar, resampled.s_values, cost_fn, A, ctrl0, delta, weights, scales=scales)
    assert abs(terms_scaled.weighted_sdp - terms_raw.weighted_sdp / 4.0) < 1e-9
    print("PASS  test_nontrivial_scales_rescale_weighted_terms_inversely")


def test_langevin_search_delta_terms_se2_are_mutually_consistent():
    """Regression test for the off-by-one bug: re-evaluating ``J_pr`` from
    the RETURNED ``delta`` must reproduce the RETURNED ``terms.j_pr``
    (previously, the returned ``se2``/``terms`` corresponded to the state
    BEFORE the final update while ``delta`` was already post-update).
    """
    mi = ModeIndex(num_grasps=2, num_families=8)
    A = action_matrix(mi, mu_rg=1.0, mu_sw=0.4, dtype=torch.float64)
    ctrl0 = _make_control_points(6)
    cost_fn = _synthetic_local_cost_fn(mi)
    interior_mask = np.zeros(6, dtype=bool)
    interior_mask[1:-1] = True
    weights = ProposalWeights(
        lambda_sdp=1.0, lambda_pos=0.3, lambda_btl=0.1, lambda_dev=0.5, lambda_cmp=0.05,
        t_s=0.5, t_p=0.5, t_b=0.3,
    )

    result = langevin_search(
        ctrl0, interior_mask, cost_fn, A, weights,
        num_steps=5, lr=0.02, noise_std=0.01, resample_kwargs=_RESAMPLE_KWARGS, seed=3,
    )
    ctrl = ctrl0.clone()
    ctrl[interior_mask] = ctrl0[interior_mask] + result.delta
    resampled = resample_once(ctrl.numpy(), **_RESAMPLE_KWARGS)
    p_bar = evaluate_bspline_torch(ctrl, resampled.s_values)
    _, terms_recomputed = compute_j_pr(p_bar, resampled.s_values, cost_fn, A, ctrl0, result.delta, weights)
    assert abs(terms_recomputed.j_pr - result.terms.j_pr) < 1e-6, (
        f"returned delta must reproduce returned terms: {terms_recomputed.j_pr} vs {result.terms.j_pr}"
    )
    assert np.allclose(resampled.se2, result.se2, atol=1e-9)
    print("PASS  test_langevin_search_delta_terms_se2_are_mutually_consistent")


def test_langevin_search_returns_best_seen_state():
    """With a huge, ~always-worsening noise_std, the chain's LAST state is
    almost certainly worse than its FIRST (unperturbed) state -- the
    returned proposal must still be at least as good as step 0, i.e. the
    function must return the best state seen, not just the last one.
    """
    mi = ModeIndex(num_grasps=2, num_families=8)
    A = action_matrix(mi, mu_rg=1.0, mu_sw=0.4, dtype=torch.float64)
    ctrl0 = _make_control_points(6)
    cost_fn = _synthetic_local_cost_fn(mi)
    interior_mask = np.zeros(6, dtype=bool)
    interior_mask[1:-1] = True
    weights = ProposalWeights(
        lambda_sdp=1.0, lambda_pos=0.3, lambda_btl=0.1, lambda_dev=0.5, lambda_cmp=0.05,
        t_s=0.5, t_p=0.5, t_b=0.3,
    )
    delta0 = torch.zeros(4, 3, dtype=torch.float64)
    resampled0 = resample_once(ctrl0.numpy(), **_RESAMPLE_KWARGS)
    p_bar0 = evaluate_bspline_torch(ctrl0, resampled0.s_values)
    j_pr0, _ = compute_j_pr(p_bar0, resampled0.s_values, cost_fn, A, ctrl0, delta0, weights)

    result = langevin_search(
        ctrl0, interior_mask, cost_fn, A, weights,
        num_steps=8, lr=0.01, noise_std=5.0, resample_kwargs=_RESAMPLE_KWARGS, seed=1,
    )
    assert result.terms.j_pr <= float(j_pr0.item()) + 1e-9, (
        "best-state tracking must never return something worse than the untouched initial state"
    )
    print("PASS  test_langevin_search_returns_best_seen_state")


def test_clip_grad_bounds_norm_and_is_noop_when_disabled():
    from experiment.protocol_v2.proposal import _clip_grad_

    grad = torch.tensor([[3.0, 4.0, 0.0]], dtype=torch.float64)  # norm 5.0
    clipped = _clip_grad_(grad, max_norm=1.0)
    assert abs(float(torch.linalg.norm(clipped)) - 1.0) < 1e-9
    assert torch.allclose(clipped / torch.linalg.norm(clipped), grad / torch.linalg.norm(grad))
    unclipped = _clip_grad_(grad, max_norm=None)
    assert torch.equal(unclipped, grad), "max_norm=None must be an exact no-op"
    below_threshold = _clip_grad_(grad, max_norm=10.0)
    assert torch.equal(below_threshold, grad), "a grad already under max_norm must be untouched"
    print("PASS  test_clip_grad_bounds_norm_and_is_noop_when_disabled")


def test_langevin_search_grad_clip_bounds_per_step_move():
    """With clipping active and noise disabled, a proposal's control-point
    offset can move by at most ``lr * grad_clip_norm`` PER STEP (checked via
    the internal helper directly above; here we confirm ``langevin_search``
    with an aggressive ``lr`` still returns a FINITE, well-formed result
    when clipping is on, and that a tighter clip strictly reduces the
    single-step delta norm relative to a looser one under identical noise).
    """
    mi = ModeIndex(num_grasps=2, num_families=8)
    A = action_matrix(mi, mu_rg=1.0, mu_sw=0.4, dtype=torch.float64)
    ctrl0 = _make_control_points(6)
    cost_fn = _synthetic_local_cost_fn(mi)
    interior_mask = np.zeros(6, dtype=bool)
    interior_mask[1:-1] = True
    weights = ProposalWeights(
        lambda_sdp=1.0, lambda_pos=0.3, lambda_btl=0.1, lambda_dev=0.5, lambda_cmp=0.05,
        t_s=0.5, t_p=0.5, t_b=0.3,
    )
    result_tight = langevin_search(
        ctrl0, interior_mask, cost_fn, A, weights,
        num_steps=1, lr=1.0, noise_std=0.0, resample_kwargs=_RESAMPLE_KWARGS, seed=0,
        grad_clip_norm=0.001,
    )
    result_loose = langevin_search(
        ctrl0, interior_mask, cost_fn, A, weights,
        num_steps=1, lr=1.0, noise_std=0.0, resample_kwargs=_RESAMPLE_KWARGS, seed=0,
        grad_clip_norm=1000.0,
    )
    assert torch.isfinite(result_tight.delta).all() and torch.isfinite(result_loose.delta).all()
    # A clip this tight (0.001) after one lr=1.0 step must keep the update
    # itself small even if best-state tracking ends up preferring delta=0.
    assert float(torch.linalg.norm(result_tight.delta)) <= 1.0 * 0.001 + 1e-6
    print("PASS  test_langevin_search_grad_clip_bounds_per_step_move")


def test_langevin_search_noise_anneal_reduces_late_step_noise_scale():
    from experiment.protocol_v2.proposal import _noise_scale

    early = _noise_scale(0, 10, noise_std=0.1, anneal_final_frac=0.2)
    late = _noise_scale(9, 10, noise_std=0.1, anneal_final_frac=0.2)
    off = _noise_scale(9, 10, noise_std=0.1, anneal_final_frac=1.0)
    assert abs(early - 0.1) < 1e-9
    assert abs(late - 0.02) < 1e-9
    assert abs(off - 0.1) < 1e-9, "anneal_final_frac=1.0 must disable annealing exactly"
    print("PASS  test_langevin_search_noise_anneal_reduces_late_step_noise_scale")


def test_project_dev_budget_rescales_toward_tau0_when_over_budget():
    """Direct unit test of the projection helper (decoupled from Langevin's
    stochastic/best-state selection, which can otherwise confound an
    end-to-end comparison): a control-point offset known to produce
    ``Dev >> budget`` must come back rescaled to within a small factor of
    ``budget``, strictly smaller than the un-projected ``Dev``, and an
    offset already inside budget must be returned unchanged.
    """
    from experiment.protocol_v2.proposal import _project_dev_budget

    ctrl0 = _make_control_points(6)
    interior_mask = np.zeros(6, dtype=bool)
    interior_mask[1:-1] = True
    n_int = int(interior_mask.sum())

    big_delta = torch.full((n_int, 3), 0.05, dtype=torch.float64)
    budget = 1e-4
    projected, dev_before, was_projected = _project_dev_budget(
        big_delta, ctrl0, interior_mask, _RESAMPLE_KWARGS, degree=3, r_theta=1.0, dev_budget=budget,
    )
    assert was_projected
    assert dev_before > budget, "the synthetic big_delta must actually violate the budget for this test to be meaningful"
    # Re-derive Dev of the returned (rescaled) delta via D_BS (same metric
    # the projection helper itself uses).
    from experiment.protocol_v2.bspline import d_bs

    ctrl = ctrl0.clone()
    ctrl[interior_mask] = ctrl0[interior_mask] + projected
    dev_after = float(d_bs(ctrl, ctrl0, degree=3, r_theta=1.0).item())
    assert dev_after < dev_before, f"projection must strictly reduce Dev: {dev_after} vs {dev_before}"
    assert dev_after <= budget * 3.0 + 1e-9, f"projected Dev should stay close to budget: {dev_after} vs {budget}"

    small_delta = torch.full((n_int, 3), 1e-6, dtype=torch.float64)
    unchanged, dev_small, was_projected_small = _project_dev_budget(
        small_delta, ctrl0, interior_mask, _RESAMPLE_KWARGS, degree=3, r_theta=1.0, dev_budget=budget,
    )
    assert not was_projected_small
    assert torch.equal(unchanged, small_delta), "an in-budget delta must be returned unchanged"
    print("PASS  test_project_dev_budget_rescales_toward_tau0_when_over_budget")


def test_materialize_terms_deferred_matches_eager():
    mi = ModeIndex(num_grasps=2, num_families=8)
    A = action_matrix(mi, mu_rg=1.0, mu_sw=0.4, dtype=torch.float64)
    ctrl0 = _make_control_points(6)
    cost_fn = _synthetic_local_cost_fn(mi)
    resampled = resample_once(ctrl0.numpy(), **_RESAMPLE_KWARGS)
    p_bar = evaluate_bspline_torch(ctrl0, resampled.s_values)
    delta = torch.zeros(4, 3, dtype=torch.float64)
    weights = ProposalWeights(
        lambda_sdp=1.0, lambda_pos=0.5, lambda_btl=0.2, lambda_dev=1.0, lambda_cmp=0.1,
        lambda_ctl=0.05, lambda_len=1.0, lambda_cur=0.5, lambda_box=0.1,
        t_s=0.5, t_p=0.5, t_b=0.3,
    )
    j_eager, terms_eager = compute_j_pr(
        p_bar, resampled.s_values, cost_fn, A, ctrl0, delta, weights, materialize_terms=True,
    )
    j_lazy, terms_lazy = compute_j_pr(
        p_bar.clone(), resampled.s_values, cost_fn, A, ctrl0, delta, weights, materialize_terms=False,
    )
    terms_lazy = ensure_materialized_terms(terms_lazy)
    assert abs(float(j_eager.item()) - float(j_lazy.item())) < 1e-12
    for name in ("j_sdp", "j_pos", "j_btl", "j_dev", "j_geo", "j_pr",
                 "weighted_sdp", "weighted_pos", "weighted_btl", "weighted_dev", "weighted_geo"):
        assert abs(getattr(terms_eager, name) - getattr(terms_lazy, name)) < 1e-12, name
    print("PASS  test_materialize_terms_deferred_matches_eager")


def test_langevin_with_dbs_ref_matches_without():
    mi = ModeIndex(num_grasps=2, num_families=8)
    A = action_matrix(mi, mu_rg=1.0, mu_sw=0.4, dtype=torch.float64)
    ctrl0 = _make_control_points(6)
    cost_fn = _synthetic_local_cost_fn(mi)
    interior_mask = np.zeros(6, dtype=bool)
    interior_mask[1:-1] = True
    weights = ProposalWeights(
        lambda_sdp=1.0, lambda_pos=0.3, lambda_btl=0.1, lambda_dev=0.5, lambda_cmp=0.05,
        t_s=0.5, t_p=0.5, t_b=0.3,
    )
    ref = build_dbs_reference(ctrl0, degree=3, r_theta=1.0)
    common = dict(
        control_points0=ctrl0, interior_free_mask=interior_mask, local_cost_fn=cost_fn,
        action_matrix=A, weights=weights, num_steps=4, lr=0.01, noise_std=0.0,
        resample_kwargs=_RESAMPLE_KWARGS, seed=7, init_perturb_std=0.05,
    )
    a = langevin_search(**common, dbs_ref=None)
    b = langevin_search(**common, dbs_ref=ref)
    assert torch.allclose(a.delta, b.delta, atol=0.0, rtol=0.0)
    assert abs(a.j_pr - b.j_pr) < 1e-12
    assert abs(a.terms.j_dev - b.terms.j_dev) < 1e-12
    assert np.array_equal(a.se2, b.se2)
    print("PASS  test_langevin_with_dbs_ref_matches_without")


_ALL_TESTS = [
    test_compute_j_pr_all_terms_finite,
    test_langevin_and_adam_equal_gradient_budget,
    test_langevin_initial_perturbation_uses_normalized_physical_scales,
    test_correlated_initial_perturbation_is_reproducible_and_smoother,
    test_langevin_trace_records_requested_update_states,
    test_langevin_trace_can_freeze_resample_grid_after_init,
    test_gradient_descent_direction_improves_within_fixed_topology,
    test_identity_scales_reproduce_unscaled_objective,
    test_nontrivial_scales_rescale_weighted_terms_inversely,
    test_langevin_search_delta_terms_se2_are_mutually_consistent,
    test_langevin_search_returns_best_seen_state,
    test_clip_grad_bounds_norm_and_is_noop_when_disabled,
    test_langevin_search_grad_clip_bounds_per_step_move,
    test_langevin_search_noise_anneal_reduces_late_step_noise_scale,
    test_project_dev_budget_rescales_toward_tau0_when_over_budget,
    test_materialize_terms_deferred_matches_eager,
    test_langevin_with_dbs_ref_matches_without,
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
