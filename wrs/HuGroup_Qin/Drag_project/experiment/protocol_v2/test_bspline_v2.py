"""Toy tests for the single-resample B-spline module (plan Sec. 3.2/3.3).

Run directly: ``python3 experiment/protocol_v2/test_bspline_v2.py``.
"""
from __future__ import annotations

import sys

import numpy as np
import torch

from experiment.protocol_v2.bspline import (
    ResampledProposal,
    build_dbs_reference,
    d_bs,
    evaluate_bspline_torch,
    fit_initial_spline,
    j_box,
    j_cur,
    j_dev,
    j_geo,
    j_cmp,
    j_len,
    resample_once,
    wrap_to_pi,
)


def _make_control_points(n_ctrl: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, 0.5, n_ctrl) + rng.normal(0, 0.01, n_ctrl)
    y = np.linspace(0.2, 0.6, n_ctrl) + rng.normal(0, 0.01, n_ctrl)
    theta = np.linspace(0.0, 1.2, n_ctrl) + rng.normal(0, 0.02, n_ctrl)
    ctrl = np.stack([x, y, theta], axis=1)
    ctrl[0] = [0.0, 0.2, 0.0]
    ctrl[-1] = [0.5, 0.6, 1.2]
    return ctrl


def test_resample_once_s_values_monotonic_and_bounded():
    ctrl = _make_control_points(6)
    r = resample_once(ctrl, target_step_xy=0.01, target_step_theta=0.05, min_waypoints=10, max_waypoints=200)
    assert isinstance(r, ResampledProposal)
    assert r.s_values[0] == 0.0 and abs(r.s_values[-1] - 1.0) < 1e-9
    assert np.all(np.diff(r.s_values) >= -1e-12), "s_values must be non-decreasing"
    assert r.se2.shape[0] == r.s_values.shape[0]
    print("PASS  test_resample_once_s_values_monotonic_and_bounded")


def test_evaluate_bspline_torch_matches_resample_output():
    """Evaluating the SAME control points at the resample's own s_values
    must reproduce the resampled waypoints, up to the dense grid's
    piecewise-linear interpolation error (``r.se2``'s (x, y) values come
    from linearly interpolating the dense-sampled curve at composite
    arc-length positions; ``evaluate_bspline_torch`` evaluates the true
    B-spline at the corresponding parameter ``s_l`` directly). Both use the
    SAME uniform-clamped-knot basis (``bspline_basis_matrix_at``), so the
    residual is only the dense-grid discretization, not a curve-family
    mismatch -- this is the regression test for that consistency.
    """
    ctrl_np = _make_control_points(7, seed=1)
    r = resample_once(
        ctrl_np, target_step_xy=0.008, target_step_theta=0.04,
        min_waypoints=15, max_waypoints=200, dense_waypoints=2000,
    )

    ctrl_t = torch.as_tensor(ctrl_np, dtype=torch.float64)
    reeval = evaluate_bspline_torch(ctrl_t, r.s_values, degree=3).numpy()

    # theta may differ by wrapping near +-pi; compare xy tightly and theta
    # via wrapped angular difference.
    max_xy_err = float(np.max(np.abs(reeval[:, :2] - r.se2[:, :2])))
    dtheta = np.abs((reeval[:, 2] - r.se2[:, 2] + np.pi) % (2 * np.pi) - np.pi)
    max_theta_err = float(np.max(dtheta))
    assert max_xy_err < 1e-5, f"xy round-trip mismatch: {max_xy_err}"
    assert max_theta_err < 1e-4, f"theta round-trip mismatch: {max_theta_err}"
    print("PASS  test_evaluate_bspline_torch_matches_resample_output")


def test_j_dev_zero_when_proposal_equals_initial():
    ctrl_np = _make_control_points(6, seed=2)
    r = resample_once(ctrl_np, target_step_xy=0.01, target_step_theta=0.05, min_waypoints=10, max_waypoints=100)
    ctrl_t = torch.as_tensor(ctrl_np, dtype=torch.float64)
    p_bar = evaluate_bspline_torch(ctrl_t, r.s_values, degree=3)

    mask = np.zeros(6, dtype=bool)
    mask[1:-1] = True
    delta = torch.zeros(int(mask.sum()), 3, dtype=torch.float64)
    val = j_dev(p_bar, r.s_values, ctrl_t, delta, interior_free_mask=mask)
    assert float(val.item()) < 1e-8, f"D_BS should vanish when proposal == initial, got {val.item()}"
    print("PASS  test_j_dev_zero_when_proposal_equals_initial")


def test_j_dev_well_defined_across_different_lengths():
    """D_BS must remain finite/meaningful when the proposal's resampled
    length differs from tau^0's (different resolution due to a perturbed
    spline that changes local arc length) -- continuous quadrature does not
    depend on the proposal waypoint count.
    """
    from experiment.protocol_v2.bspline import d_bs

    ctrl0 = _make_control_points(6, seed=3)
    ctrl1 = ctrl0.copy()
    ctrl1[2] += np.array([0.05, -0.03, 0.3])  # perturb an interior control point

    r0 = resample_once(ctrl0, target_step_xy=0.01, target_step_theta=0.05, min_waypoints=10, max_waypoints=200)
    r1 = resample_once(ctrl1, target_step_xy=0.01, target_step_theta=0.05, min_waypoints=10, max_waypoints=200)
    assert r0.se2.shape[0] != r1.se2.shape[0], "perturbation should have changed the resample length for this test to be meaningful"

    ctrl0_t = torch.as_tensor(ctrl0, dtype=torch.float64)
    ctrl1_t = torch.tensor(ctrl1, dtype=torch.float64, requires_grad=True)
    val = d_bs(ctrl1_t, ctrl0_t)
    assert torch.isfinite(val)
    assert float(val.item()) > 0.0, "a real perturbation must give nonzero deviation"
    val.backward()
    assert ctrl1_t.grad is not None and torch.isfinite(ctrl1_t.grad).all()
    print("PASS  test_j_dev_well_defined_across_different_lengths")


def test_j_geo_terms_finite_and_differentiable():
    ctrl_np = _make_control_points(6, seed=4)
    r = resample_once(ctrl_np, target_step_xy=0.01, target_step_theta=0.05, min_waypoints=10, max_waypoints=100)
    ctrl_t = torch.tensor(ctrl_np, dtype=torch.float64, requires_grad=True)
    p_bar = evaluate_bspline_torch(ctrl_t, r.s_values, degree=3)

    bounds = {"x_min": -0.65, "x_max": 0.65, "y_min": 0.10, "y_max": 1.00}
    val = j_geo(p_bar, lambda_len=1.0, lambda_cur=0.5, lambda_box=0.1, tabletop_bounds=bounds)
    assert torch.isfinite(val)
    val.backward()
    assert ctrl_t.grad is not None and torch.isfinite(ctrl_t.grad).all()
    print("PASS  test_j_geo_terms_finite_and_differentiable")


def test_relative_xy_geo_ignores_in_budget_paths_and_penalizes_loops():
    x = torch.linspace(0.0, 1.0, 101, dtype=torch.float64)
    reference = torch.stack([x, torch.zeros_like(x), torch.zeros_like(x)], dim=1)
    same = reference.clone().requires_grad_(True)
    zero = j_cmp(
        same, reference, lambda_len=1.0, lambda_cur=1.0, lambda_box=0.0,
    )
    assert float(zero.item()) < 1e-12

    theta = torch.linspace(0.0, 2.0 * np.pi, 101, dtype=torch.float64)
    loop_xy = torch.stack(
        [0.5 + 0.25 * torch.cos(theta), 0.25 * torch.sin(theta)], dim=1,
    )
    loop_xy[0] = reference[0, :2]
    loop_xy[-1] = reference[-1, :2]
    loop = torch.cat([loop_xy, torch.zeros(101, 1, dtype=torch.float64)], dim=1)
    loop.requires_grad_(True)
    penalty = j_cmp(
        loop, reference, lambda_len=1.0, lambda_cur=1.0, lambda_box=0.0,
    )
    assert float(penalty.item()) > 0.1
    penalty.backward()
    assert loop.grad is not None and torch.isfinite(loop.grad).all()
    print("PASS  test_relative_xy_geo_ignores_in_budget_paths_and_penalizes_loops")


def test_j_box_penalizes_out_of_bounds():
    inside = torch.tensor([[0.0, 0.5], [0.1, 0.6]], dtype=torch.float64)
    outside = torch.tensor([[10.0, 0.5], [0.1, -5.0]], dtype=torch.float64)
    bounds = {"x_min": -0.65, "x_max": 0.65, "y_min": 0.10, "y_max": 1.00}
    v_in = j_box(inside, bounds)
    v_out = j_box(outside, bounds)
    assert float(v_in.item()) < 1e-9
    assert float(v_out.item()) > 1.0
    print("PASS  test_j_box_penalizes_out_of_bounds")


def test_fit_initial_spline_reexport():
    se2 = np.stack([
        np.linspace(0, 1, 40),
        np.linspace(0, 0.5, 40),
        np.linspace(0, 0.8, 40),
    ], axis=1)
    c0 = fit_initial_spline(se2, n_ctrl=6, degree=3, lambda_fit=0.01)
    assert c0.shape == (6, 3)
    assert np.allclose(c0[0], se2[0], atol=1e-8)
    assert np.allclose(c0[-1], se2[-1], atol=1e-8)
    print("PASS  test_fit_initial_spline_reexport")


def test_wrap_to_pi_matches_reference_and_stays_in_range():
    torch.manual_seed(0)
    theta = torch.linspace(-10.0, 10.0, 101, dtype=torch.float64)
    wrapped = wrap_to_pi(theta)
    assert float(wrapped.min()) > -np.pi - 1e-9
    assert float(wrapped.max()) <= np.pi + 1e-9
    ref = np.mod(theta.numpy() + np.pi, 2.0 * np.pi) - np.pi
    assert np.allclose(wrapped.numpy(), ref, atol=1e-9)
    print("PASS  test_wrap_to_pi_matches_reference_and_stays_in_range")


def test_d_bs_uses_continuously_lifted_yaw():
    """D_BS uses the continuously lifted yaw fitted by the spline.

    A 2*pi offset is therefore a full additional rotation, not a wrapped
    zero difference; this is what makes D_BS the paper's quadratic Gram
    form in the control-point offsets.
    """
    from experiment.protocol_v2.bspline import d_bs

    ctrl_np = _make_control_points(6, seed=5)
    ctrl_t = torch.as_tensor(ctrl_np, dtype=torch.float64)
    shifted = ctrl_t.clone()
    shifted[:, 2] += 2.0 * np.pi
    value = float(d_bs(shifted, ctrl_t, r_theta=1.0).item())
    assert abs(value - (2.0 * np.pi) ** 2) < 1e-6
    print("PASS  test_d_bs_uses_continuously_lifted_yaw")


def test_d_bs_is_quadratic_in_control_point_offsets():
    from experiment.protocol_v2.bspline import d_bs

    ctrl0 = torch.as_tensor(_make_control_points(6, seed=7), dtype=torch.float64)
    delta = torch.zeros_like(ctrl0)
    delta[1:-1] = torch.tensor(
        [[0.01, -0.02, 0.03], [0.02, 0.01, -0.04],
         [-0.01, 0.03, 0.02], [0.01, -0.01, 0.05]],
        dtype=torch.float64,
    )
    d1 = d_bs(ctrl0 + delta, ctrl0, r_theta=0.2)
    d2 = d_bs(ctrl0 + 2.0 * delta, ctrl0, r_theta=0.2)
    assert torch.allclose(d2, 4.0 * d1, rtol=1e-10, atol=1e-12)
    print("PASS  test_d_bs_is_quadratic_in_control_point_offsets")


def test_j_dev_r_theta_scales_only_yaw_component():
    """Scaling ``r_theta`` must scale exactly the yaw contribution to
    ``J_dev``, leaving a pure-(x, y) perturbation's value unchanged.
    """
    ctrl0 = _make_control_points(6, seed=6)
    ctrl_xy = ctrl0.copy()
    ctrl_xy[2, :2] += np.array([0.02, -0.01])  # perturb only x, y

    r0 = resample_once(ctrl0, target_step_xy=0.01, target_step_theta=0.05, min_waypoints=10, max_waypoints=100)
    r_xy = resample_once(ctrl_xy, target_step_xy=0.01, target_step_theta=0.05, min_waypoints=10, max_waypoints=100)
    ctrl0_t = torch.as_tensor(ctrl0, dtype=torch.float64)
    ctrl_xy_t = torch.as_tensor(ctrl_xy, dtype=torch.float64)
    p_bar_xy = evaluate_bspline_torch(ctrl_xy_t, r_xy.s_values, degree=3)
    delta = torch.zeros(4, 3, dtype=torch.float64)

    val_r1 = float(j_dev(p_bar_xy, r_xy.s_values, ctrl0_t, delta, lambda_ctl=0.0, r_theta=1.0).item())
    val_r5 = float(j_dev(p_bar_xy, r_xy.s_values, ctrl0_t, delta, lambda_ctl=0.0, r_theta=5.0).item())
    assert abs(val_r1 - val_r5) < 1e-9, "a pure (x, y) perturbation must not depend on r_theta"

    ctrl_theta = ctrl0.copy()
    ctrl_theta[2, 2] += 0.1  # perturb only theta
    r_theta_pert = resample_once(ctrl_theta, target_step_xy=0.01, target_step_theta=0.05, min_waypoints=10, max_waypoints=100)
    ctrl_theta_t = torch.as_tensor(ctrl_theta, dtype=torch.float64)
    p_bar_theta = evaluate_bspline_torch(ctrl_theta_t, r_theta_pert.s_values, degree=3)
    v1 = float(j_dev(p_bar_theta, r_theta_pert.s_values, ctrl0_t, delta, lambda_ctl=0.0, r_theta=1.0).item())
    v2 = float(j_dev(p_bar_theta, r_theta_pert.s_values, ctrl0_t, delta, lambda_ctl=0.0, r_theta=2.0).item())
    assert v1 > 1e-9
    assert abs(v2 - 4.0 * v1) < 1e-6 * max(1.0, v1), f"doubling r_theta must ~4x a pure-yaw squared term: {v1} vs {v2}"
    print("PASS  test_j_dev_r_theta_scales_only_yaw_component")


def test_d_bs_ref_matches_uncached_path():
    """Cached DBSReference must preserve the exact uncached D_BS value."""
    n_ctrl = 6
    x = np.linspace(0.0, 0.4, n_ctrl)
    y = np.linspace(0.3, 0.5, n_ctrl)
    theta = np.linspace(0.0, 0.6, n_ctrl)
    ctrl0 = torch.as_tensor(np.stack([x, y, theta], axis=1), dtype=torch.float64)
    ctrl = ctrl0.clone()
    ctrl[2, :2] += torch.tensor([0.03, -0.02], dtype=torch.float64)
    ctrl[3, 2] += 0.15
    ref = build_dbs_reference(ctrl0, degree=3, r_theta=1.5, n_quad=64)
    v_ref = float(d_bs(ctrl, ctrl0, degree=3, r_theta=1.5, n_quad=64, ref=ref).item())
    v_raw = float(d_bs(ctrl, ctrl0, degree=3, r_theta=1.5, n_quad=64, ref=None).item())
    assert abs(v_ref - v_raw) < 1e-12, f"ref path drifted: {v_ref} vs {v_raw}"
    print("PASS  test_d_bs_ref_matches_uncached_path")


def test_dense_basis_cache_is_reused():
    from experiment.protocol_v2 import bspline as bs
    bs._DENSE_BASIS_CACHE.clear()
    a = bs._dense_basis_matrix(8, 3, 200)
    b = bs._dense_basis_matrix(8, 3, 200)
    assert a is b
    assert (8, 3, 200) in bs._DENSE_BASIS_CACHE
    print("PASS  test_dense_basis_cache_is_reused")


_ALL_TESTS = [
    test_resample_once_s_values_monotonic_and_bounded,
    test_evaluate_bspline_torch_matches_resample_output,
    test_j_dev_zero_when_proposal_equals_initial,
    test_j_dev_well_defined_across_different_lengths,
    test_j_geo_terms_finite_and_differentiable,
    test_relative_xy_geo_ignores_in_budget_paths_and_penalizes_loops,
    test_j_box_penalizes_out_of_bounds,
    test_fit_initial_spline_reexport,
    test_wrap_to_pi_matches_reference_and_stays_in_range,
    test_d_bs_uses_continuously_lifted_yaw,
    test_d_bs_is_quadratic_in_control_point_offsets,
    test_j_dev_r_theta_scales_only_yaw_component,
    test_d_bs_ref_matches_uncached_path,
    test_dense_basis_cache_is_reused,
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
