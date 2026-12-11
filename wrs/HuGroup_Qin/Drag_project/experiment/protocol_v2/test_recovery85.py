"""Unit tests for recovery85 knot insertion, RMS scale, gates, resume (no GPU)."""
from __future__ import annotations

import numpy as np

from experiment.protocol_v2.bspline import (
    fit_initial_spline,
    internal_knots,
    max_se2_curve_error,
    refine_control_points_by_knot_insertion,
    waypoint_rms_scale_factor,
)
from experiment.protocol_v2.recovery85 import (
    gate_26_of_30,
    gate_control_resolution,
    gate_progressive,
    resume_compatible,
)
from experiment.protocol_v2.repair_v2 import PROTOCOL_VERSION
from experiment.pipelines.cli.run_ic_control_resolution import build_runtime
from experiment.pipelines.cli import run_ic_recovery85 as r85_cli


def test_internal_knots_nested_8_to_13():
    k8 = set(np.round(internal_knots(8, 3), 12).tolist())
    k13 = set(np.round(internal_knots(13, 3), 12).tolist())
    assert k8 == {0.2, 0.4, 0.6, 0.8}
    assert k13 == {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9}
    assert k8.issubset(k13)
    print("PASS  test_internal_knots_nested_8_to_13")


def test_knot_insertion_curve_preserving():
    rng = np.random.default_rng(0)
    se2 = np.cumsum(rng.normal(scale=0.02, size=(40, 3)), axis=0)
    se2[:, 2] = (se2[:, 2] + np.pi) % (2 * np.pi) - np.pi
    c8 = fit_initial_spline(se2, 8, degree=3)
    c13 = refine_control_points_by_knot_insertion(c8, target_n_ctrl=13, degree=3)
    assert c13.shape == (13, 3)
    np.testing.assert_allclose(c13[0], c8[0], atol=1e-12)
    np.testing.assert_allclose(c13[-1], c8[-1], atol=1e-12)
    err = max_se2_curve_error(c8, c13, degree=3)
    assert err["max_se2"] < 1e-10, err
    print("PASS  test_knot_insertion_curve_preserving", err)


def test_knot_insertion_preserves_pi_crossing():
    """Yaw that crosses ±π must stay continuous after insertion."""
    se2 = np.zeros((40, 3), dtype=np.float64)
    se2[:, 0] = np.linspace(0.0, 0.3, 40)
    se2[:, 2] = np.linspace(2.5, 3.5, 40)  # crosses +π if wrapped
    se2[:, 2] = (se2[:, 2] + np.pi) % (2 * np.pi) - np.pi
    c8 = fit_initial_spline(se2, 8, degree=3)
    c13 = refine_control_points_by_knot_insertion(c8, target_n_ctrl=13, degree=3)
    err = max_se2_curve_error(c8, c13, degree=3)
    assert err["max_se2"] < 1e-10, err
    print("PASS  test_knot_insertion_preserves_pi_crossing", err)


def test_waypoint_rms_scale_differs_for_nctrl():
    s = np.linspace(0, 1, 50)
    f8 = waypoint_rms_scale_factor(
        n_ctrl=8, degree=3, free_ctrl_mask=None, s_values=s,
        opt_scale_xy=0.05, opt_scale_theta=0.3, reference_n_ctrl=8,
    )
    f13 = waypoint_rms_scale_factor(
        n_ctrl=13, degree=3, free_ctrl_mask=None, s_values=s,
        opt_scale_xy=0.05, opt_scale_theta=0.3, reference_n_ctrl=8,
    )
    assert abs(f8 - 1.0) < 1e-9
    assert f13 != f8
    assert 0.2 < f13 < 2.0
    print("PASS  test_waypoint_rms_scale_differs_for_nctrl", f8, f13)


def test_gates():
    g = gate_control_resolution(
        {0: 2, 1: 3, 2: 0},
        ["t_a"],
        median_j_dev_ratio=1.5,
        any_self_intersect=False,
    )
    assert g.passed
    g2 = gate_control_resolution(
        {0: 1, 1: 1, 2: 0},
        ["t_a"],
        median_j_dev_ratio=1.5,
        any_self_intersect=False,
    )
    assert not g2.passed

    gp = gate_progressive({0: 2, 1: 2, 2: 1}, ["x"], lost_stable=[])
    assert gp.passed
    gp2 = gate_progressive({0: 2, 1: 2, 2: 1}, ["x"], lost_stable=["y"])
    assert not gp2.passed

    g26 = gate_26_of_30({0: 26 / 30, 1: 27 / 30, 2: 26 / 30})
    assert g26.passed
    g26f = gate_26_of_30({0: 25 / 30, 1: 27 / 30, 2: 26 / 30})
    assert not g26f.passed
    print("PASS  test_gates")


def test_resume_and_runtime_isolates_nctrl():
    rt8 = build_runtime(
        seed_rep=0, seed_base=0, n_ctrl=8, cut_window=1,
        refinement_mode="knot_insertion", rms_match=True,
        noise_std=0.1, lr=0.02, panel="primary",
    )
    rt13 = build_runtime(
        seed_rep=0, seed_base=0, n_ctrl=13, cut_window=1,
        refinement_mode="knot_insertion", rms_match=True,
        noise_std=0.1, lr=0.02, panel="primary",
    )
    assert rt8 != rt13
    tids = ["a", "b"]
    blob = {
        "protocol_version": PROTOCOL_VERSION,
        "runtime": dict(rt8),
        "task_ids": list(tids),
    }
    assert resume_compatible(
        blob, protocol_version=PROTOCOL_VERSION, runtime=rt8, task_ids=tids,
    )
    assert not resume_compatible(
        blob, protocol_version=PROTOCOL_VERSION, runtime=rt13, task_ids=tids,
    )
    print("PASS  test_resume_and_runtime_isolates_nctrl")


def test_protocol_tag_isolates_regions_v2_from_first_cut():
    assert r85_cli.PROTOCOL_TAG == "recovery_regions_v2"
    assert r85_cli.DEFAULT_OUT_NAME == "recovery_regions_v2"
    rt_union = r85_cli.build_runtime_progressive(
        phase="development", seed_rep=0, seed_base=0, mode="union_regions",
        n_ctrl=8, cut_window=1, max_patches=3, k_verify=5,
        noise_std=0.1, lr=0.02, use_cut_btl=False, panel="primary",
        region_mode="union_regions",
    )
    rt_cut = dict(rt_union)
    rt_cut["protocol_tag"] = "recovery85_v1"
    rt_cut["mode"] = "progressive"
    rt_cut["region_mode"] = "first_cut"
    tids = ["t1"]
    blob = {
        "protocol_version": PROTOCOL_VERSION,
        "runtime": dict(rt_union),
        "task_ids": list(tids),
    }
    assert resume_compatible(
        blob, protocol_version=PROTOCOL_VERSION, runtime=rt_union, task_ids=tids,
    )
    assert not resume_compatible(
        blob, protocol_version=PROTOCOL_VERSION, runtime=rt_cut, task_ids=tids,
    )
    print("PASS  test_protocol_tag_isolates_regions_v2_from_first_cut")


def test_clean_success_on_progressive_result():
    from experiment.protocol_v2.progressive_repair import ProgressiveRepairResult

    res = ProgressiveRepairResult(
        task_id="t", mode="union_regions", recovered=True, n_patches_run=1,
        selected_j_shgdp=1.0, selected_j_dev=0.1, selected_init_perturb_std=0.1,
        initial_anatomy={}, iterations=[], n_chains_total=1, n_verifies_total=1,
        elapsed_sec=0.1, self_intersects=False, empty_omega=False, selected_j_cmp=0.0,
    )
    assert res.clean_success
    res2 = ProgressiveRepairResult(
        task_id="t", mode="union_regions", recovered=True, n_patches_run=1,
        selected_j_shgdp=1.0, selected_j_dev=0.1, selected_init_perturb_std=0.1,
        initial_anatomy={}, iterations=[], n_chains_total=1, n_verifies_total=1,
        elapsed_sec=0.1, self_intersects=True, empty_omega=False, selected_j_cmp=0.0,
    )
    assert not res2.clean_success
    print("PASS  test_clean_success_on_progressive_result")


if __name__ == "__main__":
    test_internal_knots_nested_8_to_13()
    test_knot_insertion_curve_preserving()
    test_knot_insertion_preserves_pi_crossing()
    test_waypoint_rms_scale_differs_for_nctrl()
    test_gates()
    test_resume_and_runtime_isolates_nctrl()
    test_protocol_tag_isolates_regions_v2_from_first_cut()
    test_clean_success_on_progressive_result()
    print("ALL PASS")
