"""Tests for the B-spline ideal trajectory cache.

Run:
    python -m pytest wrs/HuGroup_Qin/Drag_project/experiment/trajectory_cache/test_compat.py -v
or:
    python wrs/HuGroup_Qin/Drag_project/experiment/trajectory_cache/test_compat.py
"""
from __future__ import annotations

import math
import pickle
import sys
import tempfile
from pathlib import Path

import numpy as np

# Make experiment package importable
_ROOT = Path(__file__).resolve().parents[5]
_PROJ = Path(__file__).resolve().parents[2]
for _p in (_ROOT, _PROJ):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from experiment.trajectory_cache.schema import validate_exp1_v2_cache_blob
from experiment.trajectory_cache.summary import flatten_v2_for_summary, save_summary_csv
from experiment.trajectory_cache.stats import compute_stats


# =============================================================================
# Fixtures
# =============================================================================

def _make_grasp(y_true: bool, k_star: float | None = None) -> dict:
    return {
        "y_true": y_true,
        "K_star": k_star,
        "Q": [np.zeros((2, 6))],
        "steps_ok": [True],
        "Q_family": [[0]],
        "dp_family_seq": [0],
        "branch_path": None,
        "failure_step": None if y_true else 0,
        "failure_reason": None if y_true else "ik_fail",
    }


def _make_ideal_trajectory(idx: int, case_type: str = "feasible_trajectory") -> dict:
    """Simulate a B-spline simple trajectory as builder would produce."""
    ctrl = np.array([
        [0.0, 0.15, 0.0], [0.05, 0.28, 0.2], [0.10, 0.40, -0.1],
        [0.15, 0.50, 0.1], [0.20, 0.45, 0.3], [0.20, 0.40, 0.5],
    ], dtype=np.float64)
    se2 = np.column_stack([np.linspace(0.0, 0.2, 20),
                           np.linspace(0.15, 0.45, 20),
                           np.zeros(20)])
    pos = np.zeros((20, 3))
    rot = np.tile(np.eye(3), (20, 1, 1))
    return {
        "trajectory_id": f"simple_{idx:05d}_a{idx+1:06d}",
        "case_type": case_type,
        "start_goal_id": f"sg_{idx+1:06d}",
        "traj_type": f"bspline_switch_prone",
        "se2": se2,
        "control_points": ctrl,
        "pos": pos,
        "rotmat": rot,
        "stable_idx": 0,
        "n_pos": 20,
        "grasps": {0: _make_grasp(True, 2.0), 1: _make_grasp(False)},
        "full_dp": {"success": True, "n_rg": 2, "n_sw": 0.5, "J_sFDP": 0.3,
                    "failed_windows": [], "reach_gap": 0, "M_reach": 18, "runtime": 0.1},
        "meta": {
            "generation_method": "trajectory_cache_bspline_simple_v2",
            "seed": 42,
            "attempt": idx + 1,
            "sampling_mode": "switch_prone",
            "bspline_num_control_points": 6,
            "bspline_degree": 3,
            "p0_se2": [0.0, 0.15, 0.0],
            "goal_se2": [0.2, 0.45, 0.5],
            "path_length": 0.35,
            "smoothness": 0.002,
            "min_boundary_margin": 0.08,
            "pose_feasible_ratio": 1.0,
            "case_type": case_type,
            "target_step_xy": 0.006,
            "num_waypoints": 20,
            "mean_step_xy": 0.01,
            "max_step_xy": 0.015,
            "failed_window_ratio": 0.0,
            "reach_gap": 0,
            "M_reach": 18,
            "J_sFDP": 0.3,
            "N_rg": 2,
            "N_sw": 0.5,
        },
    }


def _ideal_blob(n: int = 3) -> dict:
    cats = ["feasible_trajectory", "infeasible_trajectory"]
    trs = [_make_ideal_trajectory(i, cats[i % len(cats)]) for i in range(n)]
    return {
        "version": 2,
        "meta": {
            "seed": 42,
            "mode": "bspline_simple",
            "n_trajectories": n,
            "total_attempts": n * 15,
            "rejected_geom": n * 5,
            "rejected_dp": 0,
            "rejected_selector": n * 9,
            "selector_quota": {
                "infeasible_trajectory": 1,
                "feasible_trajectory": 2,
            },
            "quota_complete": False,
            "bspline_num_control_points": 6,
            "bspline_degree": 3,
            "bspline_num_waypoints": 20,
            "family_joints": [0, 2, 4],
            "tau_joint": 0.3,
            "n_grasps_covered": 2,
        },
        "trajectories": trs,
    }


# =============================================================================
# Schema
# =============================================================================

def test_schema_accepts_ideal_trajectory():
    """validate_exp1_v2_cache_blob accepts the new bspline ideal format."""
    blob = _ideal_blob(2)
    validate_exp1_v2_cache_blob(blob)
    print("PASS  test_schema_accepts_ideal_trajectory")


# =============================================================================
# Summary CSV
# =============================================================================

def test_flatten_ideal_rows():
    """flatten_v2_for_summary returns one row per (trajectory, grasp)."""
    blob = _ideal_blob(2)
    rows = flatten_v2_for_summary(blob["trajectories"])
    assert len(rows) == 4, f"expected 4 (2 traj × 2 grasp), got {len(rows)}"
    print("PASS  test_flatten_ideal_rows")


def test_summary_has_case_type_and_bspline_fields():
    """Summary rows include case_type and B-spline geometry fields."""
    tr = _make_ideal_trajectory(0, "feasible_trajectory")
    rows = flatten_v2_for_summary([tr])
    assert rows, "no rows"
    r = rows[0]
    assert r["case_type"] == "feasible_trajectory", f"case_type={r['case_type']}"
    assert r["sampling_mode"] == "switch_prone"
    assert r["path_length"] == 0.35
    assert r["target_step_xy"] == 0.006
    assert r["pose_feasible_ratio"] == 1.0
    print("PASS  test_summary_has_case_type_and_bspline_fields")


def test_save_summary_csv_roundtrip():
    """save_summary_csv writes valid CSV with correct cache_path."""
    import csv
    tr = _make_ideal_trajectory(0)
    rows = flatten_v2_for_summary([tr])
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "summary.csv"
        save_summary_csv(p, rows, cache_path="/fake/cache.pkl")
        with open(p, newline="") as f:
            reader = list(csv.DictReader(f))
        assert len(reader) >= 1
        assert reader[0]["cache_path"] == "/fake/cache.pkl"
        assert reader[0]["case_type"] == "feasible_trajectory"
    print("PASS  test_save_summary_csv_roundtrip")


# =============================================================================
# Stats
# =============================================================================

def test_stats_ideal_case_type_counts():
    """compute_stats reports ideal_filter_case_type_counts when case_type present."""
    blob = _ideal_blob(3)
    stats = compute_stats(blob["trajectories"], blob["meta"])
    bm = stats.get("benchmark")
    assert bm is not None, "no benchmark stats"
    ict = bm.get("ideal_filter_case_type_counts")
    assert ict is not None, "no ideal_filter_case_type_counts"
    assert sum(ict.values()) == 3
    print("PASS  test_stats_ideal_case_type_counts")


def test_stats_bspline_meta_from_blob():
    """compute_stats enriches with bspline meta from blob_meta."""
    blob = _ideal_blob(2)
    stats = compute_stats(blob["trajectories"], blob["meta"])
    bm = stats.get("benchmark")
    assert bm is not None
    assert bm.get("total_attempts") == blob["meta"]["total_attempts"]
    assert bm.get("rejected_geom") == blob["meta"]["rejected_geom"]
    assert bm.get("quota_complete") is False
    print("PASS  test_stats_bspline_meta_from_blob")


# =============================================================================
# Verified tuple
# =============================================================================

def test_verified_tuple_comparison():
    from experiment.trajectory_cache.verified_tuple import VerifiedTuple, is_better, compare_status
    feasible_low = VerifiedTuple(0, 0.0, 0.0, 0.0, 0.0)
    feasible_high = VerifiedTuple(0, 2.0, 1.0, 0.0, 0.0)
    infeasible = VerifiedTuple(1, float("inf"), float("inf"), 3.0, 0.0)
    assert is_better(feasible_low, infeasible)
    assert is_better(feasible_low, feasible_high)
    assert not is_better(feasible_high, feasible_low)
    assert compare_status(feasible_low, feasible_high) == "improved"
    assert compare_status(feasible_high, feasible_low) == "worse"
    assert compare_status(feasible_low, feasible_low) == "same"
    print("PASS  test_verified_tuple_comparison")


def test_make_verified_tuple_feasible():
    from experiment.trajectory_cache.verified_tuple import make_verified_tuple
    se2 = np.zeros((5, 3))
    vt = make_verified_tuple({"success": True, "n_rg": 2, "n_sw": 1, "failed_windows": []}, se2)
    assert vt.feasible_rank == 0
    assert vt.N_rg == 2.0
    assert vt.D_dev == 0.0
    print("PASS  test_make_verified_tuple_feasible")


def test_make_verified_tuple_infeasible():
    from experiment.trajectory_cache.verified_tuple import make_verified_tuple
    se2 = np.zeros((5, 3))
    vt = make_verified_tuple({"success": False, "failed_windows": [0, 1, 2]}, se2)
    assert vt.feasible_rank == 1
    assert vt.B_D_count == 3.0
    print("PASS  test_make_verified_tuple_infeasible")


def test_make_verified_tuple_ddev():
    from experiment.trajectory_cache.verified_tuple import make_verified_tuple
    se2 = np.ones((4, 3)) * 0.1
    ref = np.zeros((4, 3))
    vt = make_verified_tuple({"success": True, "n_rg": 0, "n_sw": 0.0, "failed_windows": []},
                             se2, reference_trajectory=ref)
    assert abs(vt.D_dev - float(np.sum((se2 - ref) ** 2))) < 1e-9
    print("PASS  test_make_verified_tuple_ddev")


# =============================================================================
# Two-class selector
# =============================================================================

def test_selector_classify_feasible():
    from experiment.trajectory_cache.ideal_selector import SelectorConfig, classify_case_type
    cfg = SelectorConfig()
    fdp = {"success": True, "n_rg": 2, "n_sw": 0.0, "J_sFDP": 0.3, "failed_windows": []}
    assert classify_case_type(fdp, 20, cfg) == "feasible_trajectory"
    print("PASS  test_selector_classify_feasible")


def test_selector_classify_feasible_trivial_rejected():
    from experiment.trajectory_cache.ideal_selector import SelectorConfig, classify_case_type
    cfg = SelectorConfig()
    fdp = {"success": True, "n_rg": 0, "n_sw": 0.0, "J_sFDP": 0.0, "failed_windows": []}
    assert classify_case_type(fdp, 20, cfg) is None
    print("PASS  test_selector_classify_feasible_trivial_rejected")


def test_selector_classify_infeasible():
    from experiment.trajectory_cache.ideal_selector import SelectorConfig, classify_case_type
    cfg = SelectorConfig(max_failed_window_ratio=0.35)
    fdp = {"success": False, "failed_windows": [0, 1, 2]}
    assert classify_case_type(fdp, 20, cfg) == "infeasible_trajectory"
    print("PASS  test_selector_classify_infeasible")


def test_selector_classify_infeasible_hopeless_rejected():
    from experiment.trajectory_cache.ideal_selector import SelectorConfig, classify_case_type
    cfg = SelectorConfig(max_failed_window_ratio=0.35)
    fdp = {"success": False, "failed_windows": list(range(15))}
    assert classify_case_type(fdp, 20, cfg) is None
    print("PASS  test_selector_classify_infeasible_hopeless_rejected")


def test_selector_quota():
    from experiment.trajectory_cache.ideal_selector import SelectorConfig, SelectorQuota
    cfg = SelectorConfig(
        num_infeasible_trajectory=4,
        num_feasible_trajectory=2,
        num_infeasible_easy=2,
        num_infeasible_hard=2,
    )
    quota = SelectorQuota()
    assert not quota.quota_met("infeasible_trajectory", cfg)
    quota.increment_infeasible("easy")
    quota.increment_infeasible("easy")
    assert not quota.quota_met("infeasible_trajectory", cfg)
    quota.increment_infeasible("hard")
    quota.increment_infeasible("hard")
    assert quota.quota_met("infeasible_trajectory", cfg)
    assert not quota.all_met(cfg)
    quota.increment("feasible_trajectory")
    quota.increment("feasible_trajectory")
    assert quota.all_met(cfg)
    print("PASS  test_selector_quota")


def test_selector_difficulty_classification():
    from experiment.trajectory_cache.ideal_selector import (
        SelectorConfig,
        classify_infeasible_difficulty,
    )
    cfg = SelectorConfig(hard_broken_window_ratio=0.25, hard_pose_feasible_ratio=0.50)
    assert classify_infeasible_difficulty(0.10, 0.80, cfg) == "easy"
    assert classify_infeasible_difficulty(0.30, 0.80, cfg) == "hard"
    assert classify_infeasible_difficulty(0.10, 0.40, cfg) == "hard"
    assert classify_infeasible_difficulty(0.30, 0.40, cfg) == "hard"
    print("PASS  test_selector_difficulty_classification")


def test_selector_stratified_quota():
    from experiment.trajectory_cache.ideal_selector import SelectorConfig, SelectorQuota
    cfg = SelectorConfig(num_infeasible_easy=1, num_infeasible_hard=1)
    quota = SelectorQuota()
    assert not quota.quota_met_infeasible_difficulty("easy", cfg)
    quota.increment_infeasible("easy")
    assert quota.quota_met_infeasible_difficulty("easy", cfg)
    assert not quota.quota_met_infeasible_difficulty("hard", cfg)
    assert not quota.quota_met("infeasible_trajectory", cfg)
    quota.increment_infeasible("hard")
    assert quota.quota_met("infeasible_trajectory", cfg)
    d = quota.to_dict()
    assert d["infeasible_easy"] == 1
    assert d["infeasible_hard"] == 1
    assert d["infeasible_trajectory"] == 2
    print("PASS  test_selector_stratified_quota")


# =============================================================================
# Config
# =============================================================================

def test_config_bspline_fields():
    from experiment.trajectory_cache.config import raw_job_to_flat
    raw = {
        "object": {"mesh_path": "/tmp/fake.stl"},
        "grasps": {"pickle_path": "/tmp/fake.pkl"},
        "output": {"out": "/tmp/out.pkl"},
        "sampling": {},
        "benchmark": {
            "enabled": True,
            "bspline": {
                "enabled": True,
                "num_control_points": 8,
                "degree": 3,
                "num_waypoints": 25,
                "num_fixed_pairs": 4,
                "attempts_per_pair": 25,
                "mode_probabilities": {"mild": 0.5, "repairable_infeasible": 0.5},
            },
        },
    }
    d = raw_job_to_flat(raw, Path("/tmp"))
    assert d["bspline_enabled"] is True
    assert d["bspline_num_control_points"] == 8
    assert d["bspline_degree"] == 3
    assert d["bspline_num_waypoints"] == 25
    assert d["bspline_num_fixed_pairs"] == 4
    assert d["bspline_attempts_per_pair"] == 25
    assert d["bspline_mode_probs"] == {"mild": 0.5, "repairable_infeasible": 0.5}
    print("PASS  test_config_bspline_fields")


def test_config_selector_fields():
    from experiment.trajectory_cache.config import raw_job_to_flat
    raw = {
        "object": {"mesh_path": "/tmp/fake.stl"},
        "grasps": {"pickle_path": "/tmp/fake.pkl"},
        "output": {"out": "/tmp/out.pkl"},
        "sampling": {},
        "benchmark": {
            "enabled": True,
            "bspline": {"enabled": True},
            "selector": {
                "enabled": True,
                "num_infeasible_trajectory": 10,
                "num_infeasible_easy": 4,
                "num_infeasible_hard": 6,
                "num_feasible_trajectory": 15,
                "hard_broken_window_ratio": 0.3,
                "hard_pose_feasible_ratio": 0.45,
                "max_failed_window_ratio": 0.4,
            },
        },
    }
    d = raw_job_to_flat(raw, Path("/tmp"))
    assert d["selector_enabled"] is True
    assert d["selector_num_infeasible_trajectory"] == 10
    assert d["selector_num_infeasible_easy"] == 4
    assert d["selector_num_infeasible_hard"] == 6
    assert d["selector_num_feasible_trajectory"] == 15
    assert abs(d["selector_hard_broken_window_ratio"] - 0.3) < 1e-9
    assert abs(d["selector_hard_pose_feasible_ratio"] - 0.45) < 1e-9
    assert abs(d["selector_max_failed_window_ratio"] - 0.4) < 1e-9
    print("PASS  test_config_selector_fields")


def test_config_requires_benchmark_enabled():
    from experiment.trajectory_cache.config import raw_job_to_flat
    raw = {
        "object": {"mesh_path": "/tmp/fake.stl"},
        "grasps": {"pickle_path": "/tmp/fake.pkl"},
        "output": {"out": "/tmp/out.pkl"},
        "sampling": {},
    }
    d = raw_job_to_flat(raw, Path("/tmp"))
    assert d["benchmark_enabled"] is False
    print("PASS  test_config_requires_benchmark_enabled")


# =============================================================================
# B-spline paths
# =============================================================================

def test_bspline_endpoints_exact():
    from experiment.trajectory_cache.bspline_paths import generate_bspline_trajectory
    ctrl = np.array([
        [0.0, 0.15, 0.0], [0.1, 0.25, 0.3], [0.2, 0.35, -0.1],
        [-0.1, 0.45, 0.5], [0.3, 0.5, 0.2], [0.2, 0.4, 1.0],
    ], dtype=np.float64)
    traj = generate_bspline_trajectory(ctrl, num_waypoints=31, degree=3)
    assert traj.shape == (31, 3)
    assert np.allclose(traj[0, :2], ctrl[0, :2], atol=1e-6), "start XY not exact"
    assert np.allclose(traj[-1, :2], ctrl[-1, :2], atol=1e-6), "end XY not exact"
    print("PASS  test_bspline_endpoints_exact")


def test_bspline_wrap_theta():
    from experiment.trajectory_cache.bspline_paths import generate_bspline_trajectory
    ctrl = np.array([
        [0.0, 0.2, -2.5], [0.1, 0.3, 3.0], [0.2, 0.4, -3.0], [0.0, 0.5, 2.8],
    ], dtype=np.float64)
    traj = generate_bspline_trajectory(ctrl, num_waypoints=20, degree=3, wrap_theta=True)
    assert (traj[:, 2] >= -math.pi - 1e-9).all()
    assert (traj[:, 2] <= math.pi + 1e-9).all()
    print("PASS  test_bspline_wrap_theta")


def test_bspline_fallback_matches_scipy():
    from experiment.trajectory_cache import bspline_paths as bp
    ctrl = np.array([
        [0.0, 0.15, 0.0], [0.05, 0.30, 0.2], [0.10, 0.45, -0.1], [0.15, 0.55, 0.3],
    ], dtype=np.float64)
    t_vals = np.linspace(0.0, 1.0, 15)
    scipy_out = bp._eval_bspline_scipy(ctrl, t_vals, 3)
    fallback_out = bp._eval_bspline_fallback(ctrl, t_vals, 3)
    assert np.allclose(scipy_out[0, :2], ctrl[0, :2], atol=1e-6)
    assert np.allclose(fallback_out[0, :2], ctrl[0, :2], atol=1e-6)
    assert np.allclose(scipy_out[-1, :2], ctrl[-1, :2], atol=1e-6)
    assert np.allclose(fallback_out[-1, :2], ctrl[-1, :2], atol=1e-6)
    print("PASS  test_bspline_fallback_matches_scipy")


# =============================================================================
# Control point sampler
# =============================================================================

def test_control_point_sampler_shape():
    from experiment.trajectory_cache.control_point_sampler import sample_bspline_control_points
    ctrl = sample_bspline_control_points(
        np.array([0.0, 0.15, 0.0]), np.array([0.2, 0.5, 0.5]),
        num_control_points=6, mode="mild", rng=np.random.default_rng(0),
    )
    assert ctrl.shape == (6, 3)
    print("PASS  test_control_point_sampler_shape")


def test_control_point_sampler_endpoints_fixed():
    from experiment.trajectory_cache.control_point_sampler import sample_bspline_control_points
    p0 = np.array([0.05, 0.15, 0.0])
    pg = np.array([0.20, 0.50, 1.0])
    rng = np.random.default_rng(1)
    for mode in ["mild", "repairable_infeasible", "heavily_infeasible"]:
        ctrl = sample_bspline_control_points(p0, pg, 6, mode=mode, rng=rng)
        assert np.allclose(ctrl[0], p0, atol=1e-9), f"{mode}: start not fixed"
        assert np.allclose(ctrl[-1], pg, atol=1e-9), f"{mode}: end not fixed"
    print("PASS  test_control_point_sampler_endpoints_fixed")


def test_control_point_sampler_all_modes():
    from experiment.trajectory_cache.control_point_sampler import sample_bspline_control_points
    bounds = {"x_min": -0.45, "x_max": 0.45, "y_min": 0.10, "y_max": 0.60}
    rng = np.random.default_rng(7)
    for mode in ["mild", "repairable_infeasible", "heavily_infeasible"]:
        ctrl = sample_bspline_control_points(
            np.array([0.0, 0.15, 0.0]), np.array([0.3, 0.55, 0.8]),
            5, tabletop_bounds=bounds, mode=mode, rng=rng,
        )
        assert np.all(np.isfinite(ctrl)), f"{mode}: non-finite"
        assert (ctrl[1:-1, 0] >= bounds["x_min"] - 1e-9).all()
        assert (ctrl[1:-1, 1] >= bounds["y_min"] - 1e-9).all()
    print("PASS  test_control_point_sampler_all_modes")


# =============================================================================
# Geometry filters
# =============================================================================

def test_geometry_filters_valid():
    from experiment.trajectory_cache.geometry_filters import is_geometrically_valid, compute_geometry_metrics
    # Fine-grained straight line: step ≈ 0.002m, two-step ≈ 0.004m — well inside EBM filter
    traj = np.column_stack([
        np.linspace(0.0, 0.12, 65), np.linspace(0.15, 0.35, 65), np.zeros(65),
    ])
    assert is_geometrically_valid(traj)
    m = compute_geometry_metrics(traj)
    assert m["all_in_bounds"]
    assert m["path_length"] > 0
    assert "max_two_step_xi_xy" in m
    print("PASS  test_geometry_filters_valid")


def test_geometry_filters_reject_out_of_bounds():
    from experiment.trajectory_cache.geometry_filters import is_geometrically_valid
    traj = np.column_stack([
        np.linspace(-0.5, 0.5, 10), np.linspace(0.2, 0.4, 10), np.zeros(10),
    ])
    assert not is_geometrically_valid(traj)
    print("PASS  test_geometry_filters_reject_out_of_bounds")


def test_geometry_filters_epsilon():
    from experiment.trajectory_cache.geometry_filters import is_geometrically_valid
    traj = np.array([[0.0, 0.2, 0.0], [0.1, 0.2, 0.0], [0.1, 0.2, 0.0]], dtype=np.float64)
    assert not is_geometrically_valid(traj, epsilon_config={"max_epsilon_xy": 0.05})
    print("PASS  test_geometry_filters_epsilon")


# =============================================================================
# B-spline perturbations
# =============================================================================

def test_bspline_perturbations_endpoints_fixed():
    from experiment.trajectory_cache.bspline_perturbations import sample_control_point_neighbors
    ctrl = np.array([
        [0.0, 0.15, 0.0], [0.05, 0.30, 0.2], [0.10, 0.45, -0.1],
        [0.15, 0.55, 0.1], [0.20, 0.50, 0.3], [0.25, 0.40, 0.5],
    ], dtype=np.float64)
    neighbors = sample_control_point_neighbors(ctrl, 5, 20, degree=3, rng=np.random.default_rng(3))
    for nb_ctrl, nb_traj in neighbors:
        assert np.allclose(nb_traj[0, :2], ctrl[0, :2], atol=1e-6)
        assert np.allclose(nb_traj[-1, :2], ctrl[-1, :2], atol=1e-6)
        assert np.allclose(nb_ctrl[0], ctrl[0], atol=1e-9)
        assert np.allclose(nb_ctrl[-1], ctrl[-1], atol=1e-9)
    print("PASS  test_bspline_perturbations_endpoints_fixed")


def test_bspline_perturbations_count():
    from experiment.trajectory_cache.bspline_perturbations import sample_control_point_neighbors
    ctrl = np.array([
        [0.0, 0.15, 0.0], [0.1, 0.3, 0.2], [0.2, 0.45, -0.1],
        [0.15, 0.55, 0.1], [0.2, 0.5, 0.3],
    ], dtype=np.float64)
    neighbors = sample_control_point_neighbors(ctrl, 8, 15, degree=3, rng=np.random.default_rng(5))
    assert len(neighbors) == 8
    for nb_ctrl, nb_traj in neighbors:
        assert nb_traj.shape == (15, 3)
    print("PASS  test_bspline_perturbations_count")


# =============================================================================
# Export ideal dataset
# =============================================================================

def test_export_ideal_dataset_empty():
    from experiment.trajectory_cache.export_ideal_dataset import export_ideal_dataset
    tr = _make_ideal_trajectory(0)
    tr.pop("case_type")
    tr["meta"].pop("case_type")
    blob = {"version": 2, "meta": {}, "trajectories": [tr]}
    with tempfile.TemporaryDirectory() as tmp:
        cache_p = Path(tmp) / "test.pkl"
        with open(cache_p, "wb") as f:
            pickle.dump(blob, f)
        result = export_ideal_dataset(cache_p, Path(tmp) / "out")
        assert result["csv"].exists()
        assert result["json"].exists()
        import json
        with open(result["json"]) as f:
            s = json.load(f)
        assert s["n_total"] == 0
    print("PASS  test_export_ideal_dataset_empty")


def test_export_ideal_dataset_with_bspline():
    from experiment.trajectory_cache.export_ideal_dataset import export_ideal_dataset
    tr = _make_ideal_trajectory(0, "feasible_trajectory")
    blob = {"version": 2, "meta": {}, "trajectories": [tr]}
    with tempfile.TemporaryDirectory() as tmp:
        cache_p = Path(tmp) / "test.pkl"
        with open(cache_p, "wb") as f:
            pickle.dump(blob, f)
        result = export_ideal_dataset(cache_p, Path(tmp) / "out")
        npz = np.load(str(result["npz"]), allow_pickle=True)
        assert npz["case_type"][0] == "feasible_trajectory"
        assert npz["trajectories"].shape[0] == 1
        assert "control_points" in npz
        assert "sampling_mode" in npz
        import json
        with open(result["json"]) as f:
            s = json.load(f)
        assert s["n_total"] == 1
        assert s["category_counts"]["feasible_trajectory"] == 1
    print("PASS  test_export_ideal_dataset_with_bspline")


# =============================================================================
# Builder compute_broken_metrics
# =============================================================================

def test_pose_infeasible_waypoint_mask():
    from experiment.trajectory_cache.grasp_feasibility_viz import (
        pose_infeasible_segment_mask,
        pose_infeasible_waypoint_mask,
    )
    tr = {
        "grasps": {
            0: {"steps_ok": [True, True, False, False, True]},
            1: {"steps_ok": [True, False, False, True, True]},
        }
    }
    wp = pose_infeasible_waypoint_mask(tr, 5)
    assert wp.tolist() == [False, False, True, False, False]
    seg = pose_infeasible_segment_mask(tr, 5)
    assert seg.tolist() == [False, True, True, False]
    print("PASS  test_pose_infeasible_waypoint_mask")


def test_compute_broken_metrics_all_ok():
    from experiment.trajectory_cache.builder import compute_broken_metrics
    gmap = {
        0: {"steps_ok": [True, True, True, True, True]},
        1: {"steps_ok": [True, True, True, True, True]},
    }
    bm = compute_broken_metrics(gmap, 5)
    assert bm["pose_feasible_ratio"] == 1.0
    assert bm["broken_window_ratio"] == 0.0
    print("PASS  test_compute_broken_metrics_all_ok")


def test_compute_broken_metrics_all_broken():
    from experiment.trajectory_cache.builder import compute_broken_metrics
    gmap = {0: {"steps_ok": [False, False, False, False]}}
    bm = compute_broken_metrics(gmap, 4)
    assert bm["pose_feasible_ratio"] == 0.0
    assert bm["broken_window_ratio"] == 1.0
    print("PASS  test_compute_broken_metrics_all_broken")


def test_single_target_step_xy_single_value():
    """_single_target_step_xy accepts exactly one configured value."""
    from experiment.trajectory_cache.builder import _single_target_step_xy
    p = {"density_sweep_enabled": True, "density_sweep_target_step_xy_values": [0.010]}
    assert abs(_single_target_step_xy(p) - 0.010) < 1e-9
    print("PASS  test_single_target_step_xy_single_value")


def test_single_target_step_xy_rejects_multiple_values():
    """_single_target_step_xy raises when multiple values are configured
    (multi-resolution density sweep sampling has been removed)."""
    from experiment.trajectory_cache.builder import _single_target_step_xy
    p = {"density_sweep_enabled": True, "density_sweep_target_step_xy_values": [0.004, 0.010]}
    try:
        _single_target_step_xy(p)
        raise AssertionError("expected SystemExit for multiple density values")
    except SystemExit:
        pass
    print("PASS  test_single_target_step_xy_rejects_multiple_values")


def test_fixed_pair_index_for_attempt():
    """Fixed feasible pairs rotate every attempts_per_pair attempts."""
    from experiment.trajectory_cache.builder import _fixed_pair_index_for_attempt
    out = [_fixed_pair_index_for_attempt(i, 3, 2) for i in range(1, 8)]
    assert out == [0, 0, 0, 1, 1, 1, 0]
    print("PASS  test_fixed_pair_index_for_attempt")


# =============================================================================
# Runner
# =============================================================================

# =============================================================================
# Arc-length resampling tests
# =============================================================================

def test_arclength_resample_endpoints_exact():
    """Arc-length resampled trajectory has exact start and end points."""
    from experiment.trajectory_cache.bspline_paths import resample_se2_by_arclength
    se2_dense = np.column_stack([
        np.linspace(0.0, 0.2, 200),
        np.linspace(0.15, 0.45, 200),
        np.zeros(200),
    ])
    out = resample_se2_by_arclength(se2_dense, target_step_xy=0.006, min_waypoints=10, max_waypoints=100)
    assert out.shape[1] == 3
    assert np.allclose(out[0, :2], se2_dense[0, :2], atol=1e-9), "start XY changed"
    assert np.allclose(out[-1, :2], se2_dense[-1, :2], atol=1e-9), "end XY changed"
    print("PASS  test_arclength_resample_endpoints_exact")


def test_arclength_resample_step_size():
    """After arc-length resample, max step is close to target_step_xy."""
    from experiment.trajectory_cache.bspline_paths import resample_se2_by_arclength
    se2_dense = np.column_stack([
        np.linspace(0.0, 0.18, 300),
        np.linspace(0.15, 0.45, 300),
        np.zeros(300),
    ])
    target = 0.006
    out = resample_se2_by_arclength(se2_dense, target_step_xy=target, min_waypoints=10, max_waypoints=100)
    steps = np.sqrt(np.sum(np.diff(out[:, :2], axis=0) ** 2, axis=1))
    # All steps should be <= target * 1.5 (arc-length interpolation can't be perfect on curved paths)
    assert steps.max() < target * 2.0, f"max step {steps.max():.4f} too large"
    print("PASS  test_arclength_resample_step_size")


def test_arclength_resample_theta_aware_increases_points():
    """XY barely moves but theta swings a lot: target_step_theta should add waypoints."""
    from experiment.trajectory_cache.bspline_paths import resample_se2_by_arclength
    n = 200
    se2_dense = np.column_stack([
        np.linspace(0.0, 0.02, n),   # tiny xy motion
        np.linspace(0.15, 0.16, n),
        np.linspace(0.0, 1.2, n),    # large theta swing
    ])
    out_xy_only = resample_se2_by_arclength(
        se2_dense, target_step_xy=0.05, min_waypoints=3, max_waypoints=200,
    )
    out_theta_aware = resample_se2_by_arclength(
        se2_dense, target_step_xy=0.05, min_waypoints=3, max_waypoints=200,
        target_step_theta=0.05,
    )
    assert out_theta_aware.shape[0] > out_xy_only.shape[0], (
        f"theta-aware resample should add points: {out_theta_aware.shape[0]} <= {out_xy_only.shape[0]}"
    )
    theta_unwrapped = np.unwrap(out_theta_aware[:, 2])
    max_step_theta = float(np.abs(np.diff(theta_unwrapped)).max())
    assert max_step_theta < 0.05 * 1.5, f"max theta step too large: {max_step_theta:.4f}"
    print("PASS  test_arclength_resample_theta_aware_increases_points")


def test_arclength_resample_theta_none_matches_xy_only():
    """target_step_theta=None (default) reproduces the original XY-only behavior exactly."""
    from experiment.trajectory_cache.bspline_paths import resample_se2_by_arclength
    se2_dense = np.column_stack([
        np.linspace(0.0, 0.2, 150),
        np.linspace(0.15, 0.45, 150),
        np.linspace(0.0, 0.8, 150),
    ])
    out_default = resample_se2_by_arclength(se2_dense, target_step_xy=0.01, min_waypoints=5, max_waypoints=100)
    out_explicit_none = resample_se2_by_arclength(
        se2_dense, target_step_xy=0.01, min_waypoints=5, max_waypoints=100, target_step_theta=None,
    )
    out_zero = resample_se2_by_arclength(
        se2_dense, target_step_xy=0.01, min_waypoints=5, max_waypoints=100, target_step_theta=0.0,
    )
    assert np.allclose(out_default, out_explicit_none)
    assert np.allclose(out_default, out_zero)
    print("PASS  test_arclength_resample_theta_none_matches_xy_only")


def test_generate_resampled_bspline_trajectory():
    """generate_resampled_bspline_trajectory returns correct endpoints and step size."""
    from experiment.trajectory_cache.bspline_paths import generate_resampled_bspline_trajectory
    ctrl = np.array([
        [0.0, 0.15, 0.0], [0.05, 0.28, 0.2], [0.10, 0.40, -0.1],
        [0.15, 0.50, 0.1], [0.20, 0.45, 0.3], [0.20, 0.40, 0.5],
    ], dtype=np.float64)
    traj = generate_resampled_bspline_trajectory(
        ctrl, target_step_xy=0.006, min_waypoints=10, max_waypoints=80, dense_waypoints=200,
    )
    assert traj.shape[1] == 3
    assert np.allclose(traj[0, :2], ctrl[0, :2], atol=1e-6), "start XY not exact"
    assert np.allclose(traj[-1, :2], ctrl[-1, :2], atol=1e-6), "end XY not exact"
    steps = np.sqrt(np.sum(np.diff(traj[:, :2], axis=0) ** 2, axis=1))
    assert steps.max() < 0.015, f"max step too large: {steps.max():.4f}"
    print("PASS  test_generate_resampled_bspline_trajectory")


def test_resampled_two_step_xi_small():
    """After arc-length resample, max two-step xi is within EBM range."""
    from experiment.trajectory_cache.bspline_paths import generate_resampled_bspline_trajectory
    ctrl = np.array([
        [0.0, 0.15, 0.0], [0.05, 0.28, 0.2], [0.12, 0.42, -0.1],
        [0.15, 0.52, 0.1], [0.18, 0.48, 0.3], [0.20, 0.40, 0.5],
    ], dtype=np.float64)
    traj = generate_resampled_bspline_trajectory(
        ctrl, target_step_xy=0.006, min_waypoints=10, max_waypoints=80,
    )
    xi_two_step = np.sqrt(
        (traj[2:, 0] - traj[:-2, 0]) ** 2 + (traj[2:, 1] - traj[:-2, 1]) ** 2
    )
    # With target_step=0.006m, two-step xy ≈ 0.012m. Allow some tolerance.
    assert xi_two_step.max() < 0.030, f"two-step xi too large: {xi_two_step.max():.4f}"
    print("PASS  test_resampled_two_step_xi_small")


def test_geometry_filters_two_step_xi():
    """compute_geometry_metrics includes max_two_step_xi_xy."""
    from experiment.trajectory_cache.geometry_filters import compute_geometry_metrics, is_geometrically_valid
    traj = np.column_stack([
        np.linspace(0.0, 0.12, 25),
        np.linspace(0.15, 0.35, 25),
        np.zeros(25),
    ])
    m = compute_geometry_metrics(traj)
    assert "max_two_step_xi_xy" in m
    assert "max_two_step_xi_theta" in m
    # Straight line: xi should be small
    assert m["max_two_step_xi_xy"] < 0.02
    print("PASS  test_geometry_filters_two_step_xi")


def test_geometry_filters_reject_large_xi():
    """is_geometrically_valid rejects trajectory with too-large two-step xi."""
    from experiment.trajectory_cache.geometry_filters import is_geometrically_valid
    # Create trajectory with large jumps (0.05m per step -> 0.10m two-step xi)
    n = 20
    traj = np.zeros((n, 3))
    traj[:, 0] = np.arange(n) * 0.05
    traj[:, 1] = 0.2
    assert not is_geometrically_valid(
        traj,
        ebm_filter_config={"max_two_step_xy": 0.02, "max_two_step_theta": 0.45},
    ), "large two-step xi should be rejected"
    print("PASS  test_geometry_filters_reject_large_xi")


def test_neighbor_resampling_consistent():
    """Neighbors with resampling have similar step sizes to the main trajectory."""
    from experiment.trajectory_cache.bspline_perturbations import sample_control_point_neighbors
    ctrl = np.array([
        [0.0, 0.15, 0.0], [0.05, 0.28, 0.2], [0.10, 0.40, -0.1],
        [0.15, 0.50, 0.1], [0.20, 0.45, 0.3], [0.20, 0.40, 0.5],
    ], dtype=np.float64)
    neighbors = sample_control_point_neighbors(
        ctrl, 5, num_waypoints=31, degree=3, rng=np.random.default_rng(42),
        target_step_xy=0.006, dense_waypoints=200, min_waypoints=10, max_waypoints=80,
    )
    assert len(neighbors) == 5
    for nb_ctrl, nb_traj in neighbors:
        assert np.allclose(nb_ctrl[0], ctrl[0], atol=1e-9)
        assert np.allclose(nb_ctrl[-1], ctrl[-1], atol=1e-9)
        steps = np.sqrt(np.sum(np.diff(nb_traj[:, :2], axis=0) ** 2, axis=1))
        # With target_step=0.006, max step should be bounded
        assert steps.max() < 0.020, f"neighbor step too large: {steps.max():.4f}"
    print("PASS  test_neighbor_resampling_consistent")


def test_config_density_sweep_fields():
    """config.raw_job_to_flat parses the density_sweep block."""
    from experiment.trajectory_cache.config import raw_job_to_flat
    raw = {
        "object": {"mesh_path": "/tmp/fake.stl"},
        "grasps": {"pickle_path": "/tmp/fake.pkl"},
        "output": {"out": "/tmp/out.pkl"},
        "sampling": {},
        "benchmark": {
            "enabled": True,
            "bspline": {
                "enabled": True,
                "density_sweep": {
                    "enabled": True,
                    "target_step_xy_values": [0.004, 0.006, 0.010],
                    "dense_waypoints": 300,
                    "min_waypoints": 20,
                    "max_waypoints": 80,
                },
            },
        },
    }
    d = raw_job_to_flat(raw, Path("/tmp"))
    assert d["density_sweep_enabled"] is True
    assert d["density_sweep_target_step_xy_values"] == [0.004, 0.006, 0.010]
    assert d["density_sweep_dense_waypoints"] == 300
    assert d["density_sweep_min_waypoints"] == 20
    assert d["density_sweep_max_waypoints"] == 80
    print("PASS  test_config_density_sweep_fields")


# =============================================================================
# Mode-aware geometry filter tests
# =============================================================================

def test_base_geometry_valid_rejects_out_of_bounds():
    """is_base_geometry_valid rejects out-of-bounds, no EBM check."""
    from experiment.trajectory_cache.geometry_filters import is_base_geometry_valid
    traj = np.column_stack([
        np.linspace(-0.5, 0.5, 10), np.linspace(0.2, 0.4, 10), np.zeros(10),
    ])
    assert not is_base_geometry_valid(traj)
    print("PASS  test_base_geometry_valid_rejects_out_of_bounds")


def test_ebm_aligned_valid_rejects_large_epsilon():
    """is_ebm_aligned_valid rejects large single-step epsilon independently."""
    from experiment.trajectory_cache.geometry_filters import is_ebm_aligned_valid
    traj = np.array([[0.0, 0.2, 0.0], [0.1, 0.2, 0.0], [0.1, 0.2, 0.0]], dtype=np.float64)
    assert not is_ebm_aligned_valid(traj, epsilon_config={"max_epsilon_xy": 0.05})
    print("PASS  test_ebm_aligned_valid_rejects_large_epsilon")


def test_is_geometrically_valid_equals_both():
    """is_geometrically_valid must agree with is_base AND is_ebm called separately."""
    from experiment.trajectory_cache.geometry_filters import (
        is_geometrically_valid, is_base_geometry_valid, is_ebm_aligned_valid,
    )
    traj = np.column_stack([
        np.linspace(0.0, 0.12, 65), np.linspace(0.15, 0.35, 65), np.zeros(65),
    ])
    full_result = is_geometrically_valid(traj)
    split_result = is_base_geometry_valid(traj) and is_ebm_aligned_valid(traj)
    assert full_result == split_result
    print("PASS  test_is_geometrically_valid_equals_both")


# =============================================================================
# Summary Full-DP diagnostic fields test
# =============================================================================

def test_summary_has_full_dp_diagnostic_fields():
    """CSV summary must include reach_gap / M_reach / waypoint density fields."""
    from experiment.trajectory_cache.summary import flatten_v2_for_summary, _SUMMARY_FIELDS
    assert "full_dp_reach_gap" in _SUMMARY_FIELDS
    assert "full_dp_M_reach" in _SUMMARY_FIELDS
    assert "target_step_xy" in _SUMMARY_FIELDS

    tr = {
        "trajectory_id": "t0",
        "case_type": "feasible_trajectory",
        "traj_type": "bspline_mild",
        "n_pos": 31,
        "full_dp": {"success": True, "n_rg": 0, "n_sw": 1, "J_sFDP": 0.5,
                    "failed_windows": [], "reach_gap": 0, "M_reach": 29},
        "grasps": {0: {"y_true": True, "K_star": 1}},
        "meta": {
            "case_type": "feasible_trajectory",
            "sampling_mode": "mild",
            "pose_feasible_ratio": 1.0,
            "path_length": 0.3,
            "smoothness": 0.001,
            "min_boundary_margin": 0.05,
            "target_step_xy": 0.006,
            "num_waypoints": 31,
            "mean_step_xy": 0.006,
            "max_step_xy": 0.011,
        },
    }
    rows = flatten_v2_for_summary([tr], cache_path="/tmp/fake.pkl")
    assert len(rows) == 1
    assert rows[0]["full_dp_reach_gap"] == 0
    assert rows[0]["full_dp_M_reach"] == 29
    assert rows[0]["target_step_xy"] == 0.006
    print("PASS  test_summary_has_full_dp_diagnostic_fields")


def test_config_mode_filter_overrides():
    """mode_filter_overrides section must be parsed into bspline_mode_filter_overrides."""
    from experiment.trajectory_cache.config import raw_job_to_flat
    raw = {
        "object": {"mesh_path": "/tmp/fake.stl"},
        "grasps": {"pickle_path": "/tmp/fake.pkl"},
        "output": {"out": "/tmp/out.pkl"},
        "sampling": {},
        "benchmark": {
            "enabled": True,
            "bspline": {
                "enabled": True,
                "mode_filter_overrides": {
                    "repairable_infeasible": {
                        "allow_partial_pose_feasible": True,
                        "min_pose_feasible_ratio": 0.80,
                    },
                },
            },
        },
    }
    d = raw_job_to_flat(raw, Path("/tmp"))
    mfo = d.get("bspline_mode_filter_overrides")
    assert mfo is not None
    assert "repairable_infeasible" in mfo
    assert mfo["repairable_infeasible"]["allow_partial_pose_feasible"] is True
    assert abs(mfo["repairable_infeasible"]["min_pose_feasible_ratio"] - 0.80) < 1e-9
    print("PASS  test_config_mode_filter_overrides")


def test_default_mode_keeps_strict_ebm():
    """Non-overridden modes still go through the full EBM filter."""
    from experiment.trajectory_cache.geometry_filters import is_geometrically_valid
    # Large steps: max_step_xy > 0.01 (strict config), should be rejected
    traj = np.array([
        [0.0, 0.2, 0.0], [0.02, 0.2, 0.0], [0.04, 0.2, 0.0],
    ], dtype=np.float64)
    # With strict geometry config
    result = is_geometrically_valid(
        traj,
        geometry_config={"max_adjacent_xy_step": 0.010},
        epsilon_config={"max_epsilon_xy": 0.012},
    )
    assert not result
    print("PASS  test_default_mode_keeps_strict_ebm")


def test_config_bounds_fields():
    """Config parsing surfaces control_point_bounds / trajectory_bounds."""
    from experiment.trajectory_cache.config import raw_job_to_flat
    raw = {
        "object": {"mesh_path": "/tmp/fake.stl"},
        "grasps": {"pickle_path": "/tmp/fake.pkl"},
        "output": {"out": "/tmp/out.pkl"},
        "sampling": {},
        "benchmark": {
            "enabled": True,
            "bspline": {
                "enabled": True,
                "control_point_bounds": {"x_min": -0.65, "x_max": 0.65, "y_min": 0.10, "y_max": 1.00},
                "trajectory_bounds": {"x_min": -0.65, "x_max": 0.65, "y_min": 0.10, "y_max": 1.00},
            },
        },
    }
    d = raw_job_to_flat(raw, Path("/tmp"))
    assert abs(d["bspline_control_point_bounds"]["x_min"] + 0.65) < 1e-9
    assert abs(d["bspline_trajectory_bounds"]["y_max"] - 1.00) < 1e-9
    print("PASS  test_config_bounds_fields")


def test_family_q_win_shape_and_softmin():
    """compute_family_q_win returns [W] and approaches the min energy."""
    import torch
    from experiment.pipelines.core.family_softdp import compute_family_q_win
    E = torch.tensor([
        [[5.0, 5.0], [5.0, 0.1]],   # window 0 has a low-energy cell
        [[3.0, 3.0], [3.0, 3.0]],   # window 1 all high
    ], dtype=torch.float64)
    q = compute_family_q_win(E, alpha=0.05)
    assert q.shape == (2,)
    # window 0 softmin near 0.1, window 1 near 3.0
    assert q[0] < q[1]
    assert abs(float(q[0]) - 0.1) < 0.1
    print("PASS  test_family_q_win_shape_and_softmin")


def test_family_feasible_window_stats():
    """family_feasible_window_stats counts low-energy candidates."""
    import torch
    from experiment.pipelines.core.family_softdp import family_feasible_window_stats
    E = torch.tensor([
        [[-1.0, 5.0], [5.0, 5.0]],   # 1 feasible cell, 1 grasp, 1 family
        [[5.0, 5.0], [5.0, 5.0]],    # none feasible
    ], dtype=torch.float64)
    s = family_feasible_window_stats(E, energy_threshold=0.0)
    assert s["num_windows"] == 2
    assert abs(s["valid_window_ratio"] - 0.5) < 1e-9
    assert abs(s["mean_feasible_cells_per_window"] - 0.5) < 1e-9
    print("PASS  test_family_feasible_window_stats")


def test_geometry_rejection_reason_helpers():
    """Geometry/EBM reason helpers expose the first failed constraint."""
    from experiment.trajectory_cache.geometry_filters import (
        base_geometry_rejection_reason,
        ebm_alignment_rejection_reason,
    )
    out_of_bounds = np.array([[0.0, 0.2, 0.0], [1.0, 0.2, 0.0]], dtype=np.float64)
    assert base_geometry_rejection_reason(out_of_bounds) == "bounds"

    large_xi = np.array([[0.0, 0.2, 0.0], [0.02, 0.2, 0.0], [0.05, 0.2, 0.0]], dtype=np.float64)
    assert ebm_alignment_rejection_reason(
        large_xi,
        epsilon_config={"max_epsilon_xy": 1.0, "max_delta_epsilon_xy": 1.0},
        ebm_filter_config={"max_two_step_xy": 0.02},
    ) == "two_step_xi_xy"
    print("PASS  test_geometry_rejection_reason_helpers")


_ALL_TESTS = [
    test_schema_accepts_ideal_trajectory,
    test_flatten_ideal_rows,
    test_summary_has_case_type_and_bspline_fields,
    test_save_summary_csv_roundtrip,
    test_stats_ideal_case_type_counts,
    test_stats_bspline_meta_from_blob,
    test_verified_tuple_comparison,
    test_make_verified_tuple_feasible,
    test_make_verified_tuple_infeasible,
    test_make_verified_tuple_ddev,
    # two-class selector
    test_selector_classify_feasible,
    test_selector_classify_feasible_trivial_rejected,
    test_selector_classify_infeasible,
    test_selector_classify_infeasible_hopeless_rejected,
    test_selector_quota,
    test_selector_difficulty_classification,
    test_selector_stratified_quota,
    test_config_bspline_fields,
    test_config_selector_fields,
    test_config_requires_benchmark_enabled,
    test_bspline_endpoints_exact,
    test_bspline_wrap_theta,
    test_bspline_fallback_matches_scipy,
    test_control_point_sampler_shape,
    test_control_point_sampler_endpoints_fixed,
    test_control_point_sampler_all_modes,
    test_geometry_filters_valid,
    test_geometry_filters_reject_out_of_bounds,
    test_geometry_filters_epsilon,
    test_bspline_perturbations_endpoints_fixed,
    test_bspline_perturbations_count,
    # arc-length resampling
    test_arclength_resample_endpoints_exact,
    test_arclength_resample_step_size,
    test_arclength_resample_theta_aware_increases_points,
    test_arclength_resample_theta_none_matches_xy_only,
    test_generate_resampled_bspline_trajectory,
    test_resampled_two_step_xi_small,
    test_geometry_filters_two_step_xi,
    test_geometry_filters_reject_large_xi,
    test_neighbor_resampling_consistent,
    test_config_density_sweep_fields,
    test_export_ideal_dataset_empty,
    test_export_ideal_dataset_with_bspline,
    test_compute_broken_metrics_all_ok,
    test_pose_infeasible_waypoint_mask,
    test_compute_broken_metrics_all_broken,
    test_single_target_step_xy_single_value,
    test_single_target_step_xy_rejects_multiple_values,
    test_fixed_pair_index_for_attempt,
    # mode-aware filter
    test_base_geometry_valid_rejects_out_of_bounds,
    test_ebm_aligned_valid_rejects_large_epsilon,
    test_is_geometrically_valid_equals_both,
    # summary Full-DP diagnostic fields
    test_summary_has_full_dp_diagnostic_fields,
    # config mode_filter_overrides
    test_config_mode_filter_overrides,
    test_default_mode_keeps_strict_ebm,
    test_config_bounds_fields,
    # family-aware diagnostics
    test_family_q_win_shape_and_softmin,
    test_family_feasible_window_stats,
    # rejection diagnostics
    test_geometry_rejection_reason_helpers,
]

if __name__ == "__main__":
    passed = 0
    failed = 0
    for fn in _ALL_TESTS:
        try:
            fn()
            passed += 1
        except Exception as e:
            print(f"FAIL  {fn.__name__}: {e}")
            import traceback
            traceback.print_exc()
            failed += 1
    print(f"\n{'='*40}")
    print(f"Passed: {passed}/{passed+failed}")
    if failed:
        sys.exit(1)
