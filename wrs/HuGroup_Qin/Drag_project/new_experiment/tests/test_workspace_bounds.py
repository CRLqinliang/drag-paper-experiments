"""Unit tests for EBM domain bounds (no WRS runtime)."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from new_experiment.common.workspace_bounds import (
    EBM_HARD_BOUNDS,
    OPT_SAMPLING_BOUNDS,
    assert_se2_in_ebm_domain,
    bounds_hash,
    bounds_meta,
    project_control_xy,
    project_delta_to_bounds,
    se2_in_bounds,
    xy_in_bounds,
)
from new_experiment.core.proposal import (
    ProposalWeights,
    _assert_fixed_endpoints_in_domain,
    _project_u_to_domain,
    langevin_search,
)
from new_experiment.datasets.audit_domain import audit_common_pool, audit_result_jsonl
from new_experiment.datasets.build_optimization_cohorts import _bank_ok


def test_bounds_hash_stable():
    assert bounds_hash("ebm") == bounds_hash("ebm")
    assert bounds_hash("ebm") != bounds_hash("sampling")
    m = bounds_meta()
    assert m["bounds_hash"] == bounds_hash("ebm")
    assert m["ebm_hard_bounds"] == EBM_HARD_BOUNDS
    assert m["opt_sampling_bounds"] == OPT_SAMPLING_BOUNDS


def test_yaw_not_used_for_ood():
    se2 = np.array([[0.0, 0.5, 1e6], [0.1, 0.6, -1e6]], dtype=np.float64)
    assert se2_in_bounds(se2)


def test_goal_reject_and_assert():
    bad = np.array([[0.0, 0.5, 0.0], [0.9, 0.5, 0.0]], dtype=np.float64)
    assert not se2_in_bounds(bad)
    raised = False
    try:
        assert_se2_in_ebm_domain(bad, name="goal")
    except AssertionError:
        raised = True
    assert raised


def test_full_spline_reject():
    se2 = np.zeros((20, 3), dtype=np.float64)
    se2[:, 1] = 0.5
    se2[10, 0] = 0.75
    assert not se2_in_bounds(se2)


def test_project_control_keeps_endpoints():
    ctrl = np.array([
        [-0.65, 0.2, 0.0],
        [1.0, 2.0, 0.1],
        [0.65, 0.9, 0.2],
    ], dtype=np.float64)
    free = np.array([False, True, False])
    out = project_control_xy(ctrl, free_mask=free)
    assert np.allclose(out[0], ctrl[0])
    assert np.allclose(out[-1], ctrl[-1])
    assert out[1, 0] <= EBM_HARD_BOUNDS["x_max"] + 1e-12
    assert out[1, 1] <= EBM_HARD_BOUNDS["y_max"] + 1e-12


def test_project_delta_and_u():
    c0 = np.zeros((5, 3), dtype=np.float64)
    c0[:, 1] = 0.5
    c0[0, 0], c0[-1, 0] = -0.2, 0.2
    mask = np.array([False, True, True, True, False])
    d = np.array([[2.0, 0.0, 0.0], [0.0, 3.0, 0.0], [-2.0, 0.0, 0.0]], dtype=np.float64)
    d_p = project_delta_to_bounds(c0, d, mask)
    ctrl = c0.copy()
    ctrl[mask] = c0[mask] + d_p
    assert xy_in_bounds(ctrl[mask, :2]).all()
    u = torch.as_tensor(d / 0.05, dtype=torch.float64)
    scale = torch.tensor([0.05, 0.05, 0.3], dtype=torch.float64)
    c0_t = torch.as_tensor(c0, dtype=torch.float64)
    u_p = _project_u_to_domain(u, scale, c0_t, mask)
    d2 = (u_p * scale).numpy()
    assert np.allclose(d2[:, :2], d_p[:, :2], atol=1e-9)


def test_fixed_endpoint_failure():
    c0 = torch.tensor([[0.9, 0.5, 0.0], [0.0, 0.5, 0.0], [0.1, 0.5, 0.0]], dtype=torch.float64)
    raised = False
    try:
        _assert_fixed_endpoints_in_domain(c0)
    except AssertionError:
        raised = True
    assert raised


def test_projected_langevin_stays_in_domain():
    from new_experiment.core.mode_index import ModeIndex, action_matrix

    n = 7
    c0 = torch.zeros(n, 3, dtype=torch.float64)
    c0[:, 1] = 0.5
    c0[0, 0], c0[-1, 0] = -0.3, 0.3
    mask = np.zeros(n, dtype=bool)
    mask[1:-1] = True
    mi = ModeIndex(num_grasps=1, num_families=8)
    A = action_matrix(mi, 1.0, 1.0, dtype=torch.float64)

    def cost_fn(p_bar):
        return torch.zeros(p_bar.shape[0], mi.num_modes, dtype=torch.float64)

    w = ProposalWeights(lambda_sdp=0.0, lambda_pos=1.0, lambda_btl=0.0, lambda_dev=0.0)
    rkw = dict(target_step_xy=0.05, target_step_theta=0.2, min_waypoints=8, max_waypoints=40)
    res = langevin_search(
        c0, mask, cost_fn, A, w,
        num_steps=5, lr=0.5, noise_std=0.5,
        resample_kwargs=rkw, degree=3,
        seed=0, init_perturb_std=2.0,
        opt_scale_xy=0.2, opt_scale_theta=0.5,
        mode_index=mi,
    )
    assert se2_in_bounds(res.se2)


def test_bounds_hash_resume_rejection():
    """Different bounds_hash must not be treated as compatible."""
    a = {"bounds_hash": bounds_hash("ebm")}
    b = {"bounds_hash": "deadbeefdeadbeef"}
    assert a["bounds_hash"] != b["bounds_hash"]


def test_audit_rejects_missing_hash_and_incomplete_pool():
    with tempfile.TemporaryDirectory() as td:
        pool = Path(td)
        (pool / "task_ids.json").write_text(json.dumps({"task_ids": ["t0"]}))
        (pool / "t0.json").write_text(json.dumps({
            "task_id": "t0",
            "candidates": [{"candidate_id": "c0", "se2": [[0.0, 0.5, 0.0]]}],
        }))
        report = audit_common_pool(pool, expected_tasks=1)
        assert not report["ok"]
        assert report["hash_mismatch"]


def test_result_audit_checks_saved_trajectories_and_provenance():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        traj = root / "trajectory.npz"
        se2 = np.array([[0.0, 0.5, 0.0], [0.1, 0.6, 0.0]])
        np.savez_compressed(traj, initial_se2=se2, final_se2=se2)
        row = {
            "task_id": "t0", "method": "m", "seed": 0, "split": "test",
            "bounds_hash": bounds_hash("ebm"), "config_hash": "cfg",
            "cohort_hash": "cohort", "e02_scale_hash": "scale",
            "cal_knobs_hash": "knobs", "trajectory_file": traj.name,
        }
        path = root / "rows.jsonl"
        path.write_text(json.dumps(row) + "\n")
        assert audit_result_jsonl(path, expected_rows=1)["ok"]
        row["bounds_hash"] = None
        path.write_text(json.dumps(row) + "\n")
        assert not audit_result_jsonl(path, expected_rows=1)["ok"]


def test_bank_reuse_requires_matching_provenance():
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "bank.json"
        candidate = {
            "candidate_id": "c0",
            "bounds_hash": bounds_hash("ebm"),
            "se2": [[0.0, 0.5, 0.0]],
        }
        path.write_text(json.dumps({
            "bounds_hash": bounds_hash("ebm"),
            "config_hash": "cfg",
            "parent_hash": "parent",
            "candidates": [candidate],
            "fails": [],
        }))
        assert _bank_ok(path, config_hash="cfg", parent_hash="parent")
        assert not _bank_ok(path, config_hash="old", parent_hash="parent")
