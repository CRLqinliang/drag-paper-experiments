"""Equivalence tests for lossless BO performance caches.

Covers TaskContext numeric round-trip, EBM grasp-normalization reuse,
watchdog v4 DB detection, and the intentional IK Q-list cache gate.
"""
from __future__ import annotations

import sqlite3
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from experiment.lib.models.family_aware_adapter import FamilyAwareRuntime
from experiment.pipelines.cli.run_bo_watchdog import _n_complete_v2
from experiment.protocol_v2.bspline import ResampledProposal, build_dbs_reference
from experiment.protocol_v2.hgdp import HgdpResult
from experiment.protocol_v2.mode_index import ModeIndex, action_matrix
from experiment.protocol_v2.repair_v2 import (
    PROTOCOL_VERSION,
    RepairConfig,
    TASK_CONTEXT_CACHE_VERSION,
    USE_POSE_QLIST_CACHE,
    TaskContext,
    load_task_context_numeric,
    save_task_context_numeric,
    shared_context_cache_dir,
    structural_config_fingerprint,
)
from experiment.protocol_v2.proposal import ProposalWeights


def test_shared_context_cache_dir_splits_feasibility():
    root = Path("/tmp/bo_v4_dbs")
    fp = shared_context_cache_dir(root / "feasible_preserve", "feasible_preserve")
    fc = shared_context_cache_dir(root / "feasible_connectivity", "feasible_connectivity")
    ip = shared_context_cache_dir(root / "infeasible_preserve", "infeasible_preserve")
    assert fp == fc
    assert ip != fp
    assert fp.name == "feasible"
    assert ip.name == "infeasible"
    print("PASS  test_shared_context_cache_dir_splits_feasibility")


def test_task_context_numeric_roundtrip():
    cfg = RepairConfig(
        weights=ProposalWeights(
            lambda_sdp=1.0, lambda_pos=0.0, lambda_btl=0.0, lambda_dev=1.0, lambda_cmp=0.0,
        ),
        n_ctrl=6, degree=3, r_theta=1.25,
    )
    ctrl0 = torch.linspace(0.0, 1.0, 18, dtype=torch.float64).reshape(6, 3)
    dbs_ref = build_dbs_reference(ctrl0, degree=3, r_theta=cfg.r_theta, n_quad=32)
    mi = ModeIndex(num_grasps=2, num_families=8)
    A = action_matrix(mi, mu_rg=1.0, mu_sw=1.0, dtype=torch.float64)
    mask = np.zeros(6, dtype=bool)
    mask[1:-1] = True
    ctx = TaskContext(
        task_id="toy_task",
        mode_index=mi,
        action_matrix=A,
        ctrl0=ctrl0,
        resampled0=ResampledProposal(
            se2=np.linspace(0.0, 1.0, 30).reshape(10, 3),
            s_values=np.linspace(0.0, 1.0, 10),
        ),
        initial_result=HgdpResult(
            hard_pass=True, log_s_h=-1.0, log_t_l=-2.0, j_shgdp=0.5,
            n_rg_bar=1.0, n_sw_bar=0.0, best_path=[0, 1],
            n_rg_star=1, n_sw_star=0,
        ),
        initial_hard_pass=True,
        local_cost_fn=lambda p: torch.zeros(p.shape[0], mi.num_modes, dtype=p.dtype),
        interior_mask=mask,
        dbs_ref=dbs_ref,
    )
    fingerprint = structural_config_fingerprint(cfg)
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "toy_task.pt"
        save_task_context_numeric(path, ctx, fingerprint)

        class _FakeRT:
            device = torch.device("cpu")

            def normalize_grasps_raw(self, g):
                return g

        loaded = load_task_context_numeric(
            path,
            fingerprint=fingerprint,
            fa_rt=_FakeRT(),
            grasp_feat_cpu=torch.zeros(4, 10),
            grasp_ids=[0, 1],
            pos0=torch.zeros(3),
            rot0=torch.eye(3),
            h_e=0.0,
            t_e=1.0,
        )
        assert loaded is not None
        assert loaded.task_id == "toy_task"
        assert loaded.initial_hard_pass is True
        assert torch.allclose(loaded.ctrl0, ctrl0)
        assert np.array_equal(loaded.interior_mask, mask)
        assert loaded.dbs_ref is not None
        assert abs(float(loaded.dbs_ref.ell0) - float(dbs_ref.ell0)) < 1e-12
        assert np.array_equal(loaded.dbs_ref.basis_np, dbs_ref.basis_np)

        bad = load_task_context_numeric(
            path,
            fingerprint="deadbeefdeadbeef",
            fa_rt=_FakeRT(),
            grasp_feat_cpu=torch.zeros(4, 10),
            grasp_ids=[0, 1],
            pos0=torch.zeros(3),
            rot0=torch.eye(3),
            h_e=0.0,
            t_e=1.0,
        )
        assert bad is None
    print("PASS  test_task_context_numeric_roundtrip")


def test_ebm_norm_buffers_and_pre_normalized_grasps_match():
    class _DummyModel(torch.nn.Module):
        num_families = 2

        def forward_dense(self, p, grasps):
            # Deterministic energy from normalized inputs.
            return (p.sum(dim=-1, keepdim=True) + grasps.mean(dim=-1)).unsqueeze(-1).expand(-1, -1, 2)

    ns = SimpleNamespace(
        p_mean=np.zeros(9, dtype=np.float32),
        p_std=np.ones(9, dtype=np.float32),
        grasp_mean=np.zeros(4, dtype=np.float32),
        grasp_std=np.ones(4, dtype=np.float32) * 2.0,
    )
    rt = FamilyAwareRuntime(_DummyModel(), ns, torch.device("cpu"))
    p = torch.randn(3, 9, dtype=torch.float32, requires_grad=True)
    grasps_raw = torch.randn(2, 4, dtype=torch.float32)
    e1 = rt.compute_energies_torch(p, grasps_raw, grasps_already_normalized=False)
    grasps_norm = rt.normalize_grasps_raw(grasps_raw)
    e2 = rt.compute_energies_torch(p, grasps_norm, grasps_already_normalized=True)
    assert torch.allclose(e1, e2, atol=0.0, rtol=0.0)
    assert rt._p_mean is not None and rt._g_mean is not None
    g = e2.sum()
    g.backward()
    assert p.grad is not None and torch.isfinite(p.grad).all()
    print("PASS  test_ebm_norm_buffers_and_pre_normalized_grasps_match")


def test_watchdog_prefers_v4_scaled_db():
    with tempfile.TemporaryDirectory() as td:
        out = Path(td)
        case = "feasible_preserve"
        v3 = out / f"{case}_v3_study.db"
        v4 = out / f"{case}_v4_scaled_study.db"
        for db, n_complete in ((v3, 7), (v4, 3)):
            conn = sqlite3.connect(db)
            conn.execute(
                "CREATE TABLE trials (number INTEGER, state TEXT)"
            )
            for i in range(n_complete):
                conn.execute("INSERT INTO trials VALUES (?, ?)", (i, "COMPLETE"))
            conn.execute("INSERT INTO trials VALUES (?, ?)", (n_complete, "RUNNING"))
            conn.commit()
            conn.close()
        assert _n_complete_v2(case, out) == 3
        v4.unlink()
        assert _n_complete_v2(case, out) == 7
    print("PASS  test_watchdog_prefers_v4_scaled_db")


def test_pose_qlist_cache_remains_gated_off():
    # `_collect_Q_all_poses` mutates obj.pos/rotmat across waypoints and may
    # leave robot collision state dirty. Exact-byte per-pose LRU is scaffolded
    # but kept off until a host-specific WRS side-effect equivalence proof.
    assert USE_POSE_QLIST_CACHE is False
    assert PROTOCOL_VERSION == "j_shgdp_prior_v7"
    assert TASK_CONTEXT_CACHE_VERSION == 2
    print("PASS  test_pose_qlist_cache_remains_gated_off")


_ALL_TESTS = [
    test_shared_context_cache_dir_splits_feasibility,
    test_task_context_numeric_roundtrip,
    test_ebm_norm_buffers_and_pre_normalized_grasps_match,
    test_watchdog_prefers_v4_scaled_db,
    test_pose_qlist_cache_remains_gated_off,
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
