"""Unit tests for hard-oracle pilot helpers (no WRS)."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from new_experiment.experiments.hard_oracle_pilot.common import (
    E04_PILOT_METHODS,
    E05_PILOT_METHODS,
    build_front_curve,
    first_pass_from_hard_cands,
    first_pass_from_iterations,
    freeze_bmax_from_lambda_pool,
    load_nested_validate_ids,
    make_dbs_ref,
    project_ctrl_to_bmax,
    recovery_checkpoints,
)
from new_experiment.paths import NEW_EXPERIMENT_ROOT


def test_methods_isolated_from_formal():
    assert "cma_es_hard_oracle" in E04_PILOT_METHODS
    assert "cma_es_hard_repair_oracle" in E05_PILOT_METHODS
    assert len(E04_PILOT_METHODS) == 3
    assert len(E05_PILOT_METHODS) == 3


def test_load_nested_validate_ids():
    man = NEW_EXPERIMENT_ROOT / "experiments/cal_joint/results_e04_pareto_cal/cal_task_split.json"
    e04 = load_nested_validate_ids(man, "e04")
    e05 = load_nested_validate_ids(man, "e05")
    assert len(e04) == 10 and len(e05) == 10
    assert e04 != e05


def test_freeze_bmax_from_lambda_pool(tmp_path: Path):
    pool = NEW_EXPERIMENT_ROOT / "experiments/cal_joint/results_e04_pareto_cal/lambda_pool"
    out = freeze_bmax_from_lambda_pool(pool, out_path=tmp_path / "bmax.json")
    assert out["b_max"] > 0.0
    assert out["n_j_dev"] > 0
    assert (tmp_path / "bmax.json").is_file()


def test_project_ctrl_to_bmax():
    n = 5
    ctrl0 = np.zeros((n, 3), dtype=np.float64)
    ctrl0[:, 1] = 0.5
    mask = np.zeros(n, dtype=bool)
    mask[1:-1] = True
    ctrl = ctrl0.copy()
    ctrl[mask, 0] += 0.2
    dbs = make_dbs_ref(ctrl0, degree=3, r_theta=1.0)
    out, dev, projected = project_ctrl_to_bmax(
        ctrl, ctrl0, interior_mask=mask, b_max=1e-6,
        degree=3, r_theta=1.0, dbs_ref=dbs,
    )
    assert projected
    assert dev <= 1e-6 + 1e-9
    assert np.allclose(out[0], ctrl0[0]) and np.allclose(out[-1], ctrl0[-1])


def test_recovery_checkpoints_carry_forward():
    ck = recovery_checkpoints(
        first_pass_call=7,
        budgets=(5, 10, 15),
        final={"c_star": 0.0, "j_shgdp": 1.2},
    )
    assert ck["5"]["recovered"] is False
    assert ck["10"]["recovered"] is True and ck["10"]["first_pass_call"] == 7
    assert ck["15"]["recovered"] is True and ck["15"]["c_star"] == 0.0


def test_first_pass_helpers():
    its = [
        SimpleNamespace(n_verified=5, n_hard_pass=0, rebase_reason=None),
        SimpleNamespace(n_verified=5, n_hard_pass=1, rebase_reason="hard_pass"),
    ]
    assert first_pass_from_iterations(its) == 10
    cands = [
        SimpleNamespace(finite=False, hres=SimpleNamespace(hard_pass=False)),
        SimpleNamespace(finite=True, hres=SimpleNamespace(hard_pass=True)),
    ]
    assert first_pass_from_hard_cands(cands) == 2


def test_build_front_curve_respects_bmax():
    verified = [
        {"candidate_id": "a", "hard_pass": True, "j_dev": 0.1, "c_star": 1.0, "j_shgdp": 5.0},
        {"candidate_id": "b", "hard_pass": True, "j_dev": 1.0, "c_star": 0.0, "j_shgdp": 9.0},
        {"candidate_id": "tau0", "hard_pass": True, "j_dev": 0.0, "c_star": 2.0, "j_shgdp": 8.0},
    ]
    curve = build_front_curve(verified, b_max=0.2, c_star0=2.0, j0=8.0)
    assert max(curve["B"]) <= 0.2 + 1e-12
    assert curve["selected_at_bmax"]["candidate_id"] == "a"
