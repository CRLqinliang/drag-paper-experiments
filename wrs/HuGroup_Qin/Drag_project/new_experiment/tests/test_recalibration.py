"""Unit tests for E04/E05 recalibration protocol (no WRS runtime)."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from new_experiment.common.cal_hash import e04_knobs_hash, e05_knobs_hash
from new_experiment.common.cal_knobs import (
    DEFAULT_SCALE_FILE,
    E04CalKnobs,
    E05CalKnobs,
    SharedCalConfig,
    e02_scale_hash,
    load_cal_knobs,
    load_shared_cal,
    scales_plan_chains,
    verify_e02_scales,
    weights_for_method,
)
from new_experiment.common.config import load_config
from new_experiment.common.resume import JsonlResume
from new_experiment.core.cmaes_baseline import run_cmaes_surrogate
from new_experiment.experiments.cal_joint.run import (
    E04_GRID,
    E05_GRID,
    _metrics_e04,
    split_tasks,
)
from new_experiment.experiments.e05_infeasible_repair.run import _cma_eval_plan
from new_experiment.paths import NEW_EXPERIMENT_ROOT


def test_equal_weight_objective():
    cfg = load_config(NEW_EXPERIMENT_ROOT / "configs" / "experiment_calibrated.yaml")
    w = weights_for_method("j_esdp", cfg)
    assert w.lambda_sdp == 1.0 and w.lambda_pos == 1.0
    assert w.lambda_dev == 0.0 and w.lambda_best == 0.0
    for m in ("j_pos", "j_esdp_only", "j_best", "j_esdp_without_beta"):
        ww = weights_for_method(m, cfg)
        assert ww.lambda_dev == 0.0


def test_e02_scales_frozen_and_hashed():
    if not Path(DEFAULT_SCALE_FILE).is_file():
        pytest.skip("e02_scales.json not rebuilt yet")
    stats, h = verify_e02_scales(DEFAULT_SCALE_FILE)
    assert h == e02_scale_hash(DEFAULT_SCALE_FILE)
    for k in ("j_pos", "j_esdp", "j_esdp_without_beta", "j_best"):
        assert stats[k]["std"] > 1e-9
    cfg = load_config(NEW_EXPERIMENT_ROOT / "configs" / "experiment_calibrated.yaml")
    shared = load_shared_cal(cfg)
    assert shared.scale_hash == h
    kn4 = load_cal_knobs(cfg, experiment="e04")
    kn5 = load_cal_knobs(cfg, experiment="e05")
    assert kn4.lambda_gen == 0.25 and kn5.lambda_gen == 0.25
    assert kn5.init_scale == 0.0
    assert scales_plan_chains(kn5.scales_plan) == 10


def test_e05_scales_plan_sum_and_grid():
    for kn in E05_GRID:
        assert scales_plan_chains(kn.scales_plan) == 10
    assert len(E04_GRID) == 9 and len(E05_GRID) == 9
    assert _cma_eval_plan(100, ((1.0, 3), (2.0, 3), (3.0, 4))) == [30, 30, 40]


def test_budgets_in_config():
    cfg = load_config(NEW_EXPERIMENT_ROOT / "configs" / "experiment_calibrated.yaml")
    assert cfg.proposal.num_chains == 10
    assert cfg.proposal.shortlist_k == 5
    assert cfg.proposal.num_gradient_steps == 10
    # E04 proposal hard budget K=5; E05 = 3 rounds * K = 15
    assert int(cfg.proposal.shortlist_k) == 5
    assert int(cfg.proposal.shortlist_k) * 3 == 15


def test_cma_surrogate_uses_exact_evaluation_budget():
    pytest.importorskip("cma")
    ctrl0 = np.zeros((5, 3), dtype=np.float64)
    ctrl0[:, 1] = 0.5
    mask = np.array([False, True, True, True, False])

    def score_fn(ctrl):
        return float(np.square(ctrl[mask] - ctrl0[mask]).sum()), ctrl[[0, -1]]

    result = run_cmaes_surrogate(
        ctrl0, interior_mask=mask, score_fn=score_fn,
        budget=20, seed=7, sigma0=0.7,
        opt_scale_xy=0.05, opt_scale_theta=0.3,
    )
    assert result.n_evals == 20
    assert result.popsize >= 4
    assert len(result.candidates) == 20


def test_split_parent_disjoint_no_test():
    pos_p = NEW_EXPERIMENT_ROOT / "datasets/cache/feasible_costly.json"
    fail_p = NEW_EXPERIMENT_ROOT / "datasets/cache/infeasible_repair.json"
    if not pos_p.is_file() or not fail_p.is_file():
        pytest.skip("cohorts not rebuilt yet")
    pos = json.loads(pos_p.read_text())
    fail = json.loads(fail_p.read_text())
    ch = pos["cohort_hash"]
    split = split_tasks(list(pos["calibration"]), list(fail["calibration"]), ch)
    assert len(split["e04"]["screen_task_ids"]) + len(split["e04"]["validate_task_ids"]) == 20
    assert abs(len(split["e04"]["screen_task_ids"]) - 10) <= 1
    assert len(split["e05"]["screen_task_ids"]) == 10
    assert len(split["e05"]["validate_task_ids"]) == 10
    assert not set(split["e04"]["screen_parents"]) & set(split["e04"]["validate_parents"])
    assert not set(split["e05"]["screen_parents"]) & set(split["e05"]["validate_parents"])
    test_ids = {t["task_id"] for t in pos["test"]} | {t["task_id"] for t in fail["test"]}
    for side in ("e04", "e05"):
        assert not set(split[side]["screen_task_ids"]) & test_ids
        assert not set(split[side]["validate_task_ids"]) & test_ids


def test_resume_rejects_scale_hash_change():
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "rows.jsonl"
        ck = JsonlResume(path, ("task_id",), config_hash="c1", resume=False, e02_scale_hash="aaa")
        ck.commit({"task_id": "t0", "config_hash": "c1", "e02_scale_hash": "aaa"})
        ck2 = JsonlResume(path, ("task_id",), config_hash="c1", resume=True, e02_scale_hash="bbb")
        assert not ck2.has("t0")
        assert len(ck2.rows) == 0


def test_e04_metrics_equal_weight_task_seed():
    rows = [
        {"zero_release": True, "final_hard_pass": True, "initial_c_star": 2.0, "final_c_star": 0.0,
         "initial_j_shgdp": 1.0, "final_j_shgdp": 0.5, "runtime_s": 1.0, "task_id": "a", "seed": 0},
        {"zero_release": False, "final_hard_pass": True, "initial_c_star": 2.0, "final_c_star": 1.0,
         "initial_j_shgdp": 1.0, "final_j_shgdp": 0.8, "runtime_s": 1.0, "task_id": "a", "seed": 1},
        {"zero_release": False, "final_hard_pass": False, "initial_c_star": 3.0, "final_c_star": 3.0,
         "initial_j_shgdp": 1.0, "final_j_shgdp": 1.0, "runtime_s": 1.0, "task_id": "b", "seed": 0},
    ]
    m = _metrics_e04(rows)
    assert abs(m["R0_trial"] - 1.0 / 3.0) < 1e-12
    # not best-of-seeds (which would be 1.0 for task a only -> mean 0.5)


def test_random_shortlist_seed_reproducible():
    n, k = 10, 5
    def sample(seed):
        rng = np.random.default_rng(int(seed))
        return tuple(sorted(rng.choice(n, size=k, replace=False).tolist()))
    a = sample(7)
    b = sample(7)
    c = sample(8)
    assert a == b
    # Different seeds need not match; at least not forced equal across many trials
    diffs = sum(1 for s in range(50) if sample(s) != sample(s + 1))
    assert diffs > 0
    # Must be able to include later scales (indices >= 6), not stuck on first two scales
    seen_late = any(any(i >= 6 for i in sample(s)) for s in range(200))
    assert seen_late


def test_missing_cal_block_errors():
    cfg = load_config(NEW_EXPERIMENT_ROOT / "configs" / "experiment_opt.yaml")
    raised = False
    try:
        load_shared_cal(cfg)
    except RuntimeError as e:
        raised = True
        assert "cal.shared missing" in str(e)
    assert raised


def test_knob_hashes_differ_by_regime():
    if not Path(DEFAULT_SCALE_FILE).is_file():
        pytest.skip("e02_scales.json not rebuilt yet")
    shared = SharedCalConfig(lambda_gen=0.25, scale_file=str(DEFAULT_SCALE_FILE), scale_hash=e02_scale_hash())
    h4 = e04_knobs_hash(shared, E04CalKnobs())
    h5 = e05_knobs_hash(shared, E05CalKnobs())
    assert h4 != h5


def test_resume_rejects_bounds_hash_change():
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "rows.jsonl"
        ck = JsonlResume(
            path, ("task_id",), config_hash="c1", resume=False,
            e02_scale_hash="aaa", bounds_hash="b1",
        )
        ck.commit({
            "task_id": "t0", "config_hash": "c1",
            "e02_scale_hash": "aaa", "bounds_hash": "b1",
        })
        ck2 = JsonlResume(
            path, ("task_id",), config_hash="c1", resume=True,
            e02_scale_hash="aaa", bounds_hash="b2",
        )
        assert not ck2.has("t0")


def test_global_task_index_seed_equivalence():
    from new_experiment.experiments.e04_feasible_refinement import run as e04
    from new_experiment.experiments.e05_infeasible_repair import run as e05

    tasks = [{"task_id": f"t{i}"} for i in range(100)]
    full = e04.indexed_task_slice(tasks, 0, None)
    shard_a = e04.indexed_task_slice(tasks, 0, 50)
    shard_b = e04.indexed_task_slice(tasks, 50, 100)
    assert [ti for ti, _ in shard_a] == list(range(50))
    assert [ti for ti, _ in shard_b] == list(range(50, 100))
    assert [ti for ti, _ in shard_a] + [ti for ti, _ in shard_b] == [ti for ti, _ in full]
    # Wrong slice-then-enumerate would restart at 0 and break seed protocol.
    wrong_b = list(enumerate(tasks[50:100]))
    assert [ti for ti, _ in wrong_b][0] == 0
    assert e04.protocol_seed(7, 2, 50) == 7 + 2 + 50
    assert e05.protocol_seed(7, 2, 50) == 7 + 2 + 50 * 17
    assert e04.protocol_seed(7, 2, 50) != e04.protocol_seed(7, 2, 0)


def test_worker_only_and_finalize_summary(tmp_path):
    from new_experiment.experiments.e04_feasible_refinement.run import _write_summary
    from new_experiment.common.config import load_config

    cfg_path = NEW_EXPERIMENT_ROOT / "configs" / "experiment_calibrated.yaml"
    if not cfg_path.is_file():
        pytest.skip("calibrated config missing")
    cfg = load_config(cfg_path)
    rows = []
    for tid in ("t0", "t1"):
        for seed in (0, 1, 2):
            rows.append({
                "task_id": tid, "method": "j_esdp", "seed": seed, "split": "test",
                "zero_release": seed == 0, "final_hard_pass": True,
                "initial_c_star": 2.0, "final_c_star": 0.0 if seed == 0 else 1.0,
                "initial_j_shgdp": 1.0, "final_j_shgdp": 0.5,
                "runtime_proposal": 1.0, "parent_id": tid,
            })
    out = tmp_path / "e04"
    out.mkdir()
    _write_summary(out, rows, ["j_esdp"], cfg, "ch", "ck", "sh", "bh")
    assert (out / "e04_summary.json").is_file()
    assert (out / "e04_rows.csv").is_file()
    summary = json.loads((out / "e04_summary.json").read_text())
    assert summary["by_method"]["j_esdp"]["n_rows"] == 6
    assert summary["by_method"]["j_esdp"]["n_task"] == 2
