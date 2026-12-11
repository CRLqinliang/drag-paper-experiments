"""Unit tests for formal E04 Pareto protocol (no WRS)."""
from __future__ import annotations

import numpy as np

from new_experiment.common.cal_knobs import E04_SHORTLIST_K, E04_SOFT_EVALS, load_e04_knobs
from new_experiment.common.config import load_config
from new_experiment.core.cmaes_baseline import run_cmaes_surrogate_fixed110
from new_experiment.core.pareto_utils import ObjectivePoint, select_nsga2
from new_experiment.experiments.cal_joint.e04_pareto_lib import select_under_budget
from new_experiment.experiments.e04_feasible_refinement.run import DEFAULT_METHODS, PROTOCOL_VERSION
from new_experiment.paths import NEW_EXPERIMENT_ROOT


def test_formal_defaults_and_budgets():
    assert E04_SOFT_EVALS == 110
    assert E04_SHORTLIST_K == 10
    assert PROTOCOL_VERSION.startswith("e04_pareto_formal")
    assert "cma_es_surrogate" in DEFAULT_METHODS
    assert "cma_es" not in DEFAULT_METHODS
    assert "initial" not in DEFAULT_METHODS
    assert len(DEFAULT_METHODS) == 7
    cfg = load_config(NEW_EXPERIMENT_ROOT / "configs" / "experiment_calibrated.yaml")
    kn = load_e04_knobs(cfg)
    assert kn.shortlist_k == 10
    assert cfg.proposal.shortlist_k == 5  # E05 unchanged


def test_cma_fixed110_budget():
    n_int = 4
    ctrl0 = np.zeros((n_int + 2, 3), dtype=np.float64)
    ctrl0[:, 1] = 0.5  # inside EBM y-band
    mask = np.zeros(n_int + 2, dtype=bool)
    mask[1:-1] = True

    def score_fn(ctrl):
        j = float(np.sum((ctrl[mask] - ctrl0[mask]) ** 2))
        return j, j, ctrl.copy()

    out = run_cmaes_surrogate_fixed110(
        ctrl0, interior_mask=mask, score_fn=score_fn,
        seed=0, sigma0=0.3, opt_scale_xy=0.05, opt_scale_theta=0.3,
        popsize=10, n_updates=10,
    )
    assert out.n_evals == 110
    assert out.popsize == 10
    assert len(out.candidates) == 110
    assert all(np.isfinite(c.score) and np.isfinite(c.j_dev) for c in out.candidates)


def test_nsga_shortlist_and_budget_select():
    pts = [
        ObjectivePoint(config_id=f"c{i}", f1=float(i), f2=float(10 - i), meta={"fingerprint": f"f{i}"})
        for i in range(30)
    ]
    short = select_nsga2(pts, 10, dedupe=True)
    assert len(short) == 10
    verified = [
        {"candidate_id": "a", "c_star": 1.0, "j_shgdp": 5.0, "j_dev": 0.1, "hard_pass": True},
        {"candidate_id": "b", "c_star": 0.0, "j_shgdp": 9.0, "j_dev": 0.5, "hard_pass": True},
        {"candidate_id": "tau0", "c_star": 2.0, "j_shgdp": 8.0, "j_dev": 0.0, "hard_pass": True},
    ]
    assert select_under_budget(verified, 0.0)["candidate_id"] == "tau0"
    assert select_under_budget(verified, 0.2)["candidate_id"] == "a"
    assert select_under_budget(verified, 1.0)["candidate_id"] == "b"
