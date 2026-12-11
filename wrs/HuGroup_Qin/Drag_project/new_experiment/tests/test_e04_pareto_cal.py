"""Unit tests for E04 Pareto Langevin / lambda_pos calibration (no WRS)."""
from __future__ import annotations

import numpy as np
import torch

from new_experiment.common.cal_hash import e04_knobs_hash
from new_experiment.common.cal_knobs import (
    E04_SHORTLIST_K,
    E04_SOFT_EVALS,
    E04CalKnobs,
    SharedCalConfig,
    e04_to_yaml,
    load_e04_knobs,
    weights_for_method,
)
from new_experiment.common.config import load_config
from new_experiment.core.pareto_utils import ObjectivePoint, select_nsga2
from new_experiment.core.proposal import ProposalWeights, langevin_search
from new_experiment.experiments.cal_joint.e04_pareto_lib import (
    j_pr_from_z,
    oracle_front_coverage,
    rank_lambda_metrics,
)
from new_experiment.paths import NEW_EXPERIMENT_ROOT


def _toy_cost(p_bar: torch.Tensor) -> torch.Tensor:
    # [L+1, U=4] finite and differentiable in p_bar
    L = int(p_bar.shape[0])
    base = 0.2 + 0.01 * torch.arange(4, dtype=torch.float64)
    return base.unsqueeze(0).expand(L, -1) + 0.05 * p_bar[:, :1].abs()


def test_langevin_exposes_grad_plus_final_states():
    ctrl0 = torch.zeros(5, 3, dtype=torch.float64)
    ctrl0[:, 0] = 0.1
    ctrl0[:, 1] = torch.linspace(0.25, 0.55, 5)
    mask = np.array([False, True, True, True, False])
    A = torch.eye(4, dtype=torch.float64)
    w = ProposalWeights(
        lambda_sdp=0.0, lambda_pos=1.0, lambda_btl=0.0, lambda_dev=0.0,
        lambda_cmp=0.0, lambda_ctl=0.0, lambda_best=0.0,
        t_s=1.0, t_p=1.0, t_b=0.3,
    )
    out = langevin_search(
        ctrl0, mask, _toy_cost, A, w,
        num_steps=10, lr=0.01, noise_std=0.0,
        resample_kwargs=dict(target_step_xy=0.05, target_step_theta=0.2, min_waypoints=8, max_waypoints=40),
        seed=0, return_all_states=True, chain_id=3,
        opt_scale_xy=0.05, opt_scale_theta=0.3, init_perturb_std=0.05,
    )
    assert out.num_gradient_evaluations == 10
    assert len(out.states) == 11
    assert sum(1 for s in out.states if not s.is_final_forward) == 10
    assert out.states[-1].is_final_forward
    assert out.states[-1].candidate_id == "c3_s10_f"
    assert all(np.isfinite(s.j_pr) and np.isfinite(s.j_dev) for s in out.states)
    assert out.states[-1].se2.shape[1] == 3
    assert 10 * len(out.states) == 110


def test_nsga2_unique_k20():
    pts = []
    for i in range(50):
        pts.append(ObjectivePoint(
            config_id=f"a{i}", f1=float(i % 7), f2=float(i // 7),
            meta={"fingerprint": f"fp{i % 30}"},  # duplicates
        ))
    sel = select_nsga2(pts, 20, dedupe=True)
    assert len(sel) <= 20
    fps = [p.meta["fingerprint"] for p in sel]
    assert len(fps) == len(set(fps))
    sel2 = select_nsga2(pts, 20, dedupe=True)
    assert [p.config_id for p in sel] == [p.config_id for p in sel2]


def test_lambda_offline_rescore_and_rank():
    pool = []
    for i in range(30):
        pool.append({
            "candidate_id": f"c{i}" if i else "tau0",
            "fingerprint": f"f{i}",
            "j_esdp_z": float(i) * 0.1,
            "j_pos_z": float((30 - i) * 0.05),
            "j_dev": float(i) * 0.01,
            "c_star": float(i % 3),
            "j_shgdp": float(10 - i % 5),
            "hard_pass": True,
        })
    assert abs(j_pr_from_z(1.0, 2.0, 0.5) - 2.0) < 1e-12
    m0 = oracle_front_coverage(pool, 0.0, k=E04_SHORTLIST_K)
    m1 = oracle_front_coverage(pool, 1.0, k=E04_SHORTLIST_K)
    assert 0.0 <= m0["coverage"] <= 1.0
    assert 0.0 <= m1["coverage"] <= 1.0
    rows = []
    for lam in (0.0, 0.25, 1.0, 2.0):
        for t in range(3):
            r = oracle_front_coverage(pool, lam, k=E04_SHORTLIST_K)
            r["task_id"] = f"t{t}"
            rows.append(r)
    ranked = rank_lambda_metrics(rows)
    assert all(r["lambda_pos"] > 0 for r in ranked)
    assert ranked[0]["lambda_pos"] in (0.25, 1.0, 2.0)


def test_e04_knobs_protocol_and_weights():
    cfg = load_config(NEW_EXPERIMENT_ROOT / "configs" / "experiment_calibrated.yaml")
    assert load_e04_knobs(cfg).shortlist_k == 10
    kn = E04CalKnobs(lambda_pos=0.25, shortlist_k=10, num_chains=10, num_gradient_steps=10)
    assert kn.shortlist_k == E04_SHORTLIST_K
    assert E04_SOFT_EVALS == 110
    shared = SharedCalConfig(lambda_gen=0.25, scale_file="x", scale_hash="h")
    h1 = e04_knobs_hash(shared, kn)
    h2 = e04_knobs_hash(shared, E04CalKnobs(lambda_pos=0.5))
    assert h1 != h2
    from new_experiment.common.cal_knobs import CalKnobs
    flat = CalKnobs(experiment="e04", lambda_pos=0.25)
    w = weights_for_method("j_esdp", cfg, flat)
    assert w.lambda_sdp == 1.0 and abs(w.lambda_pos - 0.25) < 1e-12
    w_pos = weights_for_method("j_pos", cfg, flat)
    assert w_pos.lambda_pos == 1.0 and w_pos.lambda_sdp == 0.0
    # E05 path keeps unit full weights
    flat5 = CalKnobs(experiment="e05", lambda_pos=0.25)
    w5 = weights_for_method("j_esdp", cfg, flat5)
    assert w5.lambda_pos == 1.0
    y = e04_to_yaml(kn)
    assert y["shortlist_k"] == 10 and y["lambda_pos"] == 0.25


def test_e05_budget_unchanged_in_calibrated_config():
    cfg = load_config(NEW_EXPERIMENT_ROOT / "configs" / "experiment_calibrated.yaml")
    assert cfg.proposal.shortlist_k == 5
    assert cfg.proposal.num_chains == 10
    assert cfg.proposal.num_gradient_steps == 10
