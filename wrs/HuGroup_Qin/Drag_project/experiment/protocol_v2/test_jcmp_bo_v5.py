"""Unit tests for J_cmp naming, Stage-1 proxies, and v5 search spaces."""
from __future__ import annotations

import numpy as np
import torch

from experiment.protocol_v2.bo_objectives import (
    SurrogateOutcome,
    TaskOutcome,
    bo_objective_fc_verified,
    bo_proxy_stage1_fc,
    bo_proxy_stage1_fp,
    FixedScales,
)
from experiment.protocol_v2.bo_v5 import (
    CASE_SEARCH_SPACE_V5,
    CASE_FIXED_NUISANCE_V5,
    params_fingerprint,
    sample_weights_v5,
)
from experiment.protocol_v2.bspline import j_cmp
from experiment.protocol_v2.proposal import (
    ComponentScales,
    ProposalWeights,
    compute_j_pr,
    make_proposal_weights,
)
from experiment.protocol_v2.selection import Candidate, select_connectivity


def test_j_cmp_zero_on_reference_and_penalizes_loop():
    t = torch.linspace(0.0, 1.0, 20)
    reference = torch.stack([t, 0.2 + 0.2 * t, 0.0 * t], dim=-1)
    same = reference.clone()
    assert float(j_cmp(same, reference)) < 1e-8

    loop = reference.clone()
    mid = slice(6, 14)
    loop[mid, 0] = reference[mid, 0] + 0.15 * torch.sin(torch.linspace(0, 4 * np.pi, mid.stop - mid.start))
    loop[mid, 1] = reference[mid, 1] + 0.15 * torch.cos(torch.linspace(0, 4 * np.pi, mid.stop - mid.start))
    assert float(j_cmp(loop, reference)) > 0.05
    print("PASS  test_j_cmp_zero_on_reference_and_penalizes_loop")


def test_proposal_weights_lambda_cmp_alias():
    w = make_proposal_weights(
        lambda_sdp=1.0, lambda_pos=1.0, lambda_btl=0.0, lambda_dev=0.2, lambda_geo=0.1,
        lambda_len=1.0, lambda_cur=1.0,
    )
    assert w.lambda_cmp == 0.1
    assert w.lambda_geo == 0.1
    scales = ComponentScales(1.0, 1.0, 1.0, 0.05, 1.0)
    assert scales.scale_cmp == 1.0
    assert scales.scale_geo == 1.0
    print("PASS  test_proposal_weights_lambda_cmp_alias")


def test_compute_j_pr_includes_j_cmp():
    n_ctrl = 6
    ctrl = torch.tensor(
        np.stack([
            np.linspace(0.0, 0.4, n_ctrl),
            np.linspace(0.3, 0.5, n_ctrl),
            np.linspace(0.0, 0.6, n_ctrl),
        ], axis=1),
        dtype=torch.float64,
    )
    s = np.linspace(0.0, 1.0, 12)
    from experiment.protocol_v2.bspline import evaluate_bspline_torch
    p_bar = evaluate_bspline_torch(ctrl, s)
    # Perturb so complexity is nonzero after artificial loop-like move.
    p_bar = p_bar.clone()
    p_bar[4:8, 0] += 0.08
    p_bar[4:8, 1] -= 0.08

    def local_cost_fn(p):
        return torch.ones(p.shape[0], 4, dtype=p.dtype) * 0.5

    A = torch.ones(4, 4, dtype=torch.float64)
    mask = np.zeros(n_ctrl, dtype=bool)
    mask[1:-1] = True
    delta = torch.zeros(int(mask.sum()), 3, dtype=torch.float64)
    weights = ProposalWeights(
        lambda_sdp=1.0, lambda_pos=1.0, lambda_btl=0.0, lambda_dev=0.0, lambda_cmp=0.25,
        lambda_len=1.0, lambda_cur=1.0,
    )
    j_pr, terms = compute_j_pr(
        p_bar, s, local_cost_fn, A, ctrl, delta, weights,
        interior_free_mask=mask,
    )
    assert terms.j_cmp >= 0.0
    assert abs(float(j_pr) - (terms.weighted_sdp + terms.weighted_pos + terms.weighted_cmp)) < 1e-8
    print("PASS  test_compute_j_pr_includes_j_cmp")


def test_fc_selection_uses_q_fc():
    omega = [
        Candidate("a", j_shgdp=1.0, dev=0.2, hard_pass=True, j_cmp=5.0),
        Candidate("b", j_shgdp=1.1, dev=0.1, hard_pass=True, j_cmp=0.0),
    ]
    # Q_FC(a)=1+0.1*5=1.5, Q_FC(b)=1.1 → select b despite slightly worse J.
    sel = select_connectivity(omega, use_q_fc=True, gamma_cmp=0.1)
    assert sel.ok and sel.selected.candidate_id == "b"
    print("PASS  test_fc_selection_uses_q_fc")


def test_stage1_proxy_independent_of_trial_weights():
    outs = [
        SurrogateOutcome("t0", connectivity=10.0, connectivity0=12.0, dev=0.01, j_cmp=0.0, improved=True),
        SurrogateOutcome("t1", connectivity=11.0, connectivity0=12.0, dev=0.02, j_cmp=0.2, improved=True),
    ]
    fp = bo_proxy_stage1_fp(outs)
    fc = bo_proxy_stage1_fc(outs, scales=FixedScales(j_scale=10.0, dev_scale=0.05))
    assert np.isfinite(fp) and fp < 1.0
    assert np.isfinite(fc)
    print("PASS  test_stage1_proxy_independent_of_trial_weights")


def test_v5_search_spaces_case_specific():
    assert "lambda_dev" in CASE_SEARCH_SPACE_V5["feasible_preserve"]
    assert "lambda_cmp" not in CASE_SEARCH_SPACE_V5["feasible_preserve"]
    assert "lambda_cmp" in CASE_SEARCH_SPACE_V5["feasible_connectivity"]
    assert "lambda_dev" not in CASE_SEARCH_SPACE_V5["feasible_connectivity"]
    assert CASE_FIXED_NUISANCE_V5["feasible_preserve"]["lambda_cmp"] == 0.0
    assert CASE_FIXED_NUISANCE_V5["feasible_connectivity"]["lambda_dev"] == 0.0
    assert CASE_FIXED_NUISANCE_V5["feasible_connectivity"]["lambda_len"] == 1.0

    class _Trial:
        def __init__(self):
            self.user_attrs = {}
            self._i = 0

        def suggest_int(self, name, low, high):
            self._i += 1
            return low

        def set_user_attr(self, name, value):
            self.user_attrs[name] = value

    w, noise, lr = sample_weights_v5(_Trial(), "feasible_connectivity")
    assert w.lambda_dev == 0.0
    assert w.lambda_cmp > 0.0
    assert w.lambda_len == 1.0 and w.lambda_cur == 1.0
    assert noise >= 0.0 and lr == 0.02
    assert params_fingerprint({"lambda_sdp": 1, "lambda_pos": 1, "lambda_dev": 0, "lambda_cmp": 0.1, "noise_std": 0}) == (
        1.0, 1.0, 0.0, 0.1, 0.0,
    )
    print("PASS  test_v5_search_spaces_case_specific")


def test_fc_verified_objective_uses_j_cmp():
    scales = FixedScales(j_scale=2.0, dev_scale=0.05)
    low = [
        TaskOutcome("a", True, 2.0, 0.01, False, j_cmp=0.0),
        TaskOutcome("b", True, 2.0, 0.01, False, j_cmp=0.0),
    ]
    high = [
        TaskOutcome("a", True, 2.0, 0.01, False, j_cmp=4.0),
        TaskOutcome("b", True, 2.0, 0.01, False, j_cmp=4.0),
    ]
    assert bo_objective_fc_verified(low, scales) < bo_objective_fc_verified(high, scales)
    print("PASS  test_fc_verified_objective_uses_j_cmp")


if __name__ == "__main__":
    test_j_cmp_zero_on_reference_and_penalizes_loop()
    test_proposal_weights_lambda_cmp_alias()
    test_compute_j_pr_includes_j_cmp()
    test_fc_selection_uses_q_fc()
    test_stage1_proxy_independent_of_trial_weights()
    test_v5_search_spaces_case_specific()
    test_fc_verified_objective_uses_j_cmp()
    print("ALL PASS")
