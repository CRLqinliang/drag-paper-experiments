"""Flat stay/release prior, spectrum, and structured/dense SoftDP equivalence."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from new_experiment.core.hgdp import log_s_h, log_s_h_by_release
from new_experiment.core.hgdp_spectrum import log_w_by_rs, s_h_from_log_w
from new_experiment.core.mode_index import ModeIndex
from new_experiment.core.softdp import two_stage_softdp_fast, two_stage_softdp_prior
from new_experiment.core.transition_prior import (
    check_row_normalized,
    layer_prior,
    layer_probabilities,
    log_init_prior,
    log_release_edge,
    log_transition_matrix,
    num_release_layers,
    prior_lambdas,
    prior_spec,
    release_count_zero_probability,
)


def test_prior_lambdas_sum_only():
    lam_rg, lam_sw = prior_lambdas(1.0)
    assert abs(lam_rg + lam_sw - 1.0) < 1e-12
    spec = prior_spec(0.25)
    assert spec["kind"] == "flat_stay_release"
    assert spec["version"] == "v1"
    assert spec["Lambda"] == 0.25


def test_split_ignored_same_lambda():
    mi = ModeIndex(num_grasps=2, num_families=2)
    a = layer_probabilities(0.25, 0.0, mi, 4)
    b = layer_probabilities(0.1, 0.15, mi, 4)
    c = layer_prior(0.25, mi, 4)
    assert abs(a.p_stay - b.p_stay) < 1e-12
    assert abs(a.p_rel - c.p_rel) < 1e-12
    assert abs(a.p_stay - math.exp(-0.25 / 4.0)) < 1e-12


def test_boundaries():
    mi_u1 = ModeIndex(num_grasps=1, num_families=1)
    p0 = layer_prior(0.25, mi_u1, 3)
    assert p0.p_stay == 1.0 and p0.p_rel == 0.0 and p0.n_rel == 0
    log_t = log_transition_matrix(mi_u1, p0)
    assert check_row_normalized(log_t)
    assert abs(float(log_t[0, 0])) < 1e-12

    mi = ModeIndex(num_grasps=2, num_families=2)
    p_m0 = layer_prior(0.25, mi, 0)
    assert p_m0.p_stay == 1.0 and release_count_zero_probability(p_m0) == 1.0

    p_k1 = layer_prior(0.25, ModeIndex(num_grasps=1, num_families=3), 4)
    assert p_k1.n_rg == 0 and p_k1.n_rel == 2
    assert check_row_normalized(log_transition_matrix(ModeIndex(num_grasps=1, num_families=3), p_k1))

    p_b1 = layer_prior(0.25, ModeIndex(num_grasps=3, num_families=1), 4)
    assert p_b1.n_sw == 0 and p_b1.n_rel == 2
    assert check_row_normalized(log_transition_matrix(ModeIndex(num_grasps=3, num_families=1), p_b1))


def test_row_norm_and_zero_release():
    mi = ModeIndex(num_grasps=2, num_families=3)
    prior = layer_prior(0.25, mi, 5)
    log_t = log_transition_matrix(mi, prior)
    assert check_row_normalized(log_t)
    assert abs(release_count_zero_probability(prior) - math.exp(-0.25)) < 1e-12
    off = log_t[~torch.eye(mi.num_modes, dtype=torch.bool)]
    assert torch.allclose(off, torch.full_like(off, log_release_edge(prior)))


def test_same_release_count_equal_weight():
    mi = ModeIndex(num_grasps=2, num_families=2)
    prior = layer_prior(1.0, mi, 3)
    log_t = log_transition_matrix(mi, prior)
    log_init = log_init_prior(mi.num_modes)
    stay = float(log_t[0, 0])
    rel = float(log_t[0, 1])
    # two paths with one release each
    w1 = log_init + rel + stay + stay
    w2 = log_init + stay + rel + stay
    assert abs(w1 - w2) < 1e-12


def _toy_masks():
    mi = ModeIndex(num_grasps=2, num_families=2)
    U = mi.num_modes
    L_plus_1 = 4
    valid = torch.ones(L_plus_1, U, dtype=torch.bool)
    drag = torch.ones(L_plus_1 - 1, U, dtype=torch.bool)
    valid[2, 3] = False
    drag[1, 0] = False
    return mi, valid, drag


def test_log_w_matches_1d_collapse_and_log_s_h():
    mi, valid, drag = _toy_masks()
    L_plus_1 = valid.shape[0]
    m = num_release_layers(L_plus_1)
    prior = layer_prior(1.0, mi, m)
    log_t = log_transition_matrix(mi, prior, dtype=torch.float64)
    log_init = log_init_prior(mi.num_modes)

    ref_log_s = float(log_s_h(valid, drag, log_t, log_init).item())
    ref_by_k = log_s_h_by_release(valid, drag, log_t, log_init, mode_index=mi, max_k=m)

    log_w = log_w_by_rs(valid, drag, mi, max_r=m, max_s=m)
    score = s_h_from_log_w(log_w, prior, mi.num_modes)
    assert math.isfinite(score.log_s_h)
    assert abs(score.log_s_h - ref_log_s) < 1e-6

    s_by_k = np.zeros(m + 1, dtype=np.float64)
    for r in range(log_w.shape[0]):
        for s in range(log_w.shape[1]):
            k = r + s
            if k <= m:
                s_by_k[k] += score.s_h_rs[r, s]
    for k, ref in enumerate(ref_by_k):
        if not math.isfinite(ref):
            assert s_by_k[k] < 1e-12
        else:
            assert abs(s_by_k[k] - math.exp(ref)) < 1e-6


def test_structured_matches_dense_softdp():
    rng = torch.Generator().manual_seed(0)
    for k, b, l1 in ((1, 1, 3), (1, 3, 4), (3, 1, 4), (2, 2, 5)):
        mi = ModeIndex(num_grasps=k, num_families=b)
        c = torch.rand(l1, mi.num_modes, dtype=torch.float64, generator=rng)
        j_s, f_s = two_stage_softdp_fast(c, mi, 0.25, 0.0, 1.0)
        j_d, f_d = two_stage_softdp_prior(c, mi, 0.1, 0.15, 1.0)
        assert torch.allclose(j_s, j_d, atol=1e-8, rtol=1e-8)
        assert torch.allclose(f_s, f_d, atol=1e-8, rtol=1e-8)


if __name__ == "__main__":
    test_prior_lambdas_sum_only()
    test_split_ignored_same_lambda()
    test_boundaries()
    test_row_norm_and_zero_release()
    test_same_release_count_equal_weight()
    test_log_w_matches_1d_collapse_and_log_s_h()
    test_structured_matches_dense_softdp()
    print("ok")
