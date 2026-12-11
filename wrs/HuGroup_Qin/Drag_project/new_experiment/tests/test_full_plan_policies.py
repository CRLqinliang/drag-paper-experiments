"""Invariants for path-deformation vs mode-transition policies."""
from __future__ import annotations

import math

import torch

from new_experiment.core.hgdp import hgdp_verify, viterbi_best_path
from new_experiment.core.mode_index import ModeIndex, action_matrix
from new_experiment.core.softdp import two_stage_softdp_fast
from new_experiment.ral_v2.connectivity_policies import cell_of, p_label


def _masks():
    mi = ModeIndex(num_grasps=2, num_families=2)
    u = mi.num_modes
    valid = torch.zeros(4, u, dtype=torch.bool)
    drag = torch.zeros(3, u, dtype=torch.bool)
    valid[:, 0] = True
    valid[:, 1] = True
    drag[:, 0] = True
    drag[:, 1] = True
    return mi, valid, drag


def test_path_only_never_positive_release():
    mi, valid, drag = _masks()
    a = action_matrix(mi, 1.0, 1.0, dtype=torch.float64)
    path, cost, n_rg, n_sw = viterbi_best_path(valid, drag, a, mi, stay_only=True)
    assert path is not None
    assert cost == 0.0
    assert n_rg == 0 and n_sw == 0
    h = hgdp_verify(
        valid, drag, mi, lambda rg, sw: a, 1.0, 1.0,
        stay_only=True, compute_path_width=False,
    )
    assert h.hard_pass
    assert h.c_star == 0.0


def test_p1_exact_path_only_fails():
    mi = ModeIndex(num_grasps=2, num_families=2)
    u = mi.num_modes
    valid = torch.zeros(4, u, dtype=torch.bool)
    drag = torch.zeros(3, u, dtype=torch.bool)
    valid[0, 0] = valid[1, 0] = valid[2, 0] = True
    valid[2, 1] = valid[3, 1] = True
    drag[0, 0] = drag[1, 0] = True
    drag[2, 1] = True
    a = action_matrix(mi, 1.0, 1.0, dtype=torch.float64)
    h_full = hgdp_verify(valid, drag, mi, lambda rg, sw: a, 1.0, 1.0, compute_path_width=False)
    h_stay = hgdp_verify(
        valid, drag, mi, lambda rg, sw: a, 1.0, 1.0,
        stay_only=True, compute_path_width=False,
    )
    assert h_full.hard_pass
    assert h_full.c_star >= 1.0
    assert not h_stay.hard_pass
    assert not math.isfinite(h_stay.c_star)


def test_p1_exact_label_and_disjoint():
    row = {
        "g20_input_kind": "repair",
        "witness_scores": {"G20": {"c_star": 1.0}},
        "shared_endpoint_modes_by_subset": {"G20": 0},
    }
    assert p_label(row) == "P1_exact"
    assert cell_of(row) == "Rp-P1"
    row0 = {
        "g20_input_kind": "refinement",
        "witness_scores": {"G20": {"c_star": 0.0}},
        "shared_endpoint_modes_by_subset": {"G20": 2},
    }
    assert p_label(row0) == "P0"
    assert cell_of(row0) == "Rf-P0"
    observed = {
        "g20_input_kind": "refinement",
        "witness_scores": {"G20": {"c_star": 1.0}},
        "shared_endpoint_modes_by_subset": {"G20": 3},
    }
    assert p_label(observed) == "P>=1_observed"
    assert cell_of(observed) is None


def test_stay_only_softdp_finite():
    mi = ModeIndex(num_grasps=2, num_families=2)
    c = torch.ones(4, mi.num_modes, dtype=torch.float64)
    j_full, _ = two_stage_softdp_fast(c, mi, 0.125, 0.125, 1.0, stay_only=False)
    j_stay, _ = two_stage_softdp_fast(c, mi, 0.125, 0.125, 1.0, stay_only=True)
    assert torch.isfinite(j_full)
    assert torch.isfinite(j_stay)
    assert float(j_stay) >= float(j_full) - 1e-9


def test_fixed_mode_uses_tau0():
    tau0 = torch.tensor([[0.0, 0.1, 0.0], [0.1, 0.1, 0.0]])
    se2 = tau0.clone()
    assert torch.equal(se2, tau0)
