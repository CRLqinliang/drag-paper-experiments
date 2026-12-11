"""Gates for RAL v2 nested grasps, gamma_e cost, and stretch."""
from __future__ import annotations

import math

import numpy as np
import torch

from new_experiment.common.config import load_config
from new_experiment.common.pool_utils import make_repair_config
from new_experiment.core.bspline import path_self_intersects_xy
from new_experiment.core.ebm_cost import mode_cost
from new_experiment.core.selection import Candidate, select_hard_output
from new_experiment.paths import NEW_EXPERIMENT_ROOT, ensure_pythonpath
from new_experiment.ral_v2.grasp_manifest import build_grasp_manifest
from new_experiment.ral_v2.objects import OBJECT_IDS
from new_experiment.ral_v2.stretch import (
    path_constraint_failures,
    se2_path_length,
    straight_se2,
    stretch_ratio,
)


ensure_pythonpath()


def test_nested_grasp_manifests_stable():
    manifests = [build_grasp_manifest(oid) for oid in OBJECT_IDS]
    for m in manifests:
        g10, g20, g40 = m["G10_indices"], m["G20_indices"], m["G40_indices"]
        assert set(g10).issubset(g20)
        assert set(g20).issubset(g40)
        assert g10 == list(range(10))
        assert g20 == list(range(20))
        assert g40 == list(range(40))
        m2 = build_grasp_manifest(m["object_id"])
        assert m["master_grasp_hash"] == m2["master_grasp_hash"]
        assert m["grasp_feature_hash"] == m2["grasp_feature_hash"]
        assert m["mesh_hash"] == m2["mesh_hash"]


def test_gamma_e_mode_cost():
    e = torch.tensor([0.0, 1.0, -1.0])
    h_e, t_e = 0.0, 1.0
    c1 = mode_cost(e, h_e, t_e, gamma_e=1.0)
    c32 = mode_cost(e, h_e, t_e, gamma_e=32.0)
    # E=h_e => softplus(0)=log(2) for any gamma
    assert torch.isclose(c1[0], torch.tensor(math.log(2.0)))
    assert torch.isclose(c32[0], torch.tensor(math.log(2.0)))
    # E>h_e: larger gamma => larger cost
    assert float(c32[1]) > float(c1[1])
    # E<h_e: larger gamma => smaller cost
    assert float(c32[2]) < float(c1[2])


def test_stretch_straight_is_one():
    line = straight_se2([0, 0, 0], [0.2, 0.0, 0.5], n=21)
    s = stretch_ratio(line, line, object_radius=0.1)
    assert abs(s - 1.0) < 1e-9


def test_stretch_yaw_wrap():
    line = straight_se2([0, 0, 3.0], [0.0, 0.0, -3.0], n=30)
    # shortest wrap path should be small angle ~0.283, not ~6
    ell = se2_path_length(line, object_radius=0.1)
    assert ell < 0.1  # pure yaw * r


def test_stretch_resample_stable():
    dense = straight_se2([0, 0, 0], [0.3, 0.1, 1.0], n=80)
    sparse = straight_se2([0, 0, 0], [0.3, 0.1, 1.0], n=20)
    r = 0.12
    # detour
    mid = dense.copy()
    mid[len(mid)//2, 0] += 0.05
    s_dense = stretch_ratio(mid, dense, r)
    # same endpoints sparse reference
    mid_s = sparse.copy()
    mid_s[len(mid_s)//2, 0] += 0.05
    s_sparse = stretch_ratio(mid_s, sparse, r)
    assert abs(s_dense - s_sparse) < 0.08


def test_compact_path_protocol():
    for object_id in OBJECT_IDS:
        cfg = load_config(
            NEW_EXPERIMENT_ROOT / "configs" / f"experiment_ral_v2_{object_id}.yaml"
        )
        assert cfg.proposal.n_ctrl == 5
        assert cfg.stretch_max == 1.3
        rcfg = make_repair_config(cfg)
        assert rcfg.n_ctrl == 5
        assert rcfg.reject_self_intersection
        assert rcfg.require_exact_n_ctrl

    simple = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [2, 1, 0]], dtype=float)
    crossing = np.array([[0, 0, 0], [1, 1, 0], [0, 1, 0], [1, 0, 0]], dtype=float)
    assert not path_self_intersects_xy(simple)
    assert path_self_intersects_xy(crossing)
    stretch_fail, self_intersection_fail = path_constraint_failures(
        crossing,
        straight_se2(crossing[0], crossing[-1], n=4),
        object_radius=0.1,
        s_max=100.0,
        reject_self_intersection=True,
    )
    assert not stretch_fail
    assert self_intersection_fail


def test_hard_output_lexmin_c_star_then_j():
    initial = Candidate(
        "tau0", j_shgdp=8.0, dev=0.0, hard_pass=True,
        is_initial=True, c_star=1.0,
    )
    worse_c_better_j = Candidate(
        "p0", j_shgdp=1.0, dev=0.0, hard_pass=True, c_star=2.0,
    )
    same_c_better_j = Candidate(
        "p1", j_shgdp=6.0, dev=0.0, hard_pass=True, c_star=1.0,
    )
    better_c = Candidate(
        "p2", j_shgdp=20.0, dev=0.0, hard_pass=True, c_star=0.0,
    )

    selected = select_hard_output(
        [worse_c_better_j, same_c_better_j], initial
    ).selected
    assert selected is same_c_better_j

    selected = select_hard_output(
        [worse_c_better_j, same_c_better_j, better_c], initial
    ).selected
    assert selected is better_c

    zero_initial = Candidate(
        "tau_zero", j_shgdp=8.0, dev=0.0, hard_pass=True,
        is_initial=True, c_star=0.0,
    )
    assert select_hard_output([worse_c_better_j], zero_initial).selected is zero_initial
