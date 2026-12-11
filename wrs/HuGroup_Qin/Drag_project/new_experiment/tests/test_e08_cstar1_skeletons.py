"""Unit tests for C*=1 skeleton enumeration and group selection."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from new_experiment.core.cstar1_skeletons import (
    enumerate_cstar1_skeletons,
    reconstruct_mode_path,
    zero_release_reachability,
)
from new_experiment.core.hgdp import hgdp_verify
from new_experiment.core.mode_index import ModeIndex, action_matrix, action_type
from new_experiment.core.transition_prior import prior_lambdas
from new_experiment.experiments.e08_downstream_robot.run import select_groups_for_task


def _mi():
    return ModeIndex(num_grasps=2, num_families=2)


def test_single_regrasp_skeleton():
    mi = _mi()
    U = mi.num_modes
    # 4 waypoints: only mode 0 valid on prefix, mode 2 (grasp1,fam0) on suffix
    valid = torch.zeros(4, U, dtype=torch.bool)
    drag = torch.zeros(3, U, dtype=torch.bool)
    # u=0 = (g0,f0), u=2 = (g1,f0)
    valid[:, 0] = True
    valid[:, 2] = True
    drag[:, 0] = True
    drag[:, 2] = True
    # force release: cannot stay on 0 through the middle drag? actually stay works.
    # Break stay on mode 0 after layer 1: no drag 1->2 for mode 0
    drag[1, 0] = False
    # Break stay on mode 2 before layer 1: no reach0 on 2 at layer 1 via stay from start
    # start only mode 0
    valid[0, 2] = False
    drag[0, 2] = False

    sk = enumerate_cstar1_skeletons(valid, drag, mi)
    assert len(sk) >= 1
    assert all(s.kind == "regrasp" for s in sk)
    assert all(s.g_src == 0 and s.g_dst == 1 for s in sk)

    hs = hgdp_verify(
        valid, drag, mi,
        lambda a, b: action_matrix(mi, a, b, dtype=torch.float64),
        mu_rg=1.0, mu_sw=1.0,
        lambda_rg=prior_lambdas(0.25)[0],
        lambda_sw=prior_lambdas(0.25)[1],
    )
    assert hs.hard_pass
    assert float(hs.c_star) == 1.0


def test_ik_switch_skeleton():
    mi = _mi()
    U = mi.num_modes
    valid = torch.zeros(4, U, dtype=torch.bool)
    drag = torch.zeros(3, U, dtype=torch.bool)
    # modes 0 and 1: same grasp, different family
    valid[:, 0] = True
    valid[:, 1] = True
    drag[:, 0] = True
    drag[:, 1] = True
    drag[1, 0] = False
    valid[0, 1] = False
    drag[0, 1] = False

    sk = enumerate_cstar1_skeletons(valid, drag, mi, kinds=("ik_switch",))
    assert len(sk) >= 1
    assert all(s.kind == "ik_switch" for s in sk)
    assert action_type(mi, sk[0].u_src, sk[0].u_dst) == "ik_switch"


def test_reconstruct_path_length():
    mi = _mi()
    sk = enumerate_cstar1_skeletons(
        torch.ones(5, mi.num_modes, dtype=torch.bool),
        torch.ones(4, mi.num_modes, dtype=torch.bool),
        mi,
    )
    # fully connected has many skeletons; just check reconstruct shape
    path = reconstruct_mode_path(sk[0], 5)
    assert len(path) == 5
    assert path[sk[0].layer - 1] == sk[0].u_src or sk[0].layer == 0
    assert path[-1] == sk[0].u_dst


def test_select_groups_min_j():
    rng = np.random.default_rng(0)
    cands = []
    for i, j in enumerate([3.0, 1.0, 2.0, 4.0]):
        cands.append({
            "candidate_id": f"c{i}",
            "traj_type": "straight",
            "subset_scores": {
                "G20": {"c_star": 1.0, "j_shgdp": j, "n_rg_star": 1, "n_sw_star": 0},
            },
            "skeleton_stats": {
                "G20": {"n_skel_regrasp": 2, "n_skel_ik_switch": 0, "n_skel_total": 2},
            },
        })
    groups = select_groups_for_task(cands, grasp_subset="G20", action_type="regrasp", rng=rng)
    assert groups["Min-J-C1"]["candidate_id"] == "c1"
    assert groups["P10"]["j_shgdp"] <= groups["P90"]["j_shgdp"]


def test_zero_release_reachability_basic():
    valid = np.array([
        [True, False],
        [True, False],
        [True, True],
        [False, True],
    ])
    drag = np.array([
        [True, False],
        [True, False],
        [False, True],
    ])
    r0, rT = zero_release_reachability(valid, drag)
    assert r0[1, 0]
    assert not r0[2, 1]  # cannot reach mode1 with zero release from start
    assert rT[2, 1]
    assert not rT[0, 0]


if __name__ == "__main__":
    test_single_regrasp_skeleton()
    test_ik_switch_skeleton()
    test_reconstruct_path_length()
    test_select_groups_min_j()
    test_zero_release_reachability_basic()
    print("ok")
