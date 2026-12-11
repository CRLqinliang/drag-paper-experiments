"""Unit tests for C*=2 skeleton enumeration."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from new_experiment.core.cstar2_skeletons import enumerate_cstar2_skeletons
from new_experiment.core.hgdp import hgdp_verify
from new_experiment.core.mode_index import ModeIndex, action_matrix
from new_experiment.core.transition_prior import prior_lambdas


def test_two_regrasp_skeleton():
    mi = ModeIndex(num_grasps=3, num_families=1)
    U = mi.num_modes
    valid = torch.zeros(5, U, dtype=torch.bool)
    drag = torch.zeros(4, U, dtype=torch.bool)
    # modes 0,1,2 = three grasps
    valid[0:2, 0] = True
    valid[1:4, 1] = True
    valid[3:5, 2] = True
    drag[0, 0] = True
    drag[1:3, 1] = True
    drag[3, 2] = True
    sk = enumerate_cstar2_skeletons(valid, drag, mi, kinds=("regrasp",))
    assert len(sk) >= 1
    assert all(s.kind == "regrasp" for s in sk)
    assert all(s.hop1.layer < s.hop2.layer for s in sk)
    hs = hgdp_verify(
        valid, drag, mi,
        lambda a, b: action_matrix(mi, a, b, dtype=torch.float64),
        mu_rg=1.0, mu_sw=1.0,
        lambda_rg=prior_lambdas(0.25)[0],
        lambda_sw=prior_lambdas(0.25)[1],
    )
    assert hs.hard_pass
    assert float(hs.c_star) == 2.0


if __name__ == "__main__":
    test_two_regrasp_skeleton()
    print("ok")
