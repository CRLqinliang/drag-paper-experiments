"""RAL v2 smoke orchestration: freeze, unit gates, mini bank."""
from __future__ import annotations

import math
import sys

import numpy as np
import torch

from new_experiment.core.ebm_cost import mode_cost
from new_experiment.paths import ensure_pythonpath
from new_experiment.ral_v2.build_straight_bank import build_bank
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT
from new_experiment.ral_v2.protocol_freeze import freeze_protocol
from new_experiment.ral_v2.stretch import se2_path_length, straight_se2, stretch_ratio

ensure_pythonpath()


def _run_freeze() -> tuple[bool, str]:
    path = freeze_protocol()
    return True, str(path)


def _run_stretch_unit() -> tuple[bool, str]:
    line = straight_se2([0, 0, 0], [0.2, 0.0, 0.5], n=21)
    s = stretch_ratio(line, line, object_radius=0.1)
    if abs(s - 1.0) >= 1e-9:
        return False, f"straight stretch != 1: {s}"
    yaw_line = straight_se2([0, 0, 3.0], [0.0, 0.0, -3.0], n=30)
    ell = se2_path_length(yaw_line, object_radius=0.1)
    if ell >= 0.1:
        return False, f"yaw wrap length too large: {ell}"
    dense = straight_se2([0, 0, 0], [0.3, 0.1, 1.0], n=80)
    sparse = straight_se2([0, 0, 0], [0.3, 0.1, 1.0], n=20)
    r = 0.12
    mid = dense.copy()
    mid[len(mid) // 2, 0] += 0.05
    mid_s = sparse.copy()
    mid_s[len(mid_s) // 2, 0] += 0.05
    if abs(stretch_ratio(mid, dense, r) - stretch_ratio(mid_s, sparse, r)) >= 0.08:
        return False, "stretch resample unstable"
    return True, "stretch gates ok"


def _run_gamma_unit() -> tuple[bool, str]:
    e = torch.tensor([0.0, 1.0, -1.0])
    c1 = mode_cost(e, 0.0, 1.0, gamma_e=1.0)
    c32 = mode_cost(e, 0.0, 1.0, gamma_e=32.0)
    if not torch.isclose(c1[0], torch.tensor(math.log(2.0))):
        return False, "gamma_e=1 softplus(0) mismatch"
    if not torch.isclose(c32[0], torch.tensor(math.log(2.0))):
        return False, "gamma_e=32 softplus(0) mismatch"
    if float(c32[1]) <= float(c1[1]):
        return False, "E>h_e: gamma32 should increase cost"
    if float(c32[2]) >= float(c1[2]):
        return False, "E<h_e: gamma32 should decrease cost"
    return True, "gamma_e gates ok"


def _run_bank_sample() -> tuple[bool, str]:
    out = RAL_V2_ROOT / "bottle" / "smoke_bank"
    meta = build_bank("bottle", 8, out, seed=101)
    if not (out / "endpoints.json").is_file():
        return False, "missing endpoints.json"
    return True, str(meta)


STAGES = (
    ("freeze", _run_freeze),
    ("stretch-unit", _run_stretch_unit),
    ("gamma-unit", _run_gamma_unit),
    ("bank-sample", _run_bank_sample),
)


def main() -> None:
    ok_all = True
    for name, fn in STAGES:
        ok, msg = fn()
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {name}: {msg}")
        ok_all = ok_all and ok
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
