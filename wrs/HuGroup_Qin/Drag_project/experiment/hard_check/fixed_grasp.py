"""从 D_path segment 或已有标签得到 fixed-grasp GT。"""

from __future__ import annotations

import math
from typing import Any, Dict, Tuple

import numpy as np

from .branch_dp import build_layers, min_family_switch_dp


def k_star_from_path_segment(
    gentry: Dict[str, Any],
    seg: Dict[str, Any],
    tau_joint: float,
    family_joints: Tuple[int, ...] = (0, 2, 4),
) -> Tuple[float, bool]:
    """与 data_preprocess segment_to_sample 中 DP 部分一致：返回 (K_H, y_path)."""
    Q0 = np.asarray(gentry["Q0"], dtype=np.float64)
    if Q0.shape[0] == 0:
        return float("inf"), False
    steps_Q = seg["steps_Q"]
    steps_ok = np.asarray(seg["steps_ok"]).astype(bool)
    layers_q, layers_fam = build_layers(Q0, steps_Q, steps_ok, family_joints)
    K_H, _ = min_family_switch_dp(layers_q, layers_fam, tau_joint)
    y = int(math.isfinite(K_H))
    return float(K_H), bool(y)


def y_feasible_from_k(k_h: float) -> bool:
    return bool(math.isfinite(k_h))
