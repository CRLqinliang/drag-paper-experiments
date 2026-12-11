"""窗口级 grasp 序列展开、v2 缓存上 grasp 轨迹 hard check。"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .branch_dp import k_star_from_per_pose_Qlist


def expand_window_sequence_to_trajectory(z_seq: Sequence[int], H: int, N: int) -> np.ndarray:
    """z_j 对应主窗口 j，覆盖 k in [jH, min((j+1)H, N)]。"""
    z_seq = [int(z) for z in z_seq]
    g = np.zeros(N + 1, dtype=np.int64)
    for j, zj in enumerate(z_seq):
        lo = j * H
        hi = min((j + 1) * H, N + 1)
        if lo < N + 1:
            g[lo:hi] = zj
    tail = len(z_seq) * H
    if tail < N + 1 and len(z_seq) > 0:
        g[tail : N + 1] = z_seq[-1]
    return g


def ik_switch_proxy_from_families(family_seq: Sequence[int]) -> int:
    """同一段内 family 变化次数 proxy（非真实 IK solve，仅用于占位）。"""
    f = np.asarray(family_seq, dtype=np.int64).flatten()
    if f.size < 2:
        return 0
    return int(np.sum(f[1:] != f[:-1]))


def _gdata(grasps: dict, g: int) -> Optional[dict]:
    if g in grasps:
        return grasps[g]
    s = str(g)
    if s in grasps:
        return grasps[s]
    return None


def check_sequence_from_cached_branches(
    record: dict,
    grasp_seq: np.ndarray,
    family_joints: Tuple[int, ...] = (0, 2, 4),
    tau_joint: float = 0.5,
) -> Dict[str, Any]:
    """
    对 v2 缓存里一条 trajectory 与「每点一个 grasp_id」的序列做 hard check。
    same-grasp 段内用缓存的每点 Q 跑 DP；regrasp 不跨段连续。

    `record` 为 trajectories 中一项，需含 `grasps[gid]['Q']`。
    """
    grasp_seq = np.asarray(grasp_seq, dtype=np.int64).ravel()
    n = int(grasp_seq.size)
    if n < 1:
        return {
            "hard_success": False,
            "num_regrasp_true": 0,
            "num_ik_switch_true": None,
            "failure_step": 0,
            "failure_reason": "empty",
        }
    grasps = record.get("grasps", {})
    num_rg = int(np.sum(grasp_seq[1:] != grasp_seq[:-1])) if n > 1 else 0
    k_total = 0.0
    a = 0
    while a < n:
        b = a
        g = int(grasp_seq[a])
        gdata = _gdata(grasps, g)
        if gdata is None:
            return {
                "hard_success": False,
                "num_regrasp_true": num_rg,
                "num_ik_switch_true": None,
                "failure_step": a,
                "failure_reason": "unknown_grasp",
            }
        Qfull = gdata.get("Q")
        if not Qfull:
            return {
                "hard_success": False,
                "num_regrasp_true": num_rg,
                "num_ik_switch_true": None,
                "failure_step": a,
                "failure_reason": "missing_Q",
            }
        while b + 1 < n and int(grasp_seq[b + 1]) == g:
            b += 1
        sub: List[np.ndarray] = [
            np.asarray(Qfull[i], dtype=np.float64) for i in range(a, b + 1)
        ]
        k, _, fstep, reason = k_star_from_per_pose_Qlist(sub, family_joints, float(tau_joint))
        if not math.isfinite(k):
            gstep = a + fstep if fstep is not None else a
            return {
                "hard_success": False,
                "num_regrasp_true": num_rg,
                "num_ik_switch_true": None,
                "failure_step": gstep,
                "failure_reason": str(reason or "infeasible"),
            }
        k_total += k
        a = b + 1
    return {
        "hard_success": True,
        "num_regrasp_true": num_rg,
        "num_ik_switch_true": int(round(k_total)),
        "failure_step": None,
        "failure_reason": None,
    }
