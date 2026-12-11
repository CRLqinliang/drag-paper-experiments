"""VerifiedTuple：轨迹质量的字典序比较结构。

与 Full-DP verifier 返回结果兼容：
    success / n_rg / n_sw / failed_windows / runtime
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(order=False)
class VerifiedTuple:
    """字典序比较键。

    feasible_rank=0 表示可行，1 表示不可行。
    比较规则（从 traj_sample.md）：
      1. feasible > infeasible
      2. 均可行：N_rg ↑ → N_sw ↑ → D_dev ↑
      3. 均不可行：B_D_count ↑ → D_dev ↑
    """
    feasible_rank: int      # 0 可行, 1 不可行
    N_rg: float             # 可行时为整数; 不可行时为 inf
    N_sw: float             # 可行时为整数; 不可行时为 inf
    B_D_count: float        # 不可行时为 len(failed_windows); 可行时为 0
    D_dev: float            # 与参考轨迹的 L2^2 偏差 (0 若无参考)


def make_verified_tuple(
    eval_result: dict,
    trajectory: np.ndarray,
    reference_trajectory: Optional[np.ndarray] = None,
) -> VerifiedTuple:
    """从 Full-DP 返回 dict 构造 VerifiedTuple。

    eval_result 字段（兼容 builder.py 的 full_dp 格式）：
        success: bool
        n_rg: int | None
        n_sw: float | None
        failed_windows: list (不可行时的断裂窗口)
    """
    se2 = np.asarray(trajectory, dtype=np.float64)
    if reference_trajectory is not None:
        ref = np.asarray(reference_trajectory, dtype=np.float64)
        n = min(len(se2), len(ref))
        D_dev = float(np.sum((se2[:n] - ref[:n]) ** 2))
    else:
        D_dev = 0.0

    success = bool(eval_result.get("success", False))
    if success:
        n_rg = eval_result.get("n_rg")
        n_rg = int(n_rg) if (n_rg is not None and math.isfinite(float(n_rg))) else 0
        n_sw_raw = eval_result.get("n_sw")
        n_sw = float(n_sw_raw) if (n_sw_raw is not None and math.isfinite(float(n_sw_raw))) else 0.0
        return VerifiedTuple(
            feasible_rank=0,
            N_rg=float(n_rg),
            N_sw=n_sw,
            B_D_count=0.0,
            D_dev=D_dev,
        )
    else:
        fw = eval_result.get("failed_windows") or []
        b_d_count = float(len(fw))
        return VerifiedTuple(
            feasible_rank=1,
            N_rg=math.inf,
            N_sw=math.inf,
            B_D_count=b_d_count,
            D_dev=D_dev,
        )


def _lex_key(vt: VerifiedTuple) -> tuple:
    """返回字典序比较元组。"""
    if vt.feasible_rank == 0:
        return (0, vt.N_rg, vt.N_sw, vt.D_dev)
    else:
        return (1, vt.B_D_count, vt.D_dev)


def is_better(a: VerifiedTuple, b: VerifiedTuple) -> bool:
    """a <_lex b，即 a 优于 b 返回 True。"""
    # feasible 一定优于 infeasible
    if a.feasible_rank != b.feasible_rank:
        return a.feasible_rank < b.feasible_rank
    if a.feasible_rank == 0:
        # 均可行：N_rg → N_sw → D_dev
        if a.N_rg != b.N_rg:
            return a.N_rg < b.N_rg
        if a.N_sw != b.N_sw:
            return a.N_sw < b.N_sw
        return a.D_dev < b.D_dev
    else:
        # 均不可行：B_D_count → D_dev
        if a.B_D_count != b.B_D_count:
            return a.B_D_count < b.B_D_count
        return a.D_dev < b.D_dev


def compare_status(a: VerifiedTuple, b: VerifiedTuple) -> str:
    """返回 "improved" / "same" / "worse"（从 a 角度评价相对于 b）。"""
    if is_better(a, b):
        return "improved"
    if is_better(b, a):
        return "worse"
    return "same"


def verified_tuple_to_dict(vt: VerifiedTuple) -> dict:
    """可 JSON 序列化的字典。"""
    return {
        "feasible_rank": vt.feasible_rank,
        "N_rg": vt.N_rg if math.isfinite(vt.N_rg) else None,
        "N_sw": vt.N_sw if math.isfinite(vt.N_sw) else None,
        "B_D_count": vt.B_D_count,
        "D_dev": vt.D_dev,
    }
