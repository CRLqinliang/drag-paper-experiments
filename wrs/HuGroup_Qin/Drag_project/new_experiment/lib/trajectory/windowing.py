"""多相位窗口与主窗口 (exp_plan 第 2、5 节).

术语：
- ``H``：窗口长度（时间步数）。
- 主窗口（MainWindow）：从 0 出发、按 H 步长不重叠切分得到的段 j -> [jH, (j+1)H]，
  也就是 phase=0 的子集，序列优化（exp3 DP）的决策粒度。
- 多相位窗口（Window）：在主窗口的基础上，对起始偏移 r ∈ phase_offsets(setting,H) 同时切窗，
  即同一段长度 H 但起点错开 r 步，用于增强 EBM 评估对相位的鲁棒性。
"""

from __future__ import annotations

from typing import Dict, List, Set, Tuple

import numpy as np

from ..core.constants import PHASE_FULL, PHASE_SINGLE, PHASE_TWO
from ..core.schemas import MainWindow, Trajectory, Window
from .se2_utils import wrap_pi

GridIndex = Tuple[int, int]


def window_grid_index_map(windows: List[Window]) -> Dict[GridIndex, int]:
    """(phase, j) -> 在 ``windows`` 中的下标，用于多相位能量矩阵行对齐。"""
    return {(int(w.phase), int(w.j)): i for i, w in enumerate(windows)}


def phase_offsets(phase_setting: str, H: int) -> List[int]:
    """根据 phase_setting 给出多相位起点偏移 R（每个 r 对应一组主窗）。

    - ``single``：R = [0]，只取主窗这一组。
    - ``two``：R = [0, H//2]（H<2 退化为 [0]），两组主窗错开半个窗长。
    - ``full``：R = [0, 1, ..., H-1]，覆盖所有可能的相位。
    """
    if phase_setting == PHASE_SINGLE:
        return [0]
    if phase_setting == PHASE_TWO:
        return [0, H // 2] if H >= 2 else [0]
    if phase_setting == PHASE_FULL:
        return list(range(max(H, 1)))
    return [0]


def build_multiphase_windows(tau: Trajectory, H: int, phase_setting: str) -> List[Window]:
    """构造多相位窗口列表：每个相位 r 内部按步长 H 不重叠切窗，相位间窗口重叠。

    每个窗口保存：
    - ``phase=r, j``：相位与该相位内的窗序号；
    - ``start_idx, end_idx``：在 se2 序列中的起止索引（end 含）；
    - ``p_start_se2, p_end_se2``：起止位姿 (x, y, θ)；
    - ``epsilon``：窗口累计位移 ``(Δx, Δy, wrap_pi(Δθ))``，与训练端
      ``epsilon_h = sum(epsilon_seq, axis=0)`` 同语义（不除以 H）；
    - ``pos_start, rotmat_start``：直接取自 ``tau.pos[s] / tau.rotmat[s]``，即真实 3D 起始位姿
      （含 z 与 stable_rotmat），保证 EBM 推理特征与训练分布一致。

    若 N(=len(se2)-1) < H，循环条件 e<=N 不成立，返回空列表。
    """
    se2 = tau.se2
    N = se2.shape[0] - 1
    R = phase_offsets(phase_setting, H)
    windows: List[Window] = []
    for r in R:
        j = 0
        s = r
        e = r + H
        while e <= N:
            p0 = se2[s]
            p1 = se2[e]
            eps = np.array(
                [p1[0] - p0[0], p1[1] - p0[1], float(wrap_pi(p1[2] - p0[2]))],
                dtype=np.float64,
            )
            windows.append(
                Window(
                    phase=int(r),
                    j=j,
                    start_idx=s,
                    end_idx=e,
                    p_start_se2=p0.copy(),
                    p_end_se2=p1.copy(),
                    epsilon=eps.astype(np.float64),
                    pos_start=np.asarray(tau.pos[s], dtype=np.float64).copy(),
                    rotmat_start=np.asarray(tau.rotmat[s], dtype=np.float64).copy(),
                )
            )
            j += 1
            s += H
            e += H
    return windows


def build_stride1_sliding_windows(tau: Trajectory, H: int, phase_setting: str) -> List[Window]:
    """Stride-1 sliding windows: 对每个相位偏移 r，窗起点 ``s = r, r+1, ...`` 且 ``s+H <= N``。

    与 ``build_multiphase_windows`` 相同字段语义；``epsilon`` 为窗首尾位姿差（与现有多相位窗一致）。
    """
    se2 = tau.se2
    N = se2.shape[0] - 1
    R = phase_offsets(phase_setting, H)
    windows: List[Window] = []
    for r in R:
        j = 0
        s = r
        while s + H <= N:
            e = s + H
            p0 = se2[s]
            p1 = se2[e]
            eps = np.array(
                [p1[0] - p0[0], p1[1] - p0[1], float(wrap_pi(p1[2] - p0[2]))],
                dtype=np.float64,
            )
            windows.append(
                Window(
                    phase=int(r),
                    j=j,
                    start_idx=s,
                    end_idx=e,
                    p_start_se2=p0.copy(),
                    p_end_se2=p1.copy(),
                    epsilon=eps.astype(np.float64),
                    pos_start=np.asarray(tau.pos[s], dtype=np.float64).copy(),
                    rotmat_start=np.asarray(tau.rotmat[s], dtype=np.float64).copy(),
                )
            )
            j += 1
            s += 1
    return windows


def build_main_window_indices(N: int, H: int) -> List[Tuple[int, int]]:
    """主窗口 j: [jH, (j+1)H] 的 (start, end) 列表；要求 (j+1)H <= N。"""
    out: List[Tuple[int, int]] = []
    j = 0
    while (j + 1) * H <= N:
        out.append((j * H, (j + 1) * H))
        j += 1
    return out


def build_main_windows(tau: Trajectory, H: int) -> List[MainWindow]:
    """从 ``Trajectory`` 直接构造 MainWindow 列表（即 phase=0 的多相位窗，外加起止位姿）。"""
    se2 = tau.se2
    N = se2.shape[0] - 1
    mains: List[MainWindow] = []
    for j, (s, e) in enumerate(build_main_window_indices(N, H)):
        mains.append(
            MainWindow(
                j=j,
                start_idx=s,
                end_idx=e,
                p_start_se2=se2[s].copy(),
                p_end_se2=se2[e].copy(),
            )
        )
    return mains


def assign_multiphase_to_main_windows(
    multiphase: List[Window],
    H: int,
) -> List[Set[GridIndex]]:
    """Ω_j: 把每个多相位窗按其中点位置划入对应的主段 j（exp3 池化 EBM 能量到主窗时用）。

    具体规则：mid = 0.5 * (start + end)，``j = floor(mid / H)``；返回 ``buckets[j]``，
    内含所有落进该主段的 ``(phase, j_in_phase)`` 索引对，配合 ``window_grid_index_map``
    可以在 (J, M) 主窗-grasp 代价矩阵里取到对应的能量条目。

    若 ``multiphase`` 为空，返回空列表。
    """
    if not multiphase:
        return []
    max_j = 0
    for w in multiphase:
        mid = 0.5 * (w.start_idx + w.end_idx)
        j = int(mid // H)
        max_j = max(max_j, j)
    buckets: List[Set[GridIndex]] = [set() for _ in range(max_j + 1)]
    for w in multiphase:
        mid = 0.5 * (w.start_idx + w.end_idx)
        j = int(mid // H)
        if 0 <= j < len(buckets):
            buckets[j].add((w.phase, w.j))
    return buckets
