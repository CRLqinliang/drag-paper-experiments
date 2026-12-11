"""实验三：序列级简单统计。"""

from __future__ import annotations

from typing import List

import numpy as np


def regrasp_count(g_seq: np.ndarray | List[int]) -> int:
    g = np.asarray(g_seq, dtype=np.int64).flatten()
    if g.size < 2:
        return 0
    return int(np.sum(g[1:] != g[:-1]))


def window_ids_to_grasp_indices(z_seq: List[int], H: int, N: int) -> np.ndarray:
    """z_j -> g(k) for k in [jH,(j+1)H) (exp_plan 5.9)."""
    g = np.empty(N + 1, dtype=np.int64)
    for j, zj in enumerate(z_seq):
        lo = j * H
        hi = min((j + 1) * H, N + 1)
        g[lo:hi] = int(zj)
    tail = len(z_seq) * H
    if tail < N + 1 and len(z_seq) > 0:
        g[tail : N + 1] = z_seq[-1]
    return g
