"""Spearman / Kendall / pairwise ranking（与训练侧 rank 指标一致时可复用）。"""

from __future__ import annotations

import numpy as np
from scipy.stats import kendalltau, spearmanr


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).flatten()
    y = np.asarray(y, dtype=np.float64).flatten()
    if len(x) < 2 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan")
    r = spearmanr(x, y)[0]
    return float(r) if r == r else float("nan")


def kendall_tau(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).flatten()
    y = np.asarray(y, dtype=np.float64).flatten()
    if len(x) < 2:
        return float("nan")
    r = kendalltau(x, y)[0]
    return float(r) if r == r else float("nan")


def pairwise_rank_accuracy(energies: np.ndarray, ranks: np.ndarray) -> float:
    """与 train_eval_metric.calculate_rank_metrics 中 rank_pair_acc 同定义。"""
    e = np.asarray(energies, dtype=np.float64).flatten()
    r = np.asarray(ranks, dtype=np.int64).flatten()
    rk_list = np.unique(r)
    total = 0
    correct = 0
    for a in range(len(rk_list)):
        k1 = int(rk_list[a])
        A = np.sort(e[r == k1])
        if A.size == 0:
            continue
        for b in range(a + 1, len(rk_list)):
            k2 = int(rk_list[b])
            B = np.sort(e[r == k2])
            if B.size == 0:
                continue
            total += A.size * B.size
            idx = np.searchsorted(B, A, side="right")
            correct += int(np.sum(B.size - idx))
    return float(correct) / float(total) if total > 0 else float("nan")
