"""Exp.1 common-pool ranking metrics (paper/main.tex Sec. "Exp.~1: Soft
Score vs. Hard Graph"; plan Sec. 6).

This module is the pure-numeric aggregation layer: given an already-built
common pool (one entry per unique proposal, carrying every ranking score
plus its ``J_shgdp``/``hard_pass`` verdict from a single HG-DP call), it
computes every Exp.1 table/plot quantity. It has NO dependency on WRS, the
EBM, or Optuna, so it is fully unit-testable here; pool CONSTRUCTION (which
does require live robot IK/collision checks) is a separate concern left to
the experiment CLI that wires this module to
``experiment.protocol_v2.hgdp``/``proposal`` and the existing WRS-backed
helpers.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class PoolEntry:
    """One unique proposal in a task's common pool."""

    proposal_id: str
    scores: dict[str, float]   # {method_name: ranking score, lower = better}
    j_shgdp: float              # +inf if hard_pass is False
    hard_pass: bool
    n_rg_bar: float | None = None   # soft expected N_rg under HG-DP posterior
    n_sw_bar: float | None = None   # soft expected N_sw
    n_rg_star: int | None = None    # discrete counts on representative path
    n_sw_star: int | None = None
    # Connectivity width: log(# paths with N_rg+N_sw = k) and log|Z|.
    log_n_paths_by_k: tuple[float, ...] | None = None
    log_n_paths_total: float | None = None
    log_t_l: float | None = None  # log|T_L| for template-universe normalization
    # Exact prior-weighted hard mass by release level: log S_{h,k}.
    log_s_h_by_k: tuple[float, ...] | None = None
    log_s_h: float | None = None
    # HG-DP-only tag: same grasp feasible every layer, empty global family ∩.
    family_critical: bool = False
    source: str = "base"  # "base" | "inject_fc"


def top_k_indices(scores: np.ndarray, k: int) -> np.ndarray:
    k = min(int(k), scores.size)
    return np.argsort(scores, kind="stable")[:k]


def h_k(pool: Sequence[PoolEntry], method: str, k: int) -> float:
    """``H_K = |A_K^{s+}| / K``: hard-pass fraction among a score's top-K."""
    if not pool:
        return float("nan")
    scores = np.array([e.scores[method] for e in pool], dtype=np.float64)
    idx = top_k_indices(scores, k)
    if idx.size == 0:
        return float("nan")
    passed = sum(1 for i in idx if pool[i].hard_pass)
    return float(passed) / float(idx.size)


def s_k_indicator(pool: Sequence[PoolEntry], method: str, k: int) -> bool:
    """Per-task indicator for ``S_K`` (paper Eq. pass_at_k):
    ``1[|A_{K,n}^{s+}| > 0]``."""
    if not pool:
        return False
    scores = np.array([e.scores[method] for e in pool], dtype=np.float64)
    idx = top_k_indices(scores, k)
    return any(pool[i].hard_pass for i in idx)


def c_k_and_b_k(pool: Sequence[PoolEntry], method: str, k: int) -> tuple[float, float]:
    """``(C_K, B_K) = lexmin_{tau in A_K^{s+}} (C_min(tau), J_hg(tau))``
    restricted to the LEGACY three-tuple naming is retired; under the
    j_shgdp_v1 protocol there is a single scalar hard reference score, so
    this reduces to ``G_K = min J_shgdp`` over hard-passed top-K proposals
    (returned twice for backward-compatible column naming in
    ``paper_export.py``, which still prints a ``C_K``/``B_K`` pair per the
    LaTeX table skeleton -- both values are identical here).
    """
    if not pool:
        return float("inf"), float("inf")
    scores = np.array([e.scores[method] for e in pool], dtype=np.float64)
    idx = top_k_indices(scores, k)
    passed_j = [pool[i].j_shgdp for i in idx if pool[i].hard_pass]
    if not passed_j:
        return float("inf"), float("inf")
    g_k = float(min(passed_j))
    return g_k, g_k


def g_k(pool: Sequence[PoolEntry], method: str, k: int) -> float:
    """``G_K = min J_shgdp`` over a score's top-K hard-passed proposals."""
    return c_k_and_b_k(pool, method, k)[0]


def hard_rank(pool: Sequence[PoolEntry]) -> np.ndarray:
    """Rank (0 = best) of every hard-passed proposal by ``J_shgdp``
    (ascending, lower is better); ``nan`` for non-hard-passed entries.
    """
    ranks = np.full(len(pool), np.nan, dtype=np.float64)
    passed_idx = [i for i, e in enumerate(pool) if e.hard_pass]
    if not passed_idx:
        return ranks
    j = np.array([pool[i].j_shgdp for i in passed_idx], dtype=np.float64)
    order = np.argsort(j, kind="stable")
    for rank, pos in enumerate(order):
        ranks[passed_idx[pos]] = rank
    return ranks


def rank_correlation(pool: Sequence[PoolEntry], method: str) -> tuple[float | None, float | None]:
    """Spearman rho / Kendall tau between a score and the hard rank induced
    by ``J_shgdp``, computed ONLY on hard-passed proposals (paper: "Spearman
    rho and Kendall kappa are computed only on hard-passed proposals, using
    the hard lexicographic rank induced by (C_min, J_hg)").
    """
    passed = [e for e in pool if e.hard_pass]
    if len(passed) < 2:
        return None, None
    try:
        from scipy.stats import kendalltau, spearmanr
    except ImportError:
        return None, None
    scores = np.array([e.scores[method] for e in passed], dtype=np.float64)
    j = np.array([e.j_shgdp for e in passed], dtype=np.float64)
    rho = float(spearmanr(scores, j).statistic)
    tau = float(kendalltau(scores, j).statistic)
    return rho, tau


def hard_pass_auroc_ap(pool: Sequence[PoolEntry], method: str) -> tuple[float | None, float | None]:
    """AUROC / average-precision for predicting ``hard_pass`` from
    ``-score`` (paper's aside: "rank correlation alone ignores failed
    proposals" -- see plan / exp_detail 9.4)."""
    if not pool:
        return None, None
    y = np.array([1 if e.hard_pass else 0 for e in pool], dtype=np.int64)
    if y.sum() == 0 or y.sum() == y.size:
        return None, None
    s = np.array([-e.scores[method] for e in pool], dtype=np.float64)
    try:
        from sklearn.metrics import average_precision_score, roc_auc_score
    except ImportError:
        return None, None
    return float(roc_auc_score(y, s)), float(average_precision_score(y, s))


def k_sweep(pool: Sequence[PoolEntry], method: str, k_list: Sequence[int]) -> dict[str, list[float]]:
    """``H_K``/``S_K``/``G_K`` (task-single-pool version; caller aggregates
    ``S_K`` across tasks) for a list of ``K`` values."""
    return {
        "k_list": list(k_list),
        "H_K": [h_k(pool, method, k) for k in k_list],
        "S_K": [1.0 if s_k_indicator(pool, method, k) else 0.0 for k in k_list],
        "G_K": [g_k(pool, method, k) for k in k_list],
    }
