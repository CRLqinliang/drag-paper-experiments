"""Ranking-oriented evaluation metrics for family-aware EBM.

All functions operate on dense format energies (N, K, B) and labels (N, K, B).
Ranking metrics are preferred over classification accuracy.
"""
from __future__ import annotations

import numpy as np


def topk_positive_rate(
    energies: np.ndarray,    # (N, K*B) or (N, K, B)
    labels: np.ndarray,      # same shape, binary
    k: int,
) -> float:
    """Fraction of windows where at least one of the top-k lowest-energy
    modes is a positive (label=1).
    """
    E = energies.reshape(len(energies), -1).copy().astype(np.float64)
    L = labels.reshape(len(labels), -1).astype(bool)

    hits = 0
    valid_windows = 0
    for i in range(len(E)):
        if not L[i].any():   # no ground-truth positive in this window
            continue
        valid_windows += 1
        top_k_idx = np.argsort(E[i])[:k]
        if L[i][top_k_idx].any():
            hits += 1

    return hits / valid_windows if valid_windows > 0 else 0.0


def mrr(
    energies: np.ndarray,
    labels: np.ndarray,
) -> float:
    """Mean Reciprocal Rank: 1/rank of the first positive mode (1-indexed).

    Windows with no positives are skipped.
    """
    E = energies.reshape(len(energies), -1).copy().astype(np.float64)
    L = labels.reshape(len(labels), -1).astype(bool)

    rr_sum = 0.0
    valid_windows = 0
    for i in range(len(E)):
        if not L[i].any():
            continue
        valid_windows += 1
        order = np.argsort(E[i])
        for rank, idx in enumerate(order, start=1):
            if L[i][idx]:
                rr_sum += 1.0 / rank
                break

    return rr_sum / valid_windows if valid_windows > 0 else 0.0


def auroc(energies_flat: np.ndarray, labels_flat: np.ndarray) -> float:
    """AUROC using -energy as score."""
    from sklearn.metrics import roc_auc_score
    labels_flat = labels_flat.astype(int)
    if labels_flat.sum() == 0 or (1 - labels_flat).sum() == 0:
        return float("nan")
    return float(roc_auc_score(labels_flat, -energies_flat))


def auprc(energies_flat: np.ndarray, labels_flat: np.ndarray) -> float:
    """AUPRC using -energy as score."""
    from sklearn.metrics import average_precision_score
    labels_flat = labels_flat.astype(int)
    if labels_flat.sum() == 0:
        return float("nan")
    return float(average_precision_score(labels_flat, -energies_flat))


def energy_gap(
    energies: np.ndarray,
    labels: np.ndarray,
) -> float:
    """E[E_neg] - E[E_pos] over all modes."""
    E = energies.flatten()
    L = labels.flatten().astype(bool)
    pos = E[L]
    neg = E[~L]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(neg.mean() - pos.mean())


def compute_all_metrics(
    energies: np.ndarray,     # (N, K, B)
    labels: np.ndarray,       # (N, K, B)
    topk_list: tuple = (1, 5, 10, 20),
    known: np.ndarray | None = None,
) -> dict:
    """Compute all ranking metrics; return a flat dict."""
    if known is not None:
        known=np.asarray(known,dtype=bool)
        if known.shape != labels.shape:
            raise ValueError('Metric mask shape mismatch')
        ranked=np.where(known,energies,np.inf)
        truth=np.asarray(labels,dtype=bool)&known
        result={f'top{k}_positive_rate':topk_positive_rate(ranked,truth,k) for k in topk_list}
        result['mrr']=mrr(ranked,truth)
        e=np.asarray(energies)[known];l=np.asarray(labels)[known].astype(int)
        pos=e[l.astype(bool)];neg=e[~l.astype(bool)]
        result.update(energy_gap=float(neg.mean()-pos.mean()) if len(pos) and len(neg) else float('nan'),
                      E_pos_mean=float(pos.mean()) if len(pos) else float('nan'),
                      E_neg_mean=float(neg.mean()) if len(neg) else float('nan'),
                      auroc=auroc(e,l),auprc=auprc(e,l),n_supervised=int(known.sum()))
        return result
    results = {}

    for k in topk_list:
        results[f"top{k}_positive_rate"] = topk_positive_rate(energies, labels, k)

    results["mrr"] = mrr(energies, labels)
    results["energy_gap"] = energy_gap(energies, labels)

    E_flat = energies.flatten()
    L_flat = labels.flatten().astype(int)

    E_pos = E_flat[L_flat.astype(bool)]
    E_neg = E_flat[~L_flat.astype(bool)]
    results["E_pos_mean"] = float(E_pos.mean()) if len(E_pos) > 0 else float("nan")
    results["E_neg_mean"] = float(E_neg.mean()) if len(E_neg) > 0 else float("nan")

    results["auroc"] = auroc(E_flat, L_flat)
    results["auprc"] = auprc(E_flat, L_flat)

    return results
