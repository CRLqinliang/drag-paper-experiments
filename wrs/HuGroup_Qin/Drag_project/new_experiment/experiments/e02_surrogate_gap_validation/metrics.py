"""Shared metrics for SoftDP / HG-DP gap validation."""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import kendalltau, spearmanr


def auroc_ap(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Lower score = more hard-pass; positive class is hard-pass."""
    y = labels.astype(np.int32)
    s = -np.asarray(scores, dtype=np.float64)
    if y.min() == y.max():
        return float("nan"), float("nan")
    order = np.argsort(-s)
    y_sorted = y[order]
    tps = np.cumsum(y_sorted)
    fps = np.cumsum(1 - y_sorted)
    tpr = tps / max(tps[-1], 1)
    fpr = fps / max(fps[-1], 1)
    auroc = float(np.trapezoid(tpr, fpr))
    prec = tps / np.maximum(tps + fps, 1)
    ap = float(np.sum(prec * y_sorted) / max(y.sum(), 1))
    return auroc, ap


def f1_at_threshold(probs: np.ndarray, labels: np.ndarray, thr: float = 0.5) -> float:
    y = labels.astype(bool)
    pred = np.asarray(probs, dtype=np.float64) >= float(thr)
    tp = float(np.sum(pred & y))
    fp = float(np.sum(pred & ~y))
    fn = float(np.sum(~pred & y))
    prec = tp / max(tp + fp, 1.0)
    rec = tp / max(tp + fn, 1.0)
    if prec + rec <= 0.0:
        return float("nan")
    return float(2.0 * prec * rec / (prec + rec))


def ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    p = np.asarray(probs, dtype=np.float64).ravel()
    y = np.asarray(labels, dtype=np.float64).ravel()
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    n = max(len(p), 1)
    for i in range(n_bins):
        m = (p >= bins[i]) & (p < bins[i + 1] if i + 1 < n_bins else p <= bins[i + 1])
        if not np.any(m):
            continue
        total += abs(float(y[m].mean()) - float(p[m].mean())) * (float(m.sum()) / n)
    return float(total)


def rank_corr(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    if len(x) < 3:
        return float("nan"), float("nan")
    rho = spearmanr(x, y).correlation
    kappa = kendalltau(x, y).correlation
    return (
        float(rho) if rho is not None else float("nan"),
        float(kappa) if kappa is not None else float("nan"),
    )


def bootstrap_mean_ci(
    values: list[float],
    *,
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 0,
) -> dict[str, float | None]:
    arr = np.asarray([v for v in values if math.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return {"mean": None, "lo": None, "hi": None, "n": 0}
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        means[i] = float(rng.choice(arr, size=arr.size, replace=True).mean())
    alpha = 0.5 * (1.0 - ci)
    return {
        "mean": float(arr.mean()),
        "lo": float(np.quantile(means, alpha)),
        "hi": float(np.quantile(means, 1.0 - alpha)),
        "n": int(arr.size),
    }


def topk_hard_pass_recall(scores: np.ndarray, hard_pass: np.ndarray, k: int = 5) -> float:
    n = len(scores)
    if n == 0:
        return float("nan")
    idx = np.argsort(scores, kind="stable")[: min(k, n)]
    return float(bool(np.asarray(hard_pass, dtype=bool)[idx].any()))
