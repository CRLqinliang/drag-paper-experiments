"""实验一二分类：ROC/PR、混淆矩阵、unsafe rate。"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from sklearn.metrics import auc, precision_recall_curve, roc_curve


def confusion_matrix_2x2(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Tuple[int, int, int, int]:
    y_true = np.asarray(y_true).astype(np.int64).flatten()
    y_pred = np.asarray(y_pred).astype(np.int64).flatten()
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    return tp, fp, fn, tn


def binary_metrics_at_threshold(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    tp, fp, fn, tn = confusion_matrix_2x2(y_true, y_pred)
    acc = (tp + tn) / max(len(y_true), 1)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    fpr = fp / (tn + fp) if (tn + fp) > 0 else 0.0
    fnr = fn / (tp + fn) if (tp + fn) > 0 else 0.0
    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "specificity": spec,
        "fpr": fpr,
        "fnr": fnr,
    }


def roc_pr_auc(y_true: np.ndarray, scores_higher_is_better: np.ndarray) -> Dict[str, float]:
    """scores: 越大越像正类；内部用 -energy 形式时传入 -E 即可。"""
    y = np.asarray(y_true).astype(np.int64).flatten()
    s = np.asarray(scores_higher_is_better, dtype=np.float64).flatten()
    fpr, tpr, _ = roc_curve(y, s)
    roc_auc = auc(fpr, tpr)
    prec, rec, _ = precision_recall_curve(y, s)
    pr_auc = auc(rec, prec)
    return {"roc_auc": float(roc_auc), "pr_auc": float(pr_auc)}


def unsafe_rate(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """FP / (TP+FP) 当正类为「预测可行」时。"""
    tp, fp, fn, tn = confusion_matrix_2x2(y_true, y_pred)
    return float(fp / (tp + fp)) if (tp + fp) > 0 else 0.0


def classification_report_dict(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    m = binary_metrics_at_threshold(y_true, y_pred)
    tp, fp, fn, tn = confusion_matrix_2x2(y_true, y_pred)
    m["tp"] = float(tp)
    m["fp"] = float(fp)
    m["fn"] = float(fn)
    m["tn"] = float(tn)
    return m
