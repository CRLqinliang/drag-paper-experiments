"""实验一：ROC/PR/混淆矩阵/能量分布。"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def plot_roc_curve(
    y_true: np.ndarray,
    neg_energy: np.ndarray,
    save_path: Optional[Path] = None,
):
    from sklearn.metrics import auc, roc_curve
    import matplotlib.pyplot as plt

    y = np.asarray(y_true).astype(np.int64).flatten()
    s = -np.asarray(neg_energy, dtype=np.float64).flatten()
    fpr, tpr, _ = roc_curve(y, s)
    r = auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label=f"ROC-AUC={r:.4f}")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("FPR")
    ax.set_ylabel("TPR")
    ax.legend()
    ax.set_title("ROC")
    if save_path is not None:
        _ensure_parent(Path(save_path))
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig, r


def plot_pr_curve(
    y_true: np.ndarray,
    neg_energy: np.ndarray,
    save_path: Optional[Path] = None,
):
    from sklearn.metrics import auc, precision_recall_curve
    import matplotlib.pyplot as plt

    y = np.asarray(y_true).astype(np.int64).flatten()
    s = -np.asarray(neg_energy, dtype=np.float64).flatten()
    prec, rec, _ = precision_recall_curve(y, s)
    pr_auc = auc(rec, prec)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(rec, prec, label=f"PR-AUC={pr_auc:.4f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend()
    ax.set_title("PR")
    if save_path is not None:
        _ensure_parent(Path(save_path))
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig, pr_auc


def plot_energy_distribution(
    y_true: np.ndarray,
    e_np: np.ndarray,
    cls_thr: float,
    save_path: Optional[Path] = None,
):
    """E_max 按真实标签分组的直方图，竖线标出 cls_thr。"""
    import matplotlib.pyplot as plt

    y = np.asarray(y_true, dtype=np.int64).flatten()
    e = np.asarray(e_np, dtype=np.float64).flatten()
    e0 = e[y == 0]
    e1 = e[y == 1]
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(e.min(), e.max(), 60)
    ax.hist(e0, bins=bins, alpha=0.6, label="infeasible (y=0)", color="steelblue")
    ax.hist(e1, bins=bins, alpha=0.6, label="feasible (y=1)", color="darkorange")
    ax.axvline(cls_thr, color="red", linestyle="--", linewidth=1.5, label=f"cls_thr={cls_thr:.3f}")
    ax.set_xlabel("E_max")
    ax.set_ylabel("Count")
    ax.set_title("Energy Distribution by Class")
    ax.legend()
    fig.tight_layout()
    if save_path is not None:
        _ensure_parent(Path(save_path))
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return fig


def plot_confusion(
    tp: int,
    fp: int,
    fn: int,
    tn: int,
    save_path: Optional[Path] = None,
):
    import matplotlib.pyplot as plt

    cm = np.array([[tn, fp], [fn, tp]], dtype=np.float64)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred 0", "Pred 1"])
    ax.set_yticklabels(["True 0", "True 1"])
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{int(v)}", ha="center", va="center", color="black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("Confusion")
    if save_path is not None:
        _ensure_parent(Path(save_path))
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
