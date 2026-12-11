"""实验二 4.8 风格：按能量分箱看 K 的分布（箱线 / 条形）。"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np


def plot_energy_bin_bar_k(
    energy: np.ndarray,
    k: np.ndarray,
    n_bins: int = 5,
    save_path: Optional[Path] = None,
):
    import matplotlib.pyplot as plt

    e = np.asarray(energy, dtype=np.float64).flatten()
    k_arr = np.asarray(k, dtype=np.float64).flatten()
    assert e.size == k_arr.size and e.size > 0
    qs = np.quantile(e, np.linspace(0, 1, n_bins + 1))
    centers = []
    means = []
    stds = []
    counts = []
    for b in range(n_bins):
        lo, hi = qs[b], qs[b + 1]
        if b == n_bins - 1:
            m = (e >= lo) & (e <= hi)
        else:
            m = (e >= lo) & (e < hi)
        sub = k_arr[m]
        if sub.size == 0:
            continue
        centers.append(0.5 * (lo + hi))
        means.append(float(np.mean(sub)))
        stds.append(float(np.std(sub)) if sub.size > 1 else 0.0)
        counts.append(int(sub.size))
    fig, ax = plt.subplots(figsize=(7, 4))
    if centers:
        x = np.arange(len(centers))
        ax.bar(x, means, yerr=stds, capsize=3, alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels([f"bin {i+1} (n={counts[i]})" for i in range(len(centers))], rotation=15, ha="right")
    ax.set_ylabel("mean K_H")
    ax.set_xlabel("energy quantile bin")
    ax.set_title("K vs energy bin")
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
