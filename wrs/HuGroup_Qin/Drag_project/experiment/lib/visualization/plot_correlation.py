"""实验二：散点图。"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np


def plot_scatter_xy(
    x: np.ndarray,
    y: np.ndarray,
    xlabel: str,
    ylabel: str,
    title: str,
    save_path: Optional[Path] = None,
):
    import matplotlib.pyplot as plt

    x = np.asarray(x, dtype=np.float64).flatten()
    y = np.asarray(y, dtype=np.float64).flatten()
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(x, y, alpha=0.3, s=8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
