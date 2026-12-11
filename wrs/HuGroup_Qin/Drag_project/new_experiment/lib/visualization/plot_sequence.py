"""实验三：grasp 序列时间线。"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np


def plot_grasp_timeline(
    g_seq: np.ndarray,
    save_path: Optional[Path] = None,
):
    import matplotlib.pyplot as plt

    g = np.asarray(g_seq, dtype=np.int64).flatten()
    t = np.arange(len(g))
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.step(t, g, where="post")
    ax.set_xlabel("k")
    ax.set_ylabel("grasp id")
    ax.set_title("Grasp along trajectory")
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
