"""从已保存的 summary JSON 批量出图（不重新跑 EBM）。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import numpy as np

from .plot_classification import plot_confusion, plot_pr_curve, plot_roc_curve


def load_summary_json(path: Path) -> Dict[str, Any]:
    import json

    with open(path, encoding="utf-8") as f:
        return json.load(f)


def render_exp1_figures(summary: Dict[str, Any], figure_dir: Path) -> None:
    figure_dir = Path(figure_dir)
    figure_dir.mkdir(parents=True, exist_ok=True)
    y = np.asarray(summary.get("y_true", []), dtype=np.float64)
    e = np.asarray(summary.get("energies", []), dtype=np.float64)
    if y.size and e.size:
        plot_roc_curve(y, e, save_path=figure_dir / "roc.png")
        plot_pr_curve(y, e, save_path=figure_dir / "pr.png")
    cm = summary.get("confusion", {})
    if cm and all(k in cm for k in ("tp", "fp", "fn", "tn")):
        plot_confusion(
            int(cm["tp"]),
            int(cm["fp"]),
            int(cm["fn"]),
            int(cm["tn"]),
            save_path=figure_dir / "confusion.png",
        )
