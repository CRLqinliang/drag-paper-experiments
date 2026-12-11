"""Plot E08 Success@P curves from analyze or analyze_fixed_m summaries."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from new_experiment.paths import ensure_pythonpath

FIXED_M_METHODS = ["Min-J-C1", "Random-C1", "Max-J-C1", "Max-W1"]
BREADTH_METHODS = ["Min-J-C1", "Random-C1", "Min-J-C2", "Random-C2", "P10", "P50", "P90"]


def _fixed_m_points(cells, subset, action, method):
    cell = next(
        (
            c for c in cells
            if c["grasp_subset"] == subset and c["action_type"] == action and c["method"] == method
        ),
        None,
    )
    if not cell:
        return None
    xs, ys, lo, hi = [], [], [], []
    for key, x in (("success_at_1", 1), ("success_at_5", 5), ("success_at_10", 10), ("success_all", 11)):
        blob = cell.get(key) or {}
        if blob.get("mean") is None:
            continue
        xs.append(x)
        ys.append(float(blob["mean"]))
        lo.append(float(blob.get("lo") if blob.get("lo") is not None else blob["mean"]))
        hi.append(float(blob.get("hi") if blob.get("hi") is not None else blob["mean"]))
    return None if not xs else (xs, ys, lo, hi)


def plot_summary(summary_json: Path, out_dir: Path):
    import matplotlib.pyplot as plt

    blob = json.loads(summary_json.read_text(encoding="utf-8"))
    cells = blob["cells"]
    out_dir.mkdir(parents=True, exist_ok=True)
    fixed_m = any(isinstance(c.get("success_at_1"), dict) for c in cells)
    methods = FIXED_M_METHODS if fixed_m else BREADTH_METHODS
    for subset in sorted({c["grasp_subset"] for c in cells}):
        for action in sorted({c["action_type"] for c in cells}):
            fig, ax = plt.subplots(figsize=(5.0, 3.2))
            for method in methods:
                if fixed_m:
                    pts = _fixed_m_points(cells, subset, action, method)
                    if not pts:
                        continue
                    xs, ys, lo, hi = pts
                else:
                    pts = [
                        c for c in cells
                        if c["grasp_subset"] == subset
                        and c["action_type"] == action
                        and c["method"] == method
                        and c.get("mean") is not None
                    ]
                    if not pts:
                        continue
                    pts = sorted(pts, key=lambda c: int(c["P"]))
                    xs = [int(c["P"]) for c in pts]
                    ys = [float(c["mean"]) for c in pts]
                    lo = [float(c["lo"]) for c in pts]
                    hi = [float(c["hi"]) for c in pts]
                ax.plot(xs, ys, marker="o", label=method)
                ax.fill_between(xs, lo, hi, alpha=0.15)
            ax.set_xlabel("P (skeleton attempts)" if not fixed_m else "P / all")
            ax.set_ylabel("Success")
            ax.set_ylim(-0.05, 1.05)
            ax.set_title(f"{subset} / {action}")
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)
            if fixed_m:
                ax.set_xticks([1, 5, 10, 11], ["1", "5", "10", "all"])
            fig.tight_layout()
            fig.savefig(out_dir / f"e08_{subset}_{action}.png", dpi=160)
            plt.close(fig)
    print(f"[e08/plot] wrote figures -> {out_dir}")


def main():
    ensure_pythonpath()
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    plot_summary(Path(args.summary), Path(args.output))


if __name__ == "__main__":
    main()
