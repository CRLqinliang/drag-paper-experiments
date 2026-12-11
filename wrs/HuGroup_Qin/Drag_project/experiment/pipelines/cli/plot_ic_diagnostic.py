"""Plot IC diagnostic trajectory overlays and summary metrics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _xy(se2) -> np.ndarray:
    arr = np.asarray(se2, dtype=np.float64)
    return arr[:, :2]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--diagnostic_dir", required=True)
    p.add_argument("--out", default=None)
    p.add_argument(
        "--conditions",
        default="base,plus_dev,plus_cmp_0.05,plus_cmp_0.1",
        help="Comma-separated condition keys to overlay",
    )
    args = p.parse_args(argv)

    ddir = Path(args.diagnostic_dir)
    raw = json.loads((ddir / "raw.json").read_text(encoding="utf-8"))
    out = Path(args.out) if args.out else ddir.parent / "figures" / "ic_trajectory_diagnostic.png"
    out.parent.mkdir(parents=True, exist_ok=True)

    plots = raw.get("plot_trajectories") or {}
    keys = [k.strip() for k in args.conditions.split(",") if k.strip()]
    keys = [k for k in keys if k in plots]
    if not keys:
        # Fall back to whatever exists.
        keys = list(plots.keys())[:4]
    if not keys:
        raise SystemExit("no plot_trajectories in diagnostic raw.json")

    fig, axes = plt.subplots(1, len(keys), figsize=(3.2 * len(keys), 3.4), sharex=True, sharey=True)
    if len(keys) == 1:
        axes = [axes]
    colors = {"initial": "0.5", "selected": "C3"}
    for ax, key in zip(axes, keys):
        blob = plots[key]
        init = _xy(blob["initial_se2"])
        ax.plot(init[:, 0], init[:, 1], "-", color=colors["initial"], lw=1.5, label="initial")
        ax.scatter(init[0, 0], init[0, 1], c="k", s=18, zorder=4)
        if blob.get("selected_se2") is not None:
            sel = _xy(blob["selected_se2"])
            ax.plot(sel[:, 0], sel[:, 1], "-", color=colors["selected"], lw=1.8, label="selected")
        title = key
        hp = "pass" if blob.get("hard_pass") else "fail"
        j = blob.get("j_shgdp")
        d = blob.get("j_dev")
        c = blob.get("j_cmp")
        ax.set_title(
            f"{title}\n{hp}; J={j if j is None else f'{j:.3g}'}, "
            f"D={d if d is None else f'{d:.3g}'}, C={c if c is None else f'{c:.3g}'}",
            fontsize=8,
        )
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, loc="best")
    fig.suptitle(f"IC diagnostic overlays (task {raw.get('plot_task_id')})", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"[plot_ic_diagnostic] wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
