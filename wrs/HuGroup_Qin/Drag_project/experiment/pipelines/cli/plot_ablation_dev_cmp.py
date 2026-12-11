"""Plot FP/FC J_dev / J_cmp ablation: metric bars + 2x2 qualitative trajectories."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--summary", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--task_id", default=None, help="Optional task id for qualitative panel")
    return p


def _plot_bars(summary: dict, out_dir: Path, dpi: int) -> None:
    order = ["fp_full", "fp_no_dev", "fc_full", "fc_no_cmp"]
    labels = {
        "fp_full": "FP full",
        "fp_no_dev": r"FP w/o $J_{\mathrm{dev}}$",
        "fc_full": "FC full",
        "fc_no_cmp": r"FC w/o $J_{\mathrm{cmp}}$",
    }
    metrics = [
        ("j_shgdp", r"$\overline{J}_{\mathrm{shgdp}}$"),
        ("dev", r"$\overline{D}_{\mathrm{BS}}$"),
        ("j_cmp", r"$\overline{J}_{\mathrm{cmp}}$"),
        ("xy_turn_ratio", r"$\overline{T}/\overline{T}^{0}$"),
        ("self_x_rate", r"self-intersect rate"),
        ("improve_rate", r"$I_K$"),
    ]
    present = [k for k in order if k in summary]
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.8), constrained_layout=True)
    x = np.arange(len(present))
    colors = ["#B23A2B", "#E89C8F", "#2F5D8C", "#8FB4D8"]
    for ax, (key, title) in zip(axes.ravel(), metrics):
        vals = [float(summary[k].get(key, float("nan"))) for k in present]
        ax.bar(x, vals, color=colors[: len(present)], edgecolor="none")
        ax.set_xticks(x)
        ax.set_xticklabels([labels[k] for k in present], rotation=20, ha="right", fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.grid(True, axis="y", alpha=0.3)
    fig.suptitle(r"Paired FP/FC ablation of $J_{\mathrm{dev}}$ and $J_{\mathrm{cmp}}$", fontsize=12)
    stem = out_dir / "exp2_ablation_dev_cmp"
    fig.savefig(f"{stem}.png", dpi=dpi)
    fig.savefig(f"{stem}.pdf")
    plt.close(fig)
    print(f"[ablation-plot] wrote {stem}.png")


def _pick_task(traj_dir: Path, task_id: str | None) -> str | None:
    files = sorted(traj_dir.glob("fp_full__*.npz"))
    if not files:
        return None
    if task_id is not None:
        return task_id
    # Prefer a task present under all four conditions.
    for f in files:
        tid = f.stem.split("__", 1)[1]
        ok = all((traj_dir / f"{cond}__{tid}.npz").exists() for cond in (
            "fp_full", "fp_no_dev", "fc_full", "fc_no_cmp",
        ))
        if ok:
            return tid
    return files[0].stem.split("__", 1)[1]


def _annotate(ax, blob) -> None:
    j0 = float(blob["initial_j_shgdp"])
    j1 = float(blob["selected_j_shgdp"])
    d1 = float(blob["dev"])
    c1 = float(blob["j_cmp"]) if np.isfinite(blob["j_cmp"]) else float("nan")
    ax.set_title(
        rf"$J$: {j0:.2f}$\rightarrow${j1:.2f}, "
        rf"$D$: {d1:.3f}, $J_{{\mathrm{{cmp}}}}$: {c1:.3f}",
        fontsize=8,
    )


def _plot_qualitative(out_dir: Path, dpi: int, task_id: str | None) -> None:
    traj_dir = out_dir / "trajectories"
    if not traj_dir.is_dir():
        print("[ablation-plot] no trajectories/; skip qualitative 2x2")
        return
    tid = _pick_task(traj_dir, task_id)
    if tid is None:
        print("[ablation-plot] no fp_full trajectories; skip qualitative 2x2")
        return
    panels = [
        ("fp_full", "FP full"),
        ("fp_no_dev", r"FP w/o $J_{\mathrm{dev}}$"),
        ("fc_full", "FC full"),
        ("fc_no_cmp", r"FC w/o $J_{\mathrm{cmp}}$"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.4), constrained_layout=True)
    for ax, (cond, title) in zip(axes.ravel(), panels):
        path = traj_dir / f"{cond}__{tid}.npz"
        if not path.exists():
            ax.set_title(f"{title} (missing)")
            ax.axis("off")
            continue
        blob = np.load(path)
        init = np.asarray(blob["initial_se2"])
        sel = np.asarray(blob["selected_se2"])
        ax.plot(init[:, 0], init[:, 1], "--", color="#888888", lw=1.4, label="init")
        ax.plot(sel[:, 0], sel[:, 1], "-", color="#B23A2B", lw=1.8, label="final")
        ax.scatter([init[0, 0], init[-1, 0]], [init[0, 1], init[-1, 1]],
                   c=["#2F5D8C", "#2F5D8C"], s=18, zorder=3)
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(True, alpha=0.25)
        ax.set_xlabel(title, fontsize=10)
        _annotate(ax, blob)
        ax.legend(fontsize=7, loc="best")
    fig.suptitle(f"Ablation qualitative overlay (task {tid})", fontsize=11)
    stem = out_dir / "exp2_ablation_dev_cmp_qualitative"
    fig.savefig(f"{stem}.png", dpi=dpi)
    fig.savefig(f"{stem}.pdf")
    plt.close(fig)
    print(f"[ablation-plot] wrote {stem}.png")


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    summary = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _plot_bars(summary, out_dir, args.dpi)
    _plot_qualitative(out_dir, args.dpi, args.task_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
