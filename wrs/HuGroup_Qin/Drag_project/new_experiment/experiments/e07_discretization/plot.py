"""Plot E7 hard-pass heatmap and SoftDP stability."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from new_experiment.paths import NEW_EXPERIMENT_ROOT


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default=str(NEW_EXPERIMENT_ROOT / "experiments" / "e07_discretization" / "results"))
    args = p.parse_args()
    out = Path(args.results)
    rows = list(csv.DictReader((out / "e07_rows.csv").open()))
    alphas = sorted({float(r["resolution_scale"]) for r in rows})
    taus = sorted({float(r["tau_joint_deg"]) for r in rows})
    mat = np.zeros((len(alphas), len(taus)))
    for i, a in enumerate(alphas):
        for j, t in enumerate(taus):
            vals = [
                1.0 if r["final_hard_pass"] in ("True", "true", "1") else 0.0
                for r in rows
                if float(r["resolution_scale"]) == a and float(r["tau_joint_deg"]) == t
            ]
            mat[i, j] = float(np.mean(vals)) if vals else np.nan
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(mat, origin="lower", aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(range(len(taus)))
    ax.set_xticklabels([f"{t:g}" for t in taus])
    ax.set_yticks(range(len(alphas)))
    ax.set_yticklabels([f"{a:g}" for a in alphas])
    ax.set_xlabel(r"$\tau_j$ (deg)")
    ax.set_ylabel(r"$\alpha$")
    ax.set_title("E7: hard-pass rate")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out / "e07_hardpass_heatmap.pdf")

    soft = json.loads((out / "e07_soft_stability.json").read_text())
    xs = sorted(float(k) for k in soft["rho_vs_alpha1"])
    ys = [soft["rho_vs_alpha1"][str(x)] for x in xs]
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    ax.plot(xs, ys, "o-")
    ax.set_xlabel(r"$\alpha$")
    ax.set_ylabel(r"Spearman$\rho(J_{esdp}^{(\alpha)}, J_{esdp}^{(1)})$")
    ax.set_title("E7: SoftDP rank stability")
    fig.tight_layout()
    fig.savefig(out / "e07_soft_rho.pdf")
    print(f"wrote plots to {out}")


if __name__ == "__main__":
    main()
