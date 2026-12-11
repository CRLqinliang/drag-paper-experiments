"""Plot E2 task-wise ρ and S_K curves."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from new_experiment.paths import NEW_EXPERIMENT_ROOT


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default=str(NEW_EXPERIMENT_ROOT / "experiments" / "e02_surrogate_ranking" / "results"))
    args = p.parse_args()
    out = Path(args.results)
    macro = json.loads((out / "e02_macro.json").read_text())
    methods = list(macro.keys())
    rhos = [macro[m]["rho_mean"] or 0 for m in methods]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.bar(range(len(methods)), rhos)
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels(methods, rotation=20, ha="right")
    ax.set_ylabel("macro Spearman ρ")
    ax.set_title("E2: surrogate vs J_shgdp")
    fig.tight_layout()
    fig.savefig(out / "e02_rho.pdf")
    fig.savefig(out / "e02_rho.png", dpi=150)
    plt.close(fig)

    # S_K curves
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for m in methods:
        ks = sorted(int(k) for k in macro[m]["S_K"])
        ax.plot(ks, [macro[m]["S_K"][str(k)] for k in ks], "o-", label=m)
    ax.set_xlabel("K")
    ax.set_ylabel("S_K")
    ax.legend(fontsize=7)
    ax.set_title("E2: screening S_K")
    fig.tight_layout()
    fig.savefig(out / "e02_sk.pdf")
    print(f"wrote plots to {out}")


if __name__ == "__main__":
    main()
