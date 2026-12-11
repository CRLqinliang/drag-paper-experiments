"""Plot E5 recovery rates."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

from new_experiment.paths import NEW_EXPERIMENT_ROOT


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default=str(NEW_EXPERIMENT_ROOT / "experiments" / "e05_infeasible_repair" / "results"))
    args = p.parse_args()
    out = Path(args.results)
    s = json.loads((out / "e05_summary.json").read_text())
    methods = list(s["by_method"])
    vals = [s["by_method"][m]["R_trial"] for m in methods]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.bar(range(len(methods)), vals)
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels(methods, rotation=15, ha="right")
    ax.set_ylabel("R_trial")
    ax.set_title("E5: recovery rate")
    fig.tight_layout()
    fig.savefig(out / "e05_recovery.pdf")
    print(f"wrote {out / 'e05_recovery.pdf'}")


if __name__ == "__main__":
    main()
