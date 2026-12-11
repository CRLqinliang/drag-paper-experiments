"""Plot E1 Λ–release mass heatmaps and posterior release counts."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from new_experiment.paths import NEW_EXPERIMENT_ROOT


def _load_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default=str(NEW_EXPERIMENT_ROOT / "experiments" / "e01_prior_anatomy" / "results"))
    args = p.parse_args()
    out = Path(args.results)
    rows = _load_csv(out / "e01_rows.csv")
    if not rows:
        print("no rows")
        return

    # posterior expected release by lambda
    by_lam: dict[float, list[float]] = {}
    for r in rows:
        lam = float(r["lambda_gen"])
        by_lam.setdefault(lam, []).append(float(r.get("posterior_n_rg", 0)) + float(r.get("posterior_n_sw", 0)))

    lams = sorted(by_lam)
    means = [float(np.mean(by_lam[l])) for l in lams]
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(lams, means, "o-")
    ax.set_xlabel(r"$\Lambda$")
    ax.set_ylabel("posterior expected releases")
    ax.set_title("E1: posterior release count vs Λ")
    fig.tight_layout()
    fig.savefig(out / "e01_posterior_release.pdf")
    fig.savefig(out / "e01_posterior_release.png", dpi=150)
    plt.close(fig)
    print(f"wrote {out / 'e01_posterior_release.pdf'}")


if __name__ == "__main__":
    main()
