"""Four-panel summary figure for SoftDP / HG-DP gap validation."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from new_experiment.common.results_io import load_json
from new_experiment.paths import NEW_EXPERIMENT_ROOT, ensure_pythonpath


def _parse():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--summary",
        default=str(NEW_EXPERIMENT_ROOT / "experiments" / "e02_surrogate_gap_validation" / "results" / "summary.json"),
    )
    p.add_argument(
        "--output",
        default=str(NEW_EXPERIMENT_ROOT / "experiments" / "e02_surrogate_gap_validation" / "results" / "gap_summary.png"),
    )
    return p.parse_args()


def _mean(d):
    if d is None:
        return float("nan")
    if isinstance(d, dict):
        return float(d.get("mean") if d.get("mean") is not None else float("nan"))
    return float(d)


def main():
    ensure_pythonpath()
    args = _parse()
    s = load_json(Path(args.summary))
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 7.5))

    # Gap 1
    ax = axes[0, 0]
    g1 = s["gap1_local_classification"]["task_macro"]
    keys = ["auroc", "ap", "f1", "ece"]
    ax.bar(keys, [_mean(g1.get(k)) for k in keys], color=["#4C72B0", "#55A868", "#C44E52", "#8172B2"])
    ax.set_ylim(0, 1.05)
    ax.set_title("Gap1: local EBM vs hard nodes")
    ax.set_ylabel("task-macro")

    # Objective ranking comparison
    ax = axes[0, 1]
    g2 = s["gap2_ranking"]["pos_cost_hp"]
    methods = ["j_esdp", "j_pos", "j_btl", "j_pr_pos", "j_pr_btl"]
    labels_obj = ["esdp", "pos", "btl", "pr-pos", "pr-btl"]
    x = np.arange(len(methods))
    ax.bar(x - 0.15, [_mean(g2[m]["rho"]) for m in methods], width=0.3, label="Spearman")
    ax.bar(x + 0.15, [_mean(g2[m]["kappa"]) for m in methods], width=0.3, label="Kendall")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_obj, rotation=20)
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False)
    ax.set_title("Objective ranking vs J_shgdp")

    # Objective hard-pass screening
    ax = axes[1, 0]
    g3 = s["gap3_detection_leakage"]
    det = g3["detection"]
    ax.bar(x - 0.15, [_mean(det[m]["ap"]) for m in methods], width=0.3, label="AP")
    ax.bar(x + 0.15, [_mean(det[m]["S_5"]) for m in methods], width=0.3, label="S5")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_obj, rotation=20)
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False)
    leak = g3["leakage"]
    ax.set_title(
        f"Screening/leak  finite={_mean(leak.get('frac_finite_jesdp')):.2f} "
        f"Qmed={_mean(leak.get('soft_mass_median')):.2g}"
    )

    # Gap 4 deltas
    ax = axes[1, 1]
    d = s["gap4_oracle_ablation"]["ranking_pos_cost_hp"]
    labels = ["Δρ node", "Δρ edge", "Δρ edge-node", "Δκ node", "Δκ edge"]
    vals = [
        d.get("delta_node_minus_base_rho"),
        d.get("delta_edge_minus_base_rho"),
        d.get("delta_edge_minus_node_rho"),
        d.get("delta_node_minus_base_kappa"),
        d.get("delta_edge_minus_base_kappa"),
    ]
    vals = [float("nan") if v is None else float(v) for v in vals]
    colors = ["#55A868" if (np.isfinite(v) and v >= 0) else "#C44E52" for v in vals]
    ax.bar(labels, vals, color=colors)
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_title("Gap4: oracle improvements")
    ax.tick_params(axis="x", rotation=20)

    fig.tight_layout()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"[plot] -> {out}", flush=True)


if __name__ == "__main__":
    main()
