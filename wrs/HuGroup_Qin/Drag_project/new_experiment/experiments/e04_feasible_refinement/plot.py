"""E04 2×2 empirical-attainment curves vs deviation budget B."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from new_experiment.common.bootstrap import parent_cluster_bootstrap
from new_experiment.common.results_io import load_json
from new_experiment.experiments.cal_joint.e04_pareto_lib import select_under_budget
from new_experiment.paths import NEW_EXPERIMENT_ROOT


OBJ_METHODS = [
    "j_pos", "j_esdp_only", "j_esdp_without_beta", "j_best", "j_esdp",
]
OPT_METHODS = ["j_esdp", "cma_es_surrogate", "random_bspline"]
LABELS = {
    "j_pos": r"$J_{\rm pos}$",
    "j_esdp_only": r"$J_{\rm esdp}$",
    "j_esdp_without_beta": r"$J_{\rm esdp}^{-\beta}+J_{\rm pos}$",
    "j_best": r"$J_{\rm best}+J_{\rm pos}$",
    "j_esdp": r"$J_{\rm esdp}+J_{\rm pos}$",
    "cma_es_surrogate": "CMA-ES (surrogate)",
    "random_bspline": "Random-110",
}


def _load_rows(results: Path) -> list[dict]:
    jsonl = results / "e04_rows.jsonl"
    if jsonl.is_file():
        return [json.loads(l) for l in jsonl.read_text().splitlines() if l.strip()]
    return load_json(results / "e04_rows.json")


def _verified(row: dict, results: Path) -> list[dict]:
    rel = row.get("candidate_file")
    if rel:
        blob = load_json(results / rel)
        return list(blob.get("verified") or [])
    return list(row.get("verified") or [])


def _grid_and_curves(rows: list[dict], methods: list[str], results: Path):
    by = defaultdict(list)
    for r in rows:
        if r["method"] in methods:
            by[r["method"]].append(r)
    all_b = {0.0}
    trial_sel = {}
    for m, sub in by.items():
        for r in sub:
            verified = _verified(r, results)
            key = (m, r["task_id"], int(r["seed"]))
            trial_sel[key] = {
                "parent_id": str(r.get("parent_id") or r["task_id"]),
                "verified": verified,
                "c0": float(r["initial_c_star"]),
                "j0": float(r["initial_j_shgdp"]),
            }
            for c in verified:
                if bool(c.get("hard_pass")) and np.isfinite(float(c["j_dev"])):
                    all_b.add(float(c["j_dev"]))
    grid = np.asarray(sorted(all_b), dtype=np.float64)
    out = {}
    for m in methods:
        r0_mat, dj_mat, parents = [], [], []
        keys = [k for k in trial_sel if k[0] == m]
        for key in keys:
            t = trial_sel[key]
            parents.append(t["parent_id"])
            r0_row, dj_row = [], []
            for b in grid:
                sel = select_under_budget(t["verified"], float(b))
                if sel is None:
                    r0_row.append(0.0)
                    dj_row.append(np.nan)
                    continue
                r0_row.append(1.0 if float(sel["c_star"]) == 0.0 else 0.0)
                if float(sel["c_star"]) == float(t["c0"]) and float(t["c0"]) > 0.0:
                    dj_row.append(float(t["j0"]) - float(sel["j_shgdp"]))
                else:
                    dj_row.append(np.nan)
            r0_mat.append(r0_row)
            dj_mat.append(dj_row)
        if not r0_mat:
            out[m] = None
            continue
        r0 = np.asarray(r0_mat, dtype=np.float64)
        dj = np.asarray(dj_mat, dtype=np.float64)
        mean_r0 = np.mean(r0, axis=0)
        # parent bootstrap at each B for R0
        lo, hi = [], []
        for j in range(grid.size):
            boot = parent_cluster_bootstrap(parents, r0[:, j].tolist(), seed=j, n_boot=500)
            lo.append(boot["lo"])
            hi.append(boot["hi"])
        mean_dj = np.nanmean(dj, axis=0)
        n_tie = np.sum(np.isfinite(dj), axis=0)
        out[m] = {
            "R0": mean_r0, "R0_lo": np.asarray(lo), "R0_hi": np.asarray(hi),
            "neg_dj": mean_dj, "n_tie": n_tie,
        }
    return grid, out


def _panel(ax, grid, curves, methods, ylabel, key):
    for m in methods:
        c = curves.get(m)
        if c is None:
            continue
        y = c[key]
        ax.plot(grid, y, label=LABELS.get(m, m))
        if key == "R0":
            ax.fill_between(grid, c["R0_lo"], c["R0_hi"], alpha=0.15)
    ax.set_xlabel(r"$B$")
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--results",
        default=str(
            NEW_EXPERIMENT_ROOT / "experiments" / "e04_feasible_refinement" / "results_test_pareto_50_k10"
        ),
    )
    p.add_argument(
        "--out",
        default=str(NEW_EXPERIMENT_ROOT.parent / "paper" / "figures" / "e04_pareto_bdev.pdf"),
    )
    args = p.parse_args()
    results = Path(args.results)
    rows = _load_rows(results)
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=True)
    g1, c1 = _grid_and_curves(rows, OBJ_METHODS, results)
    g2, c2 = _grid_and_curves(rows, OPT_METHODS, results)
    _panel(axes[0, 0], g1, c1, OBJ_METHODS, r"$R_0(B)$", "R0")
    axes[0, 0].set_title("(a) Soft objectives")
    _panel(axes[0, 1], g2, c2, OPT_METHODS, r"$R_0(B)$", "R0")
    axes[0, 1].set_title("(b) Search methods")
    _panel(axes[1, 0], g1, c1, OBJ_METHODS, r"$-\Delta J_{\rm shgdp}^{\rm tie}(B)$", "neg_dj")
    axes[1, 0].set_title("(c) Soft objectives (tie)")
    _panel(axes[1, 1], g2, c2, OPT_METHODS, r"$-\Delta J_{\rm shgdp}^{\rm tie}(B)$", "neg_dj")
    axes[1, 1].set_title("(d) Search methods (tie)")
    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    fig.savefig(results / "e04_pareto_bdev.pdf")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
