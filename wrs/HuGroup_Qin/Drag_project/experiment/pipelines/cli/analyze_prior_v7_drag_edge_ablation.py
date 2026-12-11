"""Analyze prior-v7 drag-edge oracle ablation scores."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from experiment.protocol_v2.stats import bootstrap_ci


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Analyze drag-edge ablation")
    p.add_argument("--scores", required=True, help="scores.json from the ablation runner")
    p.add_argument("--out_dir", default=None)
    return p


def _spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    if x.size < 2 or y.size < 2:
        return None
    if np.unique(x).size < 2 or np.unique(y).size < 2:
        return None
    try:
        from scipy.stats import spearmanr
        return float(spearmanr(x, y).statistic)
    except Exception:
        rx = np.argsort(np.argsort(x)).astype(np.float64)
        ry = np.argsort(np.argsort(y)).astype(np.float64)
        return float(np.corrcoef(rx, ry)[0, 1])


def _pack_ci(xs: list[float]) -> dict:
    point, ci = bootstrap_ci(xs)
    return {
        "mean": float(point),
        "ci95": list(ci) if ci is not None else [float("nan"), float("nan")],
        "n": len([v for v in xs if v is not None and np.isfinite(v)]),
        "values": [float(v) for v in xs if v is not None and np.isfinite(v)],
    }


def _finite_pairs(a: list[float], b: list[float]) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for u, v in zip(a, b):
        if u is None or v is None:
            continue
        if math.isfinite(float(u)) and math.isfinite(float(v)):
            xs.append(float(u))
            ys.append(float(v))
    return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)


def analyze(scores: list[dict]) -> dict:
    task_rows = []
    all_ret, all_dj = [], []
    n_full_pass = n_node_pass = n_node_only_fail = n_total = 0
    rho_node_full, rho_esdp_full, rho_edge_full = [], [], []
    delta_rho = []

    for task in scores:
        cands = task["candidates"]
        n_total += len(cands)
        j_full = [float(c["j_full"]) for c in cands]
        j_node = [float(c["j_node"]) for c in cands]
        j_esdp = [float(c["j_esdp"]) for c in cands]
        j_edge = [float(c["j_esdp_edge"]) for c in cands]
        hp_full = [bool(c["hard_pass_full"]) for c in cands]
        hp_node = [bool(c["hard_pass_node"]) for c in cands]

        n_full_pass += sum(hp_full)
        n_node_pass += sum(hp_node)
        n_node_only_fail += sum(1 for a, b in zip(hp_node, hp_full) if a and not b)

        ret = [
            float(c["edge_mass_retention"])
            for c in cands
            if c.get("edge_mass_retention") is not None
            and math.isfinite(float(c["edge_mass_retention"]))
            and bool(c["hard_pass_node"])
        ]
        dj = [
            float(c["delta_j_edge"])
            for c in cands
            if c.get("delta_j_edge") is not None
            and math.isfinite(float(c["delta_j_edge"]))
            and bool(c["hard_pass_full"])
        ]
        all_ret.extend(ret)
        all_dj.extend(dj)

        # Rank correlations on full hard-pass only (same Exp2 hard-pass protocol).
        idx = [i for i, ok in enumerate(hp_full) if ok]
        if len(idx) >= 3:
            y = np.asarray([j_full[i] for i in idx], dtype=np.float64)
            xn, _ = _finite_pairs([j_node[i] for i in idx], [j_full[i] for i in idx])
            # Recompute with aligned arrays from idx.
            xn = np.asarray([j_node[i] for i in idx], dtype=np.float64)
            xe = np.asarray([j_esdp[i] for i in idx], dtype=np.float64)
            xg = np.asarray([j_edge[i] for i in idx], dtype=np.float64)
            # Keep only rows where surrogate/node are finite.
            m_node = np.isfinite(xn) & np.isfinite(y)
            m_esdp = np.isfinite(xe) & np.isfinite(y)
            m_edge = np.isfinite(xg) & np.isfinite(y)
            r_n = _spearman(xn[m_node], y[m_node]) if m_node.sum() >= 3 else None
            r_e = _spearman(xe[m_esdp], y[m_esdp]) if m_esdp.sum() >= 3 else None
            r_g = _spearman(xg[m_edge], y[m_edge]) if m_edge.sum() >= 3 else None
            if r_n is not None:
                rho_node_full.append(r_n)
            if r_e is not None:
                rho_esdp_full.append(r_e)
            if r_g is not None:
                rho_edge_full.append(r_g)
            if r_e is not None and r_g is not None:
                delta_rho.append(r_g - r_e)
            task_rows.append({
                "task_id": task["task_id"],
                "n_candidates": len(cands),
                "n_hard_pass_full": int(sum(hp_full)),
                "n_hard_pass_node": int(sum(hp_node)),
                "n_node_pass_full_fail": int(sum(1 for a, b in zip(hp_node, hp_full) if a and not b)),
                "edge_mass_retention_mean": float(np.mean(ret)) if ret else float("nan"),
                "delta_j_edge_mean": float(np.mean(dj)) if dj else float("nan"),
                "rho_node_vs_full": r_n,
                "rho_esdp_vs_full": r_e,
                "rho_esdp_edge_vs_full": r_g,
                "delta_rho_edge_minus_esdp": (
                    None if (r_e is None or r_g is None) else float(r_g - r_e)
                ),
            })
        else:
            task_rows.append({
                "task_id": task["task_id"],
                "n_candidates": len(cands),
                "n_hard_pass_full": int(sum(hp_full)),
                "n_hard_pass_node": int(sum(hp_node)),
                "n_node_pass_full_fail": int(sum(1 for a, b in zip(hp_node, hp_full) if a and not b)),
                "edge_mass_retention_mean": float(np.mean(ret)) if ret else float("nan"),
                "delta_j_edge_mean": float(np.mean(dj)) if dj else float("nan"),
                "rho_node_vs_full": None,
                "rho_esdp_vs_full": None,
                "rho_esdp_edge_vs_full": None,
                "delta_rho_edge_minus_esdp": None,
            })

    summary = {
        "n_tasks": len(scores),
        "n_candidates": n_total,
        "n_hard_pass_full": n_full_pass,
        "n_hard_pass_node": n_node_pass,
        "n_node_pass_full_fail": n_node_only_fail,
        "frac_node_pass_full_fail": (
            float(n_node_only_fail / n_total) if n_total else float("nan")
        ),
        "edge_mass_retention": _pack_ci(all_ret),
        "delta_j_edge": _pack_ci(all_dj),
        "rho_node_vs_full": _pack_ci(rho_node_full),
        "rho_esdp_vs_full": _pack_ci(rho_esdp_full),
        "rho_esdp_edge_vs_full": _pack_ci(rho_edge_full),
        "delta_rho_edge_minus_esdp": _pack_ci(delta_rho),
        "tasks": task_rows,
    }
    return summary


def write_figures(summary: dict, out_dir: Path) -> list[Path]:
    import matplotlib.pyplot as plt

    outs: list[Path] = []
    # Correlation comparison bar.
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    labels = [
        r"$\rho(J_{\mathrm{node}},J_{\mathrm{full}})$",
        r"$\rho(J_{\mathrm{esdp}},J_{\mathrm{full}})$",
        r"$\rho(J_{\mathrm{esdp+edge}},J_{\mathrm{full}})$",
    ]
    keys = ["rho_node_vs_full", "rho_esdp_vs_full", "rho_esdp_edge_vs_full"]
    means = [summary[k]["mean"] for k in keys]
    cis = [summary[k]["ci95"] for k in keys]
    yerr = np.array([
        [m - c[0] for m, c in zip(means, cis)],
        [c[1] - m for m, c in zip(means, cis)],
    ])
    xs = np.arange(len(labels))
    ax.bar(xs, means, yerr=yerr, capsize=4, color=["#6c8ebf", "#4a9f8a", "#d4a017"])
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_ylabel("task-wise Spearman")
    ax.axhline(0.0, color="k", lw=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    p1 = out_dir / "drag_edge_rho_compare"
    fig.savefig(p1.with_suffix(".png"), dpi=200, bbox_inches="tight")
    fig.savefig(p1.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    outs.append(p1.with_suffix(".pdf"))

    # Retention / delta-J distributions.
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.5))
    ret = np.asarray(summary["edge_mass_retention"]["values"], dtype=np.float64)
    dj = np.asarray(summary["delta_j_edge"]["values"], dtype=np.float64)
    if ret.size:
        axes[0].hist(ret, bins=30, color="#4a9f8a", alpha=0.85)
    axes[0].set_xlabel(r"edge mass retention $S_{\mathrm{full}}/S_{\mathrm{node}}$")
    axes[0].set_ylabel("count")
    if dj.size:
        axes[1].hist(dj, bins=30, color="#d4a017", alpha=0.85)
    axes[1].set_xlabel(r"$\Delta J_{\mathrm{edge}}=J_{\mathrm{full}}-J_{\mathrm{node}}$")
    axes[1].set_ylabel("count")
    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout()
    p2 = out_dir / "drag_edge_mass_delta"
    fig.savefig(p2.with_suffix(".png"), dpi=200, bbox_inches="tight")
    fig.savefig(p2.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    outs.append(p2.with_suffix(".pdf"))
    return outs


def main() -> None:
    args = _parser().parse_args()
    scores_path = Path(args.scores)
    out_dir = Path(args.out_dir or scores_path.parent)
    out_dir.mkdir(parents=True, exist_ok=True)
    scores = json.loads(scores_path.read_text())
    summary = analyze(scores)
    # Drop bulky per-task value lists from the written summary's aggregate packs
    # except keep them for figures; write a lean copy.
    lean = json.loads(json.dumps(summary))
    for key in (
        "edge_mass_retention", "delta_j_edge",
        "rho_node_vs_full", "rho_esdp_vs_full", "rho_esdp_edge_vs_full",
        "delta_rho_edge_minus_esdp",
    ):
        lean[key] = {
            "mean": summary[key]["mean"],
            "ci95": summary[key]["ci95"],
            "n": summary[key]["n"],
        }
    out_json = out_dir / "drag_edge_ablation_summary.json"
    out_json.write_text(json.dumps(lean, indent=2) + "\n")
    figs = write_figures(summary, out_dir)
    print(json.dumps({
        "summary": str(out_json),
        "figures": [str(f) for f in figs],
        "rho_esdp": lean["rho_esdp_vs_full"],
        "rho_esdp_edge": lean["rho_esdp_edge_vs_full"],
        "delta_rho": lean["delta_rho_edge_minus_esdp"],
        "frac_node_pass_full_fail": lean["frac_node_pass_full_fail"],
        "edge_mass_retention": lean["edge_mass_retention"],
    }, indent=2))


if __name__ == "__main__":
    main()
