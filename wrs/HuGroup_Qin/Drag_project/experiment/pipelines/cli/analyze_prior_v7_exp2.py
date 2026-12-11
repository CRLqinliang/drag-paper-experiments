"""Analyze prior-v7 Exp2: surrogate vs J_shgdp on the frozen common pool (no BO)."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from experiment.protocol_v2 import exp1_metrics as m
from experiment.protocol_v2.exp1_metrics import PoolEntry
from experiment.protocol_v2.prior_v7_protocol import PriorV7Manifest
from experiment.protocol_v2.stats import bootstrap_ci

_METHODS = (
    "random",
    "j_pos",
    "j_esdp_grasp_only",
    "j_esdp",
    "j_esdp_plus_pos",
)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="prior-v7 Exp2 surrogate analysis")
    p.add_argument("--manifest", required=True)
    p.add_argument("--pools", default=None)
    p.add_argument("--out_dir", default=None)
    return p


def _load_task_pools(path: Path) -> list[tuple[str, list[PoolEntry]]]:
    blob = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for task in blob:
        pool = []
        for e in task.get("pool") or []:
            scores = dict(e.get("scores") or {})
            # Ensure Exp2 method keys exist.
            for key in _METHODS:
                scores.setdefault(key, float("nan"))
            pool.append(PoolEntry(
                proposal_id=str(e["proposal_id"]),
                scores=scores,
                j_shgdp=float(e["j_shgdp"]),
                hard_pass=bool(e["hard_pass"]),
                n_rg_bar=e.get("n_rg_bar"),
                n_sw_bar=e.get("n_sw_bar"),
                n_rg_star=e.get("n_rg_star"),
                n_sw_star=e.get("n_sw_star"),
                log_n_paths_by_k=(
                    tuple(e["log_n_paths_by_k"]) if e.get("log_n_paths_by_k") is not None else None
                ),
                log_n_paths_total=e.get("log_n_paths_total"),
                log_t_l=e.get("log_t_l"),
                log_s_h_by_k=(
                    tuple(e["log_s_h_by_k"]) if e.get("log_s_h_by_k") is not None else None
                ),
                log_s_h=e.get("log_s_h"),
            ))
        out.append((str(task["task_id"]), pool))
    return out


def _random_multiseed_metrics(
    task_pools: list[tuple[str, list[PoolEntry]]],
    *,
    k_list: list[int],
    n_rankings: int,
    seed: int,
) -> dict:
    """Average Random baseline over many independent ranking seeds."""
    rng = np.random.default_rng(seed)
    rho_all, tau_all = [], []
    h_acc = {k: [] for k in k_list}
    s_acc = {k: [] for k in k_list}
    g_acc = {k: [] for k in k_list}
    auroc_all, ap_all = [], []

    for _ in range(int(n_rankings)):
        per_task_pools: list[list[PoolEntry]] = []
        all_pool: list[PoolEntry] = []
        for _tid, pool in task_pools:
            scores = rng.random(len(pool))
            rebuilt = []
            for e, s in zip(pool, scores):
                sc = dict(e.scores)
                sc["random"] = float(s)
                rebuilt.append(PoolEntry(
                    proposal_id=e.proposal_id, scores=sc, j_shgdp=e.j_shgdp,
                    hard_pass=e.hard_pass, n_rg_bar=e.n_rg_bar, n_sw_bar=e.n_sw_bar,
                    n_rg_star=e.n_rg_star, n_sw_star=e.n_sw_star,
                ))
            per_task_pools.append(rebuilt)
            all_pool.extend(rebuilt)
        for pool in per_task_pools:
            rho, tau = m.rank_correlation(pool, "random")
            if rho is not None:
                rho_all.append(rho)
            if tau is not None:
                tau_all.append(tau)
            sweep = m.k_sweep(pool, "random", k_list)
            for ki, k in enumerate(k_list):
                h_acc[k].append(sweep["H_K"][ki])
                s_acc[k].append(sweep["S_K"][ki])
                if math.isfinite(sweep["G_K"][ki]):
                    g_acc[k].append(sweep["G_K"][ki])
        auroc, ap = m.hard_pass_auroc_ap(all_pool, "random")
        if auroc is not None and math.isfinite(auroc):
            auroc_all.append(auroc)
        if ap is not None and math.isfinite(ap):
            ap_all.append(ap)

    def _mean_ci(xs):
        if not xs:
            return float("nan"), [float("nan"), float("nan")]
        point, ci = bootstrap_ci(xs)
        if ci is None:
            return float(point), [float("nan"), float("nan")]
        return float(point), [float(ci[0]), float(ci[1])]

    rho_p, rho_ci = _mean_ci(rho_all)
    tau_p, tau_ci = _mean_ci(tau_all)
    auroc_p, auroc_ci = _mean_ci(auroc_all)
    ap_p, ap_ci = _mean_ci(ap_all)
    return {
        "spearman_rho_mean": rho_p, "spearman_rho_ci95": rho_ci,
        "kendall_tau_mean": tau_p, "kendall_tau_ci95": tau_ci,
        "hard_pass_auroc": auroc_p, "hard_pass_auroc_ci95": auroc_ci,
        "hard_pass_ap": ap_p, "hard_pass_ap_ci95": ap_ci,
        "k_list": list(k_list),
        "H_K_mean": [float(np.nanmean(h_acc[k])) for k in k_list],
        "S_K_mean": [float(np.nanmean(s_acc[k])) for k in k_list],
        "G_K_mean": [float(np.mean(g_acc[k])) if g_acc[k] else float("nan") for k in k_list],
        "G_K_n_success_tasks": [len(g_acc[k]) for k in k_list],
        "n_random_rankings": int(n_rankings),
    }


def _method_metrics(task_pools, method: str, k_list: list[int]) -> dict:
    rhos, taus = [], []
    sweeps = []
    all_pool = []
    for _tid, pool in task_pools:
        all_pool.extend(pool)
        rho, tau = m.rank_correlation(pool, method)
        if rho is not None:
            rhos.append(rho)
        if tau is not None:
            taus.append(tau)
        sweeps.append(m.k_sweep(pool, method, k_list))
    auroc, ap = m.hard_pass_auroc_ap(all_pool, method)

    def _pack(xs):
        if not xs:
            return float("nan"), [float("nan"), float("nan")]
        point, ci = bootstrap_ci(xs)
        if ci is None:
            return float(point), [float("nan"), float("nan")]
        return float(point), [float(ci[0]), float(ci[1])]

    rho_p, rho_ci = _pack(rhos)
    tau_p, tau_ci = _pack(taus)
    g_vals = [
        [s["G_K"][ki] for s in sweeps if math.isfinite(s["G_K"][ki])]
        for ki in range(len(k_list))
    ]
    return {
        "spearman_rho_mean": rho_p, "spearman_rho_ci95": rho_ci,
        "kendall_tau_mean": tau_p, "kendall_tau_ci95": tau_ci,
        "n_tasks_with_rank_corr": len(rhos),
        "hard_pass_auroc": auroc, "hard_pass_ap": ap,
        "k_list": list(k_list),
        "H_K_mean": [float(np.nanmean([s["H_K"][ki] for s in sweeps])) for ki in range(len(k_list))],
        "S_K_mean": [float(np.nanmean([s["S_K"][ki] for s in sweeps])) for ki in range(len(k_list))],
        "G_K_mean": [float(np.mean(v)) if v else float("nan") for v in g_vals],
        "G_K_n_success_tasks": [len(v) for v in g_vals],
    }


def write_exp2_figures(summary: dict, out_dir: Path) -> list[Path]:
    import matplotlib.pyplot as plt

    methods = list(summary["methods"].keys())
    k_list = summary["methods"][methods[0]]["k_list"]
    outs: list[Path] = []

    # Scatter-like bar of Spearman.
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    xs = np.arange(len(methods))
    rhos = [summary["methods"][m]["spearman_rho_mean"] for m in methods]
    cis = [summary["methods"][m]["spearman_rho_ci95"] for m in methods]
    yerr = np.array([
        [r - c[0] for r, c in zip(rhos, cis)],
        [c[1] - r for r, c in zip(rhos, cis)],
    ])
    ax.bar(xs, rhos, yerr=yerr, capsize=4, color="#4a9f8a")
    ax.set_xticks(xs)
    ax.set_xticklabels(methods, rotation=25, ha="right")
    ax.set_ylabel(r"task-wise Spearman $\rho$ vs $J_{\mathrm{shgdp}}$")
    ax.axhline(0.0, color="k", lw=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    p1 = out_dir / "exp2_surrogate_scatter"
    fig.savefig(p1.with_suffix(".png"), dpi=200, bbox_inches="tight")
    fig.savefig(p1.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    outs.append(p1.with_suffix(".pdf"))

    # Top-K sweep: S_K / H_K / G_K
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.8))
    markers = ["o", "s", "^", "D", "v"]
    for mi, method in enumerate(methods):
        md = summary["methods"][method]
        axes[0].plot(k_list, md["S_K_mean"], markers[mi % 5] + "-", label=method)
        axes[1].plot(k_list, md["H_K_mean"], markers[mi % 5] + "-", label=method)
        axes[2].plot(k_list, md["G_K_mean"], markers[mi % 5] + "-", label=method)
    axes[0].set_ylabel(r"$S_K$")
    axes[1].set_ylabel(r"$H_K$")
    axes[2].set_ylabel(r"$G_K$ (cond.)")
    for ax in axes:
        ax.set_xlabel(r"$K$")
        ax.set_xticks(k_list)
        ax.grid(True, ls=":", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    p2 = out_dir / "exp2_topk_sweep"
    fig.savefig(p2.with_suffix(".png"), dpi=200, bbox_inches="tight")
    fig.savefig(p2.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    outs.append(p2.with_suffix(".pdf"))
    return outs


def main() -> None:
    args = _build_parser().parse_args()
    manifest = PriorV7Manifest.load(Path(args.manifest))
    root = Path(args.manifest).parent
    pools_path = Path(args.pools or (root / "common_pool" / "test_pools.json"))
    out_dir = Path(args.out_dir or (root / "exp2_surrogate"))
    out_dir.mkdir(parents=True, exist_ok=True)

    task_pools = _load_task_pools(pools_path)
    k_list = list(manifest.k_sweep)
    methods = {}
    for method in _METHODS:
        if method == "random":
            methods[method] = _random_multiseed_metrics(
                task_pools, k_list=k_list,
                n_rankings=manifest.n_random_rankings, seed=manifest.seed,
            )
        else:
            methods[method] = _method_metrics(task_pools, method, k_list)

    summary = {
        "protocol_tag": manifest.protocol_tag,
        "protocol_version": manifest.protocol_version,
        "n_tasks": len(task_pools),
        "n_pool_entries_total": sum(len(p) for _, p in task_pools),
        "n_pool_entries_hard_pass": sum(1 for _, p in task_pools for e in p if e.hard_pass),
        "methods": methods,
        "frozen_scale_path": str(root / "common_pool" / "frozen_scale.json"),
        "gate": _exp2_gate(methods),
    }
    (out_dir / "exp2_surrogate_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8",
    )
    figs = write_exp2_figures(summary, out_dir)
    print(json.dumps({
        "summary": str(out_dir / "exp2_surrogate_summary.json"),
        "figures": [str(f) for f in figs],
        "gate": summary["gate"],
    }, indent=2))


def _exp2_gate(methods: dict) -> dict:
    """Paper Exp2 gate: combo should track J_shgdp and help small-K screening.

    ``G_K`` is checked over the small-K set (default first three entries of the
    K sweep, typically {1,3,5}): require the mean conditional ``G_K`` not to
    worsen, rather than a single noisy K=1 point.
    """
    combo = methods.get("j_esdp_plus_pos") or {}
    esdp = methods.get("j_esdp") or {}
    rho = float(combo.get("spearman_rho_mean") or float("nan"))
    s_combo = list(combo.get("S_K_mean") or [])
    s_esdp = list(esdp.get("S_K_mean") or [])
    h_combo = list(combo.get("H_K_mean") or [])
    h_esdp = list(esdp.get("H_K_mean") or [])
    g_combo = list(combo.get("G_K_mean") or [])
    g_esdp = list(esdp.get("G_K_mean") or [])
    n_small = min(3, len(s_combo), len(s_esdp), len(g_combo), len(g_esdp))

    ok_rho = math.isfinite(rho) and rho > 0.0
    ok_sk = True
    ok_hk = True
    for i in range(n_small):
        if math.isfinite(s_combo[i]) and math.isfinite(s_esdp[i]):
            ok_sk = ok_sk and (s_combo[i] + 1e-9 >= s_esdp[i])
        if i < len(h_combo) and i < len(h_esdp):
            if math.isfinite(h_combo[i]) and math.isfinite(h_esdp[i]):
                ok_hk = ok_hk and (h_combo[i] + 1e-9 >= h_esdp[i] - 1e-6)
    g_c = [g for g in g_combo[:n_small] if math.isfinite(g)]
    g_e = [g for g in g_esdp[:n_small] if math.isfinite(g)]
    if g_c and g_e:
        ok_gk = float(np.mean(g_c)) <= float(np.mean(g_e)) + 1e-6
    else:
        ok_gk = True
    return {
        "positive_spearman_combo": ok_rho,
        "combo_sk_not_worse_than_esdp": ok_sk,
        "combo_hk_not_worse_than_esdp": ok_hk,
        "combo_gk_not_worse_than_esdp_smallK_mean": ok_gk,
        "pass": bool(ok_rho and ok_sk and ok_hk and ok_gk),
        "spearman_rho_combo": rho,
        "mean_G_K_combo_smallK": float(np.mean(g_c)) if g_c else float("nan"),
        "mean_G_K_esdp_smallK": float(np.mean(g_e)) if g_e else float("nan"),
    }


if __name__ == "__main__":
    main()
