"""Rescore an existing Exp.1 common pool with grasp-only (−β) SoftDP.

Regenerates the same Langevin/random candidates (deterministic seeds),
re-checks family-aware ``j_sdp`` / ``j_pos`` against the saved pool, scores
the same geometries with the grasp-only EBM (broadcast across families),
and writes an updated pool/summary that includes ``ebm_softdp_no_beta``.

Usage:
    python -m experiment.pipelines.cli.rescore_exp1_grasp_only \\
        --source_dir experiment/results/paper/exp1_v2_mu1 \\
        --out_dir experiment/results/paper/exp1_v2_mu1_grasp_ablation \\
        --base_config experiment/pipelines/pipeline_configs/core_exp.example.json \\
        --cache experiment/trajectory_cache/data/bspline_near_infeasible_full_bottle_57.pkl \\
        --family_aware_checkpoint family_aware_ebm/checkpoints/family_aware_ebm/best.pt \\
        --grasp_only_checkpoint family_aware_ebm/checkpoints/grasp_only_ebm/best.pt \\
        --S 30 --opt_steps 10
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

import numpy as np
import torch

from experiment.lib.core.config import load_experiment_config
from experiment.lib.models.family_aware_adapter import FamilyAwareRuntime
from experiment.pipelines.cli.run_exp1_v2 import (
    _METHODS,
    _aggregate,
    _base_cfg_and_weights,
    _load_calibration,
    _task_loader,
)
from experiment.pipelines.experiments.bo_common import BORunner
from experiment.protocol_v2.ebm_bridge import make_local_cost_fn
from experiment.protocol_v2.exp1_metrics import PoolEntry
from experiment.protocol_v2.exp1_v2 import (
    Exp1TaskResult,
    FrozenScale,
    generate_unique_candidates,
)
from experiment.protocol_v2.mode_index import ModeIndex, action_matrix
from experiment.protocol_v2.proposal import compute_j_pr

_METHODS_WITH_NO_BETA = _METHODS + ("ebm_softdp_no_beta",)


def _score_se2_list(unique_se2, unique_svals, unique_deltas, ctrl0, local_cost_fn, action_mat, weights):
    out = []
    for se2, s_vals, delta in zip(unique_se2, unique_svals, unique_deltas):
        p_bar = torch.as_tensor(se2, dtype=torch.float64)
        _, terms = compute_j_pr(p_bar, s_vals, local_cost_fn, action_mat, ctrl0, delta, weights)
        out.append({"j_sdp": float(terms.j_sdp), "j_pos": float(terms.j_pos)})
    return out


def _rebuild_pool(
    old_pool: list[dict],
    scores_plus: list[dict[str, float]],
    scores_no: list[dict[str, float]],
    *,
    atol_pos: float = 1e-3,
    atol_sdp: float = 5e-2,
    rel_sdp: float = 0.02,
) -> list[PoolEntry]:
    if len(old_pool) != len(scores_plus) or len(old_pool) != len(scores_no):
        raise RuntimeError(
            f"candidate count mismatch: old={len(old_pool)} "
            f"plus={len(scores_plus)} no={len(scores_no)}"
        )
    out: list[PoolEntry] = []
    for n, old in enumerate(old_pool):
        old_scores = old["scores"]
        d_pos = abs(float(scores_plus[n]["j_pos"]) - float(old_scores["ebm_only"]))
        d_sdp = abs(float(scores_plus[n]["j_sdp"]) - float(old_scores["ebm_softdp"]))
        scale = max(abs(float(old_scores["ebm_softdp"])), 1.0)
        if d_pos > atol_pos or (d_sdp > atol_sdp and d_sdp / scale > rel_sdp):
            raise RuntimeError(
                f"{old['proposal_id']}: regenerated +β scores disagree "
                f"(Δpos={d_pos:.3e}, Δsdp={d_sdp:.3e}); check --S/--cache/--seed"
            )
        scores = dict(old_scores)
        scores["ebm_softdp_no_beta"] = float(scores_no[n]["j_sdp"])
        out.append(PoolEntry(
            proposal_id=old["proposal_id"],
            scores=scores,
            j_shgdp=float(old["j_shgdp"]),
            hard_pass=bool(old["hard_pass"]),
            n_rg_bar=old.get("n_rg_bar"),
            n_sw_bar=old.get("n_sw_bar"),
            n_rg_star=old.get("n_rg_star"),
            n_sw_star=old.get("n_sw_star"),
            log_n_paths_by_k=(
                tuple(old["log_n_paths_by_k"])
                if old.get("log_n_paths_by_k") is not None else None
            ),
            log_n_paths_total=old.get("log_n_paths_total"),
            log_t_l=old.get("log_t_l"),
        ))
    return out


def _aggregate_with_no_beta(task_results: list[Exp1TaskResult]) -> dict:
    """Like ``_aggregate`` but includes ``ebm_softdp_no_beta``."""
    import experiment.protocol_v2.exp1_metrics as m
    from experiment.protocol_v2.stats import bootstrap_ci

    _K_LIST = (1, 3, 5, 10)
    all_pool = [e for r in task_results for e in r.pool]
    available = set()
    for e in all_pool:
        available.update(e.scores.keys())
    methods = [mth for mth in _METHODS_WITH_NO_BETA if mth in available]
    per_method: dict[str, dict] = {}
    for method in methods:
        rhos, taus = [], []
        for r in task_results:
            if not r.pool or method not in r.pool[0].scores:
                continue
            rho, tau = m.rank_correlation(r.pool, method)
            if rho is not None:
                rhos.append(rho)
            if tau is not None:
                taus.append(tau)
        sweeps = [
            m.k_sweep(r.pool, method, _K_LIST)
            for r in task_results
            if r.pool and method in r.pool[0].scores
        ]
        h_k_mean = [float(np.nanmean([s["H_K"][ki] for s in sweeps])) for ki in range(len(_K_LIST))] if sweeps else [float("nan")] * len(_K_LIST)
        s_k_mean = [float(np.nanmean([s["S_K"][ki] for s in sweeps])) for ki in range(len(_K_LIST))] if sweeps else [float("nan")] * len(_K_LIST)
        g_k_finite = [
            [s["G_K"][ki] for s in sweeps if np.isfinite(s["G_K"][ki])]
            for ki in range(len(_K_LIST))
        ]
        g_k_mean = [float(np.mean(vals)) if vals else float("nan") for vals in g_k_finite]
        auroc, ap = m.hard_pass_auroc_ap(all_pool, method)
        rho_point, rho_ci = bootstrap_ci(rhos)
        tau_point, tau_ci = bootstrap_ci(taus)
        per_method[method] = {
            "spearman_rho_mean": rho_point, "spearman_rho_ci95": rho_ci,
            "kendall_tau_mean": tau_point, "kendall_tau_ci95": tau_ci,
            "n_tasks_with_rank_corr": len(rhos),
            "hard_pass_auroc": auroc, "hard_pass_ap": ap,
            "k_list": list(_K_LIST), "H_K_mean": h_k_mean, "S_K_mean": s_k_mean, "G_K_mean": g_k_mean,
        }
    return {
        "n_tasks": len(task_results),
        "n_tasks_initial_hard_pass": sum(1 for r in task_results if r.initial_hard_pass),
        "n_pool_entries_total": len(all_pool),
        "n_pool_entries_hard_pass": sum(1 for e in all_pool if e.hard_pass),
        "methods": per_method,
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Rescore Exp.1 pools with grasp-only SoftDP")
    p.add_argument("--source_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--base_config", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--family_aware_checkpoint", required=True)
    p.add_argument(
        "--grasp_only_checkpoint",
        default="family_aware_ebm/checkpoints/grasp_only_ebm/best.pt",
    )
    p.add_argument("--S", type=int, default=30)
    p.add_argument("--opt_steps", type=int, default=10)
    p.add_argument("--n_random", type=int, default=4)
    p.add_argument("--n_optimized", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None)
    p.add_argument("--max_tasks", type=int, default=0, help="debug: limit test tasks")
    return p


def main() -> None:
    args = _build_parser().parse_args()
    source = Path(args.source_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_old = json.loads((source / "exp1_v2_summary.json").read_text())
    pools_old = json.loads((source / "exp1_v2_pools.json").read_text())
    calib_tids = list(summary_old.get("calibration_task_ids") or [])
    test_tids = list(summary_old["task_ids"])
    if args.max_tasks > 0:
        test_tids = test_tids[: args.max_tasks]
        pools_old = [r for r in pools_old if r["task_id"] in set(test_tids)]

    cfg = load_experiment_config(str(Path(args.base_config).expanduser().resolve()))
    if args.device is not None:
        cfg.device = args.device
    runner = BORunner(cfg, args.cache, family_aware_checkpoint=args.family_aware_checkpoint)
    h_e_plus, t_e_plus = _load_calibration(args.family_aware_checkpoint, runner.fa_rt.device)
    go = str(Path(args.grasp_only_checkpoint).resolve())
    fa_rt_no = FamilyAwareRuntime.from_checkpoint(go, device=runner.fa_rt.device)
    h_e_no, t_e_no = _load_calibration(go, runner.fa_rt.device)
    weights, base_cfg = _base_cfg_and_weights(runner, args)
    base_cfg = dataclasses.replace(base_cfg, S=args.S, opt_steps=args.opt_steps)

    old_fs = summary_old.get("frozen_scale") or {}
    frozen = FrozenScale(
        mean_j_pos=float(old_fs["mean_j_pos"]),
        std_j_pos=float(old_fs["std_j_pos"]),
        mean_j_sdp=float(old_fs["mean_j_sdp"]),
        std_j_sdp=float(old_fs["std_j_sdp"]),
        mean_j_btl=float(old_fs.get("mean_j_btl", 0.0)),
        std_j_btl=float(old_fs.get("std_j_btl", 1.0)),
        mean_j_bal=float(old_fs.get("mean_j_bal", 0.0)),
        std_j_bal=float(old_fs.get("std_j_bal", 1.0)),
    ) if old_fs else None

    pools_by_id = {r["task_id"]: r for r in pools_old}
    task_results: list[Exp1TaskResult] = []
    t0 = time.perf_counter()
    print(
        f"[rescore_grasp_only] scoring {len(test_tids)} test tasks "
        f"(+β ckpt={args.family_aware_checkpoint}, −β ckpt={go})",
        flush=True,
    )
    for i, tid in enumerate(test_tids):
        old = pools_by_id[tid]
        grasp_by_id, grasp_ids, initial_se2, pos0, rot0 = _task_loader(runner, tid)
        seed = args.seed + i
        unique_se2, unique_svals, unique_deltas, ctrl0 = generate_unique_candidates(
            grasp_ids, initial_se2, pos0, rot0,
            runner.fa_rt, runner.gf_cpu, h_e_plus, t_e_plus, weights, base_cfg,
            n_random=args.n_random, n_optimized=args.n_optimized,
            random_perturb_std=0.02, seed=seed,
        )
        K = len(grasp_ids)
        mode_index = ModeIndex(num_grasps=K, num_families=8)
        A = action_matrix(mode_index, base_cfg.mu_rg, base_cfg.mu_sw, dtype=torch.float64)
        cost_plus = make_local_cost_fn(
            runner.fa_rt, runner.gf_cpu, grasp_ids, pos0, rot0, h_e_plus, t_e_plus,
        )
        cost_no = make_local_cost_fn(
            fa_rt_no, runner.gf_cpu, grasp_ids, pos0, rot0, h_e_no, t_e_no,
        )
        scores_plus = _score_se2_list(
            unique_se2, unique_svals, unique_deltas, ctrl0, cost_plus, A, weights,
        )
        scores_no = _score_se2_list(
            unique_se2, unique_svals, unique_deltas, ctrl0, cost_no, A, weights,
        )
        pool = _rebuild_pool(old["pool"], scores_plus, scores_no)
        task_results.append(Exp1TaskResult(
            task_id=tid,
            initial_hard_pass=bool(old["initial_hard_pass"]),
            pool=pool,
        ))
        # quick per-task correlation peek
        from experiment.protocol_v2.exp1_metrics import rank_correlation
        rho_p, _ = rank_correlation(pool, "ebm_softdp")
        rho_n, _ = rank_correlation(pool, "ebm_softdp_no_beta")
        print(
            f"[rescore_grasp_only] {i+1}/{len(test_tids)} {tid} n={len(pool)} "
            f"rho+={rho_p} rho-={rho_n}",
            flush=True,
        )

    summary = _aggregate_with_no_beta(task_results)
    summary["elapsed_sec"] = time.perf_counter() - t0
    summary["task_ids"] = test_tids
    summary["calibration_task_ids"] = calib_tids
    summary["frozen_scale"] = dataclasses.asdict(frozen) if frozen is not None else old_fs
    summary["rescored_from"] = str(source)
    summary["grasp_only_checkpoint"] = go
    summary["methods_list"] = list(_METHODS_WITH_NO_BETA)

    test_dump = [
        {
            "task_id": r.task_id,
            "initial_hard_pass": r.initial_hard_pass,
            "pool": [
                {
                    "proposal_id": e.proposal_id,
                    "scores": e.scores,
                    "j_shgdp": e.j_shgdp,
                    "hard_pass": e.hard_pass,
                    "n_rg_bar": e.n_rg_bar,
                    "n_sw_bar": e.n_sw_bar,
                    "n_rg_star": e.n_rg_star,
                    "n_sw_star": e.n_sw_star,
                    "log_n_paths_by_k": list(e.log_n_paths_by_k) if e.log_n_paths_by_k is not None else None,
                    "log_n_paths_total": e.log_n_paths_total,
                }
                for e in r.pool
            ],
        }
        for r in task_results
    ]
    (out_dir / "exp1_v2_summary.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "exp1_v2_pools.json").write_text(json.dumps(test_dump, indent=2))
    print(f"[rescore_grasp_only] done in {summary['elapsed_sec']:.1f}s -> {out_dir}", flush=True)
    for m in ("ebm_softdp", "ebm_softdp_no_beta", "sdp_plus_pose", "ebm_only"):
        s = summary["methods"][m]
        print(
            f"  {m}: rho={s['spearman_rho_mean']:.4f} kappa={s['kendall_tau_mean']:.4f} "
            f"H_K={s['H_K_mean']} G_K={[round(x, 2) for x in s['G_K_mean']]}",
            flush=True,
        )


if __name__ == "__main__":
    main()
