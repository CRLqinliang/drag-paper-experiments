"""Rescore an existing Exp.1 common pool with legacy ``J_bal``.

Regenerates the same Langevin/random candidates (deterministic seeds), scores
``j_bal`` (and re-checks ``j_pos``/``j_sdp``), reuses stored HG-DP labels, and
writes an updated pool/summary that includes
``sdp_plus_pose_plus_bal = z(J_esdp)+z(J_pos)+z(J_bal)``.

Usage:
    python -m experiment.pipelines.cli.rescore_exp1_bal \\
        --source_dir experiment/results/paper/exp1_v2 \\
        --out_dir experiment/results/paper/exp1_v2_bal \\
        --base_config experiment/pipelines/pipeline_configs/core_exp.example.json \\
        --cache experiment/trajectory_cache/data/bspline_near_infeasible_smoke_bottle_57.pkl \\
        --family_aware_checkpoint family_aware_ebm/checkpoints/family_aware_ebm/best.pt \\
        --S 8 --opt_steps 10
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
from experiment.pipelines.cli.run_exp1_v2 import (
    _METHODS,
    _aggregate,
    _base_cfg_and_weights,
    _load_calibration,
    _task_loader,
)
from experiment.pipelines.experiments.bo_common import BORunner
from experiment.protocol_v2.bspline import fit_initial_spline, resample_once
from experiment.protocol_v2.ebm_bridge import make_local_cost_fn
from experiment.protocol_v2.exp1_metrics import PoolEntry
from experiment.protocol_v2.exp1_v2 import (
    Exp1TaskResult,
    FrozenScale,
    _optimizer_variants,
    _se2_hash,
    frozen_scale_from_raw,
)
from experiment.protocol_v2.mode_index import ModeIndex, action_matrix
from experiment.protocol_v2.proposal import compute_j_pr, langevin_search


def _score_unique_candidates(
    runner: BORunner,
    grasp_by_id,
    grasp_ids,
    initial_se2,
    pos0,
    rot0,
    h_e: float,
    t_e: float,
    weights,
    cfg,
    *,
    n_random: int,
    n_optimized: int,
    random_perturb_std: float,
    seed: int,
) -> list[dict[str, float]]:
    """Same candidate construction as ``build_candidates``, without HG-DP."""
    K = len(grasp_ids)
    mode_index = ModeIndex(num_grasps=K, num_families=8)
    A = action_matrix(mode_index, cfg.mu_rg, cfg.mu_sw, dtype=torch.float64)
    local_cost_fn = make_local_cost_fn(
        runner.fa_rt, runner.gf_cpu, grasp_ids, pos0, rot0, h_e, t_e,
    )
    c0 = fit_initial_spline(initial_se2, cfg.n_ctrl, degree=cfg.degree)
    ctrl0 = torch.as_tensor(c0, dtype=torch.float64)
    n_int = cfg.n_ctrl - 2
    interior_mask = np.zeros(cfg.n_ctrl, dtype=bool)
    interior_mask[1:-1] = True

    tau0_resampled = resample_once(c0, **cfg.resample_kwargs, degree=cfg.degree)
    rng = np.random.default_rng(seed)
    candidate_se2 = [tau0_resampled.se2]
    candidate_svals = [tau0_resampled.s_values]
    candidate_deltas = [torch.zeros(n_int, 3, dtype=torch.float64)]

    for _ in range(n_random):
        delta = torch.as_tensor(
            rng.normal(0, random_perturb_std, size=(n_int, 3)), dtype=torch.float64,
        )
        ctrl = ctrl0.clone()
        ctrl[interior_mask] = ctrl0[interior_mask] + delta
        r = resample_once(ctrl.numpy(), **cfg.resample_kwargs, degree=cfg.degree)
        candidate_se2.append(r.se2)
        candidate_svals.append(r.s_values)
        candidate_deltas.append(delta)

    variant_seed = 1000
    for variant_weights in _optimizer_variants(weights).values():
        for i in range(n_optimized):
            result = langevin_search(
                ctrl0, interior_mask, local_cost_fn, A, variant_weights,
                num_steps=cfg.opt_steps, lr=cfg.lr, noise_std=cfg.noise_std,
                resample_kwargs=cfg.resample_kwargs, degree=cfg.degree,
                seed=variant_seed + i,
            )
            candidate_se2.append(result.se2)
            candidate_svals.append(result.s_values)
            candidate_deltas.append(result.delta)
        variant_seed += n_optimized

    seen: dict[str, int] = {}
    unique_idx: list[int] = []
    for i, se2 in enumerate(candidate_se2):
        h = _se2_hash(se2)
        if h not in seen:
            seen[h] = i
            unique_idx.append(i)

    raw_scores: list[dict[str, float]] = []
    for i in unique_idx:
        se2, s_vals, delta = candidate_se2[i], candidate_svals[i], candidate_deltas[i]
        p_bar = torch.as_tensor(se2, dtype=torch.float64)
        _, terms = compute_j_pr(p_bar, s_vals, local_cost_fn, A, ctrl0, delta, weights)
        raw_scores.append({
            "j_pos": terms.j_pos,
            "j_sdp": terms.j_sdp,
            "j_btl": terms.j_btl,
            "j_bal": terms.j_bal,
            "j_pr": terms.j_pr,
        })
    return raw_scores


def _rebuild_pool_scores(
    old_pool: list[dict],
    raw_scores: list[dict[str, float]],
    frozen: FrozenScale,
    seed: int,
    *,
    atol_pos: float = 1e-4,
    atol_sdp: float = 1e-3,
) -> list[PoolEntry]:
    if len(old_pool) != len(raw_scores):
        raise RuntimeError(
            f"candidate count mismatch: old={len(old_pool)} new={len(raw_scores)}"
        )
    z_pos = np.array([frozen.z("j_pos", s["j_pos"]) for s in raw_scores])
    z_sdp = np.array([frozen.z("j_sdp", s["j_sdp"]) for s in raw_scores])
    z_btl = np.array([frozen.z("j_btl", s["j_btl"]) for s in raw_scores])
    z_bal = np.array([frozen.z("j_bal", s["j_bal"]) for s in raw_scores])
    rng_scores = np.random.default_rng(seed + 1).random(len(raw_scores))

    out: list[PoolEntry] = []
    for n, old in enumerate(old_pool):
        old_scores = old["scores"]
        d_pos = abs(float(raw_scores[n]["j_pos"]) - float(old_scores["ebm_only"]))
        d_sdp = abs(float(raw_scores[n]["j_sdp"]) - float(old_scores["ebm_softdp"]))
        if d_pos > atol_pos or d_sdp > atol_sdp:
            raise RuntimeError(
                f"{old['proposal_id']}: regenerated scores disagree "
                f"(Δpos={d_pos:.3e}, Δsdp={d_sdp:.3e}); check --S/--cache/--seed"
            )
        scores = {
            "random": float(old_scores.get("random", rng_scores[n])),
            "ebm_only": float(raw_scores[n]["j_pos"]),
            "ebm_softdp": float(raw_scores[n]["j_sdp"]),
            "btl_only": float(raw_scores[n]["j_btl"]),
            "bal_only": float(raw_scores[n]["j_bal"]),
            "sdp_plus_pose": float(z_sdp[n] + z_pos[n]),
            "sdp_plus_pose_plus_btl": float(z_sdp[n] + z_pos[n] + z_btl[n]),
            "sdp_plus_pose_plus_bal": float(z_sdp[n] + z_pos[n] + z_bal[n]),
            "full_pr": float(raw_scores[n]["j_pr"]),
        }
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


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Rescore Exp.1 pools with J_bal")
    p.add_argument("--source_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--base_config", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--family_aware_checkpoint", required=True)
    p.add_argument("--S", type=int, default=8)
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
    calib_tids = list(summary_old["calibration_task_ids"])
    test_tids = list(summary_old["task_ids"])
    if args.max_tasks > 0:
        test_tids = test_tids[: args.max_tasks]
        pools_old = [r for r in pools_old if r["task_id"] in set(test_tids)]

    cfg = load_experiment_config(str(Path(args.base_config).expanduser().resolve()))
    if args.device is not None:
        cfg.device = args.device
    runner = BORunner(cfg, args.cache, family_aware_checkpoint=args.family_aware_checkpoint)
    h_e, t_e = _load_calibration(args.family_aware_checkpoint, runner.fa_rt.device)
    weights, base_cfg = _base_cfg_and_weights(runner, args)
    # Match run_exp1_v2: n_ctrl stays 8; --S only sets RepairConfig.S.
    base_cfg = dataclasses.replace(base_cfg, S=args.S, opt_steps=args.opt_steps)

    t0 = time.perf_counter()
    all_pos, all_sdp, all_btl, all_bal = [], [], [], []
    print(f"[rescore_bal] calibrating J_bal scale on {len(calib_tids)} tasks", flush=True)
    for i, tid in enumerate(calib_tids):
        grasp_by_id, grasp_ids, initial_se2, pos0, rot0 = _task_loader(runner, tid)
        raw = _score_unique_candidates(
            runner, grasp_by_id, grasp_ids, initial_se2, pos0, rot0, h_e, t_e,
            weights, base_cfg, n_random=args.n_random, n_optimized=args.n_optimized,
            random_perturb_std=0.02, seed=args.seed + i,
        )
        all_pos.extend(s["j_pos"] for s in raw)
        all_sdp.extend(s["j_sdp"] for s in raw)
        all_btl.extend(s["j_btl"] for s in raw)
        all_bal.extend(s["j_bal"] for s in raw)
        print(f"[rescore_bal:calib] {i+1}/{len(calib_tids)} {tid} n={len(raw)}", flush=True)

    # Keep original pos/sdp/btl frozen stats when available; only fit bal anew
    # if regeneration agrees. Prefer regenerated stats for consistency.
    frozen = frozen_scale_from_raw(all_pos, all_sdp, all_btl, all_bal)
    old_fs = summary_old.get("frozen_scale") or {}
    if old_fs:
        frozen = FrozenScale(
            mean_j_pos=float(old_fs["mean_j_pos"]),
            std_j_pos=float(old_fs["std_j_pos"]),
            mean_j_sdp=float(old_fs["mean_j_sdp"]),
            std_j_sdp=float(old_fs["std_j_sdp"]),
            mean_j_btl=float(old_fs["mean_j_btl"]),
            std_j_btl=float(old_fs["std_j_btl"]),
            mean_j_bal=frozen.mean_j_bal,
            std_j_bal=frozen.std_j_bal,
        )
    print(f"[rescore_bal] frozen scale: {frozen}", flush=True)

    pools_by_id = {r["task_id"]: r for r in pools_old}
    task_results: list[Exp1TaskResult] = []
    print(f"[rescore_bal] scoring {len(test_tids)} test tasks", flush=True)
    for i, tid in enumerate(test_tids):
        old = pools_by_id[tid]
        grasp_by_id, grasp_ids, initial_se2, pos0, rot0 = _task_loader(runner, tid)
        raw = _score_unique_candidates(
            runner, grasp_by_id, grasp_ids, initial_se2, pos0, rot0, h_e, t_e,
            weights, base_cfg, n_random=args.n_random, n_optimized=args.n_optimized,
            random_perturb_std=0.02, seed=args.seed + i,
        )
        pool = _rebuild_pool_scores(old["pool"], raw, frozen, seed=args.seed + i)
        task_results.append(Exp1TaskResult(
            task_id=tid,
            initial_hard_pass=bool(old["initial_hard_pass"]),
            pool=pool,
        ))
        print(
            f"[rescore_bal:test] {i+1}/{len(test_tids)} {tid} "
            f"n={len(pool)} match_ok",
            flush=True,
        )

    summary = _aggregate(task_results)
    summary["elapsed_sec"] = time.perf_counter() - t0
    summary["task_ids"] = test_tids
    summary["calibration_task_ids"] = calib_tids
    summary["frozen_scale"] = dataclasses.asdict(frozen)
    summary["rescored_from"] = str(source)
    summary["methods_list"] = list(_METHODS)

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
    print(f"[rescore_bal] done in {summary['elapsed_sec']:.1f}s -> {out_dir}", flush=True)
    for m in ("sdp_plus_pose", "sdp_plus_pose_plus_bal", "ebm_softdp"):
        s = summary["methods"][m]
        print(
            f"  {m}: rho={s['spearman_rho_mean']:.4f} "
            f"H_K={s['H_K_mean']} G_K={[round(x,2) for x in s['G_K_mean']]}",
            flush=True,
        )


if __name__ == "__main__":
    main()
