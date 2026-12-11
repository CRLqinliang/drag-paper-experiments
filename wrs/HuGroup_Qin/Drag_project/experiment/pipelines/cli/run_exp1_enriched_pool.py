"""Exp.1 enriched common pool: base candidates + HG-DP family-critical inject.

Builds one within-task common pool containing:
  * standard Exp.1 proposals (tau0 + random + Langevin variants), and
  * extra trajectories screened ONLY by HG-DP hard criteria as family-critical
    (same grasp feasible every layer, empty global family intersection).

Every unique SE2 is scored with family-aware SoftDP, grasp-only SoftDP,
J_pos, and their z-sum, then verified once with live HG-DP — so Fig.2/3
methods are compared on the exact same enriched pool.

Usage:
    python -m experiment.pipelines.cli.run_exp1_enriched_pool \\
        --base_config experiment/pipelines/pipeline_configs/core_exp.example.json \\
        --cache experiment/trajectory_cache/data/bspline_near_infeasible_full_bottle_57.pkl \\
        --family_aware_checkpoint family_aware_ebm/checkpoints/family_aware_ebm/best.pt \\
        --grasp_only_checkpoint family_aware_ebm/checkpoints/grasp_only_ebm/best.pt \\
        --tasks_from_summary experiment/results/paper/exp1_v2_mu1/exp1_v2_summary.json \\
        --extra_tasks_from_csv experiment/results/paper/exp1_beta_counterfactual/beta_counterfactual_raw.csv \\
        --out_dir experiment/results/paper/exp1_v2_mu1_enriched_fc \\
        --n_critical_target 5 --max_extra_verify 40 --S 30
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from experiment.lib.core.config import load_experiment_config
from experiment.lib.models.family_aware_adapter import FamilyAwareRuntime
from experiment.pipelines.experiments.bo_common import BORunner
from experiment.protocol_v2.ebm_bridge import make_local_cost_fn
from experiment.protocol_v2.exp1_beta_counterfactual import (
    decode_representative_path,
    family_sets_for_grasp,
    is_family_critical,
)
from experiment.protocol_v2.exp1_metrics import PoolEntry
from experiment.protocol_v2.exp1_v2 import (
    Exp1TaskResult,
    FrozenScale,
    _se2_hash,
    generate_unique_candidates,
)
from experiment.protocol_v2.mode_index import ModeIndex, action_matrix
from experiment.protocol_v2.proposal import ProposalWeights, compute_j_pr
from experiment.protocol_v2.repair_v2 import RepairConfig, verify_se2_with_inputs
from experiment.protocol_v2.bspline import fit_initial_spline, resample_once

_METHODS_LIST = (
    "random", "ebm_only", "ebm_softdp_no_beta", "ebm_softdp", "sdp_plus_pose",
)
_K_LIST = (1, 3, 5, 10, 15, 20)


def _cal(path: str, device: torch.device) -> tuple[float, float]:
    from family_aware_ebm.utils.checkpoint import get_calibration, load_checkpoint
    ckpt = load_checkpoint(path, device)
    cal = get_calibration(ckpt, required=True)
    return float(cal["h_e"]), float(cal["t_e"])


def _task_loader(runner: BORunner, tid: str):
    from experiment.pipelines.experiments.repair_common import trajectory_row_to_trajectory
    tr = runner.trs_by_id[tid]
    tau0 = trajectory_row_to_trajectory(tr)
    grasp_ids = sorted(int(k) for k in tr["grasps"].keys())
    grasp_by_id = {gid: runner.grasp_collect._grasp_list[gid] for gid in grasp_ids}
    pos0 = torch.as_tensor(tau0.pos[0], dtype=torch.float32)
    rot0 = torch.as_tensor(tau0.rotmat[0], dtype=torch.float32)
    return grasp_by_id, grasp_ids, tau0.se2, pos0, rot0


def _rss_mb() -> float:
    import psutil
    return psutil.Process().memory_info().rss / 1e6


def _weights_cfg(runner: BORunner, args) -> tuple[ProposalWeights, RepairConfig]:
    weights = ProposalWeights(
        lambda_sdp=1.0, lambda_pos=0.3, lambda_btl=0.1, lambda_dev=0.3, lambda_cmp=0.05,
        lambda_ctl=0.02, t_s=0.5, t_p=0.5, t_b=0.3,
    )
    cfg = RepairConfig(
        weights=weights, S=args.S, K=3, opt_steps=args.opt_steps,
        lr=0.02, noise_std=0.02, n_ctrl=8, degree=3,
        mu_rg=1.0, mu_sw=1.0, t_h=0.5, tau_joint=runner.tau_joint,
        family_joints=runner.family_joints, b_pre=0.05, optimizer="langevin",
    )
    return weights, cfg


def _check_family_critical(hres, inputs, mode_index: ModeIndex) -> bool:
    if hres.best_path is None:
        return False
    decoded = decode_representative_path(hres.best_path, mode_index)
    if decoded is None:
        return False
    fsets = family_sets_for_grasp(inputs.valid, mode_index, decoded.grasp_id)
    ok, _ = is_family_critical(fsets)
    return bool(ok)


def _score_pair(
    se2: np.ndarray,
    *,
    cost_plus,
    cost_no,
    A: torch.Tensor,
    weights: ProposalWeights,
    n_ctrl: int,
) -> tuple[float, float, float]:
    """Return ``(j_pos_plus, j_sdp_plus, j_sdp_no)``."""
    s_values = np.linspace(0.0, 1.0, se2.shape[0])
    p_bar = torch.as_tensor(se2, dtype=torch.float64)
    n_int = n_ctrl - 2
    ctrl0 = torch.zeros(n_ctrl, 3, dtype=torch.float64)
    dummy_delta = torch.zeros(n_int, 3, dtype=torch.float64)
    _, terms_plus = compute_j_pr(p_bar, s_values, cost_plus, A, ctrl0, dummy_delta, weights)
    _, terms_no = compute_j_pr(p_bar, s_values, cost_no, A, ctrl0, dummy_delta, weights)
    return float(terms_plus.j_pos), float(terms_plus.j_sdp), float(terms_no.j_sdp)


def _make_entry(
    *,
    tid: str,
    idx: int,
    j_pos: float,
    j_sdp: float,
    j_sdp_no: float,
    hres,
    frozen: FrozenScale,
    rng: np.random.Generator,
    family_critical: bool,
    source: str,
) -> dict:
    z_pos = frozen.z("j_pos", j_pos)
    z_sdp = frozen.z("j_sdp", j_sdp)
    return {
        "proposal_id": f"{tid}_p{idx}",
        "scores": {
            "random": float(rng.random()),
            "ebm_only": float(j_pos),
            "ebm_softdp": float(j_sdp),
            "ebm_softdp_no_beta": float(j_sdp_no),
            "sdp_plus_pose": float(z_sdp + z_pos),
        },
        "j_shgdp": float(hres.j_shgdp) if hres.hard_pass else float("inf"),
        "hard_pass": bool(hres.hard_pass),
        "n_rg_bar": hres.n_rg_bar,
        "n_sw_bar": hres.n_sw_bar,
        "n_rg_star": hres.n_rg_star,
        "n_sw_star": hres.n_sw_star,
        "log_n_paths_by_k": None,
        "log_n_paths_total": None,
        "family_critical": bool(family_critical),
        "source": source,
    }


def _random_se2_batch(
    initial_se2: np.ndarray,
    cfg: RepairConfig,
    *,
    n: int,
    perturb_std: float,
    seed: int,
) -> list[np.ndarray]:
    c0 = fit_initial_spline(initial_se2, cfg.n_ctrl, degree=cfg.degree)
    ctrl0 = torch.as_tensor(c0, dtype=torch.float64)
    n_int = cfg.n_ctrl - 2
    interior_mask = np.zeros(cfg.n_ctrl, dtype=bool)
    interior_mask[1:-1] = True
    rng = np.random.default_rng(seed)
    out: list[np.ndarray] = []
    for _ in range(n):
        delta = torch.as_tensor(
            rng.normal(0, perturb_std, size=(n_int, 3)), dtype=torch.float64,
        )
        ctrl = ctrl0.clone()
        ctrl[interior_mask] = ctrl0[interior_mask] + delta
        r = resample_once(ctrl.numpy(), **cfg.resample_kwargs, degree=cfg.degree)
        out.append(r.se2)
    return out


def _run_one_task(
    *,
    tid: str,
    runner: BORunner,
    fa_rt_no: FamilyAwareRuntime,
    h_e_plus: float,
    t_e_plus: float,
    h_e_no: float,
    t_e_no: float,
    weights: ProposalWeights,
    cfg: RepairConfig,
    frozen: FrozenScale,
    seed: int,
    n_random: int,
    n_optimized: int,
    n_critical_target: int,
    max_extra_verify: int,
    extra_perturb_std: float,
    extra_batch_size: int,
) -> dict:
    grasp_by_id, grasp_ids, initial_se2, pos0, rot0 = _task_loader(runner, tid)
    unique_se2, _svals, _deltas, _ctrl0 = generate_unique_candidates(
        grasp_ids, initial_se2, pos0, rot0,
        runner.fa_rt, runner.gf_cpu, h_e_plus, t_e_plus, weights, cfg,
        n_random=n_random, n_optimized=n_optimized,
        random_perturb_std=0.02, seed=seed,
    )

    K = len(grasp_ids)
    mode_index = ModeIndex(num_grasps=K, num_families=8)
    A = action_matrix(mode_index, cfg.mu_rg, cfg.mu_sw, dtype=torch.float64)
    cost_plus = make_local_cost_fn(
        runner.fa_rt, runner.gf_cpu, grasp_ids, pos0, rot0, h_e_plus, t_e_plus,
    )
    cost_no = make_local_cost_fn(
        fa_rt_no, runner.gf_cpu, grasp_ids, pos0, rot0, h_e_no, t_e_no,
    )

    rng = np.random.default_rng(seed + 777)
    seen = {_se2_hash(se2) for se2 in unique_se2}
    pool_entries: list[dict] = []
    n_fc = 0
    tau0_hard_pass = False

    for i, se2 in enumerate(unique_se2):
        hres, inputs = verify_se2_with_inputs(
            runner.robot, runner.obj_cmodel, grasp_by_id, grasp_ids,
            se2, pos0, rot0, mode_index, cfg,
        )
        if i == 0:
            tau0_hard_pass = bool(hres.hard_pass)
        j_pos, j_sdp, j_sdp_no = _score_pair(
            se2, cost_plus=cost_plus, cost_no=cost_no, A=A,
            weights=weights, n_ctrl=cfg.n_ctrl,
        )
        fc = _check_family_critical(hres, inputs, mode_index)
        if fc:
            n_fc += 1
        pool_entries.append(_make_entry(
            tid=tid, idx=i, j_pos=j_pos, j_sdp=j_sdp, j_sdp_no=j_sdp_no,
            hres=hres, frozen=frozen, rng=rng, family_critical=fc, source="base",
        ))

    # Targeted inject: HG-DP-only family-critical search (no EBM filter).
    # If the base pool has no switched hard paths, further random search is
    # usually barren — spend a smaller verify budget there.
    n_sw_base = sum(
        1 for e in pool_entries
        if e["hard_pass"] and (e.get("n_sw_star") or 0) > 0
    )
    verify_budget = max_extra_verify if (n_fc > 0 or n_sw_base > 0) else min(max_extra_verify, 12)

    n_extra_verified = 0
    extra_round = 0
    next_idx = len(pool_entries)
    while n_fc < n_critical_target and n_extra_verified < verify_budget:
        batch = _random_se2_batch(
            initial_se2, cfg,
            n=extra_batch_size,
            perturb_std=extra_perturb_std,
            seed=seed + 10_000 + extra_round * 97,
        )
        extra_round += 1
        for se2 in batch:
            if n_fc >= n_critical_target or n_extra_verified >= verify_budget:
                break
            h = _se2_hash(se2)
            if h in seen:
                continue
            seen.add(h)
            hres, inputs = verify_se2_with_inputs(
                runner.robot, runner.obj_cmodel, grasp_by_id, grasp_ids,
                se2, pos0, rot0, mode_index, cfg,
            )
            n_extra_verified += 1
            fc = _check_family_critical(hres, inputs, mode_index)
            # Keep only family-critical hits in the injected stream (base
            # already carries the ordinary Exp.1 diversity).
            if not fc:
                continue
            j_pos, j_sdp, j_sdp_no = _score_pair(
                se2, cost_plus=cost_plus, cost_no=cost_no, A=A,
                weights=weights, n_ctrl=cfg.n_ctrl,
            )
            n_fc += 1
            pool_entries.append(_make_entry(
                tid=tid, idx=next_idx, j_pos=j_pos, j_sdp=j_sdp, j_sdp_no=j_sdp_no,
                hres=hres, frozen=frozen, rng=rng, family_critical=True, source="inject_fc",
            ))
            next_idx += 1

    return {
        "task_id": tid,
        "initial_hard_pass": bool(tau0_hard_pass),
        "pool": pool_entries,
        "n_family_critical": n_fc,
        "n_inject_fc": sum(1 for e in pool_entries if e["source"] == "inject_fc"),
        "n_extra_verified": n_extra_verified,
    }


def _run_worker(args) -> None:
    cfg = load_experiment_config(str(Path(args.base_config).expanduser().resolve()))
    if args.device is not None:
        cfg.device = args.device
    runner = BORunner(cfg, args.cache, family_aware_checkpoint=args.family_aware_checkpoint)
    h_e_plus, t_e_plus = _cal(args.family_aware_checkpoint, runner.fa_rt.device)
    go = str(Path(args.grasp_only_checkpoint).resolve())
    fa_rt_no = FamilyAwareRuntime.from_checkpoint(go, device=runner.fa_rt.device)
    h_e_no, t_e_no = _cal(go, runner.fa_rt.device)
    weights, base_cfg = _weights_cfg(runner, args)
    frozen = FrozenScale(**json.loads(args._worker_frozen_scale))

    task_ids = json.loads(args._worker_task_ids)
    out_path = Path(args._worker_out_file)
    done: list[dict] = []

    def flush():
        out_path.write_text(json.dumps(done))

    for i, tid in enumerate(task_ids):
        if tid not in runner.trs_by_id:
            print(f"[enriched_fc:worker] SKIP missing task {tid}", flush=True)
            continue
        seed = args.seed + args._worker_seed_offset + i
        t0 = time.perf_counter()
        result = _run_one_task(
            tid=tid, runner=runner, fa_rt_no=fa_rt_no,
            h_e_plus=h_e_plus, t_e_plus=t_e_plus, h_e_no=h_e_no, t_e_no=t_e_no,
            weights=weights, cfg=base_cfg, frozen=frozen, seed=seed,
            n_random=args.n_random, n_optimized=args.n_optimized,
            n_critical_target=args.n_critical_target,
            max_extra_verify=args.max_extra_verify,
            extra_perturb_std=args.extra_perturb_std,
            extra_batch_size=args.extra_batch_size,
        )
        done.append(result)
        flush()
        print(
            f"[enriched_fc:worker] {tid} n={len(result['pool'])} "
            f"n_hp={sum(1 for e in result['pool'] if e['hard_pass'])} "
            f"n_fc={result['n_family_critical']} "
            f"n_inject={result['n_inject_fc']} "
            f"extra_v={result['n_extra_verified']} "
            f"({time.perf_counter() - t0:.1f}s) rss={_rss_mb():.0f}MB",
            flush=True,
        )
        if _rss_mb() > args.max_rss_mb:
            print("[enriched_fc:worker] RSS high; stopping early", flush=True)
            break


def _spawn(args, task_ids: list[str], frozen: FrozenScale, out_dir: Path) -> list[dict]:
    results: list[dict] = []
    remaining = list(task_ids)
    seed_offset = 0
    batch_idx = 0
    while remaining:
        batch = remaining[: args.tasks_per_worker]
        batch_idx += 1
        out_file = out_dir / f"_batch{batch_idx}.json"
        cmd = [
            sys.executable, "-m", "experiment.pipelines.cli.run_exp1_enriched_pool",
            "--base_config", args.base_config,
            "--cache", args.cache,
            "--family_aware_checkpoint", args.family_aware_checkpoint,
            "--grasp_only_checkpoint", args.grasp_only_checkpoint,
            "--out_dir", str(out_dir),
            "--n_random", str(args.n_random),
            "--n_optimized", str(args.n_optimized),
            "--seed", str(args.seed),
            "--S", str(args.S),
            "--opt_steps", str(args.opt_steps),
            "--n_critical_target", str(args.n_critical_target),
            "--max_extra_verify", str(args.max_extra_verify),
            "--extra_perturb_std", str(args.extra_perturb_std),
            "--extra_batch_size", str(args.extra_batch_size),
            "--tasks_per_worker", str(args.tasks_per_worker),
            "--max_rss_mb", str(args.max_rss_mb),
            "--_worker_task_ids", json.dumps(batch),
            "--_worker_out_file", str(out_file),
            "--_worker_seed_offset", str(seed_offset),
            "--_worker_frozen_scale", json.dumps(dataclasses.asdict(frozen)),
        ]
        if args.device:
            cmd += ["--device", args.device]
        print(f"[enriched_fc] spawn batch {batch_idx}: {batch}", flush=True)
        subprocess.run(cmd, check=True)
        batch_done = json.loads(out_file.read_text()) if out_file.exists() else []
        results.extend(batch_done)
        n_done = len(batch_done)
        if n_done == 0:
            # Worker skipped every task in this batch (missing from cache).
            seed_offset += len(batch)
            remaining = remaining[len(batch):]
            continue
        seed_offset += n_done
        remaining = remaining[n_done:]
    return results


def _pool_entry_from_dict(e: dict) -> PoolEntry:
    known = {f.name for f in dataclasses.fields(PoolEntry)}
    payload = {k: v for k, v in e.items() if k in known}
    return PoolEntry(**payload)


def _aggregate(task_results: list[Exp1TaskResult]) -> dict:
    import experiment.protocol_v2.exp1_metrics as m
    from experiment.protocol_v2.stats import bootstrap_ci

    all_pool = [e for r in task_results for e in r.pool]
    per_method: dict[str, dict] = {}
    for method in _METHODS_LIST:
        rhos, taus = [], []
        for r in task_results:
            if not r.pool:
                continue
            rho, tau = m.rank_correlation(r.pool, method)
            if rho is not None:
                rhos.append(rho)
            if tau is not None:
                taus.append(tau)
        sweeps = [m.k_sweep(r.pool, method, _K_LIST) for r in task_results if r.pool]
        h_k_mean = [
            float(np.nanmean([s["H_K"][ki] for s in sweeps])) for ki in range(len(_K_LIST))
        ] if sweeps else [float("nan")] * len(_K_LIST)
        s_k_mean = [
            float(np.nanmean([s["S_K"][ki] for s in sweeps])) for ki in range(len(_K_LIST))
        ] if sweeps else [float("nan")] * len(_K_LIST)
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
            "k_list": list(_K_LIST), "H_K_mean": h_k_mean, "S_K_mean": s_k_mean,
            "G_K_mean": g_k_mean,
        }
    return {
        "n_tasks": len(task_results),
        "n_tasks_initial_hard_pass": sum(1 for r in task_results if r.initial_hard_pass),
        "n_pool_entries_total": len(all_pool),
        "n_pool_entries_hard_pass": sum(1 for e in all_pool if e.hard_pass),
        "n_family_critical": sum(1 for e in all_pool if e.family_critical),
        "n_inject_fc": sum(1 for e in all_pool if e.source == "inject_fc"),
        "methods": per_method,
    }


def _resolve_task_ids(args) -> tuple[list[str], FrozenScale, dict]:
    src_summary = json.loads(Path(args.tasks_from_summary).read_text())
    task_ids = list(src_summary["task_ids"])
    frozen = FrozenScale(**src_summary["frozen_scale"])
    if args.extra_tasks_from_csv:
        with open(args.extra_tasks_from_csv, newline="") as f:
            extra = sorted({row["task_id"] for row in csv.DictReader(f)})
        before = len(task_ids)
        for tid in extra:
            if tid not in task_ids:
                task_ids.append(tid)
        print(
            f"[enriched_fc] merged {len(task_ids) - before} extra CF tasks "
            f"(total {len(task_ids)})",
            flush=True,
        )
    return task_ids, frozen, src_summary


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Exp.1 enriched pool with family-critical inject")
    p.add_argument("--base_config", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--family_aware_checkpoint", required=True)
    p.add_argument(
        "--grasp_only_checkpoint",
        default="family_aware_ebm/checkpoints/grasp_only_ebm/best.pt",
    )
    p.add_argument(
        "--tasks_from_summary", default=None,
        help="Parent-only: exp1_v2_summary.json providing task_ids + frozen_scale",
    )
    p.add_argument(
        "--extra_tasks_from_csv", default=None,
        help="Optional CSV with task_id column (e.g. beta_counterfactual_raw.csv) "
             "to merge family-critical-rich tasks into the evaluation set",
    )
    p.add_argument("--out_dir", required=True)
    p.add_argument("--n_random", type=int, default=4)
    p.add_argument("--n_optimized", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--S", type=int, default=30)
    p.add_argument("--opt_steps", type=int, default=10)
    p.add_argument("--n_critical_target", type=int, default=5,
                   help="Desired family-critical count per task (base + inject)")
    p.add_argument("--max_extra_verify", type=int, default=40,
                   help="Max extra HG-DP verifies spent searching for injects")
    p.add_argument("--extra_perturb_std", type=float, default=0.05)
    p.add_argument("--extra_batch_size", type=int, default=8)
    p.add_argument("--device", default=None)
    p.add_argument("--tasks_per_worker", type=int, default=1)
    p.add_argument("--max_rss_mb", type=float, default=10000.0)
    p.add_argument("--_worker_task_ids", default=None, help=argparse.SUPPRESS)
    p.add_argument("--_worker_out_file", default=None, help=argparse.SUPPRESS)
    p.add_argument("--_worker_seed_offset", type=int, default=0, help=argparse.SUPPRESS)
    p.add_argument("--_worker_frozen_scale", default=None, help=argparse.SUPPRESS)
    return p


def main() -> None:
    args = _parser().parse_args()
    if args._worker_task_ids:
        _run_worker(args)
        return

    if not args.tasks_from_summary:
        raise SystemExit("--tasks_from_summary is required in parent mode")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    task_ids, frozen, src_summary = _resolve_task_ids(args)
    print(f"[enriched_fc] {len(task_ids)} tasks; target_fc/task={args.n_critical_target}", flush=True)
    print(f"[enriched_fc] reusing frozen scale: {frozen}", flush=True)

    t0 = time.perf_counter()
    batch_results = _spawn(args, task_ids, frozen, out_dir)
    task_results = [
        Exp1TaskResult(
            task_id=r["task_id"], initial_hard_pass=r["initial_hard_pass"],
            pool=[_pool_entry_from_dict(e) for e in r["pool"]],
        )
        for r in batch_results
    ]
    elapsed = time.perf_counter() - t0

    summary = _aggregate(task_results)
    summary["elapsed_sec"] = elapsed
    summary["task_ids"] = [r["task_id"] for r in batch_results]
    summary["calibration_task_ids"] = src_summary.get("calibration_task_ids", [])
    summary["frozen_scale"] = dataclasses.asdict(frozen)
    summary["grasp_only_checkpoint"] = str(Path(args.grasp_only_checkpoint).resolve())
    summary["rescored_from"] = args.tasks_from_summary
    summary["extra_tasks_from_csv"] = args.extra_tasks_from_csv
    summary["methods_list"] = list(_METHODS_LIST)
    summary["mode"] = "enriched_common_pool_family_critical"
    summary["n_critical_target"] = args.n_critical_target
    summary["max_extra_verify"] = args.max_extra_verify
    summary["per_task_fc"] = {
        r["task_id"]: {
            "n_family_critical": r["n_family_critical"],
            "n_inject_fc": r["n_inject_fc"],
            "n_extra_verified": r["n_extra_verified"],
            "n_pool": len(r["pool"]),
        }
        for r in batch_results
    }

    (out_dir / "exp1_v2_summary.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "exp1_v2_pools.json").write_text(json.dumps(batch_results, indent=2))
    print(f"[enriched_fc] done in {elapsed:.1f}s -> {out_dir}", flush=True)
    print(
        f"  pool={summary['n_pool_entries_total']} "
        f"hard_pass={summary['n_pool_entries_hard_pass']} "
        f"family_critical={summary['n_family_critical']} "
        f"inject_fc={summary['n_inject_fc']}",
        flush=True,
    )
    for method in ("ebm_only", "ebm_softdp_no_beta", "ebm_softdp", "sdp_plus_pose"):
        s = summary["methods"][method]
        print(
            f"  {method}: rho={s['spearman_rho_mean']:.4f} kappa={s['kendall_tau_mean']:.4f} "
            f"H_K={s['H_K_mean']} G_K={[round(x, 2) for x in s['G_K_mean']]}",
            flush=True,
        )


if __name__ == "__main__":
    main()
