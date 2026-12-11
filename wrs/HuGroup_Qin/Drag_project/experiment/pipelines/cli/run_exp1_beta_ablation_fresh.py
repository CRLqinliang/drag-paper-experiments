"""Fresh Exp.1-style common pool with dual SoftDP scores (+β / −β) and live HG-DP.

Unlike rematching a saved pool (Langevin non-determinism breaks index join),
this builds one proposal pool with the family-aware EBM, verifies each unique
trajectory once with HG-DP, and scores SoftDP under both EBMs on the *same*
geometries — the correct β ablation on a common pool.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

from experiment.lib.core.config import load_experiment_config
from experiment.lib.models.family_aware_adapter import FamilyAwareRuntime
from experiment.pipelines.experiments.bo_common import BORunner
from experiment.pipelines.experiments.repair_common import trajectory_row_to_trajectory
from experiment.protocol_v2.ebm_bridge import make_local_cost_fn
from experiment.protocol_v2.exp1_beta_ablation import (
    AblationEntry,
    aggregate_ablation,
    dump_task_entries,
    score_se2_list,
    write_ablation_tex,
)
from experiment.protocol_v2.exp1_v2 import generate_unique_candidates
from experiment.protocol_v2.mode_index import ModeIndex, action_matrix
from experiment.protocol_v2.proposal import ProposalWeights
from experiment.protocol_v2.repair_v2 import RepairConfig, _verify_se2
from family_aware_ebm.utils.checkpoint import get_calibration, load_checkpoint

_DEFAULT_CACHE = "experiment/trajectory_cache/data/bspline_near_infeasible_smoke_bottle_57.pkl"
_DEFAULT_GRASP_ONLY = "family_aware_ebm/checkpoints/grasp_only_ebm/best.pt"
_DEFAULT_TASKS_FROM = "experiment/results/paper/exp1_v2/exp1_v2_summary.json"


def _cal(path: str, device: torch.device) -> tuple[float, float]:
    ckpt = load_checkpoint(path, device)
    cal = get_calibration(ckpt, required=True)
    return float(cal["h_e"]), float(cal["t_e"])


def _task_loader(runner: BORunner, tid: str):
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


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Fresh Exp.1 β ablation with live HG-DP")
    p.add_argument("--base_config", required=True)
    p.add_argument("--cache", default=_DEFAULT_CACHE)
    p.add_argument("--family_aware_checkpoint", required=True)
    p.add_argument("--grasp_only_checkpoint", default=_DEFAULT_GRASP_ONLY)
    p.add_argument("--tasks_from_summary", default=_DEFAULT_TASKS_FROM)
    p.add_argument("--out_dir", default="experiment/results/paper/exp1_beta_ablation_fresh")
    p.add_argument("--n_random", type=int, default=4)
    p.add_argument("--n_optimized", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--S", type=int, default=8)
    p.add_argument("--opt_steps", type=int, default=10)
    p.add_argument("--device", default=None)
    p.add_argument("--tasks_per_worker", type=int, default=1)
    p.add_argument("--max_rss_mb", type=float, default=9000.0)
    p.add_argument("--_worker_task_ids", default=None, help=argparse.SUPPRESS)
    p.add_argument("--_worker_out_file", default=None, help=argparse.SUPPRESS)
    p.add_argument("--_worker_seed_offset", type=int, default=0, help=argparse.SUPPRESS)
    return p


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
    seed: int,
    n_random: int,
    n_optimized: int,
) -> list[AblationEntry]:
    grasp_by_id, grasp_ids, initial_se2, pos0, rot0 = _task_loader(runner, tid)
    unique_se2, unique_svals, unique_deltas, ctrl0 = generate_unique_candidates(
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
    scores_plus = score_se2_list(
        unique_se2, unique_svals, unique_deltas, ctrl0, cost_plus, A, weights,
    )
    scores_no = score_se2_list(
        unique_se2, unique_svals, unique_deltas, ctrl0, cost_no, A, weights,
    )

    entries: list[AblationEntry] = []
    for i, se2 in enumerate(unique_se2):
        hres = _verify_se2(
            runner.robot, runner.obj_cmodel, grasp_by_id, grasp_ids, se2, pos0, rot0, mode_index, cfg,
        )
        entries.append(AblationEntry(
            proposal_id=f"{tid}_p{i}",
            j_sdp_plus_beta=float(scores_plus[i]["j_sdp"]),
            j_sdp_no_beta=float(scores_no[i]["j_sdp"]),
            j_pos_plus_beta=float(scores_plus[i]["j_pos"]),
            j_pos_no_beta=float(scores_no[i]["j_pos"]),
            j_shgdp=float(hres.j_shgdp) if hres.hard_pass else float("inf"),
            hard_pass=bool(hres.hard_pass),
            n_sw_bar=hres.n_sw_bar,
            n_rg_bar=hres.n_rg_bar,
            n_sw_star=hres.n_sw_star,
            n_rg_star=hres.n_rg_star,
            match_ok=True,
            j_sdp_plus_rel_err=0.0,
        ))
    return entries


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
    task_ids = json.loads(args._worker_task_ids)
    out_path = Path(args._worker_out_file)
    done: list[dict] = []

    def flush():
        out_path.write_text(json.dumps(done))

    for i, tid in enumerate(task_ids):
        seed = args.seed + args._worker_seed_offset + i
        t0 = time.perf_counter()
        entries = _run_one_task(
            tid=tid, runner=runner, fa_rt_no=fa_rt_no,
            h_e_plus=h_e_plus, t_e_plus=t_e_plus, h_e_no=h_e_no, t_e_no=t_e_no,
            weights=weights, cfg=base_cfg, seed=seed,
            n_random=args.n_random, n_optimized=args.n_optimized,
        )
        done.append({
            "task_id": tid,
            "entries": [e.__dict__ for e in entries],
            "elapsed_sec": time.perf_counter() - t0,
            "n_hard_pass": sum(1 for e in entries if e.hard_pass),
        })
        flush()
        print(
            f"[beta_fresh:worker] {tid} n={len(entries)} hard={done[-1]['n_hard_pass']} "
            f"({done[-1]['elapsed_sec']:.1f}s) rss={_rss_mb():.0f}MB",
            flush=True,
        )
        if _rss_mb() > args.max_rss_mb:
            print(f"[beta_fresh:worker] RSS high; stopping early", flush=True)
            break


def _spawn(args, task_ids: list[str], out_dir: Path) -> list[dict]:
    results: list[dict] = []
    seed_offset = 0
    remaining = list(task_ids)
    batch_idx = 0
    while remaining:
        batch = remaining[: args.tasks_per_worker]
        batch_idx += 1
        out_file = out_dir / f"_batch{batch_idx}.json"
        cmd = [
            sys.executable, "-m", "experiment.pipelines.cli.run_exp1_beta_ablation_fresh",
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
            "--tasks_per_worker", str(args.tasks_per_worker),
            "--max_rss_mb", str(args.max_rss_mb),
            "--_worker_task_ids", json.dumps(batch),
            "--_worker_out_file", str(out_file),
            "--_worker_seed_offset", str(seed_offset),
        ]
        if args.device:
            cmd += ["--device", args.device]
        print(f"[beta_fresh] spawn batch {batch_idx}: {batch}", flush=True)
        subprocess.run(cmd, check=True)
        batch_done = json.loads(out_file.read_text()) if out_file.exists() else []
        results.extend(batch_done)
        n_done = len(batch_done)
        seed_offset += n_done
        remaining = remaining[n_done:]
        if n_done == 0:
            raise RuntimeError(f"empty batch {batch_idx}")
    return results


def main() -> None:
    args = _parser().parse_args()
    if args._worker_task_ids:
        _run_worker(args)
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_src = json.loads(Path(args.tasks_from_summary).read_text())
    task_ids = list(summary_src["task_ids"])

    t0 = time.perf_counter()
    batch_results = _spawn(args, task_ids, out_dir)
    task_entries = {
        row["task_id"]: [AblationEntry(**e) for e in row["entries"]]
        for row in batch_results
    }
    summary = aggregate_ablation(task_entries)
    summary["elapsed_sec"] = time.perf_counter() - t0
    summary["task_ids"] = list(task_entries.keys())
    summary["mode"] = "fresh_common_pool_with_hgdp"
    (out_dir / "exp1_beta_ablation_summary.json").write_text(json.dumps(summary, indent=2))
    dump_task_entries(out_dir / "exp1_beta_ablation_entries.json", task_entries)
    write_ablation_tex(summary, out_dir / "exp1_beta_ablation.tex")
    print(json.dumps(summary["methods"], indent=2))
    print(f"[beta_fresh] done -> {out_dir} elapsed={summary['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
