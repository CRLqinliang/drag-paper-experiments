"""Exp.1 IK-family counterfactual ranking ablation CLI.

Deterministically reconstructs Exp.1 proposal geometries, selectively replays
HG-DP on tier-1 candidates, and compares valid switching paths against
constant-family counterfactuals under +β and −β EBMs.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from experiment.lib.core.config import load_experiment_config
from experiment.lib.models.family_aware_adapter import FamilyAwareRuntime
from experiment.pipelines.cli.export_exp1_hgdp_counts import _task_seeds_from_batches
from experiment.pipelines.experiments.bo_common import BORunner
from experiment.pipelines.experiments.repair_common import trajectory_row_to_trajectory
from experiment.protocol_v2.ebm_bridge import make_local_cost_fn
from experiment.protocol_v2.exp1_beta_ablation import score_se2_list
from experiment.protocol_v2.exp1_beta_counterfactual import (
    CounterfactualRow,
    ExclusionRow,
    LocalFamilyPairRow,
    aggregate_counterfactual,
    aggregate_local_family_ranking,
    best_constant_family_cost,
    build_local_family_pair_rows,
    check_reconstruction_match,
    coarse_prefilter_indices,
    decode_representative_path,
    family_sets_for_grasp,
    is_family_critical,
    margin_from_costs,
    path_conditioned_cost_hard,
    plot_effectiveness,
    plot_margin_by_task,
    plot_margin_paired,
    sufficiency_audit,
    write_counterfactual_tex,
    write_exclusions_csv,
    write_local_ranking_csv,
    write_raw_csv,
)
from experiment.protocol_v2.exp1_v2 import generate_unique_candidates
from experiment.protocol_v2.mode_index import ModeIndex, action_matrix
from experiment.protocol_v2.proposal import ProposalWeights
from experiment.protocol_v2.repair_v2 import RepairConfig, verify_se2_with_inputs
from family_aware_ebm.utils.checkpoint import get_calibration, load_checkpoint

_DEFAULT_CACHE = "experiment/trajectory_cache/data/bspline_near_infeasible_smoke_bottle_57.pkl"
_DEFAULT_GRASP_ONLY = "family_aware_ebm/checkpoints/grasp_only_ebm/best.pt"
_DEFAULT_POOLS = "experiment/results/paper/exp1_v2/exp1_v2_pools_with_counts.json"
_DEFAULT_SUMMARY = "experiment/results/paper/exp1_v2/exp1_v2_summary.json"
_DEFAULT_OUT = "experiment/results/paper/exp1_beta_counterfactual"

# Pre-registered extension tasks (40-cache minus 20 test + 5 calibration).
EXTENDED_TASK_IDS: tuple[str, ...] = (
    "simple_00002_a000023_s0.0100",
    "simple_00004_a000033_s0.0100",
    "simple_00006_a000044_s0.0100",
    "simple_00011_a000052_s0.0100",
    "simple_00016_a000101_s0.0100",
    "simple_00018_a000104_s0.0100",
    "simple_00019_a000105_s0.0100",
    "simple_00024_a000111_s0.0100",
    "simple_00025_a000112_s0.0100",
    "simple_00026_a000115_s0.0100",
    "simple_00028_a000117_s0.0100",
    "simple_00030_a000132_s0.0100",
    "simple_00031_a000133_s0.0100",
    "simple_00032_a000145_s0.0100",
    "simple_00036_a000209_s0.0100",
)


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


def _rss_mb() -> float:
    import psutil
    return psutil.Process().memory_info().rss / 1e6


def _load_pools(path: Path) -> dict[str, list[dict]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return {t["task_id"]: t["pool"] for t in data}
    raise ValueError(f"Unexpected pools JSON structure in {path}")


def _traj_length(se2: np.ndarray) -> float:
    if se2.shape[0] < 2:
        return 0.0
    d = np.diff(se2, axis=0)
    return float(np.sum(np.linalg.norm(d, axis=1)))


def _dry_run_counts(pools: dict[str, list[dict]], task_ids: list[str]) -> dict:
    funnel = {
        "n_tasks": len(task_ids),
        "n_proposals": 0,
        "n_hard_pass": 0,
        "n_tier1_nrg0_nswpos": 0,
        "n_family_critical": None,
        "note": "family_critical requires live HG-DP replay",
    }
    for tid in task_ids:
        pool = pools.get(tid, [])
        funnel["n_proposals"] += len(pool)
        hp = [e for e in pool if e.get("hard_pass")]
        funnel["n_hard_pass"] += len(hp)
        funnel["n_tier1_nrg0_nswpos"] += len(coarse_prefilter_indices(pool))
    return funnel


def _process_candidate(
    *,
    tid: str,
    proposal_id: str,
    stratum: str,
    seed: int,
    se2: np.ndarray,
    saved: dict | None,
    runner: BORunner,
    grasp_by_id: dict,
    grasp_ids: list[int],
    pos0: torch.Tensor,
    rot0: torch.Tensor,
    mode_index: ModeIndex,
    cfg: RepairConfig,
    cost_plus,
    cost_no,
    j_sdp_plus: float,
    weights: ProposalWeights,
    action_mat: torch.Tensor,
    ctrl0: torch.Tensor,
    unique_svals,
    unique_deltas,
    idx: int,
) -> tuple[CounterfactualRow | None, ExclusionRow | None, list[LocalFamilyPairRow]]:
    hres, inputs = verify_se2_with_inputs(
        runner.robot, runner.obj_cmodel, grasp_by_id, grasp_ids,
        se2, pos0, rot0, mode_index, cfg,
    )

    recon_ok = True
    recon_extra: dict = {}
    if saved is not None:
        recon_ok, recon_extra = check_reconstruction_match(
            saved, j_sdp_plus, hres.n_rg_star, hres.n_sw_star, hres.hard_pass,
        )
        if not recon_ok:
            return None, ExclusionRow(
                task_id=tid, proposal_id=proposal_id, stratum=stratum,
                reason="reconstruction_mismatch",
                n_rg_star=hres.n_rg_star, n_sw_star=hres.n_sw_star,
                extra=recon_extra,
            ), None

    if not hres.hard_pass or hres.best_path is None:
        return None, ExclusionRow(
            task_id=tid, proposal_id=proposal_id, stratum=stratum,
            reason="hard_fail_on_replay", extra={"failure": hres.failure_reason},
        ), None

    if hres.n_rg_star != 0 or (hres.n_sw_star or 0) <= 0:
        return None, ExclusionRow(
            task_id=tid, proposal_id=proposal_id, stratum=stratum,
            reason="tier1_mismatch_on_replay",
            n_rg_star=hres.n_rg_star, n_sw_star=hres.n_sw_star,
        ), None

    decoded = decode_representative_path(hres.best_path, mode_index)
    if decoded is None:
        return None, ExclusionRow(
            task_id=tid, proposal_id=proposal_id, stratum=stratum,
            reason="decode_failed_or_not_fixed_grasp",
            n_rg_star=hres.n_rg_star, n_sw_star=hres.n_sw_star,
        ), None

    if decoded.n_sw != int(hres.n_sw_star or 0):
        return None, ExclusionRow(
            task_id=tid, proposal_id=proposal_id, stratum=stratum,
            reason="switch_count_mismatch",
            extra={"decoded_n_sw": decoded.n_sw, "n_sw_star": hres.n_sw_star},
        ), None

    fsets = family_sets_for_grasp(inputs.valid, mode_index, decoded.grasp_id)
    ok_fc, fc_reason = is_family_critical(fsets)
    if not ok_fc:
        return None, ExclusionRow(
            task_id=tid, proposal_id=proposal_id, stratum=stratum,
            reason=fc_reason,
            grasp_id=decoded.grasp_id,
            family_intersection_size=len(fsets.global_intersection),
            n_rg_star=hres.n_rg_star, n_sw_star=hres.n_sw_star,
        ), None

    # Verify path families are locally valid at each waypoint.
    for l, u in enumerate(decoded.modes):
        if not bool(inputs.valid[l, u].item()):
            return None, ExclusionRow(
                task_id=tid, proposal_id=proposal_id, stratum=stratum,
                reason="representative_mode_invalid_at_layer",
                grasp_id=decoded.grasp_id, extra={"layer": l, "mode": u},
            ), None
    for sw in decoded.switch_layers:
        if not bool(inputs.valid[sw.layer, sw.post_action_mode].item()):
            return None, ExclusionRow(
                task_id=tid, proposal_id=proposal_id, stratum=stratum,
                reason="post_action_mode_invalid",
                grasp_id=decoded.grasp_id, extra={"layer": sw.layer},
            ), None

    p_bar = torch.as_tensor(se2, dtype=torch.float64)
    c_plus = cost_plus(p_bar).detach().cpu().numpy()
    c_no = cost_no(p_bar).detach().cpu().numpy()

    c_valid_plus = path_conditioned_cost_hard(
        c_plus, decoded.modes, decoded.switch_layers, cfg.mu_rg, cfg.mu_sw, mode_index,
    )
    c_valid_no = path_conditioned_cost_hard(
        c_no, decoded.modes, decoded.switch_layers, cfg.mu_rg, cfg.mu_sw, mode_index,
    )
    c_const_plus, best_m_plus, _ = best_constant_family_cost(
        c_plus, decoded.grasp_id, len(decoded.modes), mode_index, broadcast_tie=False,
    )
    c_const_no, best_m_no, tie_no = best_constant_family_cost(
        c_no, decoded.grasp_id, len(decoded.modes), mode_index, broadcast_tie=True,
    )

    m_plus = margin_from_costs(c_valid_plus, c_const_plus)
    m_no = margin_from_costs(c_valid_no, c_const_no)

    local_pairs = build_local_family_pair_rows(
        c_plus=c_plus,
        c_no=c_no,
        fsets=fsets,
        mode_index=mode_index,
        task_id=tid,
        proposal_id=proposal_id,
        stratum=stratum,
    )

    return CounterfactualRow(
        task_id=tid,
        proposal_id=proposal_id,
        stratum=stratum,
        seed=seed,
        L=len(decoded.modes) - 1,
        traj_length=_traj_length(se2),
        grasp_id=decoded.grasp_id,
        n_rg_star=int(hres.n_rg_star or 0),
        n_sw_star=int(hres.n_sw_star or 0),
        family_intersection_size=0,
        switch_layers=[s.layer for s in decoded.switch_layers],
        incoming_families=[mode_index.family_of(s.incoming_mode) for s in decoded.switch_layers],
        post_action_families=[mode_index.family_of(s.post_action_mode) for s in decoded.switch_layers],
        best_const_family_plus=best_m_plus,
        best_const_family_no=best_m_no,
        const_broadcast_tie_no=tie_no,
        c_valid_plus=c_valid_plus,
        c_valid_no=c_valid_no,
        c_const_plus=c_const_plus,
        c_const_no=c_const_no,
        m_plus=m_plus,
        m_no=m_no,
        delta_m=m_plus - m_no,
        j_shgdp=float(hres.j_shgdp) if hres.hard_pass else float("inf"),
        reconstruction_ok=recon_ok,
    ), None, local_pairs


def _run_one_task(
    *,
    tid: str,
    stratum: str,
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
    pool: list[dict] | None,
    tier1_only: bool,
) -> tuple[list[CounterfactualRow], list[ExclusionRow], list[LocalFamilyPairRow], dict]:
    grasp_by_id, grasp_ids, initial_se2, pos0, rot0 = _task_loader(runner, tid)
    unique_se2, unique_svals, unique_deltas, ctrl0 = generate_unique_candidates(
        grasp_ids, initial_se2, pos0, rot0,
        runner.fa_rt, runner.gf_cpu, h_e_plus, t_e_plus, weights, cfg,
        n_random=n_random, n_optimized=n_optimized,
        random_perturb_std=0.02, seed=seed,
    )

    if pool is not None and len(unique_se2) != len(pool):
        raise RuntimeError(
            f"{tid}: regenerated {len(unique_se2)} proposals but pool has {len(pool)}"
        )

    indices = coarse_prefilter_indices(pool) if (pool is not None and tier1_only) else list(range(len(unique_se2)))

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

    retained: list[CounterfactualRow] = []
    excluded: list[ExclusionRow] = []
    local_pairs: list[LocalFamilyPairRow] = []
    stats = {"tier1_candidates": len(indices), "processed": 0}

    for i in indices:
        saved = pool[i] if pool is not None else None
        proposal_id = str(saved.get("proposal_id", f"{tid}_p{i}")) if saved else f"{tid}_p{i}"
        stats["processed"] += 1
        row, ex, pairs = _process_candidate(
            tid=tid, proposal_id=proposal_id, stratum=stratum, seed=seed,
            se2=unique_se2[i], saved=saved, runner=runner,
            grasp_by_id=grasp_by_id, grasp_ids=grasp_ids, pos0=pos0, rot0=rot0,
            mode_index=mode_index, cfg=cfg, cost_plus=cost_plus, cost_no=cost_no,
            j_sdp_plus=float(scores_plus[i]["j_sdp"]),
            weights=weights, action_mat=A, ctrl0=ctrl0,
            unique_svals=unique_svals, unique_deltas=unique_deltas, idx=i,
        )
        if row is not None:
            retained.append(row)
            local_pairs.extend(pairs)
        if ex is not None:
            excluded.append(ex)

    stats["retained"] = len(retained)
    stats["n_local_pairs"] = len(local_pairs)
    return retained, excluded, local_pairs, stats


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Exp.1 β counterfactual ranking ablation")
    p.add_argument("--base_config", default="experiment/pipelines/pipeline_configs/core_exp.example.json")
    p.add_argument("--cache", default=_DEFAULT_CACHE)
    p.add_argument("--family_aware_checkpoint", default="family_aware_ebm/checkpoints/family_aware_ebm/best.pt")
    p.add_argument("--grasp_only_checkpoint", default=_DEFAULT_GRASP_ONLY)
    p.add_argument("--pools_json", default=_DEFAULT_POOLS)
    p.add_argument("--summary_json", default=_DEFAULT_SUMMARY)
    p.add_argument("--out_dir", default=_DEFAULT_OUT)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_random", type=int, default=4)
    p.add_argument("--n_optimized", type=int, default=4)
    p.add_argument("--S", type=int, default=8)
    p.add_argument("--opt_steps", type=int, default=10)
    p.add_argument("--device", default=None)
    p.add_argument("--tasks_per_worker", type=int, default=1)
    p.add_argument("--max_rss_mb", type=float, default=9000.0)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--with-extension", action="store_true", help="Force extended stratum even if primary is sufficient")
    p.add_argument("--with-secondary", action="store_true", help="Write optional J_sdp vs N_sw scalar diagnostic")
    p.add_argument("--max_tasks", type=int, default=None, help="Smoke limit")
    p.add_argument("--_worker_payload", default=None, help=argparse.SUPPRESS)
    p.add_argument("--_worker_out_file", default=None, help=argparse.SUPPRESS)
    return p


def _run_worker(args) -> None:
    payload = json.loads(args._worker_payload)
    out_path = Path(args._worker_out_file)
    cfg = load_experiment_config(str(Path(args.base_config).expanduser().resolve()))
    if args.device is not None:
        cfg.device = args.device
    runner = BORunner(cfg, args.cache, family_aware_checkpoint=args.family_aware_checkpoint)
    h_e_plus, t_e_plus = _cal(args.family_aware_checkpoint, runner.fa_rt.device)
    fa_rt_no = FamilyAwareRuntime.from_checkpoint(
        str(Path(args.grasp_only_checkpoint).resolve()), device=runner.fa_rt.device,
    )
    h_e_no, t_e_no = _cal(args.grasp_only_checkpoint, runner.fa_rt.device)
    weights, base_cfg = _weights_cfg(runner, args)

    pools_path = Path(args.pools_json)
    pools = _load_pools(pools_path) if pools_path.exists() else {}
    pools_dir = pools_path.parent
    task_seeds_primary = _task_seeds_from_batches(pools_dir, args.seed) if pools_dir.exists() else {}

    done: list[dict] = []

    def flush():
        out_path.write_text(json.dumps(done, indent=2), encoding="utf-8")

    for job in payload["jobs"]:
        tid = job["task_id"]
        stratum = job["stratum"]
        seed = int(job["seed"])
        pool = pools.get(tid) if stratum == "primary" else None
        tier1_only = stratum == "primary"
        t0 = time.perf_counter()
        retained, excluded, local_pairs, stats = _run_one_task(
            tid=tid, stratum=stratum, runner=runner, fa_rt_no=fa_rt_no,
            h_e_plus=h_e_plus, t_e_plus=t_e_plus, h_e_no=h_e_no, t_e_no=t_e_no,
            weights=weights, cfg=base_cfg, seed=seed,
            n_random=args.n_random, n_optimized=args.n_optimized,
            pool=pool, tier1_only=tier1_only,
        )
        done.append({
            "task_id": tid,
            "stratum": stratum,
            "retained": [r.__dict__ for r in retained],
            "excluded": [e.__dict__ for e in excluded],
            "local_pairs": [p.__dict__ for p in local_pairs],
            "stats": stats,
            "elapsed_sec": time.perf_counter() - t0,
        })
        flush()
        print(
            f"[beta_cf:worker] {tid} stratum={stratum} retained={len(retained)} "
            f"excluded={len(excluded)} ({done[-1]['elapsed_sec']:.1f}s) rss={_rss_mb():.0f}MB",
            flush=True,
        )
        if _rss_mb() > args.max_rss_mb:
            print("[beta_cf:worker] RSS high; stopping early", flush=True)
            break


def _spawn(args, jobs: list[dict], out_dir: Path) -> list[dict]:
    results: list[dict] = []
    remaining = list(jobs)
    batch_idx = 0
    while remaining:
        batch = remaining[: args.tasks_per_worker]
        batch_idx += 1
        out_file = out_dir / f"_batch{batch_idx}.json"
        cmd = [
            sys.executable, "-m", "experiment.pipelines.cli.run_exp1_beta_counterfactual",
            "--base_config", args.base_config,
            "--cache", args.cache,
            "--family_aware_checkpoint", args.family_aware_checkpoint,
            "--grasp_only_checkpoint", args.grasp_only_checkpoint,
            "--pools_json", args.pools_json,
            "--summary_json", args.summary_json,
            "--out_dir", str(out_dir),
            "--seed", str(args.seed),
            "--n_random", str(args.n_random),
            "--n_optimized", str(args.n_optimized),
            "--S", str(args.S),
            "--opt_steps", str(args.opt_steps),
            "--tasks_per_worker", str(args.tasks_per_worker),
            "--max_rss_mb", str(args.max_rss_mb),
            "--_worker_payload", json.dumps({"jobs": batch}),
            "--_worker_out_file", str(out_file),
        ]
        if args.device:
            cmd += ["--device", args.device]
        print(f"[beta_cf] spawn batch {batch_idx}: {[j['task_id'] for j in batch]}", flush=True)
        subprocess.run(cmd, check=True)
        batch_done = json.loads(out_file.read_text(encoding="utf-8")) if out_file.exists() else []
        results.extend(batch_done)
        remaining = remaining[len(batch_done):]
        if not batch_done:
            raise RuntimeError(f"empty batch {batch_idx}")
    return results


def _build_jobs(
    task_ids: list[str],
    stratum: str,
    task_seeds: dict[str, int],
    base_seed: int,
    seed_offset: int = 0,
) -> list[dict]:
    jobs = []
    for i, tid in enumerate(task_ids):
        seed = task_seeds.get(tid, base_seed + seed_offset + i)
        jobs.append({"task_id": tid, "stratum": stratum, "seed": seed})
    return jobs


def _secondary_scalar_diagnostic(
    retained: list[CounterfactualRow],
    out_dir: Path,
) -> dict:
    """Optional trajectory-level J_sdp vs N_sw* correlation (not a success criterion)."""
    if not retained:
        return {"n": 0}
    j_vals = np.array([r.j_shgdp for r in retained], dtype=np.float64)
    n_sw = np.array([r.n_sw_star for r in retained], dtype=np.float64)
    report: dict = {
        "n": len(retained),
        "note": "secondary scalar diagnostic; not used for hypothesis testing",
        "j_shgdp_vs_n_sw_star": {},
    }
    try:
        from scipy.stats import kendalltau, spearmanr
        if len(retained) >= 2:
            report["j_shgdp_vs_n_sw_star"] = {
                "spearman": float(spearmanr(j_vals, n_sw).statistic),
                "kendall": float(kendalltau(j_vals, n_sw).statistic),
            }
    except ImportError:
        report["j_shgdp_vs_n_sw_star"]["error"] = "scipy unavailable"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "secondary_scalar_summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8",
    )
    return report


def main() -> None:
    args = _parser().parse_args()
    if args._worker_payload:
        _run_worker(args)
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pools_path = Path(args.pools_json)
    summary_path = Path(args.summary_json)
    pools = _load_pools(pools_path) if pools_path.exists() else {}
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    primary_task_ids = list(summary.get("task_ids", []))
    if args.max_tasks is not None:
        primary_task_ids = primary_task_ids[: int(args.max_tasks)]

    task_seeds_primary = _task_seeds_from_batches(pools_path.parent, args.seed)

    if args.dry_run:
        funnel = _dry_run_counts(pools, primary_task_ids)
        report = {
            "dry_run": True,
            "pools_json": str(pools_path.resolve()),
            "family_aware_checkpoint": str(Path(args.family_aware_checkpoint).resolve()),
            "grasp_only_checkpoint": str(Path(args.grasp_only_checkpoint).resolve()),
            "primary_task_ids": primary_task_ids,
            "extended_task_ids": list(EXTENDED_TASK_IDS),
            "funnel": funnel,
            "missing_seeds": [t for t in primary_task_ids if t not in task_seeds_primary],
            "missing_checkpoints": [
                p for p in (args.family_aware_checkpoint, args.grasp_only_checkpoint)
                if not Path(p).exists()
            ],
        }
        print(json.dumps(report, indent=2))
        (out_dir / "beta_counterfactual_dry_run.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return

    t0 = time.perf_counter()
    primary_jobs = _build_jobs(primary_task_ids, "primary", task_seeds_primary, args.seed)
    batch_results = _spawn(args, primary_jobs, out_dir)

    retained: list[CounterfactualRow] = []
    excluded: list[ExclusionRow] = []
    local_pairs: list[LocalFamilyPairRow] = []
    for row in batch_results:
        retained.extend(CounterfactualRow(**r) for r in row.get("retained", []))
        excluded.extend(ExclusionRow(**e) for e in row.get("excluded", []))
        local_pairs.extend(LocalFamilyPairRow(**p) for p in row.get("local_pairs", []))

    audit = sufficiency_audit(retained)
    extension_ran = False
    if audit["needs_extension"] or args.with_extension:
        extension_ran = True
        ext_jobs = _build_jobs(
            list(EXTENDED_TASK_IDS), "extended", {}, base_seed=args.seed + 10_000,
        )
        ext_results = _spawn(args, ext_jobs, out_dir)
        for row in ext_results:
            retained.extend(CounterfactualRow(**r) for r in row.get("retained", []))
            excluded.extend(ExclusionRow(**e) for e in row.get("excluded", []))
            local_pairs.extend(LocalFamilyPairRow(**p) for p in row.get("local_pairs", []))
        audit = sufficiency_audit([r for r in retained if r.stratum == "primary"])
        audit_extended = sufficiency_audit([r for r in retained if r.stratum == "extended"])
    else:
        audit_extended = None

    primary_rows = [r for r in retained if r.stratum == "primary"]
    extended_rows = [r for r in retained if r.stratum == "extended"]
    primary_pairs = [p for p in local_pairs if p.stratum == "primary"]
    extended_pairs = [p for p in local_pairs if p.stratum == "extended"]

    local_primary = aggregate_local_family_ranking(primary_pairs, label="primary")
    local_extended = (
        aggregate_local_family_ranking(extended_pairs, label="extended")
        if extended_pairs else None
    )
    local_combined = aggregate_local_family_ranking(local_pairs, label="combined")

    summary_out = {
        "elapsed_sec": time.perf_counter() - t0,
        "family_aware_checkpoint": str(Path(args.family_aware_checkpoint).resolve()),
        "grasp_only_checkpoint": str(Path(args.grasp_only_checkpoint).resolve()),
        "pools_json": str(pools_path.resolve()),
        "seed": args.seed,
        "extension_ran": extension_ran,
        "sufficiency_primary": audit,
        "sufficiency_extended": audit_extended,
        "local_ranking_primary": local_primary,
        "local_ranking_extended": local_extended,
        "local_ranking_combined": local_combined,
        "primary_aggregate": aggregate_counterfactual(primary_rows, label="primary"),
        "extended_aggregate": aggregate_counterfactual(extended_rows, label="extended") if extended_rows else None,
        "combined_aggregate": aggregate_counterfactual(retained, label="combined"),
        "n_excluded": len(excluded),
        "n_local_pairs": len(local_pairs),
        "exclusion_reasons": {},
    }
    for ex in excluded:
        summary_out["exclusion_reasons"][ex.reason] = summary_out["exclusion_reasons"].get(ex.reason, 0) + 1

    write_raw_csv(out_dir / "beta_counterfactual_raw.csv", retained)
    write_local_ranking_csv(out_dir / "beta_local_family_ranking_raw.csv", local_pairs)
    write_exclusions_csv(out_dir / "beta_counterfactual_exclusions.csv", excluded)
    (out_dir / "beta_counterfactual_summary.json").write_text(json.dumps(summary_out, indent=2), encoding="utf-8")
    write_counterfactual_tex(summary_out, out_dir / "beta_counterfactual_table.tex")
    plot_effectiveness(
        primary_pairs or local_pairs,
        primary_rows or retained,
        out_dir / "beta_effectiveness",
        local_summary=local_primary,
    )
    plot_margin_by_task(primary_rows or retained, out_dir / "beta_counterfactual_by_task")
    if args.with_secondary:
        _secondary_scalar_diagnostic(retained, out_dir / "secondary_scalar_diagnostic")

    print(json.dumps({
        "local_ranking_primary": local_primary,
        "primary": summary_out["primary_aggregate"],
        "sufficiency": audit,
        "n_excluded": len(excluded),
        "n_local_pairs": len(local_pairs),
    }, indent=2))
    print(f"[beta_cf] done -> {out_dir} elapsed={summary_out['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
