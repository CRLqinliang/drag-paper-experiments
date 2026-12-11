"""CLI for revised D_BS/lex Exp.2 four-case held-out evaluation.

Freezes per-case BO weights from ``run_bo_v2`` ``*_best.json``, evaluates on
disjoint test trajectories (excluding BO calibration IDs), and writes
``exp2_v2_summary.json`` + ``four_case_exp.tex``.

Memory-safety: same driver/worker subprocess pattern as ``run_exp1_v2.py`` /
``run_bo_v2.py`` (bounded ``--tasks_per_worker`` batches + ``--max_rss_mb``).

Usage:
    python -m experiment.pipelines.cli.apply_bo_v2_presets \\
        --bo_dir experiment/results/paper/bo_v2

    python -m experiment.pipelines.cli.run_exp2_v2 \\
        --base_config experiment/pipelines/pipeline_configs/core_exp.example.json \\
        --cache experiment/trajectory_cache/data/bspline_near_infeasible_full_bottle_57.pkl \\
        --bo_dir experiment/results/paper/bo_v2 \\
        --out_dir experiment/results/paper/exp2_v2
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch

from experiment.lib.core.config import load_experiment_config
from experiment.pipelines.experiments.bo_common import BORunner
from experiment.pipelines.experiments.repair_common import trajectory_row_to_trajectory
from experiment.protocol_v2.bo_weights import load_all_case_presets
from experiment.protocol_v2.exp2_v2 import (
    _CASES,
    dump_task_outcomes,
    ids_for_split,
    load_task_outcomes,
    preference_for_case,
    repair_output_to_outcome,
    select_test_ids,
    summarize_case,
    write_four_case_tex,
)
from experiment.protocol_v2.proposal import ComponentScales, ProposalWeights
from experiment.protocol_v2.repair_v2 import PROTOCOL_VERSION, RepairConfig, repair_trajectory_v2

_DEFAULT_CACHE = "experiment/trajectory_cache/data/bspline_near_infeasible_full_bottle_57.pkl"


def _load_calibration(checkpoint_path: str, device: torch.device) -> tuple[float, float]:
    from family_aware_ebm.utils.checkpoint import get_calibration, load_checkpoint
    ckpt = load_checkpoint(checkpoint_path, device)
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


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="D_BS/lex Exp.2 four-case evaluation")
    p.add_argument("--base_config", required=True)
    p.add_argument("--cache", default=_DEFAULT_CACHE)
    p.add_argument("--family_aware_checkpoint", default=None)
    p.add_argument("--bo_dir", default="experiment/results/paper/bo_v4_dbs")
    p.add_argument("--out_dir", default="experiment/results/paper/exp2_v2")
    p.add_argument("--cases", nargs="*", default=list(_CASES), choices=_CASES)
    p.add_argument(
        "--n_cal", type=int, default=30,
        help="Fallback calibration count for legacy BO files without persisted task IDs",
    )
    p.add_argument("--n_test", type=int, default=100, help="Max held-out tasks per case (capped by pool)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--S", type=int, default=10, help="Proposal count (paper main protocol)")
    p.add_argument("--K", type=int, default=5, help="Top-K HG-DP verify count (paper main protocol)")
    p.add_argument("--opt_steps", type=int, default=10, help="Langevin steps per proposal (N_grad)")
    p.add_argument("--device", default=None)
    p.add_argument("--tasks_per_worker", type=int, default=3)
    p.add_argument("--max_rss_mb", type=float, default=16000.0)
    p.add_argument("--_worker_case", default=None, help=argparse.SUPPRESS)
    p.add_argument("--_worker_task_ids", default=None, help=argparse.SUPPRESS)
    p.add_argument("--_worker_out_file", default=None, help=argparse.SUPPRESS)
    return p


def _base_repair_cfg(runner: BORunner, args) -> RepairConfig:
    return RepairConfig(
        weights=ProposalWeights(
            lambda_sdp=1.0, lambda_pos=0.3, lambda_btl=0.0, lambda_dev=0.3, lambda_cmp=0.0,
            lambda_ctl=0.0, lambda_len=0.0, lambda_cur=0.0, lambda_box=0.0,
            t_s=0.5, t_p=0.5, t_b=0.3,
        ),
        S=args.S, K=args.K, opt_steps=args.opt_steps,
        lr=0.02, noise_std=0.02, n_ctrl=8, degree=3,
        mu_rg=1.0, mu_sw=1.0, t_h=0.5, tau_joint=runner.tau_joint,
        family_joints=runner.family_joints, b_pre=0.05, optimizer="langevin",
    )


def _load_runner(args) -> tuple[BORunner, float, float]:
    cfg = load_experiment_config(str(Path(args.base_config).expanduser().resolve()))
    if args.device is not None:
        cfg.device = args.device
    if str(getattr(cfg, "device", "")).lower() == "cuda" and not torch.cuda.is_available():
        raise SystemExit(
            "CUDA was requested but is unavailable. "
            f"This interpreter uses torch={torch.__version__} with CUDA {torch.version.cuda}. "
            "Run Exp.2 with the CUDA-compatible wrs environment "
            "(/home/lqin/miniconda3/envs/wrs/bin/python)."
        )
    fa_ckpt = args.family_aware_checkpoint or str(getattr(cfg, "family_aware_checkpoint", "") or "")
    if not fa_ckpt:
        raise SystemExit("--family_aware_checkpoint (or config field) is required")
    runner = BORunner(cfg, args.cache, family_aware_checkpoint=fa_ckpt)
    h_e, t_e = _load_calibration(fa_ckpt, runner.fa_rt.device)
    print(f"[run_exp2_v2] loaded calibration h_e={h_e:.4f} t_e={t_e:.4f}", flush=True)
    return runner, h_e, t_e


def _run_worker(args) -> None:
    import psutil

    runner, h_e, t_e = _load_runner(args)
    presets = load_all_case_presets(Path(args.bo_dir), cases=tuple(args.cases), require_all=True)
    case = args._worker_case
    preset = presets[case]
    base_cfg = _base_repair_cfg(runner, args)
    scales_blob = preset.get("component_scales")
    scales = ComponentScales(**scales_blob) if scales_blob is not None else None
    cfg = replace(
        base_cfg,
        weights=preset["weights"],
        noise_std=preset["noise_std"],
        lr=preset["lr"],
        scales=scales,
        r_theta=preset["r_theta"],
        apply_fp_projection=False,
        opt_scale_xy=preset["opt_scale_xy"],
        opt_scale_theta=preset["opt_scale_theta"],
        init_perturb_std=preset["init_perturb_std"],
    )
    preference = preference_for_case(case)
    task_ids = json.loads(args._worker_task_ids)
    out_path = Path(args._worker_out_file)
    proc = psutil.Process()
    done: list[dict] = []

    for i, tid in enumerate(task_ids):
        grasp_by_id, grasp_ids, initial_se2, pos0, rot0 = _task_loader(runner, tid)
        t0 = time.perf_counter()
        out = repair_trajectory_v2(
            runner.robot, runner.obj_cmodel, grasp_by_id, grasp_ids, initial_se2,
            pos0, rot0, runner.fa_rt, runner.gf_cpu, h_e, t_e, preference, cfg,
        )
        elapsed = time.perf_counter() - t0
        outcome = repair_output_to_outcome(tid, out, total_time_sec=elapsed)
        row = dump_task_outcomes([outcome])[0]
        done.append(row)
        out_path.write_text(json.dumps(done, indent=2) + "\n")
        rss_mb = proc.memory_info().rss / 1e6
        print(
            f"[run_exp2_v2:worker] case={case} task {i+1}/{len(task_ids)} {tid} "
            f"sel_ok={outcome.selection_ok} hard_pass={outcome.selected_hard_pass} "
            f"J={outcome.selected_j_shgdp:.2f} ({elapsed:.1f}s) rss={rss_mb:.0f}MB",
            flush=True,
        )
        if rss_mb > args.max_rss_mb:
            print(
                f"[run_exp2_v2:worker] RSS {rss_mb:.0f}MB > --max_rss_mb {args.max_rss_mb:.0f}MB; "
                f"stopping after {i+1}/{len(task_ids)} tasks.",
                flush=True,
            )
            break


def _load_existing_case_batches(out_dir: Path, case: str) -> dict[str, dict]:
    """Resume from ``_{case}_batch*.json`` and ``{case}_outcomes.json`` if present."""
    results_by_tid: dict[str, dict] = {}
    outcomes_path = out_dir / f"{case}_outcomes.json"
    if outcomes_path.exists():
        try:
            for r in json.loads(outcomes_path.read_text(encoding="utf-8")):
                tid = r.get("task_id")
                if tid:
                    results_by_tid[str(tid)] = r
        except (json.JSONDecodeError, TypeError):
            pass
    for batch_path in sorted(out_dir.glob(f"_{case}_batch*.json")):
        try:
            rows = json.loads(batch_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if not isinstance(rows, list):
            continue
        for r in rows:
            tid = r.get("task_id")
            if tid:
                results_by_tid[str(tid)] = r
    return results_by_tid


def _next_batch_num(out_dir: Path, case: str) -> int:
    nums = []
    for p in out_dir.glob(f"_{case}_batch*.json"):
        suffix = p.stem.split("batch")[-1]
        if suffix.isdigit():
            nums.append(int(suffix))
    return (max(nums) + 1) if nums else 1


def _spawn_worker_batches(
    args,
    case: str,
    task_ids: list[str],
    out_dir: Path,
) -> list[dict]:
    results_by_tid = _load_existing_case_batches(out_dir, case)
    if results_by_tid:
        print(
            f"[run_exp2_v2] case={case} resume: {len(results_by_tid)}/{len(task_ids)} "
            f"tasks already on disk",
            flush=True,
        )
    remaining = [tid for tid in task_ids if tid not in results_by_tid]
    batch_num = _next_batch_num(out_dir, case) - 1
    while remaining:
        batch = remaining[: args.tasks_per_worker]
        batch_num += 1
        out_file = out_dir / f"_{case}_batch{batch_num}.json"
        print(
            f"[run_exp2_v2] case={case} spawning worker batch {batch_num}: "
            f"{len(batch)} tasks ({len(results_by_tid)}/{len(task_ids)} done)",
            flush=True,
        )
        cmd = [
            sys.executable, "-m", "experiment.pipelines.cli.run_exp2_v2",
            "--base_config", args.base_config,
            "--cache", args.cache,
            "--bo_dir", args.bo_dir,
            "--cases", case,
            "--out_dir", str(out_dir),
            "--n_cal", str(args.n_cal),
            "--n_test", str(args.n_test),
            "--seed", str(args.seed),
            "--S", str(args.S),
            "--K", str(args.K),
            "--opt_steps", str(args.opt_steps),
            "--tasks_per_worker", str(args.tasks_per_worker),
            "--max_rss_mb", str(args.max_rss_mb),
            "--_worker_case", case,
            "--_worker_task_ids", json.dumps(batch),
            "--_worker_out_file", str(out_file),
        ]
        if args.family_aware_checkpoint:
            cmd += ["--family_aware_checkpoint", args.family_aware_checkpoint]
        if args.device:
            cmd += ["--device", args.device]
        result = subprocess.run(cmd)
        if result.returncode != 0:
            raise SystemExit(
                f"[run_exp2_v2] worker batch {batch_num} for {case} exited with code {result.returncode}"
            )
        batch_results = json.loads(out_file.read_text(encoding="utf-8")) if out_file.exists() else []
        for r in batch_results:
            results_by_tid[r["task_id"]] = r
        remaining = remaining[len(batch_results):]
    return [results_by_tid[tid] for tid in task_ids if tid in results_by_tid]


def _run_driver(args) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    presets = load_all_case_presets(Path(args.bo_dir), cases=tuple(args.cases), require_all=True)
    for case in args.cases:
        if case not in presets:
            raise SystemExit(f"Missing preset for {case} in {args.bo_dir}")

    runner, _, _ = _load_runner(args)
    trs_by_id = runner.trs_by_id

    t0 = time.perf_counter()
    summary: dict = {
        "protocol_version": PROTOCOL_VERSION,
        "cache": args.cache,
        "bo_dir": args.bo_dir,
        "n_cal": args.n_cal,
        "n_test_requested": args.n_test,
        "seed": args.seed,
        "S": args.S,
        "K": args.K,
        "opt_steps": args.opt_steps,
        "cases": {},
        "task_splits": {},
    }

    for case in args.cases:
        preset_cal_ids = list(presets[case].get("calibration_task_ids") or [])
        if preset_cal_ids:
            # Exclude the exact calibration tasks persisted by BO; relying
            # only on n_cal/seed can silently leak if task-pool ordering changes.
            want_feasible = case.startswith("feasible")
            pool = ids_for_split(trs_by_id, want_feasible)
            random.Random(args.seed).shuffle(pool)
            cal_set = set(preset_cal_ids)
            cal_ids = [tid for tid in preset_cal_ids if tid in trs_by_id]
            test_ids = [tid for tid in pool if tid not in cal_set][: args.n_test]
        else:
            cal_ids, test_ids = select_test_ids(
                trs_by_id, case, n_cal=args.n_cal, n_test=args.n_test, seed=args.seed,
            )
        if not test_ids:
            print(f"[run_exp2_v2] WARNING: case={case} has no test tasks after excluding {len(cal_ids)} cal IDs", flush=True)
            continue
        print(
            f"[run_exp2_v2] case={case} cal={len(cal_ids)} test={len(test_ids)} "
            f"(pool feasible/infeasible split)",
            flush=True,
        )
        summary["task_splits"][case] = {
            "calibration_ids": cal_ids,
            "test_ids": test_ids,
        }
        (out_dir / f"_{case}_task_split.json").write_text(
            json.dumps(summary["task_splits"][case], indent=2) + "\n", encoding="utf-8",
        )
        rows = _spawn_worker_batches(args, case, test_ids, out_dir)
        outcomes = load_task_outcomes(rows)
        summary["cases"][case] = summarize_case(case, outcomes)
        (out_dir / f"{case}_outcomes.json").write_text(
            json.dumps(rows, indent=2) + "\n", encoding="utf-8",
        )

    summary["elapsed_sec"] = time.perf_counter() - t0
    # Per-invocation summary (safe when multiple case drivers share out_dir).
    tag = "_".join(args.cases) if args.cases else "all"
    partial_path = out_dir / f"exp2_v2_summary__{tag}.json"
    partial_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    # Combined summary when this process ran all cases, or when all four
    # ``{case}_outcomes.json`` already exist on disk (parallel merge).
    merged = _try_merge_all_case_summaries(out_dir, summary)
    summary_path = out_dir / "exp2_v2_summary.json"
    summary_path.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
    write_four_case_tex(merged, out_dir / "four_case_exp.tex")
    print(f"[run_exp2_v2] done in {summary['elapsed_sec']:.1f}s -> {partial_path}")
    print(f"[run_exp2_v2] wrote {summary_path} and {out_dir / 'four_case_exp.tex'}")


def _try_merge_all_case_summaries(out_dir: Path, latest: dict) -> dict:
    """Merge on-disk ``{case}_outcomes.json`` into a four-case summary when possible."""
    from experiment.protocol_v2.exp2_v2 import _CASES, load_task_outcomes, summarize_case

    merged = dict(latest)
    merged["cases"] = dict(latest.get("cases") or {})
    merged["task_splits"] = dict(latest.get("task_splits") or {})
    for case in _CASES:
        if case in merged["cases"]:
            continue
        outcomes_path = out_dir / f"{case}_outcomes.json"
        if not outcomes_path.exists():
            continue
        rows = json.loads(outcomes_path.read_text(encoding="utf-8"))
        outcomes = load_task_outcomes(rows)
        merged["cases"][case] = summarize_case(case, outcomes)
        split_path = out_dir / f"_{case}_task_split.json"
        if split_path.exists():
            merged["task_splits"][case] = json.loads(split_path.read_text(encoding="utf-8"))
    return merged


def main() -> None:
    args = _build_parser().parse_args()
    if args._worker_case is not None:
        _run_worker(args)
    else:
        _run_driver(args)


if __name__ == "__main__":
    main()
