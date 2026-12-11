"""CLI for HG-DP discretization sensitivity (Appendix sec:appendix_discretization).

Full ``(alpha, tau_j)`` grid on 30 quasi-feasible trajectories from the full
cache. Each task uses only the initial B-spline (``tau^0``). No EBM / Langevin.

Usage:
    PYTHONPATH=. python3 -m experiment.pipelines.cli.run_discretization_v2 \\
        --base_config experiment/pipelines/pipeline_configs/core_exp.example.json \\
        --cache experiment/trajectory_cache/data/bspline_near_infeasible_full_bottle_57.pkl \\
        --n_tasks 30 --out_dir experiment/results/paper/discretization_v2_grid30
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from experiment.hard_check.wrs_exp1 import init_wrs
from experiment.lib.core.config import load_experiment_config
from experiment.lib.io.exp1_precomputed import load_any_cache
from experiment.pipelines.experiments.repair_common import _mesh_and_env, trajectory_row_to_trajectory
from experiment.protocol_v2.discretization_v2 import (
    NOMINAL_RESAMPLE_BASE,
    NOMINAL_TAU_JOINT,
    build_heatmap_matrices,
    collect_sensitivity_controls,
    default_settings,
    evaluate_controls_at_setting,
    summarize_setting,
    write_discretization_tex,
)
from experiment.protocol_v2.exp2_v2 import ids_for_split
from experiment.protocol_v2.proposal import ProposalWeights
from experiment.protocol_v2.repair_v2 import RepairConfig

_DEFAULT_CACHE = "experiment/trajectory_cache/data/bspline_near_infeasible_full_bottle_57.pkl"


@dataclass
class HgdpRunner:
    robot: object
    obj_cmodel: object
    grasp_collect: object
    trs_by_id: dict
    tau_joint: float
    family_joints: tuple[int, ...]


def _load_hgdp_runner(args) -> HgdpRunner:
    cfg = load_experiment_config(str(Path(args.base_config).expanduser().resolve()))
    blob = load_any_cache(Path(args.cache).expanduser().resolve())
    meta = dict(blob.get("meta") or {})
    trs_by_id = {str(t.get("trajectory_id", "")): t for t in (blob.get("trajectories") or [])}
    ex = dict(cfg.extra) if cfg.extra else {}
    mesh, env_blob = _mesh_and_env(cfg, meta)
    robot, obj_cmodel, grasp_collect, _reasoner, _fs = init_wrs(
        mesh, str(cfg.grasp_pickle), env=env_blob,
    )
    tau_joint = float(getattr(cfg, "tau_joint", ex.get("tau_joint", meta.get("tau_joint", NOMINAL_TAU_JOINT))))
    family_joints = tuple(
        int(x) for x in (getattr(cfg, "family_joints", None) or meta.get("family_joints") or [0, 2, 4])
    )
    return HgdpRunner(
        robot=robot, obj_cmodel=obj_cmodel, grasp_collect=grasp_collect,
        trs_by_id=trs_by_id, tau_joint=tau_joint, family_joints=family_joints,
    )


def _task_loader(runner: HgdpRunner, tid: str):
    tr = runner.trs_by_id[tid]
    tau0 = trajectory_row_to_trajectory(tr)
    grasp_ids = sorted(int(k) for k in tr["grasps"].keys())
    grasp_by_id = {gid: runner.grasp_collect._grasp_list[gid] for gid in grasp_ids}
    pos0 = torch.as_tensor(tau0.pos[0], dtype=torch.float32)
    rot0 = torch.as_tensor(tau0.rotmat[0], dtype=torch.float32)
    return grasp_by_id, grasp_ids, tau0.se2, pos0, rot0


def _base_repair_cfg(runner: HgdpRunner, args) -> RepairConfig:
    weights = ProposalWeights(
        lambda_sdp=1.0, lambda_pos=0.3, lambda_btl=0.1, lambda_dev=0.3, lambda_cmp=0.05,
        lambda_ctl=0.02, t_s=0.5, t_p=0.5, t_b=0.3,
    )
    return RepairConfig(
        weights=weights,
        n_ctrl=args.n_ctrl,
        degree=3,
        resample_kwargs=dict(NOMINAL_RESAMPLE_BASE),
        mu_rg=1.0,
        mu_sw=1.0,
        t_h=0.5,
        tau_joint=runner.tau_joint,
        family_joints=runner.family_joints,
    )


def _select_feasible_ids(trs_by_id: dict, n: int, seed: int) -> list[str]:
    pool = ids_for_split(trs_by_id, want_feasible=True)
    rng = random.Random(seed)
    rng.shuffle(pool)
    if len(pool) < n:
        raise SystemExit(f"only {len(pool)} feasible tasks available, need {n}")
    return pool[:n]


def _rss_mb() -> float:
    import psutil
    return psutil.Process().memory_info().rss / 1e6


def _controls_path(out_dir: Path, task_id: str) -> Path:
    safe = task_id.replace("/", "_")
    return out_dir / "controls" / f"{safe}.json"


def _save_controls(path: Path, controls: list[np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"controls": [c.tolist() for c in controls]}), encoding="utf-8")


def _load_controls(path: Path) -> list[np.ndarray]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [np.asarray(c, dtype=np.float64) for c in data["controls"]]


def _task_result_path(out_dir: Path, task_id: str) -> Path:
    safe = task_id.replace("/", "_")
    return out_dir / "tasks" / f"{safe}.json"


def _run_worker(args) -> None:
    runner = _load_hgdp_runner(args)
    base_cfg = _base_repair_cfg(runner, args)
    task_ids = json.loads(args._worker_task_ids)
    out_dir = Path(args.out_dir)
    settings = default_settings()
    done: list[dict] = []
    out_path = Path(args._worker_out_file)

    def flush():
        out_path.write_text(json.dumps(done), encoding="utf-8")

    for i, tid in enumerate(task_ids):
        task_path = _task_result_path(out_dir, tid)
        if task_path.is_file() and not args.rebuild_controls:
            row = json.loads(task_path.read_text(encoding="utf-8"))
            done.append(row)
            flush()
            print(
                f"[run_discretization_v2:worker] task {i+1}/{len(task_ids)} {tid} "
                f"(cached) rss={_rss_mb():.0f}MB",
                flush=True,
            )
            continue

        t_task0 = time.perf_counter()
        grasp_by_id, grasp_ids, initial_se2, pos0, rot0 = _task_loader(runner, tid)
        seed = args.seed + args._worker_seed_offset + i
        ctrl_path = _controls_path(out_dir, tid)
        if ctrl_path.is_file() and not args.rebuild_controls:
            controls = _load_controls(ctrl_path)
        else:
            controls = collect_sensitivity_controls(
                initial_se2,
                n_ctrl=base_cfg.n_ctrl,
                degree=base_cfg.degree,
                n_random=args.n_random,
                random_perturb_std=args.random_perturb_std,
                seed=seed,
            )
            _save_controls(ctrl_path, controls)

        setting_rows: list[dict] = []
        for si, setting in enumerate(settings):
            outcomes = evaluate_controls_at_setting(
                runner.robot, runner.obj_cmodel, grasp_by_id, grasp_ids,
                pos0, rot0, controls, setting, base_cfg,
            )
            setting_rows.append({
                "setting_id": setting.setting_id,
                "alpha": setting.alpha,
                "tau_joint_deg": setting.tau_joint_deg,
                "proposals": [asdict(o) for o in outcomes],
            })
            if (si + 1) % 5 == 0:
                print(
                    f"[run_discretization_v2:worker] {tid} setting {si+1}/{len(settings)}",
                    flush=True,
                )

        row = {
            "task_id": tid,
            "n_controls": len(controls),
            "settings": setting_rows,
            "elapsed_sec": time.perf_counter() - t_task0,
        }
        task_path.parent.mkdir(parents=True, exist_ok=True)
        task_path.write_text(json.dumps(row), encoding="utf-8")
        done.append(row)
        flush()
        rss_mb = _rss_mb()
        print(
            f"[run_discretization_v2:worker] task {i+1}/{len(task_ids)} {tid} "
            f"({row['elapsed_sec']:.1f}s, {len(controls)} curves, {len(settings)} cells) "
            f"rss={rss_mb:.0f}MB",
            flush=True,
        )
        if rss_mb > args.max_rss_mb:
            print(
                f"[run_discretization_v2:worker] RSS {rss_mb:.0f}MB > --max_rss_mb "
                f"{args.max_rss_mb:.0f}MB; stopping early after {i+1}/{len(task_ids)} tasks.",
                flush=True,
            )
            break


def _spawn_worker_batches(args, task_ids: list[str], out_dir: Path) -> list[dict]:
    results_by_tid: dict[str, dict] = {}
    # Prefer already-written per-task files (resume).
    for tid in task_ids:
        path = _task_result_path(out_dir, tid)
        if path.is_file():
            results_by_tid[tid] = json.loads(path.read_text(encoding="utf-8"))

    remaining = [tid for tid in task_ids if tid not in results_by_tid]
    batch_num = 0
    seed_offset = len(results_by_tid)
    while remaining:
        batch = remaining[: args.tasks_per_worker]
        batch_num += 1
        out_file = out_dir / f"_batch{batch_num}.json"
        print(
            f"[run_discretization_v2] spawning worker batch {batch_num}: "
            f"{len(batch)} tasks {batch}",
            flush=True,
        )
        cmd = [
            sys.executable, "-m", "experiment.pipelines.cli.run_discretization_v2",
            "--base_config", args.base_config,
            "--cache", args.cache,
            "--out_dir", str(out_dir),
            "--seed", str(args.seed),
            "--n_tasks", str(args.n_tasks),
            "--n_random", str(args.n_random),
            "--n_ctrl", str(args.n_ctrl),
            "--random_perturb_std", str(args.random_perturb_std),
            "--tasks_per_worker", str(args.tasks_per_worker),
            "--max_rss_mb", str(args.max_rss_mb),
            "--_worker_task_ids", json.dumps(batch),
            "--_worker_out_file", str(out_file),
            "--_worker_seed_offset", str(seed_offset),
        ]
        if args.rebuild_controls:
            cmd.append("--rebuild_controls")
        result = subprocess.run(cmd)
        if result.returncode != 0:
            raise SystemExit(
                f"[run_discretization_v2] worker batch {batch_num} exited with code {result.returncode}"
            )
        # Reload from per-task files (durable).
        for tid in batch:
            path = _task_result_path(out_dir, tid)
            if path.is_file():
                results_by_tid[tid] = json.loads(path.read_text(encoding="utf-8"))
        n_done_this_batch = sum(1 for tid in batch if tid in results_by_tid)
        seed_offset += n_done_this_batch
        remaining = [tid for tid in task_ids if tid not in results_by_tid]
        if n_done_this_batch == 0:
            raise SystemExit(
                f"[run_discretization_v2] worker batch {batch_num} produced no task files"
            )
    return [results_by_tid[tid] for tid in task_ids]


def _aggregate(task_rows: list[dict]) -> dict:
    settings = default_settings()
    by_setting: dict[str, list[dict]] = {s.setting_id: [] for s in settings}
    for row in task_rows:
        for srow in row["settings"]:
            by_setting[srow["setting_id"]].append({
                "task_id": row["task_id"],
                "proposals": srow["proposals"],
            })
    setting_summaries = [
        summarize_setting(setting, by_setting[setting.setting_id])
        for setting in settings
    ]
    heatmap = build_heatmap_matrices(setting_summaries)
    return {
        "pool_mode": "tau0_only" if all(r["n_controls"] == 1 for r in task_rows) else "mixed",
        "split": "feasible",
        "nominal_resample_base": NOMINAL_RESAMPLE_BASE,
        "nominal_tau_joint": NOMINAL_TAU_JOINT,
        "nominal_tau_joint_deg": float(np.degrees(NOMINAL_TAU_JOINT)),
        "n_tasks": len(task_rows),
        "n_proposals_per_task_mean": float(np.mean([r["n_controls"] for r in task_rows])),
        "n_grid_cells": len(settings),
        "settings": setting_summaries,
        "heatmap": heatmap,
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="HG-DP discretization sensitivity (5x5 grid)")
    p.add_argument("--base_config", required=True)
    p.add_argument("--cache", default=_DEFAULT_CACHE)
    p.add_argument("--out_dir", default="experiment/results/paper/discretization_v2_grid30")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_tasks", type=int, default=30, help="Number of feasible tasks")
    p.add_argument("--n_random", type=int, default=0, help="Extra random curves (paper uses 0)")
    p.add_argument("--n_ctrl", type=int, default=8)
    p.add_argument("--random_perturb_std", type=float, default=0.02)
    p.add_argument("--tasks_per_worker", type=int, default=1)
    p.add_argument("--max_rss_mb", type=float, default=8000.0)
    p.add_argument("--rebuild_controls", action="store_true")
    p.add_argument("--_worker_task_ids", default=None)
    p.add_argument("--_worker_out_file", default=None)
    p.add_argument("--_worker_seed_offset", type=int, default=0)
    return p


def main() -> None:
    args = _build_parser().parse_args()
    if args._worker_task_ids:
        _run_worker(args)
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Select task IDs without loading WRS (cache meta only).
    blob = load_any_cache(Path(args.cache).expanduser().resolve())
    trs_by_id = {str(t.get("trajectory_id", "")): t for t in (blob.get("trajectories") or [])}
    task_ids = _select_feasible_ids(trs_by_id, args.n_tasks, args.seed)
    (out_dir / "task_ids.json").write_text(json.dumps(task_ids, indent=2), encoding="utf-8")
    print(
        f"[run_discretization_v2] {len(task_ids)} feasible tasks, "
        f"{len(default_settings())} grid cells "
        f"(~{len(task_ids) * len(default_settings())} HG-DP calls)",
        flush=True,
    )

    t0 = time.perf_counter()
    task_rows = _spawn_worker_batches(args, task_ids, out_dir)
    if len(task_rows) < len(task_ids):
        raise SystemExit(
            f"[run_discretization_v2] incomplete: {len(task_rows)}/{len(task_ids)} tasks"
        )
    agg = _aggregate(task_rows)
    agg["task_ids"] = task_ids
    agg["cache"] = args.cache
    agg["elapsed_sec"] = time.perf_counter() - t0
    summary_out = out_dir / "discretization_v2_summary.json"
    summary_out.write_text(json.dumps(agg, indent=2), encoding="utf-8")
    tex_out = out_dir / "discretization_sensitivity.tex"
    write_discretization_tex(agg, tex_out)
    print(f"[run_discretization_v2] done in {agg['elapsed_sec']:.1f}s -> {summary_out}", flush=True)


if __name__ == "__main__":
    main()
