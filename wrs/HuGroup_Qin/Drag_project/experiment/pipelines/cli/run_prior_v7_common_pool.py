"""Build the BO-free prior-v7 common pool (Exp1 + Exp2 shared).

Usage:
  PYTHONPATH=. python -m experiment.pipelines.cli.run_prior_v7_common_pool \\
      --base_config experiment/pipelines/pipeline_configs/core_exp.example.json \\
      --manifest experiment/results/paper/prior_v7/manifest.json \\
      --role test
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

from experiment.protocol_v2.exp1_v2 import FrozenScale, frozen_scale_from_raw
from experiment.protocol_v2.prior_v7_pool import build_prior_v7_pool_for_task, pool_entry_to_dict
from experiment.protocol_v2.prior_v7_protocol import PriorV7Manifest
from experiment.protocol_v2.proposal import ProposalWeights
from experiment.protocol_v2.repair_v2 import RepairConfig


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="prior-v7 BO-free common pool")
    p.add_argument("--base_config", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--role", choices=("calibration", "test", "pilot", "all"), default="all")
    p.add_argument("--out_dir", default=None, help="defaults to <manifest.parent>/common_pool")
    p.add_argument("--device", default=None)
    p.add_argument("--tasks_per_worker", type=int, default=2)
    p.add_argument("--max_rss_mb", type=float, default=14000.0)
    p.add_argument("--max_tasks", type=int, default=None, help="optional cap for smoke")
    p.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--_worker_task_ids", default=None, help=argparse.SUPPRESS)
    p.add_argument("--_worker_out_file", default=None, help=argparse.SUPPRESS)
    p.add_argument("--_worker_role", default=None, help=argparse.SUPPRESS)
    p.add_argument("--_worker_frozen_scale", default=None, help=argparse.SUPPRESS)
    p.add_argument("--_worker_seed_offset", type=int, default=0, help=argparse.SUPPRESS)
    return p


def _load_manifest(path: str) -> PriorV7Manifest:
    return PriorV7Manifest.load(Path(path))


def _load_calibration(checkpoint_path: str, device: torch.device) -> tuple[float, float]:
    from family_aware_ebm.utils.checkpoint import get_calibration, load_checkpoint
    ckpt = load_checkpoint(checkpoint_path, device)
    cal = get_calibration(ckpt, required=True)
    return float(cal["h_e"]), float(cal["t_e"])


def _task_loader(runner, tid: str):
    from experiment.pipelines.experiments.repair_common import trajectory_row_to_trajectory
    tr = runner.trs_by_id[tid]
    tau0 = trajectory_row_to_trajectory(tr)
    grasp_ids = sorted(int(k) for k in tr["grasps"].keys())
    grasp_by_id = {gid: runner.grasp_collect._grasp_list[gid] for gid in grasp_ids}
    pos0 = torch.as_tensor(tau0.pos[0], dtype=torch.float32)
    rot0 = torch.as_tensor(tau0.rotmat[0], dtype=torch.float32)
    return grasp_by_id, grasp_ids, tau0.se2, pos0, rot0


def _cfg_from_manifest(manifest: PriorV7Manifest, runner) -> tuple[ProposalWeights, RepairConfig]:
    weights = ProposalWeights(
        lambda_sdp=1.0, lambda_pos=1.0, lambda_btl=0.0, lambda_dev=0.0, lambda_cmp=0.0,
        lambda_ctl=0.0, t_s=manifest.t_s, t_p=manifest.t_p, t_b=0.3,
    )
    cfg = RepairConfig(
        weights=weights, S=8, K=3, opt_steps=1,
        lr=0.02, noise_std=0.02, n_ctrl=8, degree=3,
        mu_rg=manifest.mu_rg, mu_sw=manifest.mu_sw, t_h=manifest.t_h,
        lambda_rg=manifest.lambda_rg, lambda_sw=manifest.lambda_sw,
        tau_joint=runner.tau_joint, family_joints=runner.family_joints,
        b_pre=0.05, optimizer="langevin",
    )
    return weights, cfg


def _rss_mb() -> float:
    try:
        import psutil
        return psutil.Process().memory_info().rss / 1e6
    except Exception:
        return float("nan")


def _run_worker(args) -> None:
    from experiment.lib.core.config import load_experiment_config
    from experiment.lib.models.family_aware_adapter import FamilyAwareRuntime
    from experiment.pipelines.experiments.bo_common import BORunner

    manifest = _load_manifest(args.manifest)
    cfg = load_experiment_config(str(Path(args.base_config).expanduser().resolve()))
    if args.device is not None:
        cfg.device = args.device
    runner = BORunner(cfg, manifest.cache_path, family_aware_checkpoint=manifest.family_aware_checkpoint)
    h_e, t_e = _load_calibration(manifest.family_aware_checkpoint, runner.fa_rt.device)

    go_rt = None
    go_h_e = go_t_e = None
    go_path = Path(manifest.grasp_only_checkpoint)
    if go_path.is_file():
        go_rt = FamilyAwareRuntime.from_checkpoint(str(go_path), device=runner.fa_rt.device)
        go_h_e, go_t_e = _load_calibration(str(go_path), runner.fa_rt.device)

    weights, base_cfg = _cfg_from_manifest(manifest, runner)
    task_ids = json.loads(args._worker_task_ids)
    out_path = Path(args._worker_out_file)
    frozen = FrozenScale(**json.loads(args._worker_frozen_scale)) if args._worker_frozen_scale else None
    done: list[dict] = []

    for i, tid in enumerate(task_ids):
        grasp_by_id, grasp_ids, initial_se2, pos0, rot0 = _task_loader(runner, tid)
        seed = manifest.seed + int(args._worker_seed_offset) + i
        t0 = time.perf_counter()
        if args._worker_role == "calibration":
            # Calibration only needs raw surrogate scores for frozen z-scale.
            result = build_prior_v7_pool_for_task(
                tid, runner.robot, runner.obj_cmodel, grasp_by_id, grasp_ids,
                initial_se2, pos0, rot0, runner.fa_rt, runner.gf_cpu, h_e, t_e,
                weights, base_cfg,
                perturb_scales=manifest.perturb_scales,
                n_random_per_scale=manifest.n_random_per_scale,
                seed=seed, frozen_scale=None,
                grasp_only_rt=go_rt, grasp_only_h_e=go_h_e, grasp_only_t_e=go_t_e,
            )
            done.append({
                "task_id": tid,
                "j_pos": [e.scores["j_pos"] for e in result.pool],
                "j_sdp": [e.scores["j_esdp"] for e in result.pool],
                "j_btl": [0.0 for _ in result.pool],
                "j_bal": [0.0 for _ in result.pool],
            })
        else:
            result = build_prior_v7_pool_for_task(
                tid, runner.robot, runner.obj_cmodel, grasp_by_id, grasp_ids,
                initial_se2, pos0, rot0, runner.fa_rt, runner.gf_cpu, h_e, t_e,
                weights, base_cfg,
                perturb_scales=manifest.perturb_scales,
                n_random_per_scale=manifest.n_random_per_scale,
                seed=seed, frozen_scale=frozen,
                grasp_only_rt=go_rt, grasp_only_h_e=go_h_e, grasp_only_t_e=go_t_e,
            )
            done.append({
                "task_id": result.task_id,
                "initial_hard_pass": result.initial_hard_pass,
                "candidate_meta": result.candidate_meta,
                "pool": [pool_entry_to_dict(e) for e in result.pool],
            })
        out_path.write_text(json.dumps(done))
        print(
            f"[prior_v7_pool:{args._worker_role}] {i+1}/{len(task_ids)} {tid} "
            f"{time.perf_counter()-t0:.1f}s rss={_rss_mb():.0f}MB",
            flush=True,
        )
        if _rss_mb() > float(args.max_rss_mb):
            print("[prior_v7_pool] RSS circuit breaker; stopping worker early", flush=True)
            break


def _spawn(args, role: str, task_ids: list[str], frozen: FrozenScale | None, out_dir: Path) -> list[dict]:
    results_by_tid: dict[str, dict] = {}
    remaining = list(task_ids)
    batch_num = 0
    seed_offset = 0
    while remaining:
        batch = remaining[: args.tasks_per_worker]
        batch_num += 1
        out_file = out_dir / f"_{role}_batch{batch_num}.json"
        # Resume: skip already-complete batches.
        if out_file.exists():
            try:
                prev = json.loads(out_file.read_text())
                if len(prev) == len(batch) and all(r.get("task_id") in batch for r in prev):
                    for r in prev:
                        results_by_tid[r["task_id"]] = r
                    seed_offset += len(prev)
                    remaining = remaining[len(prev):]
                    print(f"[prior_v7_pool] resume skip {role} batch {batch_num}", flush=True)
                    continue
            except Exception:
                pass
        cmd = [
            sys.executable, "-m", "experiment.pipelines.cli.run_prior_v7_common_pool",
            "--base_config", args.base_config, "--manifest", args.manifest,
            "--role", role, "--out_dir", str(out_dir),
            "--tasks_per_worker", str(args.tasks_per_worker),
            "--max_rss_mb", str(args.max_rss_mb),
            "--_worker", "--_worker_role", role,
            "--_worker_task_ids", json.dumps(batch),
            "--_worker_out_file", str(out_file),
            "--_worker_seed_offset", str(seed_offset),
        ]
        if args.device:
            cmd += ["--device", args.device]
        if frozen is not None:
            cmd += ["--_worker_frozen_scale", json.dumps(dataclasses.asdict(frozen))]
        print(f"[prior_v7_pool] spawn {role} batch {batch_num}: {batch}", flush=True)
        rc = subprocess.run(cmd).returncode
        if rc != 0:
            raise SystemExit(f"worker batch {batch_num} failed rc={rc}")
        batch_results = json.loads(out_file.read_text()) if out_file.exists() else []
        for r in batch_results:
            results_by_tid[r["task_id"]] = r
        n_done = len(batch_results)
        seed_offset += n_done
        remaining = remaining[n_done:]
    return [results_by_tid[tid] for tid in task_ids]


def main() -> None:
    args = _build_parser().parse_args()
    if args._worker:
        _run_worker(args)
        return

    manifest = _load_manifest(args.manifest)
    out_dir = Path(args.out_dir or (Path(args.manifest).parent / "common_pool"))
    out_dir.mkdir(parents=True, exist_ok=True)

    roles: list[tuple[str, list[str]]] = []
    if args.role in ("calibration", "all"):
        roles.append(("calibration", list(manifest.scale_calibration_task_ids)))
    if args.role in ("pilot", "all"):
        roles.append(("pilot", list(manifest.pilot_task_ids)))
    if args.role in ("test", "all"):
        roles.append(("test", list(manifest.test_task_ids)))

    if args.max_tasks is not None:
        roles = [(r, tids[: args.max_tasks]) for r, tids in roles]

    t0 = time.perf_counter()
    frozen = None
    for role, tids in roles:
        if not tids:
            continue
        if role == "calibration":
            calib = _spawn(args, "calibration", tids, None, out_dir)
            frozen = frozen_scale_from_raw(
                [v for r in calib for v in r["j_pos"]],
                [v for r in calib for v in r["j_sdp"]],
                [v for r in calib for v in r["j_btl"]],
                [v for r in calib for v in r["j_bal"]],
            )
            (out_dir / "frozen_scale.json").write_text(
                json.dumps(dataclasses.asdict(frozen), indent=2) + "\n",
            )
            print(f"[prior_v7_pool] frozen_scale={frozen}", flush=True)
            continue

        if frozen is None and (out_dir / "frozen_scale.json").exists():
            frozen = FrozenScale(**json.loads((out_dir / "frozen_scale.json").read_text()))
        results = _spawn(args, role, tids, frozen, out_dir)
        (out_dir / f"{role}_pools.json").write_text(json.dumps(results, indent=2) + "\n")
        n_hp = sum(1 for r in results for e in r["pool"] if e["hard_pass"])
        n_tot = sum(len(r["pool"]) for r in results)
        print(
            f"[prior_v7_pool] wrote {role}_pools.json "
            f"tasks={len(results)} pool={n_tot} hard_pass={n_hp}",
            flush=True,
        )

    summary = {
        "protocol_tag": manifest.protocol_tag,
        "protocol_version": manifest.protocol_version,
        "elapsed_sec": time.perf_counter() - t0,
        "perturb_scales": manifest.perturb_scales,
        "n_random_per_scale": manifest.n_random_per_scale,
        "frozen_scale": dataclasses.asdict(frozen) if frozen is not None else None,
        "roles": {r: tids for r, tids in roles},
    }
    (out_dir / "common_pool_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[prior_v7_pool] done in {summary['elapsed_sec']:.1f}s -> {out_dir}")


if __name__ == "__main__":
    main()
