"""Recompute prior-v7 ComponentScales / FixedScales on frozen IC calibration IDs.

Writes ``calibration.json`` + a scales-only ``knee.json`` under ``--bo_dir``
for ``run_ic_compact`` to consume. Does NOT run weight search.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from experiment.lib.core.config import load_experiment_config
from experiment.pipelines.cli import run_bo_v2 as bo_v2_cli
from experiment.pipelines.experiments.bo_common import BORunner
from experiment.pipelines.experiments.repair_common import trajectory_row_to_trajectory
from experiment.protocol_v2.bo_ic import CASE_IC, IC_FIXED_RUNTIME
from experiment.protocol_v2.bo_v2 import compute_bo_fixed_scales, weights_for_scale_reference
from experiment.protocol_v2.prior_v7_protocol import PriorV7Manifest
from experiment.protocol_v2.repair_v2 import (
    PROTOCOL_VERSION,
    RepairConfig,
    compute_calibration_scales,
    precompute_task_context,
)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base_config", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--bo_dir", required=True)
    p.add_argument("--device", default=None)
    p.add_argument("--max_tasks", type=int, default=None)
    return p


def main() -> None:
    args = _build_parser().parse_args()
    manifest = PriorV7Manifest.load(Path(args.manifest))
    cfg = load_experiment_config(str(Path(args.base_config).resolve()))
    if args.device:
        cfg.device = args.device
    runner = BORunner(
        cfg, manifest.cache_path,
        family_aware_checkpoint=manifest.family_aware_checkpoint,
    )
    h_e, t_e = bo_v2_cli._load_calibration(
        manifest.family_aware_checkpoint, runner.fa_rt.device, fa_rt=runner.fa_rt,
    )
    base_cfg = RepairConfig(
        weights=weights_for_scale_reference(CASE_IC),
        S=10, K=5, opt_steps=5, lr=float(IC_FIXED_RUNTIME["lr"]), noise_std=0.02,
        n_ctrl=8, degree=3,
        mu_rg=manifest.mu_rg, mu_sw=manifest.mu_sw, t_h=manifest.t_h,
        lambda_rg=manifest.lambda_rg, lambda_sw=manifest.lambda_sw,
        tau_joint=runner.tau_joint, family_joints=runner.family_joints,
        b_pre=0.05, optimizer="langevin",
    )
    tids = list(manifest.ic_calibration_task_ids)
    if args.max_tasks is not None:
        tids = tids[: int(args.max_tasks)]

    contexts = []
    live_flags = []
    for tid in tids:
        tr = runner.trs_by_id[tid]
        tau0 = trajectory_row_to_trajectory(tr)
        grasp_ids = sorted(int(k) for k in tr["grasps"].keys())
        grasp_by_id = {gid: runner.grasp_collect._grasp_list[gid] for gid in grasp_ids}
        pos0 = torch.as_tensor(tau0.pos[0], dtype=torch.float32)
        rot0 = torch.as_tensor(tau0.rotmat[0], dtype=torch.float32)
        ctx = precompute_task_context(
            runner.robot, runner.obj_cmodel, grasp_by_id, grasp_ids, tau0.se2, pos0, rot0,
            runner.fa_rt, runner.gf_cpu, h_e, t_e, base_cfg, task_id=tid,
        )
        contexts.append(ctx)
        live_flags.append(bool(ctx.initial_result.hard_pass))
        print(
            f"[prior_v7_scales] {len(contexts)}/{len(tids)} {tid} "
            f"hard_pass={live_flags[-1]}",
            flush=True,
        )

    weights_ref = weights_for_scale_reference(CASE_IC)
    scales = compute_calibration_scales(contexts, weights_ref, base_cfg)
    bo_scales = compute_bo_fixed_scales(contexts, base_cfg, component_scales=scales)

    bo_dir = Path(args.bo_dir)
    bo_dir.mkdir(parents=True, exist_ok=True)
    cal = {
        "protocol_version": PROTOCOL_VERSION,
        "case": CASE_IC,
        "n_cal": len(tids),
        "seed": manifest.seed,
        "require_live_hard_fail": False,  # IDs frozen in prior-v7 manifest
        "task_ids": tids,
        "initial_hard_pass": live_flags,
        "scales": asdict(scales),
        "bo_scales": asdict(bo_scales),
        "prior_v7": True,
        "lambda_rg": manifest.lambda_rg,
        "lambda_sw": manifest.lambda_sw,
    }
    (bo_dir / "calibration.json").write_text(json.dumps(cal, indent=2) + "\n")

    # Minimal knee.json so run_ic_compact._load_scales works before IC's own Pareto.
    knee = {
        "protocol_version": PROTOCOL_VERSION,
        "case": CASE_IC,
        "bo_stage": "scales_only",
        "best_value": None,
        "best_params": None,
        "component_scales": asdict(scales),
        "bo_scales": asdict(bo_scales),
        "selection_scales": {
            "j_scale": float(bo_scales.j_scale),
            "dev_scale": float(bo_scales.dev_scale),
            "cmp_scale": 1.0,
            "worst_q": 5.0,
        },
        "calibration_task_ids": tids,
        "prior_v7": True,
        "note": "scales recomputed under j_shgdp_prior_v7; weights come from ic_compact",
    }
    (bo_dir / "knee.json").write_text(json.dumps(knee, indent=2) + "\n")
    print(json.dumps({"bo_dir": str(bo_dir), "scales": asdict(scales)}, indent=2))


if __name__ == "__main__":
    main()
