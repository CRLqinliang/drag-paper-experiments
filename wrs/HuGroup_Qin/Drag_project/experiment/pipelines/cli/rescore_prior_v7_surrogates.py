"""Rescore a frozen prior-v7 pool with the prior-weighted SoftDP only.

The candidate trajectories are regenerated from the frozen manifest. Existing
HG-DP fields are preserved, so correcting a surrogate implementation does not
repeat live IK/collision/continuation checks or change the common pool.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from experiment.pipelines.cli.run_prior_v7_common_pool import (
    _cfg_from_manifest,
    _load_calibration,
    _task_loader,
)
from experiment.protocol_v2.ebm_bridge import make_local_cost_fn
from experiment.protocol_v2.exp1_v2 import frozen_scale_from_raw
from experiment.protocol_v2.mode_index import ModeIndex, action_matrix
from experiment.protocol_v2.prior_v7_pool import generate_dual_scale_random_candidates
from experiment.protocol_v2.prior_v7_protocol import PriorV7Manifest
from experiment.protocol_v2.proposal import compute_j_pr


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Rescore frozen prior-v7 surrogates")
    p.add_argument("--base_config", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--pools", default=None)
    p.add_argument("--device", default=None)
    return p


def _score_task(
    runner,
    manifest: PriorV7Manifest,
    weights,
    cfg,
    task_id: str,
    seed: int,
    h_e: float,
    t_e: float,
    grasp_only_rt,
    grasp_only_h_e: float,
    grasp_only_t_e: float,
) -> tuple[list[dict[str, float]], list[dict]]:
    grasp_by_id, grasp_ids, initial_se2, pos0, rot0 = _task_loader(runner, task_id)
    del grasp_by_id  # Surrogate-only rescore never performs hard verification.
    mode_index = ModeIndex(num_grasps=len(grasp_ids), num_families=8)
    action_mat = action_matrix(mode_index, cfg.mu_rg, cfg.mu_sw, dtype=torch.float64)
    local_cost_fn = make_local_cost_fn(
        runner.fa_rt, runner.gf_cpu, grasp_ids, pos0, rot0, h_e, t_e,
    )
    grasp_only_cost_fn = make_local_cost_fn(
        grasp_only_rt, runner.gf_cpu, grasp_ids, pos0, rot0,
        grasp_only_h_e, grasp_only_t_e,
    )
    se2s, s_values, deltas, ctrl0, meta = generate_dual_scale_random_candidates(
        initial_se2,
        cfg,
        perturb_scales=manifest.perturb_scales,
        n_random_per_scale=manifest.n_random_per_scale,
        seed=seed,
    )

    rows: list[dict[str, float]] = []
    for se2, s_vals, delta in zip(se2s, s_values, deltas):
        p_bar = torch.as_tensor(se2, dtype=torch.float64)
        _, terms = compute_j_pr(
            p_bar, s_vals, local_cost_fn, action_mat, ctrl0, delta, weights,
            mode_index=mode_index,
            lambda_rg=cfg.lambda_rg,
            lambda_sw=cfg.lambda_sw,
        )
        _, grasp_only_terms = compute_j_pr(
            p_bar, s_vals, grasp_only_cost_fn, action_mat, ctrl0, delta, weights,
            mode_index=mode_index,
            lambda_rg=cfg.lambda_rg,
            lambda_sw=cfg.lambda_sw,
        )
        rows.append({
            "j_pos": float(terms.j_pos),
            "j_esdp": float(terms.j_sdp),
            "j_esdp_grasp_only": float(grasp_only_terms.j_sdp),
        })
    return rows, meta


def _same_candidate_meta(old: list[dict], new: list[dict]) -> bool:
    if len(old) != len(new):
        return False
    keys = ("source", "perturb_std", "scale_idx")
    return all(all(a.get(k) == b.get(k) for k in keys) for a, b in zip(old, new))


def main() -> None:
    args = _parser().parse_args()
    manifest_path = Path(args.manifest)
    manifest = PriorV7Manifest.load(manifest_path)
    pools_path = Path(args.pools or (manifest_path.parent / "common_pool" / "test_pools.json"))

    from experiment.lib.core.config import load_experiment_config
    from experiment.lib.models.family_aware_adapter import FamilyAwareRuntime
    from experiment.pipelines.experiments.bo_common import BORunner

    exp_cfg = load_experiment_config(str(Path(args.base_config).expanduser().resolve()))
    if args.device is not None:
        exp_cfg.device = args.device
    runner = BORunner(
        exp_cfg, manifest.cache_path,
        family_aware_checkpoint=manifest.family_aware_checkpoint,
    )
    h_e, t_e = _load_calibration(manifest.family_aware_checkpoint, runner.fa_rt.device)
    grasp_only_rt = FamilyAwareRuntime.from_checkpoint(
        manifest.grasp_only_checkpoint, device=runner.fa_rt.device,
    )
    grasp_only_h_e, grasp_only_t_e = _load_calibration(
        manifest.grasp_only_checkpoint, runner.fa_rt.device,
    )
    weights, cfg = _cfg_from_manifest(manifest, runner)

    calibration_rows: list[dict[str, float]] = []
    for index, task_id in enumerate(manifest.scale_calibration_task_ids):
        rows, _ = _score_task(
            runner, manifest, weights, cfg, task_id, manifest.seed + index,
            h_e, t_e, grasp_only_rt, grasp_only_h_e, grasp_only_t_e,
        )
        calibration_rows.extend(rows)
        print(f"[prior_v7_rescore:calibration] {index + 1}/{len(manifest.scale_calibration_task_ids)} {task_id}", flush=True)

    frozen = frozen_scale_from_raw(
        [r["j_pos"] for r in calibration_rows],
        [r["j_esdp"] for r in calibration_rows],
        [0.0 for _ in calibration_rows],
        [0.0 for _ in calibration_rows],
    )
    frozen_path = pools_path.parent / "frozen_scale.json"
    old_frozen_path = pools_path.parent / "frozen_scale.pre_prior_softdp.json"
    if frozen_path.exists() and not old_frozen_path.exists():
        shutil.copy2(frozen_path, old_frozen_path)
    frozen_path.write_text(json.dumps(dataclasses.asdict(frozen), indent=2) + "\n")

    pools = json.loads(pools_path.read_text())
    pools_by_task = {str(task["task_id"]): task for task in pools}
    expected = set(manifest.test_task_ids)
    if set(pools_by_task) != expected:
        raise RuntimeError("test pool task IDs do not match the frozen manifest")

    for index, task_id in enumerate(manifest.test_task_ids):
        task = pools_by_task[task_id]
        rows, meta = _score_task(
            runner, manifest, weights, cfg, task_id, manifest.seed + index,
            h_e, t_e, grasp_only_rt, grasp_only_h_e, grasp_only_t_e,
        )
        entries = task.get("pool") or []
        if len(entries) != len(rows):
            raise RuntimeError(
                f"{task_id}: regenerated {len(rows)} candidates, frozen pool has {len(entries)}"
            )
        if not _same_candidate_meta(task.get("candidate_meta") or [], meta):
            raise RuntimeError(f"{task_id}: regenerated candidate metadata mismatch")

        for entry, row in zip(entries, rows):
            scores = entry["scores"]
            z_pos = frozen.z("j_pos", row["j_pos"])
            z_esdp = frozen.z("j_sdp", row["j_esdp"])
            combo = float(z_pos + z_esdp)
            scores.update({
                "j_pos": row["j_pos"],
                "j_esdp": row["j_esdp"],
                "j_esdp_grasp_only": row["j_esdp_grasp_only"],
                "j_esdp_plus_pos": combo,
                "ebm_only": row["j_pos"],
                "ebm_softdp": row["j_esdp"],
                "ebm_softdp_no_beta": row["j_esdp_grasp_only"],
                "sdp_plus_pose": combo,
            })
        print(f"[prior_v7_rescore:test] {index + 1}/{len(manifest.test_task_ids)} {task_id}", flush=True)

    backup_path = pools_path.with_name("test_pools.pre_prior_softdp.json")
    if not backup_path.exists():
        shutil.copy2(pools_path, backup_path)
    tmp_path = pools_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(pools, indent=2) + "\n")
    tmp_path.replace(pools_path)
    print(json.dumps({
        "pools": str(pools_path),
        "backup": str(backup_path),
        "frozen_scale": str(frozen_path),
        "n_calibration_scores": len(calibration_rows),
        "n_test_tasks": len(pools),
        "softdp": "prior-weighted",
    }, indent=2))


if __name__ == "__main__":
    main()
