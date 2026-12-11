"""Gamma=32 family-token ablation on the cached gap pool."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from new_experiment.common.config import load_config
from new_experiment.common.pool_utils import make_local_costs, make_repair_config
from new_experiment.common.resume import JsonlResume
from new_experiment.common.results_io import load_json, load_pool_tasks, write_json
from new_experiment.common.wrs_env import load_wrs_env, task_payload
from new_experiment.core.mode_index import ModeIndex
from new_experiment.core.softdp import local_cost_normalized, two_stage_softdp_fast
from new_experiment.experiments.e02_surrogate_gap_validation.cost_transform_ablation import (
    _sharp_gate,
)
from new_experiment.experiments.e02_surrogate_gap_validation.metrics import (
    auroc_ap,
    bootstrap_mean_ci,
    rank_corr,
)
from new_experiment.paths import NEW_EXPERIMENT_ROOT, ensure_pythonpath

ROOT = NEW_EXPERIMENT_ROOT / "experiments" / "e02_surrogate_gap_validation"
POOL = NEW_EXPERIMENT_ROOT / "datasets" / "cache" / "gap_validation_pool"
OUT = ROOT / "results_beta_ablation"
METHODS = ("family", "minus_beta")


def main() -> None:
    ensure_pythonpath()
    cfg = load_config(NEW_EXPERIMENT_ROOT / "configs" / "experiment_gap_validation.yaml")
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = load_pool_tasks(POOL)
    provenance = load_json(POOL / "pool_provenance.json")
    split = load_json(POOL / "split_manifest.json")
    test_ids = {item["task_id"] for item in split["test"]}
    family_rows = {
        row["candidate_id"]: row
        for row in load_json(ROOT / "results_cost_transform" / "per_candidate.json")
    }
    run_hash = cfg.config_hash + "_beta_gamma32_v1"
    checkpoint = JsonlResume(
        OUT / "rows.jsonl",
        ("candidate_id",),
        config_hash=run_hash,
        resume=True,
        cohort_hash=provenance["pool_provenance_hash"],
    )
    env = load_wrs_env(cfg, need_grasp_only=True)
    if env.go_rt is None:
        raise RuntimeError("grasp-only EBM runtime is unavailable")
    rcfg = make_repair_config(cfg)

    for task_index, task in enumerate(tasks):
        task_id = task["task_id"]
        _, grasp_ids, _, pos0, rot0 = task_payload(env, task_id)
        mode_index = ModeIndex(len(grasp_ids), 8)
        _, grasp_only_cost = make_local_costs(env, grasp_ids, pos0, rot0, cfg)
        if grasp_only_cost is None:
            raise RuntimeError("grasp-only local cost is unavailable")
        for candidate in task["candidates"]:
            candidate_id = candidate["candidate_id"]
            if checkpoint.has(candidate_id):
                continue
            se2 = torch.as_tensor(candidate["se2"], dtype=torch.float64)
            c = _sharp_gate(grasp_only_cost(se2), 32.0)
            score, _ = two_stage_softdp_fast(
                local_cost_normalized(c, c.shape[0]),
                mode_index,
                rcfg.lambda_rg,
                rcfg.lambda_sw,
                1.0,
            )
            checkpoint.commit({
                "task_id": task_id,
                "candidate_id": candidate_id,
                "split": "test" if task_id in test_ids else "calibration",
                "hard_pass": bool(candidate["hard_pass"]),
                "c_star": float(candidate["c_star"]),
                "j_shgdp": float(candidate["j_shgdp"]),
                "family": float(family_rows[candidate_id]["gate_a32__j_esdp"]),
                "minus_beta": float(score),
                "config_hash": run_hash,
                "cohort_hash": provenance["pool_provenance_hash"],
            })
        print(f"[beta-ablation] task {task_index + 1}/{len(tasks)} rows={len(checkpoint.rows)}", flush=True)

    test_rows = [row for row in checkpoint.rows if row["split"] == "test"]
    per_task = []
    for task_id in sorted(test_ids):
        rows = [row for row in test_rows if row["task_id"] == task_id]
        hard_pass = np.array([row["hard_pass"] for row in rows], dtype=bool)
        c_star = np.array([row["c_star"] for row in rows], dtype=np.float64)
        target = np.array([row["j_shgdp"] for row in rows], dtype=np.float64)
        rank_mask = hard_pass & (c_star > 0.0) & np.isfinite(target)
        entry = {"task_id": task_id, "methods": {}}
        for method in METHODS:
            score = np.array([row[method] for row in rows], dtype=np.float64)
            rho, kappa = rank_corr(score[rank_mask], target[rank_mask])
            auroc, ap = auroc_ap(score, hard_pass.astype(np.float64))
            entry["methods"][method] = {
                "rho": rho,
                "kappa": kappa,
                "auroc": auroc,
                "ap": ap,
            }
        per_task.append(entry)

    macro = {}
    for method in METHODS:
        macro[method] = {
            metric: bootstrap_mean_ci([
                task["methods"][method][metric]
                for task in per_task
                if math.isfinite(task["methods"][method][metric])
            ])
            for metric in ("rho", "kappa", "auroc", "ap")
        }
    paired_rho = [
        task["methods"]["family"]["rho"] - task["methods"]["minus_beta"]["rho"]
        for task in per_task
        if math.isfinite(task["methods"]["family"]["rho"])
        and math.isfinite(task["methods"]["minus_beta"]["rho"])
    ]
    summary = {
        "gamma_e": 32,
        "n_test_candidates": len(test_rows),
        "macro": macro,
        "family_minus_beta_rho": bootstrap_mean_ci(paired_rho),
        "per_task": per_task,
    }
    write_json(OUT / "summary.json", summary)
    print(summary["macro"], flush=True)
    print("family-minus-beta rho", summary["family_minus_beta_rho"], flush=True)


if __name__ == "__main__":
    main()
