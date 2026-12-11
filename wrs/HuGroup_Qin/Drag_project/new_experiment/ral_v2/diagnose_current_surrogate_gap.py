"""Current RAL-v2 decomposition of pointwise-node and drag-edge surrogate gaps."""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from scipy.stats import kendalltau
from sklearn.metrics import roc_auc_score

from new_experiment.common.config import load_config
from new_experiment.common.pool_utils import make_repair_config
from new_experiment.common.results_io import write_json
from new_experiment.core.proposal import local_cost_normalized
from new_experiment.core.repair_v2 import verify_se2_with_inputs
from new_experiment.core.softdp import (
    two_stage_softdp_fast,
    two_stage_softdp_fast_hard_masked,
)
from new_experiment.ral_v2.diagnose_soft_cma_search import _env, _task_env
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT
from new_experiment.ral_v2.rescore_e02_without_beta import _pool_by_hash
from new_experiment.ral_v2.run_e02_surrogate import _ordered_task_ids
from new_experiment.ral_v2.refinement_run import _prepare_task


def _recover_candidates(object_id: str, task_id: str):
    root = RAL_V2_ROOT / object_id
    rows = [
        json.loads(line)
        for line in (root / "results/RAL_E02/e02_candidates.jsonl").read_text().splitlines()
        if line.strip()
    ]
    task_rows = sorted(
        [row for row in rows if row["endpoint_id"] == task_id],
        key=lambda row: int(row["candidate_i"]),
    )
    cfg = load_config(
        f"new_experiment/configs/experiment_ral_v2_{object_id}.yaml",
        data_mode="full",
    )
    meta = json.loads(
        (root / "results/RAL_E02/e02_run_meta.json").read_text()
    )
    cfg = replace(
        cfg, stretch_max=float(meta["candidate_protocol"]["stretch_max"])
    )
    cohorts = json.loads((root / "cohorts.json").read_text())
    task_order = _ordered_task_ids(
        cohorts, ("diagnostic_calibration", "diagnostic_test")
    )
    npz = dict(
        np.load(root / "straight_bank" / f"{task_id}.npz", allow_pickle=False)
    )
    amplitudes = np.unique([
        float(row["candidate_meta"]["amplitude"])
        for row in task_rows
        if "amplitude" in row["candidate_meta"]
    ])
    by_hash = _pool_by_hash(
        np.asarray(npz["se2"], dtype=np.float64),
        cfg,
        object_radius=float(cfg.object_radius),
        seed=int(cfg.seed) + 1000 * task_order.index(task_id),
        amplitudes=amplitudes,
        max_direction_trial=3000,
        need_hashes={row["candidate_hash"] for row in task_rows},
    )
    return task_rows, by_hash


def run_task(object_id: str, task_id: str) -> Path:
    base = _env(object_id)
    env = _task_env(base, object_id, task_id)
    prepared = _prepare_task(
        env, base["cfg"], "cma_j_esdp", env["se2_line"],
        base["s_max"], base["scales_sum"],
    )
    rcfg = prepared["rcfg"]
    mode_index = prepared["mode_index"]
    task_rows, by_hash = _recover_candidates(object_id, task_id)
    rows = []
    with torch.no_grad():
        for index, source in enumerate(task_rows):
            se2, _ = by_hash[source["candidate_hash"]]
            p = torch.as_tensor(se2, dtype=torch.float64)
            c, margin = prepared["cost_fn"].cost_and_margin(p)
            c_bar = local_cost_normalized(c, c.shape[0])
            with torch.enable_grad():
                hard, inputs = verify_se2_with_inputs(
                    env["robot"], env["obj_cmodel"], env["grasp_by_id"],
                    env["grasp_ids"], se2, env["pos0"], env["rot0"],
                    mode_index, rcfg,
                )
            valid = inputs.valid.to(dtype=torch.bool)
            drag = inputs.drag_valid.to(dtype=torch.bool)
            soft_valid = margin <= 0.0
            soft_modes = soft_valid.all(dim=0)
            node_modes = valid.all(dim=0)
            full_modes = node_modes & drag.all(dim=0)
            j_base, _ = two_stage_softdp_fast(
                c_bar, mode_index, rcfg.lambda_rg, rcfg.lambda_sw, 1.0,
            )
            j_node, _ = two_stage_softdp_fast_hard_masked(
                c_bar, mode_index, rcfg.lambda_rg, rcfg.lambda_sw, 1.0,
                valid=valid, drag_valid=torch.ones_like(drag),
                edge_fail_only=False,
            )
            j_full, _ = two_stage_softdp_fast_hard_masked(
                c_bar, mode_index, rcfg.lambda_rg, rcfg.lambda_sw, 1.0,
                valid=valid, drag_valid=drag, edge_fail_only=False,
            )
            rows.append({
                "candidate_i": int(source["candidate_i"]),
                "candidate_hash": source["candidate_hash"],
                "c_star": float(hard.c_star),
                "j_shgdp": float(hard.j_shgdp),
                "hard_pass": bool(hard.hard_pass),
                "soft_c0": bool(soft_modes.any()),
                "node_c0": bool(node_modes.any()),
                "full_c0": bool(full_modes.any()),
                "n_soft_modes": int(soft_modes.sum()),
                "n_node_modes": int(node_modes.sum()),
                "n_full_modes": int(full_modes.sum()),
                "local_tp": int((soft_valid & valid).sum()),
                "local_fp": int((soft_valid & ~valid).sum()),
                "local_fn": int((~soft_valid & valid).sum()),
                "local_tn": int((~soft_valid & ~valid).sum()),
                "j_esdp": float(j_base),
                "j_esdp_node": float(j_node),
                "j_esdp_full": float(j_full),
                "c0_parity": bool(full_modes.any()) == (
                    bool(hard.hard_pass) and float(hard.c_star) == 0.0
                ),
            })
            print(
                f"{task_id[:8]} [{index + 1}/{len(task_rows)}] "
                f"S/N/E={int(soft_modes.any())}/"
                f"{int(node_modes.any())}/{int(full_modes.any())}",
                flush=True,
            )
    out = (
        RAL_V2_ROOT / object_id / "results/RAL_E02"
        / "current_gap_decomposition"
    )
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{task_id}.json"
    write_json(path, {"object_id": object_id, "task_id": task_id, "rows": rows})
    print("wrote", path)
    return path


def _mean_finite(values) -> float:
    finite = [float(value) for value in values if math.isfinite(float(value))]
    return float(np.mean(finite)) if finite else float("nan")


def summarize(object_id: str) -> Path:
    root = (
        RAL_V2_ROOT / object_id / "results/RAL_E02"
        / "current_gap_decomposition"
    )
    files = sorted(path for path in root.glob("*.json") if path.name != "summary.json")
    tasks = [json.loads(path.read_text()) for path in files]
    rows = [row for task in tasks for row in task["rows"]]
    local = {
        key: sum(int(row[key]) for row in rows)
        for key in ("local_tp", "local_fp", "local_fn", "local_tn")
    }
    local["precision"] = local["local_tp"] / (
        local["local_tp"] + local["local_fp"]
    )
    local["recall"] = local["local_tp"] / (
        local["local_tp"] + local["local_fn"]
    )
    local["fpr"] = local["local_fp"] / (
        local["local_fp"] + local["local_tn"]
    )
    sequence = {
        "n": len(rows),
        "soft_c0": sum(row["soft_c0"] for row in rows),
        "node_c0": sum(row["node_c0"] for row in rows),
        "full_c0": sum(row["full_c0"] for row in rows),
        "soft_positive_node_gap": sum(
            row["soft_c0"] and not row["node_c0"] for row in rows
        ),
        "soft_positive_edge_gap": sum(
            row["soft_c0"] and row["node_c0"] and not row["full_c0"]
            for row in rows
        ),
        "node_to_edge_loss": sum(
            row["node_c0"] and not row["full_c0"] for row in rows
        ),
        "soft_false_negative_full_c0": sum(
            not row["soft_c0"] and row["full_c0"] for row in rows
        ),
        "parity_all": all(row["c0_parity"] for row in rows),
    }
    metric_rows = []
    for task in tasks:
        task_rows = task["rows"]
        hard_j = [
            row["j_shgdp"] if math.isfinite(row["j_shgdp"]) else 1e6
            for row in task_rows
        ]
        target = hard_j
        is_c0 = np.asarray([row["full_c0"] for row in task_rows])
        entry = {"task_id": task["task_id"], "methods": {}}
        for method in ("j_esdp", "j_esdp_node", "j_esdp_full"):
            score = np.asarray([row[method] for row in task_rows])
            score = np.nan_to_num(
                score, nan=1e6, posinf=1e6, neginf=-1e6,
            )
            tau = kendalltau(score, target).correlation
            auc = (
                roc_auc_score(is_c0, -score)
                if is_c0.any() and not is_c0.all() else float("nan")
            )
            entry["methods"][method] = {
                "kendall": float(tau) if tau == tau else float("nan"),
                "auc_c0": float(auc),
                "top1_c0": float(is_c0[int(np.argmin(score))]),
            }
        metric_rows.append(entry)
    ranking = {
        method: {
            metric: _mean_finite(
                task["methods"][method][metric] for task in metric_rows
            )
            for metric in ("kendall", "auc_c0", "top1_c0")
        }
        for method in ("j_esdp", "j_esdp_node", "j_esdp_full")
    }
    summary = {
        "object_id": object_id,
        "n_tasks": len(tasks),
        "local": local,
        "sequence": sequence,
        "ranking": ranking,
        "per_task": metric_rows,
    }
    path = root / "summary.json"
    write_json(path, summary)
    print(json.dumps(summary, indent=2))
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--object-id", default="bottle")
    parser.add_argument("--task-id")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        summarize(args.object_id)
    else:
        if not args.task_id:
            raise ValueError("--task-id is required unless --summarize")
        run_task(args.object_id, args.task_id)


if __name__ == "__main__":
    main()
