"""Fingerprints for calibration knobs and optimization cohorts (resume safety)."""
from __future__ import annotations

import hashlib
import json
from typing import Any

from new_experiment.common.cal_knobs import (
    CalKnobs,
    E04CalKnobs,
    E05CalKnobs,
    SharedCalConfig,
    cal_knobs_to_yaml_dict,
    e02_scale_hash,
    e04_to_yaml,
    e05_to_yaml,
    shared_to_yaml,
)
from new_experiment.common.config import ExperimentConfig


def stable_hash(obj: Any, *, n: int = 16) -> str:
    blob = json.dumps(obj, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha1(blob).hexdigest()[:n]


def cal_knobs_hash(knobs: CalKnobs) -> str:
    return stable_hash(cal_knobs_to_yaml_dict(knobs))


def shared_cal_hash(shared: SharedCalConfig) -> str:
    return stable_hash(shared_to_yaml(shared))


def e04_knobs_hash(shared: SharedCalConfig, knobs: E04CalKnobs, *, budget_k: int | None = None) -> str:
    k = int(knobs.shortlist_k if budget_k is None else budget_k)
    soft = int(knobs.num_chains) * (int(knobs.num_gradient_steps) + 1)
    return stable_hash({
        "shared": shared_to_yaml(shared),
        "e04": e04_to_yaml(knobs),
        "budget_k": k,
        "soft_evals": soft,
        "state_exposure": "grad_plus_final",
        "protocol": "e04_pareto_cal_v1",
    })


def e05_knobs_hash(
    shared: SharedCalConfig,
    knobs: E05CalKnobs,
    *,
    budget_k: int = 5,
    max_patches: int = 3,
) -> str:
    return stable_hash({
        "shared": shared_to_yaml(shared),
        "e05": e05_to_yaml(knobs),
        "budget_k": int(budget_k),
        "max_patches": int(max_patches),
        "rebase": "fewer_broken_segments_then_waypoints",
        "protocol": "e05_cal_v1",
    })


def scale_hash_from_file(path=None) -> str:
    return e02_scale_hash(path)


def partition_hash_from_manifest(manifest: dict[str, Any]) -> str:
    """Hash of parent slots only (stable across re-assemble of same partition)."""
    payload = {
        "policy": manifest.get("disjoint_policy"),
        "bounds_hash": manifest.get("bounds_hash"),
        "config_hash": manifest.get("config_hash"),
        "parents_hash": manifest.get("parents_hash"),
        "e04_cal": sorted(manifest.get("e04_calibration_parents") or []),
        "e04_test": sorted(manifest.get("e04_test_parents") or []),
        "e05_cal": sorted(manifest.get("e05_calibration_parents") or []),
        "e05_test": sorted(manifest.get("e05_test_parents") or []),
        "excluded": sorted(manifest.get("excluded_common_pool_parents") or []),
        "n_cal": manifest.get("n_calibration"),
        "n_test": manifest.get("n_test"),
    }
    return stable_hash(payload)


# Backward-compatible alias used by partition writer.
cohort_hash_from_manifest = partition_hash_from_manifest


def cohort_hash_from_tasks(
    feasible: dict[str, Any],
    infeasible: dict[str, Any],
    *,
    partition_hash: str,
    protocol: str = "opt_cohort_v2",
) -> str:
    """Hash of assembled task identities + geometry fingerprints."""

    def _side(blob: dict[str, Any], split: str, kind: str) -> list[dict[str, Any]]:
        rows = []
        for t in blob.get(split) or []:
            if kind == "e04":
                rows.append({
                    "task_id": t["task_id"],
                    "parent_id": t["parent_id"],
                    "cand": t.get("source_candidate"),
                    "c_star": float(t["c_star"]),
                    "ctrl0": t.get("ctrl0"),
                    "delta": t.get("delta"),
                })
            else:
                rows.append({
                    "task_id": t["task_id"],
                    "parent_id": t["parent_id"],
                    "cand": t.get("fail_candidate_id"),
                    "bwr": float(t.get("broken_window_ratio") or 0.0),
                    "ctrl0": t.get("ctrl0"),
                    "delta": t.get("delta"),
                })
        return sorted(rows, key=lambda r: r["task_id"])

    payload = {
        "protocol": protocol,
        "partition_hash": partition_hash,
        "e04_cal": _side(feasible, "calibration", "e04"),
        "e04_test": _side(feasible, "test", "e04"),
        "e05_cal": _side(infeasible, "calibration", "e05"),
        "e05_test": _side(infeasible, "test", "e05"),
    }
    return stable_hash(payload)


def scores_config_hash(cfg: ExperimentConfig) -> str:
    """Knobs that affect surrogate scores on a fixed geometry pool."""
    return stable_hash({
        "mu_regrasp": cfg.graph.mu_regrasp,
        "mu_switch": cfg.graph.mu_switch,
        "lambda_eval": cfg.graph.lambda_eval,
        "tau_joint_deg": cfg.graph.tau_joint_deg,
        "n_ctrl": cfg.proposal.n_ctrl,
        "degree": cfg.proposal.degree,
        "resample": dict(cfg.proposal.resample),
    })


def hard_config_hash(cfg: ExperimentConfig) -> str:
    """Knobs that affect HG-DP hard scores on cached masks."""
    return stable_hash({
        "mu_regrasp": cfg.graph.mu_regrasp,
        "mu_switch": cfg.graph.mu_switch,
        "lambda_eval": cfg.graph.lambda_eval,
        "tau_joint_deg": cfg.graph.tau_joint_deg,
    })
