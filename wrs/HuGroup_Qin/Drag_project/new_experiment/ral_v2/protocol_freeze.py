"""Freeze grasp manifests, experiment matrix, and protocol hashes."""
from __future__ import annotations

from new_experiment.ral_v2 import (
    CONNECTIVITY_SUBSETS,
    GAMMA_E_PROPOSED,
    GRASP_SUBSETS,
    MAIN_K,
    PAIRED_PROTOCOL,
    PAIRED_REFINE_N,
    PAIRED_REPAIR_N,
    STRATUM_QUOTA,
    WITNESS_STRATA,
)
from new_experiment.ral_v2.atomic_io import write_json_atomic
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT, build_all_manifests, load_grasp_manifest
from new_experiment.ral_v2.hash_utils import stable_hash
from new_experiment.ral_v2.objects import DISPLAY_NAMES, OBJECT_IDS, OBJECT_SPECS, WORKSPACE_LHS


EXPERIMENT_MATRIX = {
    "protocol_version": PAIRED_PROTOCOL,
    "objects": list(OBJECT_IDS),
    "object_display_names": dict(DISPLAY_NAMES),
    "grasp_master": "FPS160",
    "grasp_subsets": list(GRASP_SUBSETS),
    "connectivity_subsets": list(CONNECTIVITY_SUBSETS),
    "main_K": MAIN_K,
    "sampling_anchor": "G20",
    "connectivity_gate": "G10",
    "gamma_e_proposed": GAMMA_E_PROPOSED,
    "alpha_e_proposed": GAMMA_E_PROPOSED,
    "gamma_e_sensitivity": [16, 32, 64, 128],
    "lambda_default": 0.25,
    "paired_quota": {
        "refinement": PAIRED_REFINE_N,
        "repair": PAIRED_REPAIR_N,
        "per_stratum": STRATUM_QUOTA,
        "strata": list(WITNESS_STRATA),
        "pairs_per_object": PAIRED_REFINE_N + PAIRED_REPAIR_N,
        "pairs_total": 5 * (PAIRED_REFINE_N + PAIRED_REPAIR_N),
    },
    "e01": {"n_per_object": 100, "resample": True, "require_g10_valid": False},
    "selection_policy": {
        "soft_rank_key": "J_esdp",
        "soft_shortlist_key": "J_esdp",
        "hard_final_key": "lexmin(C_star, J_shgdp)",
        "shortlist_k": 10,
        "zero_release_early_return": True,
        "lexmin": True,
        "c_star_role": "lexmin_primary",
    },
    "proposed_objective": {"J_pr": "J_esdp", "lambda_pos": 0, "lambda_btl": 0, "lambda_best": 0},
    "proposed_optimizer": "cma_es",
    "proposed_method": "esdp_cma",
    "stretch": {"role": "diagnostic_only", "in_J_pr": False, "symbol": "s_max", "filters_shortlist": False},
    "workspace_lhs": WORKSPACE_LHS,
    "object_radii": {oid: float(OBJECT_SPECS[oid].object_radius) for oid in OBJECT_IDS},
    "seeds": {oid: int(OBJECT_SPECS[oid].seed) for oid in OBJECT_IDS},
    "optimizer_seeds": [0, 1, 2],
    "full_plan": {
        "refinement": 20, "repair": 20, "subset": "G20",
        "policies": ["fixed_mode", "path_only", "hybrid"],
        "cells": ["Rf-P0", "Rf-P1", "Rp-P0", "Rp-P1"],
        "n_per_cell": 10,
        "p1_rule": "G20_endpoint_mode_disjoint",
    },
    "refinement_search": {
        "grasp_subset": "G20",
        "init_scale": 0.5,
        "noise_std": 0.5,
        "step_size": 0.01,
        "num_chains": 10,
        "num_gradient_steps": 10,
        "soft_evals": 110,
        "shortlist_k": 10,
        "cma_sigma0": 0.5,
        "cma_popsize": 10,
        "cma_updates": 10,
        "hard_cma_H": [10, 30, 60, 110],
        "methods": {
            "objectives_under_cma": [
                "cma_j_pos", "cma_j_esdp_without_beta", "cma_j_best", "cma_j_esdp",
            ],
            "optimizers_under_j_esdp": ["cma_j_esdp", "gd_j_esdp", "langevin_j_esdp", "random_j_esdp"],
            "hard": ["cma_hard"],
        },
        "result_dir": "RAL_E03_paired_v1",
        "protocol_version": PAIRED_PROTOCOL,
    },
    "watchdog": {
        "poll_s": 10,
        "max_retries": 2,
        "recycle_exit": 75,
    },
    "superseded": ["known_connected_v5", "known_feasible_v4", "ral_v2_n50_pressure_test"],
}


def freeze_protocol():
    paths = build_all_manifests()
    manifests = {oid: load_grasp_manifest(oid) for oid in OBJECT_IDS}
    payload = {
        "protocol_version": PAIRED_PROTOCOL,
        "experiment_matrix": EXPERIMENT_MATRIX,
        "manifests": {
            oid: {
                "path": str(paths[oid]),
                "master_grasp_hash": manifests[oid]["master_grasp_hash"],
                "mesh_hash": manifests[oid]["mesh_hash"],
                "grasp_feature_hash": manifests[oid]["grasp_feature_hash"],
                "subset_hashes": manifests[oid]["subset_hashes"],
                "num_grasps_master": manifests[oid]["num_grasps_master"],
                "fps40_equals_prefix": manifests[oid]["fps40_equals_prefix"],
                **{f"{s}_indices": manifests[oid][f"{s}_indices"] for s in CONNECTIVITY_SUBSETS},
            }
            for oid in OBJECT_IDS
        },
    }
    payload["protocol_hash"] = stable_hash(payload)
    out = RAL_V2_ROOT / "protocol_freeze.json"
    write_json_atomic(out, payload)
    write_json_atomic(RAL_V2_ROOT / "experiment_matrix.json", EXPERIMENT_MATRIX)
    write_json_atomic(RAL_V2_ROOT / "paired_v1_status.json", {
        "protocol": PAIRED_PROTOCOL,
        "protocol_hash": payload["protocol_hash"],
        "independent_subset_collector": "superseded_independent_subset",
    })
    return out


if __name__ == "__main__":
    from new_experiment.paths import ensure_pythonpath
    ensure_pythonpath()
    print("wrote", freeze_protocol())
