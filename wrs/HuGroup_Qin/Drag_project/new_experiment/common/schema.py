"""Unified result row schema and failure reasons."""
from __future__ import annotations

from typing import Any

FAILURE_REASONS = (
    "no_valid_initial_mode",
    "empty_waypoint",
    "broken_drag_segment",
    "fixed_endpoint_unrepairable",
    "no_hard_pass_in_shortlist",
    "downstream_release_failure",
    "downstream_drag_failure",
    "collision",
    "timeout",
    "no_hard_valid_path",
)

RESULT_COLUMNS = (
    "experiment_id",
    "object_id",
    "endpoint_id",
    "task_id",
    "split",
    "K",
    "seed",
    "proposal_seed",
    "method",
    "lambda_gen",
    "lambda_eval",
    "resolution_scale",
    "tau_joint_deg",
    "gamma_e",
    "initial_hard_pass",
    "final_hard_pass",
    "initial_c_star",
    "final_c_star",
    "initial_n_regrasp",
    "final_n_regrasp",
    "initial_n_switch",
    "final_n_switch",
    "initial_j_shgdp",
    "final_j_shgdp",
    "j_esdp",
    "j_pos",
    "j_dev",
    "stretch",
    "s_max",
    "hard_pass",
    "failure_kind",
    "runtime_proposal",
    "runtime_hgdp",
    "num_hgdp_calls",
    "num_downstream_attempts",
    "downstream_success",
    "robot_success",
    "failure_reason",
    "config_hash",
    "git_commit",
    "protocol_version",
)

# E08 breadth / planning extras (must be listed so CSV/Parquet keep them).
E08_COLUMNS = RESULT_COLUMNS + (
    "grasp_subset",
    "action_type",
    "j_shgdp_group",
    "candidate_id",
    "traj_type",
    "P",
    "success_at_p",
    "release_success_at_p",
    "n_attempts",
    "n_skel_total",
    "planning_time_s",
    "failure_stage",
)

# E08 fixed-budget mechanism study: one row per scanned release skeleton.
E08_FIXED_M_COLUMNS = RESULT_COLUMNS + (
    "grasp_subset",
    "action_type",
    "candidate_id",
    "traj_type",
    "candidate_pool_size",
    "j_min",
    "j_max",
    "j_spread",
    "evaluation_objective",
    "skeleton_budget",
    "scan_cap",
    "skeleton_id",
    "skeleton_rank",
    "skeleton_kind",
    "skel_order_mode",
    "heuristic_score",
    "counts_toward_budget",
    "skeleton_success",
    "release_success",
    "n_skel_total",
    "planning_time_s",
    "failure_stage",
    "dense_drag_checked",
    "cohort_hash",
    "replicate",
    "L_rel",
    "L_depart",
    "L_rrt",
    "L_approach",
    "L_drag0",
    "L_drag1",
    "L_full",
    "n_waypoints",
    "rrt_direct",
    "rrt_detour",
)


def empty_result_row(**overrides: Any) -> dict[str, Any]:
    row = {c: None for c in RESULT_COLUMNS}
    row.update(overrides)
    return row
