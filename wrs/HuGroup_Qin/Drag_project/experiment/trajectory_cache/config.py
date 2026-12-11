"""JSON config loading for the B-spline ideal trajectory cache builder."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


def resolve_path_against(p: str, base: Path) -> str:
    pp = Path(p).expanduser()
    if pp.is_absolute():
        return str(pp.resolve())
    return str((base / pp).resolve())


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if (
            k in out
            and isinstance(out.get(k), dict)
            and isinstance(v, dict)
        ):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def merge_job_defaults(defaults: Dict[str, Any], job: Dict[str, Any]) -> Dict[str, Any]:
    """Job values override defaults; nested dicts are merged recursively."""
    out = copy.deepcopy(defaults)
    for k, v in job.items():
        if k in ("_comment", "jobs"):
            continue
        if k in out and isinstance(out.get(k), dict) and isinstance(v, dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def raw_job_to_flat(raw: Dict[str, Any], base: Path) -> Dict[str, Any]:
    """Flatten object/grasps/env/sampling/output/benchmark into builder-ready dict."""

    def rp(v: Any) -> Optional[str]:
        if v is None or v == "":
            return None
        return resolve_path_against(str(v), base)

    obj = raw.get("object") or {}
    gr = raw.get("grasps") or {}
    out = raw.get("output") or {}
    smp = raw.get("sampling") or {}
    env = raw.get("env")
    if env is not None and not isinstance(env, dict):
        raise SystemExit("env must be an object or omitted/null")

    mesh = rp(obj.get("mesh_path"))
    gpk = rp(gr.get("pickle_path"))
    outp = rp(out.get("out"))
    if not mesh or not gpk or not outp:
        raise SystemExit("Config must specify object.mesh_path, grasps.pickle_path, output.out")

    s_out = out.get("summary_out")
    summary = rp(s_out) if s_out not in (None, "") else None

    d: Dict[str, Any] = {
        "object_mesh_path": mesh,
        "grasp_pickle": gpk,
        "out": outp,
        "summary_out": summary,
        "grasp_max": gr.get("grasp_max"),
        "env": env if env else None,
        # sampling
        "N_min": int(smp.get("N_min", 8)),
        "N_max": int(smp.get("N_max", 32)),
        "seed": int(smp.get("seed", 0)),
        "xyrange": str(smp.get("xyrange", "-0.45,0.45,0.1,0.6,0,6.283185307179586")),
        "family_joints": str(smp.get("family_joints", "0,2,4")),
        "tau_joint": float(smp.get("tau_joint", 0.5)),
        "max_pose_retries": int(smp.get("max_pose_retries", 200)),
        "merge_parts": bool(smp.get("merge_parts", True)),
        "delete_parts_after_merge": bool(smp.get("delete_parts_after_merge", False)),
    }

    if raw.get("job_id") is not None:
        d["job_id"] = str(raw["job_id"])
    if raw.get("data_type") is not None:
        d["data_type"] = str(raw["data_type"])

    # --- benchmark / bspline ideal mode ---
    bm = raw.get("benchmark") or {}
    d["benchmark_enabled"] = bool(bm.get("enabled", False))

    if d["benchmark_enabled"]:
        d["benchmark_goal_distance_min"] = float(bm.get("goal_distance_min", 0.05))
        d["benchmark_goal_distance_max"] = float(bm.get("goal_distance_max", 0.18))
        d["benchmark_goal_dtheta_min"] = float(bm.get("goal_dtheta_min", 0.0))
        d["benchmark_goal_dtheta_max"] = float(bm.get("goal_dtheta_max", 0.6))
        d["benchmark_goal_theta_weight"] = float(bm.get("goal_theta_weight", 0.1))
        d["benchmark_store_q"] = bool(bm.get("store_q", True))
        d["benchmark_max_task_attempts"] = int(bm.get("max_task_attempts", 10000))

        # bspline config (required in new mode)
        bs = bm.get("bspline") or {}
        d["bspline_enabled"] = bool(bs.get("enabled", False))
        if d["bspline_enabled"]:
            ncp = bs.get("num_control_points", 6)
            if isinstance(ncp, (list, tuple)):
                d["bspline_num_control_points"] = [int(v) for v in ncp]
            else:
                d["bspline_num_control_points"] = int(ncp)
            d["bspline_num_control_points_weights"] = (
                [float(v) for v in bs["num_control_points_weights"]]
                if "num_control_points_weights" in bs else None
            )
            d["bspline_degree"] = int(bs.get("degree", 3))
            d["bspline_num_waypoints"] = int(bs.get("num_waypoints", 31))
            d["bspline_mode_probs"] = dict(bs.get("mode_probabilities", {})) or None
            d["bspline_mode_configs"] = dict(bs.get("mode_configs", {})) or None
            d["bspline_geometry_config"] = dict(bs.get("geometry_filter", {})) or None
            # Per-mode filter overrides (optional; geometry_filter only)
            mfo = bs.get("mode_filter_overrides")
            d["bspline_mode_filter_overrides"] = dict(mfo) if isinstance(mfo, dict) else {}
            # Start/goal sampling mode: "random" (default) or "fixed_feasible_pair"
            d["bspline_start_goal_mode"] = str(bs.get("start_goal_mode", "random"))
            # fixed_feasible_pair mode: explicit start/goal (optional; else auto-search)
            d["bspline_fixed_start_se2"] = (
                list(bs["fixed_start_se2"]) if "fixed_start_se2" in bs else None
            )
            d["bspline_fixed_goal_se2"] = (
                list(bs["fixed_goal_se2"]) if "fixed_goal_se2" in bs else None
            )
            d["bspline_fixed_pair_search_attempts"] = int(bs.get("fixed_pair_search_attempts", 500))
            d["bspline_num_fixed_pairs"] = int(bs.get("num_fixed_pairs", 1))
            d["bspline_attempts_per_pair"] = int(bs.get("attempts_per_pair", 50))
            d["bspline_control_point_bounds"] = dict(bs.get("control_point_bounds", {})) or None
            d["bspline_trajectory_bounds"] = dict(bs.get("trajectory_bounds", {})) or None

            # Waypoint resolution: single target_step_xy value (multi-value
            # density sweep sampling has been removed).
            ds = bs.get("density_sweep") or {}
            d["density_sweep_enabled"] = bool(ds.get("enabled", False))
            d["density_sweep_target_step_xy_values"] = [
                float(v) for v in ds.get("target_step_xy_values", [])
            ]
            d["density_sweep_dense_waypoints"] = int(ds.get("dense_waypoints", 300))
            d["density_sweep_min_waypoints"] = int(ds.get("min_waypoints", 10))
            d["density_sweep_max_waypoints"] = int(ds.get("max_waypoints", 200))
            # Optional theta-aware composite resampling (0.0 => XY-only, original behavior).
            d["density_sweep_target_step_theta"] = float(ds.get("target_step_theta", 0.0))
        else:
            d["bspline_enabled"] = False

        # selector config: classify each candidate into infeasible_trajectory /
        # feasible_trajectory, driven only by Full-DP output.
        sel = bm.get("selector") or {}
        d["selector_enabled"] = bool(sel.get("enabled", True))
        d["selector_num_infeasible_trajectory"] = int(sel.get("num_infeasible_trajectory", 50))
        d["selector_num_feasible_trajectory"] = int(sel.get("num_feasible_trajectory", 50))
        if "num_infeasible_easy" in sel:
            d["selector_num_infeasible_easy"] = int(sel["num_infeasible_easy"])
        if "num_infeasible_hard" in sel:
            d["selector_num_infeasible_hard"] = int(sel["num_infeasible_hard"])
        d["selector_hard_broken_window_ratio"] = float(sel.get("hard_broken_window_ratio", 0.25))
        d["selector_hard_pose_feasible_ratio"] = float(sel.get("hard_pose_feasible_ratio", 0.50))
        d["selector_max_failed_window_ratio"] = float(sel.get("max_failed_window_ratio", 0.35))
        d["selector_min_feasible_quality_gap"] = float(sel.get("min_feasible_quality_gap", 0.0))
        d["selector_exclude_boundary_only_failures"] = bool(sel.get("exclude_boundary_only_failures", False))

    return d


def read_subprocess_per_job(config_path: Path) -> bool:
    path = config_path.expanduser().resolve()
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, dict):
        return True
    v = (raw.get("sampling") or {}).get("subprocess_per_job")
    return True if v is None else bool(v)


def load_config_file(config_path: Path, job_index: Optional[int] = None) -> List[dict]:
    """Load JSON config. Single task → [1 item]; jobs array → one item per job.

    ``job_index`` selects a single job (used by subprocess mode).
    """
    path = config_path.expanduser().resolve()
    base = path.parent
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, dict):
        raise SystemExit("Config top-level must be a JSON object")

    if "jobs" in raw and isinstance(raw["jobs"], list) and len(raw["jobs"]) > 0:
        defaults = {k: v for k, v in raw.items() if k not in ("jobs", "_comment")}
        flats: List[dict] = []
        for i, job in enumerate(raw["jobs"]):
            if not isinstance(job, dict):
                raise SystemExit(f"jobs[{i}] must be an object")
            merged = merge_job_defaults(defaults, job)
            jid = job.get("job_id")
            if jid is None and job.get("data_type") is not None:
                jid = str(job["data_type"])
            if jid is not None:
                merged["job_id"] = str(jid)
            elif "job_id" not in merged:
                merged["job_id"] = f"job_{i}"
            if job.get("data_type") is not None:
                merged["data_type"] = job["data_type"]
            flats.append(raw_job_to_flat(merged, base))
    else:
        flats = [raw_job_to_flat(raw, base)]

    if job_index is not None:
        if job_index < 0 or job_index >= len(flats):
            raise SystemExit(f"job_index={job_index} out of range (total {len(flats)} jobs)")
        return [flats[job_index]]
    return flats
