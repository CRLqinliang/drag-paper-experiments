"""B-spline trajectory cache builder (two-class: infeasible / feasible).

Stop condition: selector quota (num_infeasible_trajectory + num_feasible_trajectory)
all met, or max_attempts reached. All saved trajectories are cubic B-spline
generated and carry a case_type label.

Usage (config-driven):
    python -m experiment.trajectory_cache \
        --config experiment/trajectory_cache/sample_config_bspline_simple.json \
        --job-index 0
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import json
import math
import pickle
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from experiment.ik_branch import BRANCH_CONVENTION, BRANCH_POLICY
from panda3d.core import RenderState, TransformState
from tqdm import tqdm

from experiment.hard_check.branch_dp import (
    dp_family_seq_from_path,
    family_ids_for_Qk,
    k_star_from_per_pose_Qlist,
)
from experiment.hard_check.wrs_exp1 import collect_branches_at_pose, init_wrs, sample_p0_from_fs
from experiment.lib.io.data_storage import save_json
from experiment.lib.trajectory.se2_utils import pose_to_se2, real_pose_seq_from_se2, rotmat_z

from .bspline_paths import (
    generate_bspline_trajectory,
    generate_resampled_bspline_trajectory,
    validate_bspline_trajectory,
)
from .config import load_config_file, read_subprocess_per_job
from .control_point_sampler import (
    DEFAULT_MODE_PROBS,
    sample_bspline_control_points,
    sample_mode,
)
from .geometry_filters import base_geometry_rejection_reason, compute_geometry_metrics
from .ideal_selector import (
    SelectorQuota,
    classify_case_type,
    classify_infeasible_difficulty,
    config_from_dict,
)
from .stats import compute_and_save_stats
from .summary import flatten_v2_for_summary, save_summary_csv


# ---------------------------------------------------------------------------
# Memory helpers
# ---------------------------------------------------------------------------

def _release_python_heap() -> None:
    gc.collect()
    TransformState.garbage_collect()
    RenderState.garbage_collect()
    libc = ctypes.CDLL("libc.so.6")
    libc.malloc_trim(0)


def _release_trajectory_heavy_fields(tr: dict) -> None:
    tr.pop("se2", None)
    tr.pop("pos", None)
    tr.pop("rotmat", None)
    gmap = tr.pop("grasps", None)
    if isinstance(gmap, dict):
        for gdata in gmap.values():
            if isinstance(gdata, dict):
                gdata.pop("Q", None)


def _strip_q_from_gmap(gmap: dict) -> None:
    for gdata in gmap.values():
        if isinstance(gdata, dict):
            gdata.pop("Q", None)


def _release_gmap_q(gmap: dict | None) -> None:
    """Drop cached IK arrays from a temporary grasp map."""
    if isinstance(gmap, dict):
        for gdata in gmap.values():
            if isinstance(gdata, dict):
                gdata.pop("Q", None)


# ---------------------------------------------------------------------------
# WRS / IK helpers
# ---------------------------------------------------------------------------

def _collect_Q_all_poses(robot, grasp, pos: np.ndarray, rot: np.ndarray, obj) -> List[np.ndarray]:
    n = int(pos.shape[0])
    out: List[np.ndarray] = []
    for k in range(n):
        obj.pos = pos[k].copy()
        obj.rotmat = rot[k].copy()
        out.append(collect_branches_at_pose(robot, grasp, pos[k], rot[k], obj).astype(np.float64))
    return out


def evaluate_trajectory_grasps(
    robot: Any,
    obj: Any,
    ogr: Any,
    pos: np.ndarray,
    rot: np.ndarray,
    gids: List[int],
    fam: tuple,
    tau_joint: float,
    *,
    store_q: bool = True,
) -> dict:
    """Per-grasp IK + branch-DP hard-check for a full trajectory."""
    gmap: dict = {}
    for gid in gids:
        grasp = ogr._grasp_list[gid]
        Qlist = _collect_Q_all_poses(robot, grasp, pos, rot, obj)
        k, bpath, fstep, reason = k_star_from_per_pose_Qlist(Qlist, fam, tau_joint)
        yb = bool(math.isfinite(k))
        steps_ok = [bool(Qlist[i].size > 0) for i in range(len(Qlist))]
        Q_fam = [family_ids_for_Qk(Qlist[i], fam) for i in range(len(Qlist))]
        dp_fam = dp_family_seq_from_path(Qlist, bpath, fam)
        gentry: dict = {
            "y_true": yb,
            "K_star": k if math.isfinite(k) else None,
            "failure_step": fstep,
            "failure_reason": reason if not yb else None,
            "branch_path": bpath,
            "steps_ok": steps_ok,
            "Q_family": Q_fam,
            "branch_convention": BRANCH_CONVENTION,
            "dp_family_seq": dp_fam,
        }
        if store_q:
            gentry["Q"] = Qlist
        gmap[gid] = gentry
    return gmap


def sample_start_goal_task(
    fs: Any,
    xyrange: tuple,
    rng: np.random.Generator,
    *,
    goal_distance_min: float = 0.05,
    goal_distance_max: float = 0.18,
    goal_dtheta_min: float = 0.0,
    goal_dtheta_max: float = 0.6,
    goal_theta_weight: float = 0.1,
) -> tuple:
    """Sample a start pose and a goal SE(2) for one sampling attempt.

    Returns ``(pos0, rot0, stable_idx, p0_se2, goal_se2)``.
    """
    theta_weight = float(goal_theta_weight)
    if theta_weight <= 0.0:
        raise ValueError("goal_theta_weight must be positive")
    theta_min = abs(float(goal_dtheta_min))
    theta_max = abs(float(goal_dtheta_max))
    if theta_min > theta_max:
        raise ValueError("goal_dtheta_min must be <= goal_dtheta_max")
    if theta_weight * theta_min > goal_distance_max:
        raise ValueError("goal_dtheta_min is too large for goal_distance_max and goal_theta_weight")

    pos0, rot0, sidx = sample_p0_from_fs(fs, xyrange, rng)
    p0_se2 = pose_to_se2(pos0, rot0)
    theta_max_feasible = min(theta_max, goal_distance_max / theta_weight)
    theta_abs = float(rng.uniform(theta_min, theta_max_feasible))
    dtheta = theta_abs * (1.0 if rng.random() < 0.5 else -1.0)
    theta_dist = theta_weight * theta_abs
    dist_min = max(float(goal_distance_min), theta_dist)
    dist = float(rng.uniform(dist_min, goal_distance_max))
    angle = float(rng.uniform(0.0, 2.0 * math.pi))
    xy_dist = math.sqrt(max(0.0, dist * dist - theta_dist * theta_dist))
    goal_se2 = np.array(
        [p0_se2[0] + xy_dist * math.cos(angle), p0_se2[1] + xy_dist * math.sin(angle), p0_se2[2] + dtheta],
        dtype=np.float64,
    )
    return pos0, rot0, sidx, p0_se2, goal_se2


def _xy_bounds_from_xyrange(xyrange: tuple) -> dict:
    return {
        "x_min": float(xyrange[0]),
        "x_max": float(xyrange[1]),
        "y_min": float(xyrange[2]),
        "y_max": float(xyrange[3]),
    }


def _fixed_pose_array(value: Any) -> np.ndarray | None:
    if value is None:
        return None
    arr = np.asarray(value, dtype=np.float64).reshape(3)
    return arr


def _apply_fixed_se2(pos0: np.ndarray, rot0: np.ndarray, p0_se2: np.ndarray, fixed_se2: np.ndarray) -> tuple:
    """Override only (x, y, theta) of a sampled pose, keeping its stable placement."""
    stable_rot = rotmat_z(-float(p0_se2[2])) @ rot0
    new_pos0 = pos0.copy()
    new_pos0[0] = float(fixed_se2[0])
    new_pos0[1] = float(fixed_se2[1])
    new_rot0 = rotmat_z(float(fixed_se2[2])) @ stable_rot
    return new_pos0, new_rot0


def search_fixed_feasible_pair(
    fs: Any,
    xyr: tuple,
    rng: np.random.Generator,
    robot: Any,
    obj: Any,
    ogr: Any,
    gids: List[int],
    fam: tuple,
    tau_joint: float,
    *,
    goal_distance_min: float,
    goal_distance_max: float,
    goal_dtheta_min: float,
    goal_dtheta_max: float,
    goal_theta_weight: float,
    num_control_points: int,
    degree: int,
    num_waypoints: int,
    max_search_attempts: int = 500,
) -> tuple:
    """Search for a start/goal SE(2) pair whose straight (mild) B-spline
    trajectory is fully Full-DP feasible (no failed windows at all).

    This guarantees the endpoint windows are always reachable, so any
    infeasibility introduced later by perturbing interior control points
    must show up as an *interior* failed window (never a boundary one).
    """
    for _ in range(max_search_attempts):
        pos0, rot0, sidx, p0_se2, goal_se2 = sample_start_goal_task(
            fs, xyr, rng,
            goal_distance_min=goal_distance_min,
            goal_distance_max=goal_distance_max,
            goal_dtheta_min=goal_dtheta_min,
            goal_dtheta_max=goal_dtheta_max,
            goal_theta_weight=goal_theta_weight,
        )
        obj.pos = pos0.copy()
        obj.rotmat = rot0.copy()
        ctrl_pts = sample_bspline_control_points(
            p0_se2, goal_se2, num_control_points=num_control_points,
            tabletop_bounds=_xy_bounds_from_xyrange(xyr), mode="mild", rng=rng,
        )
        se2 = generate_bspline_trajectory(
            ctrl_pts, num_waypoints=num_waypoints, degree=degree,
            clamp_endpoints=True, wrap_theta=True,
        )
        if not validate_bspline_trajectory(se2):
            continue
        pos, rot = real_pose_seq_from_se2(se2, pos0, rot0)
        gmap = evaluate_trajectory_grasps(robot, obj, ogr, pos, rot, gids, fam, tau_joint, store_q=True)
        full_dp_result = _compute_full_dp_for_traj("pair_search", pos, rot, gmap, gids, fam, tau_joint)
        _release_gmap_q(gmap)
        del gmap, pos, rot
        if full_dp_result["success"] and not full_dp_result["failed_windows"]:
            return pos0, rot0, sidx, p0_se2, goal_se2
    raise SystemExit(
        f"fixed_feasible_pair: no fully feasible start/goal pair found after "
        f"{max_search_attempts} attempts"
    )


def compute_broken_metrics(gmap: dict, n_pos: int) -> dict:
    """Compute trajectory-level broken / local-validity metrics."""
    if n_pos < 2 or not gmap:
        return {
            "pose_feasible_ratio": 0.0,
            "local_valid_window_ratio": 0.0,
            "broken_window_ratio": 1.0,
        }

    pose_feasible = np.zeros(n_pos, dtype=bool)
    for gdata in gmap.values():
        steps_ok = gdata.get("steps_ok")
        if steps_ok is not None:
            arr = np.asarray(steps_ok, dtype=bool)
            length = min(len(arr), n_pos)
            pose_feasible[:length] |= arr[:length]
    pose_feasible_ratio = float(pose_feasible.mean()) if n_pos > 0 else 0.0

    n_windows = max(0, n_pos - 2)
    if n_windows == 0:
        return {
            "pose_feasible_ratio": pose_feasible_ratio,
            "local_valid_window_ratio": 1.0,
            "broken_window_ratio": 0.0,
        }

    window_valid = np.zeros(n_windows, dtype=bool)
    for gdata in gmap.values():
        steps_ok = gdata.get("steps_ok")
        if steps_ok is None:
            continue
        arr = np.asarray(steps_ok, dtype=bool)
        for wi in range(n_windows):
            if wi + 1 < len(arr) and arr[wi] and arr[wi + 1]:
                window_valid[wi] = True

    local_valid_window_ratio = float(window_valid.mean())
    return {
        "pose_feasible_ratio": round(pose_feasible_ratio, 4),
        "local_valid_window_ratio": round(local_valid_window_ratio, 4),
        "broken_window_ratio": round(1.0 - local_valid_window_ratio, 4),
    }


def _compute_full_dp_for_traj(
    traj_id: str,
    pos: np.ndarray,
    rot: np.ndarray,
    gmap: dict,
    gids: List[int],
    fam: tuple,
    tau_joint: float,
) -> dict:
    """Run Full-DP verifier and return normalized result dict."""
    from experiment.pipelines.core.full_dp import hard_verify_full_dp
    from experiment.lib.core.schemas import Trajectory

    se2_seq = np.stack([pose_to_se2(pos[i], rot[i]) for i in range(pos.shape[0])], axis=0)
    tau = Trajectory(se2=se2_seq, pos=pos, rotmat=rot, trajectory_id=traj_id)

    ql_map = {gid: gmap[gid]["Q"] for gid in gids if "Q" in gmap.get(gid, {})}
    pool_sorted_li = sorted(ql_map.keys())
    if not pool_sorted_li:
        return {
            "success": False,
            "n_rg": int(10**9),
            "n_sw": float("inf"),
            "J_sFDP": float("inf"),
            "failed_windows": [],
            "reach_gap": int(10**9),
            "M_reach": 0,
            "runtime": 0.0,
        }

    raw = hard_verify_full_dp(tau, ql_map, pool_sorted_li, tau_joint=tau_joint, family_joints=fam)
    return {
        "success": bool(raw.get("success", raw.get("hard_success", False))),
        "n_rg": int(raw.get("n_rg", raw.get("N_rg_hard", 10**9))),
        "n_sw": float(raw.get("n_sw", raw.get("N_sw_hard", float("inf")))),
        "J_sFDP": float(raw.get("J_sFDP", float("inf"))),
        "failed_windows": list(raw.get("failed_windows", [])),
        "reach_gap": int(raw.get("reach_gap", 10**9)),
        "M_reach": int(raw.get("M_reach", 0)),
        "runtime": float(raw.get("runtime", raw.get("time_verify_wall", 0.0))),
    }


# ---------------------------------------------------------------------------
# Cache serialization helpers
# ---------------------------------------------------------------------------

def _env_meta_for_blob(env: Any) -> Any:
    if not env or not isinstance(env, dict):
        return None
    keys = ("env_module", "env_class", "robot_kwargs")
    return {k: env[k] for k in keys if k in env}


def _make_blob(
    p: Dict[str, Any],
    trajectories: list,
    fam: tuple,
    gids: list,
    meta_extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "seed": int(p["seed"]),
        "family_joints": list(fam),
        "branch_convention": BRANCH_CONVENTION,
        "branch_policy": BRANCH_POLICY,
        "tau_joint": float(p["tau_joint"]),
        "n_grasps_covered": len(gids),
        "n_trajectories": len(trajectories),
        "object_mesh_path": str(p["object_mesh_path"]),
        "grasp_pickle": str(p["grasp_pickle"]),
        "env": _env_meta_for_blob(p.get("env")),
        "job_id": p.get("job_id"),
        "data_type": p.get("data_type"),
    }
    if meta_extra:
        meta.update(meta_extra)
    return {"version": 2, "meta": meta, "trajectories": trajectories}


def json_safe(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [json_safe(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    if isinstance(x, (float, int, str, type(None), bool)):
        return x
    if isinstance(x, (bytes, bytearray)):
        return f"<{len(x)} bytes>"
    return str(x)


def _new_rejection_stats() -> dict[str, Counter]:
    return {
        "geometry": Counter(),
        "dp": Counter(),
        "selector": Counter(),
        "quota": Counter(),
        "accepted": Counter(),
    }


def _counter_tree_to_dict(tree: dict[str, Counter]) -> dict[str, dict[str, int]]:
    return {stage: dict(counter) for stage, counter in tree.items()}


def _write_rejection_stats(path: Path, stats: dict[str, Any]) -> Path:
    out = path.with_name(f"{path.stem}_rejection_stats.json")
    save_json(json_safe(stats), out)
    return out


def _write_blob_to_path(outp: Path, blob: dict[str, Any]) -> None:
    outp.parent.mkdir(parents=True, exist_ok=True)
    if str(outp).lower().endswith((".pkl", ".pickle")):
        with open(outp, "wb") as f:
            pickle.dump(blob, f, protocol=pickle.HIGHEST_PROTOCOL)
    else:
        save_json(json_safe(blob), outp)


# ---------------------------------------------------------------------------
# Core: simple B-spline collector (infeasible / feasible two-class)
# ---------------------------------------------------------------------------

def _single_target_step_xy(p: Dict[str, Any]) -> float:
    """Return the single target_step_xy resolution to use (0.0 == fixed n_wp).

    Multi-value density sweep (re-resampling the same control points at
    several step sizes) has been removed: exactly one resolution is used per
    sample. Raises if the config still lists more than one value.
    """
    if not p.get("density_sweep_enabled"):
        return 0.0
    values = p.get("density_sweep_target_step_xy_values") or []
    if not values:
        return 0.0
    if len(values) > 1:
        raise SystemExit(
            "density_sweep.target_step_xy_values must contain exactly one value "
            f"(multi-resolution sweep sampling has been removed); got {values}"
        )
    return float(values[0])


def _fixed_pair_index_for_attempt(attempt: int, attempts_per_pair: int, n_pairs: int) -> int:
    """Round-robin fixed-pair index, changing every attempts_per_pair attempts."""
    return ((int(attempt) - 1) // max(1, int(attempts_per_pair))) % max(1, int(n_pairs))


def run_simple_bspline_core(p: Dict[str, Any]) -> None:
    """Two-class B-spline trajectory collector: infeasible_trajectory / feasible_trajectory.

    Each attempt:
      1. Sample start-goal + B-spline control points (mode-driven: mild or
         repairable_infeasible).
      2. Resample the B-spline trajectory at the single configured
         target_step_xy resolution.
      3. Base geometry filter (bounds / step size / smoothness only).
      4. WRS IK + Full-DP.
      5. Classify into infeasible_trajectory / feasible_trajectory, or reject.
      6. If accepted and quota not yet met: append.

    Stops when both class quotas are met or max_attempts is reached.
    """
    fam = tuple(int(x) for x in str(p["family_joints"]).split(","))
    xyr = tuple(float(x) for x in str(p["xyrange"]).split(","))
    rng = np.random.default_rng(int(p["seed"]))

    selector_cfg = config_from_dict(p)
    quota = SelectorQuota()

    # B-spline parameters. ``bspline_num_control_points`` may be a single int
    # (fixed complexity, legacy behavior) or a list of ints (e.g. [2..10]),
    # in which case one value is drawn per attempt so the resulting dataset
    # spans a range of trajectory complexities. Complexity 0 (num_control_points
    # == 2, i.e. only the fixed start/goal endpoints) degenerates to a straight
    # line / linear interpolation between start and goal.
    ncp_raw = p.get("bspline_num_control_points", 6)
    n_ctrl_choices: list[int] = (
        [int(v) for v in ncp_raw] if isinstance(ncp_raw, (list, tuple)) else [int(ncp_raw)]
    )
    n_ctrl_choices = [max(2, v) for v in n_ctrl_choices]
    ncp_weights_raw = p.get("bspline_num_control_points_weights")
    if ncp_weights_raw and len(ncp_weights_raw) == len(n_ctrl_choices):
        n_ctrl_probs = np.array(ncp_weights_raw, dtype=np.float64)
        n_ctrl_probs /= n_ctrl_probs.sum()
    else:
        n_ctrl_probs = None
    n_ctrl = max(n_ctrl_choices)  # representative value for fixed-pair search
    degree = int(p.get("bspline_degree", 3))
    n_wp = int(p.get("bspline_num_waypoints", 31))
    mode_probs: dict = p.get("bspline_mode_probs") or DEFAULT_MODE_PROBS
    mode_configs: dict | None = p.get("bspline_mode_configs") or None
    geom_cfg: dict | None = p.get("bspline_geometry_config") or None
    mode_filter_overrides: dict = p.get("bspline_mode_filter_overrides") or {}
    start_goal_mode: str = str(p.get("bspline_start_goal_mode", "random"))
    default_xy_bounds = _xy_bounds_from_xyrange(xyr)
    control_point_bounds: dict = p.get("bspline_control_point_bounds") or default_xy_bounds
    trajectory_bounds: dict = p.get("bspline_trajectory_bounds") or default_xy_bounds
    _fixed_pair_mode = start_goal_mode == "fixed_feasible_pair"
    fixed_start_se2 = _fixed_pose_array(p.get("bspline_fixed_start_se2"))
    fixed_goal_se2 = _fixed_pose_array(p.get("bspline_fixed_goal_se2"))
    fixed_pair_search_attempts = int(p.get("bspline_fixed_pair_search_attempts", 500))
    num_fixed_pairs = max(1, int(p.get("bspline_num_fixed_pairs", 1)))
    attempts_per_pair = max(1, int(p.get("bspline_attempts_per_pair", 50)))

    target_step_xy = _single_target_step_xy(p)
    target_step_theta = float(p.get("density_sweep_target_step_theta", 0.0))
    dense_wp = int(p.get("density_sweep_dense_waypoints", 300))
    min_wp = int(p.get("density_sweep_min_waypoints", 10))
    max_wp = int(p.get("density_sweep_max_waypoints", 200))

    goal_dmin = float(p.get("benchmark_goal_distance_min", 0.05))
    goal_dmax = float(p.get("benchmark_goal_distance_max", 0.18))
    goal_dtheta_min = float(p.get("benchmark_goal_dtheta_min", 0.0))
    goal_dtheta_max = float(p.get("benchmark_goal_dtheta_max", 0.6))
    goal_theta_weight = float(p.get("benchmark_goal_theta_weight", 0.1))
    tau_joint = float(p["tau_joint"])
    max_attempts = int(p.get("benchmark_max_task_attempts", 10000))
    save_q = bool(p.get("benchmark_store_q", True))

    env = p.get("env")
    robot, obj, ogr, _, fs = init_wrs(str(p["object_mesh_path"]), str(p["grasp_pickle"]), env=env)
    n_grasps_all = int(len(ogr._grasp_list))
    gm = p.get("grasp_max")
    gmax = int(gm) if gm is not None else n_grasps_all
    gids = list(range(min(gmax, n_grasps_all)))

    frozen_pairs: list[tuple] = []
    if _fixed_pair_mode:
        if fixed_start_se2 is not None and fixed_goal_se2 is not None:
            pos0, rot0, sidx, p0_se2, _ = sample_start_goal_task(
                fs, xyr, rng,
                goal_distance_min=goal_dmin, goal_distance_max=goal_dmax,
                goal_dtheta_min=goal_dtheta_min, goal_dtheta_max=goal_dtheta_max,
                goal_theta_weight=goal_theta_weight,
            )
            pos0, rot0 = _apply_fixed_se2(pos0, rot0, p0_se2, fixed_start_se2)
            frozen_pairs.append((pos0, rot0, sidx, fixed_start_se2.copy(), fixed_goal_se2.copy()))
        else:
            for pair_i in range(num_fixed_pairs):
                frozen_pairs.append(search_fixed_feasible_pair(
                    fs, xyr, rng, robot, obj, ogr, gids, fam, tau_joint,
                    goal_distance_min=goal_dmin, goal_distance_max=goal_dmax,
                    goal_dtheta_min=goal_dtheta_min, goal_dtheta_max=goal_dtheta_max,
                    goal_theta_weight=goal_theta_weight,
                    num_control_points=n_ctrl, degree=degree, num_waypoints=n_wp,
                    max_search_attempts=fixed_pair_search_attempts,
                ))
                print(
                    f"[fixed_feasible_pair] pair={pair_i} "
                    f"p0_se2={frozen_pairs[-1][3]} goal_se2={frozen_pairs[-1][4]}"
                )
        if fixed_start_se2 is not None and fixed_goal_se2 is not None:
            print(
                f"[fixed_feasible_pair] pair=0 p0_se2={frozen_pairs[0][3]} "
                f"goal_se2={frozen_pairs[0][4]}"
            )

    outp = Path(p["out"]).expanduser().resolve()
    outp.parent.mkdir(parents=True, exist_ok=True)
    summary_p = Path(p["summary_out"]).expanduser().resolve() if p.get("summary_out") else None
    traj_desc = p.get("data_type") or p.get("job_id") or "bspline_simple"

    total_quota = (
        selector_cfg.num_infeasible_easy
        + selector_cfg.num_infeasible_hard
        + selector_cfg.num_feasible_trajectory
    )

    trajectories: list = []
    attempt = 0
    rejected_geom = 0
    rejected_dp = 0
    rejected_selector = 0
    rejection_stats = _new_rejection_stats()

    with tqdm(
        total=total_quota,
        desc=f"[{traj_desc}] simple",
        unit="traj",
        file=sys.stderr,
        leave=True,
        dynamic_ncols=False,
        mininterval=5.0,
    ) as bar:
        while not quota.all_met(selector_cfg) and attempt < max_attempts:
            attempt += 1
            if attempt % 25 == 0:
                bar.set_postfix(
                    trajs=len(trajectories), att=attempt,
                    rg=rejected_geom, rd=rejected_dp, rs=rejected_selector,
                )
                bar.refresh()
                _release_python_heap()

            # 1. Start-goal + control points
            if _fixed_pair_mode:
                pair_idx = _fixed_pair_index_for_attempt(attempt, attempts_per_pair, len(frozen_pairs))
                f_pos0, f_rot0, sidx, p0_se2, goal_se2 = frozen_pairs[pair_idx]
                pos0, rot0 = f_pos0.copy(), f_rot0.copy()
                p0_se2, goal_se2 = p0_se2.copy(), goal_se2.copy()
            else:
                pair_idx = None
                pos0, rot0, sidx, p0_se2, goal_se2 = sample_start_goal_task(
                    fs, xyr, rng,
                    goal_distance_min=goal_dmin,
                    goal_distance_max=goal_dmax,
                    goal_dtheta_min=goal_dtheta_min,
                    goal_dtheta_max=goal_dtheta_max,
                    goal_theta_weight=goal_theta_weight,
                )
            obj.pos = pos0.copy()
            obj.rotmat = rot0.copy()

            sampling_mode = sample_mode(rng, mode_probs)
            n_ctrl_attempt = (
                int(rng.choice(n_ctrl_choices, p=n_ctrl_probs))
                if len(n_ctrl_choices) > 1 else n_ctrl_choices[0]
            )
            ctrl_pts = sample_bspline_control_points(
                p0_se2, goal_se2, num_control_points=n_ctrl_attempt,
                tabletop_bounds=control_point_bounds, mode=sampling_mode,
                rng=rng, mode_configs=mode_configs,
            )

            mode_override: dict = mode_filter_overrides.get(sampling_mode, {})
            mode_geom_cfg = {**(geom_cfg or {}), **mode_override.get("geometry_filter", {})}

            # 2. Resample at the single configured waypoint resolution.
            use_resample = target_step_xy > 0.0
            if use_resample:
                se2 = generate_resampled_bspline_trajectory(
                    ctrl_pts, target_step_xy=target_step_xy,
                    min_waypoints=min_wp, max_waypoints=max_wp,
                    dense_waypoints=dense_wp, degree=degree,
                    target_step_theta=target_step_theta if target_step_theta > 0.0 else None,
                )
            else:
                se2 = generate_bspline_trajectory(
                    ctrl_pts, num_waypoints=n_wp, degree=degree,
                    clamp_endpoints=True, wrap_theta=True,
                )
            if not validate_bspline_trajectory(se2):
                rejected_geom += 1
                rejection_stats["geometry"]["invalid_bspline"] += 1
                continue

            base_reason = base_geometry_rejection_reason(
                se2, geometry_config=mode_geom_cfg or None,
                bounds=trajectory_bounds, mode=sampling_mode,
            )
            if base_reason is not None:
                rejected_geom += 1
                rejection_stats["geometry"][base_reason] += 1
                continue

            geom_metrics = compute_geometry_metrics(se2, bounds=trajectory_bounds)

            # 3. WRS IK + Full-DP
            pos, rot = real_pose_seq_from_se2(se2, pos0, rot0)
            tid = f"simple_{len(trajectories):05d}_a{attempt:06d}_s{target_step_xy:.4f}"
            gmap = evaluate_trajectory_grasps(
                robot, obj, ogr, pos, rot, gids, fam, tau_joint, store_q=True
            )
            bm = compute_broken_metrics(gmap, int(se2.shape[0]))

            # Only discard the trivially-hopeless case (no grasp feasible at ANY
            # pose); partial pose infeasibility is exactly what makes a good
            # infeasible_trajectory sample, so let Full-DP classify it.
            min_pfr = float(mode_override.get("min_pose_feasible_ratio", 0.0))
            if bm["pose_feasible_ratio"] <= min_pfr:
                rejected_dp += 1
                rejection_stats["dp"]["pose_feasible_ratio_low"] += 1
                _release_gmap_q(gmap)
                del gmap, pos, rot
                _release_python_heap()
                continue

            full_dp_result = _compute_full_dp_for_traj(tid, pos, rot, gmap, gids, fam, tau_joint)

            # 4. Two-class selection (+ infeasible easy/hard stratification)
            case_type = classify_case_type(full_dp_result, int(se2.shape[0]), selector_cfg)
            if case_type is None:
                rejected_selector += 1
                rejection_stats["selector"]["not_matching_case_type"] += 1
                _release_gmap_q(gmap)
                del gmap, pos, rot
                _release_python_heap()
                continue

            infeasible_difficulty = None
            if case_type == "infeasible_trajectory":
                infeasible_difficulty = classify_infeasible_difficulty(
                    bm["broken_window_ratio"],
                    bm["pose_feasible_ratio"],
                    selector_cfg,
                )
                if quota.quota_met_infeasible_difficulty(infeasible_difficulty, selector_cfg):
                    rejected_selector += 1
                    rejection_stats["quota"][f"quota_full_infeasible_{infeasible_difficulty}"] += 1
                    _release_gmap_q(gmap)
                    del gmap, pos, rot
                    _release_python_heap()
                    continue
                quota.increment_infeasible(infeasible_difficulty)
            else:
                if quota.quota_met(case_type, selector_cfg):
                    rejected_selector += 1
                    rejection_stats["quota"][f"quota_full_{case_type}"] += 1
                    _release_gmap_q(gmap)
                    del gmap, pos, rot
                    _release_python_heap()
                    continue
                quota.increment(case_type)
            if not save_q:
                _strip_q_from_gmap(gmap)

            n_pos = int(se2.shape[0])
            step_xy = np.sqrt((np.diff(se2[:, :2], axis=0) ** 2).sum(axis=1))
            traj_entry: dict = {
                "trajectory_id": tid,
                "case_type": case_type,
                "traj_type": f"bspline_{sampling_mode}",
                "start_goal_id": f"sg_{attempt:06d}",
                "se2": se2.astype(np.float64),
                "control_points": ctrl_pts.astype(np.float64),
                "pos": pos.astype(np.float64),
                "rotmat": rot.astype(np.float64),
                "stable_idx": sidx,
                "n_pos": n_pos,
                "grasps": gmap,
                "full_dp": full_dp_result,
                "meta": {
                    "generation_method": "trajectory_cache_bspline_simple_v2",
                    "seed": int(p["seed"]),
                    "attempt": attempt,
                        "fixed_pair_index": pair_idx,
                    "sampling_mode": sampling_mode,
                    "bspline_num_control_points": n_ctrl_attempt,
                    "trajectory_complexity": n_ctrl_attempt - 2,
                    "bspline_degree": degree,
                    "control_point_bounds": control_point_bounds,
                    "trajectory_bounds": trajectory_bounds,
                    "p0_se2": p0_se2.tolist(),
                    "goal_se2": goal_se2.tolist(),
                    "path_length": geom_metrics.get("path_length"),
                    "smoothness": geom_metrics.get("smoothness"),
                    "min_boundary_margin": geom_metrics.get("min_boundary_margin"),
                    "pose_feasible_ratio": bm["pose_feasible_ratio"],
                    "broken_window_ratio": bm["broken_window_ratio"],
                    "infeasible_difficulty": infeasible_difficulty,
                    "case_type": case_type,
                    # waypoint density diagnostics
                    "target_step_xy": target_step_xy if use_resample else None,
                    "target_step_theta": target_step_theta if (use_resample and target_step_theta > 0.0) else None,
                    "num_waypoints": n_pos,
                    "mean_step_xy": float(step_xy.mean()) if len(step_xy) else 0.0,
                    "max_step_xy": float(step_xy.max()) if len(step_xy) else 0.0,
                    "max_step_theta": geom_metrics.get("max_step_theta"),
                    # Full-DP diagnostics
                    "failed_window_ratio": round(
                        len(full_dp_result.get("failed_windows", []))
                        / max(1, n_pos - 2), 4,
                    ),
                    "reach_gap": full_dp_result.get("reach_gap"),
                    "M_reach": full_dp_result.get("M_reach"),
                    "J_sFDP": full_dp_result.get("J_sFDP"),
                    "N_rg": full_dp_result.get("n_rg"),
                    "N_sw": full_dp_result.get("n_sw"),
                },
            }

            trajectories.append(traj_entry)
            rejection_stats["accepted"][case_type] += 1
            bar.n = quota.total()
            bar.set_postfix(trajs=len(trajectories), att=attempt, rg=rejected_geom, rs=rejected_selector)
            bar.refresh()
            _release_python_heap()

            if quota.all_met(selector_cfg):
                break

    # Write output
    reject_stats_dict = _counter_tree_to_dict(rejection_stats)
    meta_extra = {
        "mode": "bspline_simple",
        "n_trajectories": len(trajectories),
        "total_attempts": attempt,
        "rejected_geom": rejected_geom,
        "rejected_dp": rejected_dp,
        "rejected_selector": rejected_selector,
        "rejection_stats": reject_stats_dict,
        "selector_quota": quota.to_dict(),
        "bspline_num_control_points": n_ctrl_choices if len(n_ctrl_choices) > 1 else n_ctrl_choices[0],
        "bspline_degree": degree,
        "bspline_num_waypoints": n_wp,
        "density_sweep_enabled": bool(p.get("density_sweep_enabled")),
        "target_step_xy": target_step_xy,
        "target_step_theta": target_step_theta if target_step_theta > 0.0 else None,
        "control_point_bounds": control_point_bounds,
        "trajectory_bounds": trajectory_bounds,
        "quota_complete": quota.all_met(selector_cfg),
        "start_goal_mode": start_goal_mode,
        "num_fixed_pairs": len(frozen_pairs),
        "attempts_per_pair": attempts_per_pair if _fixed_pair_mode else None,
        "fixed_pairs": [
            {"p0_se2": pair[3].tolist(), "goal_se2": pair[4].tolist()}
            for pair in frozen_pairs
        ],
        "fixed_pair_p0_se2": frozen_pairs[0][3].tolist() if frozen_pairs else None,
        "fixed_pair_goal_se2": frozen_pairs[0][4].tolist() if frozen_pairs else None,
    }
    blob = _make_blob(p, trajectories, fam, gids, meta_extra=meta_extra)
    _write_blob_to_path(outp, blob)
    rejection_stats_path = _write_rejection_stats(outp, {
        "cache_path": str(outp),
        "total_attempts": attempt,
        "accepted": len(trajectories),
        "rejected_geom": rejected_geom,
        "rejected_dp": rejected_dp,
        "rejected_selector": rejected_selector,
        "selector_quota": quota.to_dict(),
        "rejection_stats": reject_stats_dict,
    })

    tag = p.get("job_id") or p.get("data_type")
    print(f"[{tag}] saved {outp}" if tag else f"saved {outp}")
    print(f"[{tag}] rejection_stats {rejection_stats_path}" if tag else f"rejection_stats {rejection_stats_path}")

    if summary_p is not None:
        srows = flatten_v2_for_summary(trajectories)
        save_summary_csv(summary_p, srows, cache_path=str(outp))
        print(f"[{tag}] summary {summary_p}" if tag else f"summary {summary_p}")

    stats_p = compute_and_save_stats(outp, print_to_terminal=True)
    print(f"[{tag}] stats {stats_p}" if tag else f"stats {stats_p}")

    from .visualize_sampling_summary import render_summary
    fig_path = outp.parent / "figures" / f"{outp.stem}_summary.png"
    render_summary(trajectories, fig_path, title=outp.name, meta=blob["meta"])
    print(f"[{tag}] figure {fig_path}" if tag else f"figure {fig_path}")


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------

def run_core(p: Dict[str, Any]) -> None:
    if not p.get("benchmark_enabled") or not p.get("bspline_enabled"):
        raise SystemExit(
            "Only the simple B-spline mode is supported. "
            "Set benchmark.enabled=true and benchmark.bspline.enabled=true in your config."
        )
    run_simple_bspline_core(p)


def run_jobs(flat_list: List[dict]) -> None:
    if not flat_list:
        raise SystemExit("无任务")
    for p in flat_list:
        run_core(p)


def run_from_config_path(
    config_path: str | Path,
    *,
    job_index: int | None = None,
    no_subprocess: bool = False,
    no_merge_parts: bool = False,
    delete_parts_after_merge: bool = False,
) -> None:
    path = Path(config_path).expanduser().resolve()
    if job_index is not None:
        jobs = load_config_file(path, job_index=job_index)
    else:
        jobs = load_config_file(path)

    for j in jobs:
        if no_merge_parts:
            j["merge_parts"] = False
        if delete_parts_after_merge:
            j["delete_parts_after_merge"] = True

    if job_index is None and len(jobs) > 1 and not no_subprocess and read_subprocess_per_job(path):
        extra = ["--no-subprocess-jobs"]
        if no_merge_parts:
            extra.append("--no-merge-parts")
        if delete_parts_after_merge:
            extra.append("--delete-parts-after-merge")
        for i in range(len(jobs)):
            subprocess.run(
                [sys.executable, "-m", "experiment.trajectory_cache",
                 "--config", str(path), "--job-index", str(i), *extra],
                check=True,
            )
        return

    run_jobs(jobs)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main_cli(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="B-spline ideal trajectory cache builder")
    p.add_argument("--config", type=str, default=None,
                   help="JSON config file (object/grasps/env/sampling/benchmark)")
    p.add_argument("--job-index", type=int, default=None,
                   help="Run only the i-th job in config (for subprocess use)")
    p.add_argument("--no-subprocess-jobs", action="store_true",
                   help="Run multiple jobs sequentially in-process")
    p.add_argument("--no-merge-parts", action="store_true",
                   help="Do not merge checkpoint parts into a single .pkl")
    p.add_argument("--delete-parts-after-merge", action="store_true",
                   help="Delete part files after merging")
    args = p.parse_args(argv)
    if args.config is None:
        p.error("--config is required")
    run_from_config_path(
        args.config,
        job_index=args.job_index,
        no_subprocess=args.no_subprocess_jobs,
        no_merge_parts=args.no_merge_parts,
        delete_parts_after_merge=args.delete_parts_after_merge,
    )


if __name__ == "__main__":
    main_cli()
