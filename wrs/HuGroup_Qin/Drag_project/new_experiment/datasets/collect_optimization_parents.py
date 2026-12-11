"""Collect start--goal parents for e04/e05, endpoint-disjoint from common_pool.

Each parent stores a mild hard-pass reference with exact control points.
Parents are identified by endpoint_hash(p0, goal).

Usage:
  cd Drag_project
  PYTHONPATH=. python -m new_experiment.datasets.collect_optimization_parents \\
    --n-parents 120 --seed 99
"""
from __future__ import annotations

import argparse
import pickle
import time
from pathlib import Path

import numpy as np

from new_experiment.common.endpoint_identity import endpoint_hash, endpoint_hash_from_se2
from new_experiment.common.results_io import load_json, write_json
from new_experiment.common.workspace_bounds import (
    EBM_HARD_BOUNDS,
    bounds_meta,
    se2_in_bounds,
    xyrange_tuple,
)
from new_experiment.core.bspline import refine_control_points_by_knot_insertion, resample_once
from new_experiment.datasets.optimization_cohort_utils import common_pool_parent_hashes
from new_experiment.paths import NEW_EXPERIMENT_ROOT, ensure_pythonpath


def _next_opt_index(parents: list[dict]) -> int:
    mx = -1
    for p in parents:
        tid = str(p.get("trajectory_id") or "")
        if tid.startswith("opt_"):
            parts = tid.split("_")
            if len(parts) >= 2 and parts[1].isdigit():
                mx = max(mx, int(parts[1]))
    return mx + 1


def _parse():
    p = argparse.ArgumentParser()
    p.add_argument("--n-parents", type=int, default=120)
    p.add_argument("--seed", type=int, default=99)
    p.add_argument("--n-ctrl", type=int, default=13)
    p.add_argument("--degree", type=int, default=3)
    p.add_argument("--max-pair-attempts", type=int, default=500)
    p.add_argument(
        "--exclude-task-ids",
        default=str(NEW_EXPERIMENT_ROOT / "datasets" / "cache" / "common_pool" / "task_ids.json"),
    )
    p.add_argument(
        "--exclude-cache",
        default=str(
            NEW_EXPERIMENT_ROOT / "trajectory_cache" / "data" / "bspline_near_infeasible_full_bottle_57.pkl"
        ),
    )
    p.add_argument(
        "--output",
        default=str(NEW_EXPERIMENT_ROOT / "datasets" / "cache" / "opt_parents" / "parents.json"),
    )
    p.add_argument(
        "--pickle-out",
        default=str(NEW_EXPERIMENT_ROOT / "datasets" / "cache" / "opt_parents" / "opt_parents.pkl"),
    )
    return p.parse_args()


def main():
    ensure_pythonpath()
    args = _parse()
    from experiment.trajectory_cache.builder import (
        _compute_full_dp_for_traj,
        _release_gmap_q,
        evaluate_trajectory_grasps,
        generate_bspline_trajectory,
        init_wrs,
        real_pose_seq_from_se2,
        sample_bspline_control_points,
        sample_start_goal_task,
        validate_bspline_trajectory,
    )

    excluded = common_pool_parent_hashes(Path(args.exclude_task_ids), Path(args.exclude_cache))
    print(f"[opt-parents] excluded common_pool parents={len(excluded)}", flush=True)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing = []
    seen = set(excluded)
    if out_path.is_file():
        prev = load_json(out_path)
        existing = list(prev.get("parents") or [])
        for p in existing:
            seen.add(p["parent_id"])
        print(f"[opt-parents] resume loaded={len(existing)}", flush=True)

    mesh = "/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/objects/meshes/bottle.stl"
    grasps = "/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Shared_grasp_project/grasps/Bottle/bottle_grasp_57.pickle"
    env_mod = "wrs.HuGroup_Qin.robot_sim.nova2_wrsv3gripper_regrasp_env_without_wall"
    robot, obj, ogr, _, fs = init_wrs(mesh, grasps, env={"env_module": env_mod, "env_class": "nova2_gripper_v3", "robot_kwargs": {"enable_cc": True}})
    gids = list(range(len(ogr._grasp_list)))
    fam = (0, 2, 4)
    tau = 0.3
    xyr = xyrange_tuple("sampling")
    rng = np.random.default_rng(int(args.seed) + len(existing) * 17)
    bounds = dict(EBM_HARD_BOUNDS)
    resample_kw = dict(target_step_xy=0.01, target_step_theta=0.05, min_waypoints=20, max_waypoints=300)
    meta_bounds = bounds_meta()

    parents = list(existing)
    next_idx = _next_opt_index(parents)
    attempts = 0
    t0 = time.perf_counter()
    while len(parents) < int(args.n_parents):
        attempts += 1
        pos0, rot0, sidx, p0_se2, goal_se2 = sample_start_goal_task(
            fs, xyr, rng,
            goal_distance_min=0.3, goal_distance_max=0.8,
            goal_dtheta_min=0.01, goal_dtheta_max=1.0, goal_theta_weight=0.3,
        )
        # Reject OOD goals; never clip endpoints.
        if not se2_in_bounds(np.asarray(p0_se2, dtype=np.float64).reshape(1, 3), bounds):
            continue
        if not se2_in_bounds(np.asarray(goal_se2, dtype=np.float64).reshape(1, 3), bounds):
            continue
        pid_sample = endpoint_hash(p0_se2, goal_se2)
        if pid_sample in seen:
            continue
        # Mild / nearly straight control polygon at a low resolution, then lift.
        n_low = 8
        ctrl_low = sample_bspline_control_points(
            p0_se2, goal_se2, num_control_points=n_low,
            tabletop_bounds=bounds, mode="mild", rng=rng,
        )
        se2_coarse = generate_bspline_trajectory(
            ctrl_low, num_waypoints=31, degree=int(args.degree),
            clamp_endpoints=True, wrap_theta=True,
        )
        if not validate_bspline_trajectory(se2_coarse):
            continue
        if not se2_in_bounds(se2_coarse, bounds):
            continue
        obj.pos = pos0.copy()
        obj.rotmat = rot0.copy()
        pos, rot = real_pose_seq_from_se2(se2_coarse, pos0, rot0)
        gmap = evaluate_trajectory_grasps(robot, obj, ogr, pos, rot, gids, fam, tau, store_q=True)
        full_dp = _compute_full_dp_for_traj("opt_parent", pos, rot, gmap, gids, fam, tau)
        _release_gmap_q(gmap)
        del gmap, pos, rot
        if not (full_dp["success"] and not full_dp["failed_windows"]):
            continue
        ctrl13 = refine_control_points_by_knot_insertion(
            np.asarray(ctrl_low, dtype=np.float64),
            target_n_ctrl=int(args.n_ctrl),
            degree=int(args.degree),
        )
        se2 = resample_once(ctrl13, **resample_kw, degree=int(args.degree)).se2
        if not se2_in_bounds(se2, bounds):
            continue
        # Identity must match the protocol-resampled trajectory endpoints.
        pid = endpoint_hash_from_se2(se2)
        if pid in seen:
            continue
        # Re-check protocol-resampled trajectory with Full-DP once.
        pos, rot = real_pose_seq_from_se2(se2, pos0, rot0)
        gmap = evaluate_trajectory_grasps(robot, obj, ogr, pos, rot, gids, fam, tau, store_q=True)
        full_dp2 = _compute_full_dp_for_traj("opt_parent13", pos, rot, gmap, gids, fam, tau)
        if not (full_dp2["success"] and not full_dp2["failed_windows"]):
            _release_gmap_q(gmap)
            del gmap, pos, rot
            continue
        # Keep grasp keys for task_payload; drop heavy Q to save disk.
        grasps_lite = {
            int(gid): {
                "steps_ok": np.asarray(gdata.get("steps_ok"), dtype=bool).tolist()
                if gdata.get("steps_ok") is not None else None,
            }
            for gid, gdata in gmap.items()
        }
        _release_gmap_q(gmap)
        del gmap
        tid = f"opt_{next_idx:05d}_{pid}"
        next_idx += 1
        parent = {
            "trajectory_id": tid,
            "parent_id": pid,
            "case_type": "feasible_trajectory",
            "control_points": ctrl13.tolist(),
            "se2": np.asarray(se2, dtype=np.float64).tolist(),
            "pos": np.asarray(pos, dtype=np.float64).tolist(),
            "rotmat": np.asarray(rot, dtype=np.float64).tolist(),
            "grasps": grasps_lite,
            "pos0": np.asarray(pos0, dtype=np.float64).tolist(),
            "rot0": np.asarray(rot0, dtype=np.float64).tolist(),
            "stable_idx": int(sidx) if sidx is not None else None,
            "meta": {
                "p0_se2": np.asarray(p0_se2, dtype=np.float64).tolist(),
                "goal_se2": np.asarray(goal_se2, dtype=np.float64).tolist(),
                "pid_sample": pid_sample,
                "source": "collect_optimization_parents",
                "n_ctrl": int(args.n_ctrl),
                **meta_bounds,
            },
        }
        del pos, rot
        parents.append(parent)
        seen.add(pid)
        write_json(out_path, {
            "n_parents": len(parents),
            "seed": int(args.seed),
            "excluded_common_pool_parents": sorted(excluded),
            **meta_bounds,
            "parents": parents,
        })
        # Incremental pickle so builders can resume mid-collection.
        _write_pkl(Path(args.pickle_out), parents, excluded, int(args.seed))
        dt = time.perf_counter() - t0
        print(
            f"[opt-parents] accept {len(parents)}/{args.n_parents} "
            f"pid={pid} attempts={attempts} elapsed={dt/60:.1f}m",
            flush=True,
        )

    _write_pkl(Path(args.pickle_out), parents, excluded, int(args.seed))
    print(f"[opt-parents] done n={len(parents)} json={out_path} pkl={args.pickle_out}", flush=True)


def _write_pkl(pkl_path: Path, parents: list, excluded: set, seed: int) -> None:
    trs = []
    for p in parents:
        trs.append({
            "trajectory_id": p["trajectory_id"],
            "case_type": "feasible_trajectory",
            "traj_type": "bspline",
            "se2": p["se2"],
            "control_points": p["control_points"],
            "pos": p["pos"],
            "rotmat": p["rotmat"],
            "grasps": p["grasps"],
            "full_dp": {"success": True, "failed_windows": []},
            "meta": p["meta"],
            "n_pos": len(p["se2"]),
            "stable_idx": p.get("stable_idx"),
            "start_goal_id": p["parent_id"],
        })
    pkl = {
        "version": 2,
        "trajectories": trs,
        "meta": {
            "source": "collect_optimization_parents",
            "n_parents": len(parents),
            "seed": seed,
            "excluded_common_pool_parents": sorted(excluded),
        },
    }
    pkl_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = pkl_path.with_suffix(".tmp.pkl")
    with tmp.open("wb") as f:
        pickle.dump(pkl, f)
    tmp.replace(pkl_path)


if __name__ == "__main__":
    main()
