"""E8 / paper Exp.6: downstream planning + J_shgdp comparison."""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from new_experiment.common.config import load_config
from new_experiment.common.resume import JsonlResume
from new_experiment.common.results_io import annotate_row, load_json, write_csv, write_json, write_parquet
from new_experiment.common.schema import E08_COLUMNS
from new_experiment.core.cstar1_skeletons import CStar1Skeleton, enumerate_cstar1_skeletons
from new_experiment.core.cstar2_skeletons import CStar2Skeleton, enumerate_cstar2_skeletons
from new_experiment.core.mode_index import ModeIndex
from new_experiment.core.release_planner import (
    OPEN_JAW,
    arm_time,
    check_dense_drag_segment,
    plan_home_bracket,
    plan_release_motion,
    resolve_mode_joint,
)
from new_experiment.paths import DRAG_PROJECT_ROOT, NEW_EXPERIMENT_ROOT, ensure_pythonpath
from new_experiment.ral_v2.grasp_manifest import load_grasp_manifest, subset_indices
from new_experiment.ral_v2.straight_bank import slice_mode_masks


def extract_top_p_skeletons(
    skeletons: Sequence[CStar1Skeleton],
    p: int,
    *,
    rng: np.random.Generator,
    kind: str | None = None,
) -> list[CStar1Skeleton]:
    pool = [s for s in skeletons if kind is None or s.kind == kind]
    if not pool:
        return []
    order = np.arange(len(pool))
    rng.shuffle(order)
    return [pool[int(i)] for i in order[: max(int(p), 0)]]


def extract_top_p_paths(hres, p: int) -> list[list[int]]:
    """Legacy helper: Viterbi best path only."""
    if hres is None or not getattr(hres, "hard_pass", False):
        return []
    if hres.best_path is None:
        return []
    return [list(hres.best_path)][: max(int(p), 0)]


def plan_release_skeleton(
    *,
    robot,
    planner,
    obj_cmodel,
    grasp_by_id: dict,
    grasp_ids: list[int],
    pos_seq: np.ndarray,
    rot_seq: np.ndarray,
    skeleton: CStar1Skeleton,
    mode_index: ModeIndex,
    skip_dense_drag: bool = False,
    rrt_max_time: float = 30.0,
    tau_joint: float = 0.3,
    lin_distance: float = 0.07,
    with_home: bool = False,
) -> dict[str, Any]:
    """Plan one C*=1 skeleton end-to-end."""
    t0 = time.perf_counter()
    l = int(skeleton.layer)
    g_src = grasp_ids[skeleton.g_src]
    g_dst = grasp_ids[skeleton.g_dst]
    grasp_src = grasp_by_id[int(g_src)]
    grasp_dst = grasp_by_id[int(g_dst)]

    j_src = resolve_mode_joint(
        robot, obj_cmodel, grasp_src, pos_seq[l], rot_seq[l], skeleton.fam_src,
    )
    if j_src is None:
        return {
            "success": False,
            "release_success": False,
            "failure_type": "ik_src_missing",
            "n_attempts": 1,
            "planning_time_s": time.perf_counter() - t0,
        }
    j_dst = resolve_mode_joint(
        robot, obj_cmodel, grasp_dst, pos_seq[l], rot_seq[l], skeleton.fam_dst,
    )
    if j_dst is None:
        return {
            "success": False,
            "release_success": False,
            "failure_type": "ik_dst_missing",
            "n_attempts": 1,
            "planning_time_s": time.perf_counter() - t0,
        }

    L_drag0 = 0.0
    jv0 = []
    j_start = j_src
    if not skip_dense_drag and l > 0:
        j0 = resolve_mode_joint(
            robot, obj_cmodel, grasp_src, pos_seq[0], rot_seq[0], skeleton.fam_src,
        )
        if j0 is None:
            return {
                "success": False,
                "release_success": False,
                "failure_type": "dense_drag_src_start_ik",
                "n_attempts": 1,
                "planning_time_s": time.perf_counter() - t0,
            }
        drag0 = check_dense_drag_segment(
            robot, obj_cmodel, grasp_src, pos_seq[: l + 1], rot_seq[: l + 1], j0,
            tau_joint=tau_joint,
        )
        if not drag0["success"]:
            return {
                "success": False,
                "release_success": False,
                "failure_type": drag0["failure_type"],
                "n_attempts": 1,
                "planning_time_s": time.perf_counter() - t0,
            }
        L_drag0 = float(drag0["L_drag"])
        jv0 = drag0["jv_list"]
        j_start = j0

    obj_cmodel.pos = pos_seq[l].copy()
    obj_cmodel.rotmat = rot_seq[l].copy()
    rel = plan_release_motion(
        planner, robot, j_src, j_dst, obj_cmodel,
        depart_ee_values=OPEN_JAW,
        approach_ee_values=OPEN_JAW,
        depart_distance=lin_distance,
        approach_distance=lin_distance,
        max_time=rrt_max_time,
    )
    if not rel["success"]:
        return {
            "success": False,
            "release_success": False,
            "failure_type": rel["failure_type"],
            "n_attempts": 1,
            "planning_time_s": time.perf_counter() - t0,
            "stage_times": rel.get("stage_times"),
        }

    L_drag1 = 0.0
    jv1 = []
    j_end = j_dst
    if not skip_dense_drag and l < len(pos_seq) - 1:
        drag1 = check_dense_drag_segment(
            robot, obj_cmodel, grasp_dst, pos_seq[l:], rot_seq[l:], j_dst,
            tau_joint=tau_joint,
        )
        if not drag1["success"]:
            return {
                "success": False,
                "release_success": True,
                "failure_type": drag1["failure_type"],
                "n_attempts": 1,
                "planning_time_s": time.perf_counter() - t0,
            }
        L_drag1 = float(drag1["L_drag"])
        jv1 = drag1["jv_list"]
        j_end = drag1["end_jnv"]

    if with_home:
        home = plan_home_bracket(
            planner, robot, obj_cmodel, j_start, j_end,
            pos_seq[0], rot_seq[0], pos_seq[-1], rot_seq[-1],
            distance=lin_distance, max_time=rrt_max_time,
        )
        if not home["success"]:
            return {
                "success": False,
                "release_success": True,
                "failure_type": home["failure_type"],
                "n_attempts": 1,
                "planning_time_s": time.perf_counter() - t0,
                "start_jnv": j_start,
                "end_jnv": j_end,
            }

    quality = {
        k: rel.get(k)
        for k in (
            "L_rel", "L_depart", "L_rrt", "L_approach",
            "n_waypoints", "rrt_direct", "rrt_detour",
        )
    }
    t_drag = arm_time(jv0) + arm_time(jv1)
    t_rel = float(rel["t_rel"])
    t_rel_lb = float(rel["t_rel_lb"])
    quality["L_drag0"] = float(L_drag0)
    quality["L_drag1"] = float(L_drag1)
    quality["L_drag"] = float(L_drag0) + float(L_drag1)
    quality["L_full"] = float(L_drag0) + float(rel["L_rel"]) + float(L_drag1)
    quality["L_rel_lb"] = float(rel["L_depart"]) + float(rel["rrt_direct"]) + float(rel["L_approach"])
    quality["t_drag"] = t_drag
    quality["t_rel"] = t_rel
    quality["t_rel_lb"] = t_rel_lb
    quality["t_arm"] = t_drag + t_rel
    quality["t_arm_lb"] = t_drag + t_rel_lb
    quality["n_grip"] = 2
    return {
        "success": True,
        "release_success": True,
        "failure_type": None,
        "n_attempts": 1,
        "planning_time_s": time.perf_counter() - t0,
        "path_len": len(rel["jv_list"] or []),
        "stage_times": rel.get("stage_times"),
        "start_jnv": j_start,
        "end_jnv": j_end,
        **quality,
    }


def plan_cstar2_skeleton(**kwargs) -> dict[str, Any]:
    """Plan three drag segments connected by exactly two release motions.

    Carry each segment's terminal joint configuration into its release. A
    single-release end-to-end planner cannot validate either hop in isolation:
    the middle mode need only reach the second release, not the global goal.
    """
    skeleton: CStar2Skeleton = kwargs.pop("skeleton")
    with_home = bool(kwargs.pop("with_home", False))
    skip_dense = bool(kwargs.pop("skip_dense_drag", False))
    t0 = time.perf_counter()
    pos, rot = np.asarray(kwargs["pos_seq"]), np.asarray(kwargs["rot_seq"])
    h1, h2 = skeleton.hop1, skeleton.hop2
    if not (0 < h1.layer < h2.layer < len(pos) - 1):
        raise ValueError("two releases must occur at ordered interior waypoints")
    if h1.u_dst != h2.u_src or (h1.g_dst, h1.fam_dst) != (h2.g_src, h2.fam_src):
        raise ValueError("the two releases must share the middle grasp/IK mode")
    robot, planner, obj = kwargs["robot"], kwargs["planner"], kwargs["obj_cmodel"]
    gids, gmap = kwargs["grasp_ids"], kwargs["grasp_by_id"]
    tau = float(kwargs.get("tau_joint", 0.3))
    distance = float(kwargs.get("lin_distance", 0.07))
    max_time = float(kwargs.get("rrt_max_time", 30.0))
    drags, releases = [], []

    def fail(stage, reason):
        return {
            "success": False,
            "release_success": len(releases) == 2,
            "completed_releases": len(releases),
            "failure_stage": stage,
            "failure_type": reason,
            "n_attempts": 1,
            "planning_time_s": time.perf_counter() - t0,
        }

    def grasp(g):
        return gmap[int(gids[g])]

    q = resolve_mode_joint(robot, obj, grasp(h1.g_src), pos[0], rot[0], h1.fam_src)
    if q is None:
        return fail("drag_prefix", "initial_ik_missing")
    q_start = np.asarray(q).copy()

    def drag_segment(g, family, lo, hi, seed):
        if skip_dense:
            end = resolve_mode_joint(robot, obj, grasp(g), pos[hi], rot[hi], family)
            return {"success": end is not None, "end_jnv": end, "L_drag": 0.0,
                    "jv_list": [], "failure_type": "segment_end_ik_missing" if end is None else None}
        return check_dense_drag_segment(
            robot, obj, grasp(g), pos[lo:hi + 1], rot[lo:hi + 1], seed,
            tau_joint=tau,
        )

    lo = 0
    for number, hop in enumerate((h1, h2), 1):
        stage = "drag_prefix" if number == 1 else "drag_middle"
        drag = drag_segment(hop.g_src, hop.fam_src, lo, hop.layer, q)
        if not drag.get("success"):
            return fail(stage, drag.get("failure_type") or "dense_drag_fail")
        drags.append(drag)
        q_src = np.asarray(drag["end_jnv"])
        q_dst = resolve_mode_joint(
            robot, obj, grasp(hop.g_dst), pos[hop.layer], rot[hop.layer], hop.fam_dst,
        )
        if q_dst is None:
            return fail(f"release_{number}", "ik_dst_missing")
        obj.pos, obj.rotmat = pos[hop.layer].copy(), rot[hop.layer].copy()
        rel = plan_release_motion(
            planner, robot, q_src, q_dst, obj,
            depart_ee_values=OPEN_JAW, approach_ee_values=OPEN_JAW,
            depart_distance=distance, approach_distance=distance, max_time=max_time,
        )
        if not rel.get("success"):
            return fail(f"release_{number}", rel.get("failure_type") or "release_fail")
        releases.append(rel)
        q, lo = np.asarray(q_dst), hop.layer

    tail = drag_segment(h2.g_dst, h2.fam_dst, lo, len(pos) - 1, q)
    if not tail.get("success"):
        return fail("drag_suffix", tail.get("failure_type") or "dense_drag_fail")
    drags.append(tail)
    q_end = np.asarray(tail["end_jnv"])
    if with_home:
        home = plan_home_bracket(
            planner, robot, obj, q_start, q_end,
            pos[0], rot[0], pos[-1], rot[-1],
            distance=distance, max_time=max_time,
        )
        if not home["success"]:
            return fail("home", home["failure_type"])
    quality = {
        k: sum(float(r.get(k) or 0.0) for r in releases)
        for k in ("L_rel", "L_depart", "L_rrt", "L_approach", "rrt_direct", "t_rel", "t_rel_lb")
    }
    quality["L_drag0"], quality["L_drag_middle"], quality["L_drag1"] = [float(d["L_drag"]) for d in drags]
    quality["L_drag"] = sum(float(d["L_drag"]) for d in drags)
    quality["L_full"] = quality["L_drag"] + quality["L_rel"]
    quality["L_rel_lb"] = quality["L_depart"] + quality["rrt_direct"] + quality["L_approach"]
    quality["t_drag"] = sum(arm_time(d["jv_list"]) for d in drags)
    quality["t_arm"] = quality["t_drag"] + quality["t_rel"]
    quality["t_arm_lb"] = quality["t_drag"] + quality["t_rel_lb"]
    quality["n_grip"] = 4
    return {
        "success": True,
        "release_success": True,
        "completed_releases": 2,
        "failure_stage": None,
        "failure_type": None,
        "n_attempts": 1,
        "planning_time_s": time.perf_counter() - t0,
        "start_jnv": q_start,
        "end_jnv": q_end,
        **quality,
    }


def success_curve_skeletons(
    *,
    skeletons: list[CStar1Skeleton],
    p_sweep: Sequence[int],
    rng: np.random.Generator,
    kind: str,
    plan_one,
    max_scan: int | None = None,
) -> dict[int, dict[str, Any]]:
    """One shuffled scan; Success@P derived from first-success attempt index.

    Mask/live mismatches (``ik_*_missing``) do not consume the attempt budget.
    RRT stochasticity cannot create Success@1 > Success@5 because larger P
    reuses the same attempt prefix.
    """
    p_sorted = sorted({int(p) for p in p_sweep})
    p_max = p_sorted[-1] if p_sorted else 0
    empty = {
        "success_at_p": False,
        "release_success_at_p": False,
        "n_attempts": 0,
        "planning_time_s": 0.0,
        "failure_stage": "no_skeleton",
    }
    pool = [s for s in skeletons if kind is None or s.kind == kind]
    if not pool or p_max <= 0:
        return {p: dict(empty) for p in p_sorted}

    order = np.arange(len(pool))
    rng.shuffle(order)
    scan_cap = int(max_scan) if max_scan is not None else len(pool)
    attempts = 0
    t_sum = 0.0
    last_fail = "no_realizable_skeleton"
    first_success_attempt = None
    scanned = 0
    for idx in order:
        if scanned >= scan_cap or attempts >= p_max:
            break
        scanned += 1
        out = plan_one(pool[int(idx)])
        t_sum += float(out.get("planning_time_s") or 0.0)
        ft = out.get("failure_type")
        if ft in ("ik_src_missing", "ik_dst_missing"):
            continue
        attempts += 1
        if out.get("success"):
            first_success_attempt = attempts
            last_fail = None
            break
        if out.get("release_success"):
            last_fail = ft or "downstream_drag_failure"
        else:
            last_fail = ft or "downstream_release_failure"

    out_map = {}
    for p in p_sorted:
        ok = first_success_attempt is not None and first_success_attempt <= p
        out_map[p] = {
            "success_at_p": bool(ok),
            "release_success_at_p": bool(ok),
            "n_attempts": int(first_success_attempt) if ok else int(min(attempts, p)),
            "planning_time_s": float(t_sum),
            "failure_stage": None if ok else (last_fail if attempts else "no_realizable_skeleton"),
        }
    return out_map


def success_at_p_skeletons(
    *,
    skeletons: list[CStar1Skeleton],
    p: int,
    rng: np.random.Generator,
    kind: str,
    plan_one,
    max_scan: int | None = None,
) -> dict[str, Any]:
    return success_curve_skeletons(
        skeletons=skeletons,
        p_sweep=[int(p)],
        rng=rng,
        kind=kind,
        plan_one=plan_one,
        max_scan=max_scan,
    )[int(p)]


def _percentile_pick(cands: list[dict], q: float) -> dict | None:
    if not cands:
        return None
    ranked = sorted(cands, key=lambda c: float(c["j_shgdp"]))
    if len(ranked) == 1:
        return ranked[0]
    idx = int(round(q * (len(ranked) - 1)))
    return ranked[idx]


def equal_cstar_candidates(
    candidates: list[dict],
    *,
    grasp_subset: str,
    action_type: str,
    c_star: float = 1.0,
) -> list[dict]:
    """Candidates with the requested C* and at least one matching skeleton."""
    c_star = float(c_star)
    pool = []
    for c in candidates:
        ss = (c.get("subset_scores") or {}).get(grasp_subset)
        if ss is None or float(ss.get("c_star", "inf")) != c_star:
            continue
        stats = (c.get("skeleton_stats") or {}).get(grasp_subset) or {}
        if action_type == "release":
            key = "n_skel_total"
        elif action_type == "regrasp":
            key = "n_skel_regrasp"
        else:
            key = "n_skel_ik_switch"
        if int(stats.get(key, 0)) <= 0:
            continue
        pool.append({
            **c,
            "j_shgdp": float(ss["j_shgdp"]),
            "c_star": c_star,
        })
    return pool


def select_groups_for_task(
    candidates: list[dict],
    *,
    grasp_subset: str,
    action_type: str,
    rng: np.random.Generator,
    c_star: float = 1.0,
) -> dict[str, dict]:
    """Build comparison groups among equal-C* candidates with matching skeleton type."""
    c_star = float(c_star)
    tag = "C1" if c_star == 1.0 else f"C{int(c_star)}"
    pool = equal_cstar_candidates(
        candidates,
        grasp_subset=grasp_subset,
        action_type=action_type,
        c_star=c_star,
    )
    if len(pool) < 1:
        return {}

    def _n_skel(c):
        stats = (c.get("skeleton_stats") or {}).get(grasp_subset) or {}
        if action_type == "release":
            key = "n_skel_total"
        elif action_type == "regrasp":
            key = "n_skel_regrasp"
        else:
            key = "n_skel_ik_switch"
        return int(stats.get(key, 0))

    max_w = max(pool, key=lambda c: (_n_skel(c), -float(c["j_shgdp"])))
    out = {
        f"Min-J-{tag}": min(pool, key=lambda c: c["j_shgdp"]),
        f"Max-J-{tag}": max(pool, key=lambda c: c["j_shgdp"]),
        f"Random-{tag}": pool[int(rng.integers(0, len(pool)))],
        f"Max-W{int(c_star)}": max_w,
        "P10": _percentile_pick(pool, 0.10),
        "P50": _percentile_pick(pool, 0.50),
        "P90": _percentile_pick(pool, 0.90),
    }
    # keep legacy key for C*=1 callers/tests
    if int(c_star) == 1:
        out["Max-W1"] = max_w
    return {k: v for k, v in out.items() if v is not None}


def _load_robot_env(object_id: str):
    import pickle
    import sys
    from new_experiment.ral_v2.objects import EXTRA_OBJECT_SPECS, get_object

    wrs_root = str(DRAG_PROJECT_ROOT.parents[2])  # .../Desktop/wrs
    if wrs_root not in sys.path:
        sys.path.insert(0, wrs_root)
    data_col = str(DRAG_PROJECT_ROOT / "data_collection")
    if data_col not in sys.path:
        sys.path.insert(0, data_col)

    import wrs.basis.robot_math as rm
    import wrs.modeling.collision_model as mcm
    from wrs.HuGroup_Qin.Shared_grasp_project.util.anime_show_shared_grasp_trajectory import (
        PickPlacePlannerFromModel,
    )

    spec = get_object(object_id)
    if object_id in EXTRA_OBJECT_SPECS:
        from wrs.HuGroup_Qin.robot_sim.nova2_wrsv3gripper_drag_env_with_wall import nova2_gripper_v3
        robot = nova2_gripper_v3(enable_cc=True)
        if object_id == "big_box":
            robot._drag_home = np.array([0.32, 40.21, -82.64, -50.25, 89.32, -80.69]) * np.pi / 180
        else:
            robot._drag_home = np.array([-85.4140 + 180, 23.6925, -98.4057, -15.7708, 92.7166, 13.5423]) * np.pi / 180
        robot.home_conf = robot._drag_home.copy()
        robot.goto_home_conf()
    else:
        from wrs.HuGroup_Qin.robot_sim.nova2_wrsv3gripper_regrasp_env_without_wall import nova2_gripper_v3
        robot = nova2_gripper_v3(enable_cc=True)
        init_jnv = np.array([-90, -18.1839, 136.3675, -28.1078, -90.09, -350.7043]) * np.pi / 180
        robot._drag_home = init_jnv.copy()
        robot.goto_given_conf(jnt_values=init_jnv)
    obj_cmodel = mcm.CollisionModel(initor=str(spec.mesh_path))
    obj_cmodel.alpha = 0.3
    with open(spec.grasp_fps40_path, "rb") as f:
        gc = pickle.load(f)
    grasps = list(gc._grasp_list)
    grasp_by_id = {i: grasps[i] for i in range(len(grasps))}
    planner = PickPlacePlannerFromModel(robot)
    return robot, planner, obj_cmodel, grasp_by_id, rm


def _pose_seq_from_task(task: dict, se2: np.ndarray, rm):
    from experiment.pipelines.core.shared import real_pose_seq_from_se2_torch
    import torch

    pos0 = torch.as_tensor(task["pos0"], dtype=torch.float32)
    rot0 = torch.as_tensor(task["rot0"], dtype=torch.float32)
    pos, rot = real_pose_seq_from_se2_torch(torch.as_tensor(se2, dtype=torch.float32), pos0, rot0)
    return pos.detach().cpu().numpy().astype(np.float64), rot.detach().cpu().numpy().astype(np.float64)


def _parse():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(NEW_EXPERIMENT_ROOT / "configs" / "experiment_ral_v2_bottle.yaml"))
    p.add_argument("--mode", choices=("zero_release_validation", "breadth", "breadth_offline"), required=True)
    p.add_argument("--pool", default=None, help="E08 pool dir with tasks.json")
    p.add_argument("--tasks", default=None)
    p.add_argument("--output", default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--grasp-subsets", default="G10,G20,G40")
    p.add_argument("--action-types", default="regrasp,ik_switch")
    p.add_argument("--max-tasks", type=int, default=None)
    p.add_argument("--rrt-max-time", type=float, default=20.0)
    p.add_argument("--skip-dense-drag", action="store_true")
    p.add_argument("--groups", default="Min-J-C1,Random-C1,P10,P50,P90")
    p.add_argument("--c-star", type=float, default=1.0)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--max-new-tasks", type=int, default=4, help="recycle process after N new tasks (0=no recycle)")
    p.add_argument("--reload-robot-every", type=int, default=1, help="reload robot env every N tasks")
    return p.parse_args()


def _run_zero_release(cfg, tasks_path: Path, out_dir: Path, seed: int):
    blob = load_json(tasks_path) if tasks_path.exists() else {"tasks": []}
    tasks = blob.get("tasks") or blob.get("calibration") or []
    rows = []
    for spec in tasks:
        tid = spec["task_id"]
        rows.append(annotate_row({
            "experiment_id": "e08",
            "object_id": "bottle",
            "task_id": tid,
            "split": "zero_release",
            "seed": seed,
            "method": "unchanged_terminal",
            "lambda_eval": cfg.graph.lambda_eval,
            "initial_hard_pass": True,
            "final_hard_pass": True,
            "initial_c_star": 0.0,
            "final_c_star": 0.0,
            "failure_reason": "planner_not_wired",
        }, config_hash=cfg.config_hash) | {
            "dense_drag_success": None,
            "robot_success": None,
            "observed_release_count": None,
        })
    write_parquet(out_dir / "e08_zero_release_rows.parquet", rows, E08_COLUMNS)
    write_csv(out_dir / "e08_zero_release_rows.csv", rows, E08_COLUMNS)
    write_json(out_dir / "e08_zero_release_summary.json", {
        "n_tasks": len(tasks),
        "status": "skeleton_only",
        "config_hash": cfg.config_hash,
    })
    print(f"[e08/zero] skeleton n={len(tasks)} -> {out_dir}")


def _iter_pool_tasks(pool_dir: Path) -> list[dict]:
    blob = load_json(pool_dir / "tasks.json")
    return list(blob.get("tasks") or [])


def _flush_breadth(out_dir: Path, rows: list[dict], *, n_tasks: int, p_sweep, live: bool, cfg, recycled: bool):
    write_parquet(out_dir / "e08_breadth_rows.parquet", rows, E08_COLUMNS)
    write_csv(out_dir / "e08_breadth_rows.csv", rows, E08_COLUMNS)
    write_json(out_dir / "e08_breadth_summary.json", {
        "n_tasks": n_tasks,
        "n_rows": len(rows),
        "P_sweep": p_sweep,
        "live": live,
        "status": "live" if live else "offline_structural",
        "recycled": recycled,
        "config_hash": cfg.config_hash,
    })
    print(f"[e08/breadth] rows={len(rows)} live={live} recycled={recycled} -> {out_dir}", flush=True)


def _run_breadth(cfg, pool_dir: Path, out_dir: Path, seed: int, args, *, live: bool):
    import gc

    p_sweep = [int(x) for x in cfg.e8.get("P_sweep", [1, 3, 5, 10])]
    subsets = [s.strip() for s in args.grasp_subsets.split(",") if s.strip()]
    actions = [s.strip() for s in args.action_types.split(",") if s.strip()]
    groups_keep = {s.strip() for s in args.groups.split(",") if s.strip()}
    c_star = float(args.c_star)
    tasks = _iter_pool_tasks(pool_dir)
    if args.max_tasks is not None:
        tasks = tasks[: int(args.max_tasks)]

    object_id = tasks[0]["object_id"] if tasks else "bottle"
    manifest = load_grasp_manifest(object_id)
    master = list(manifest["master_indices"])
    robot = planner = obj_cmodel = grasp_by_id = rm = None
    if live:
        robot, planner, obj_cmodel, grasp_by_id, rm = _load_robot_env(object_id)

    resume_h = JsonlResume(
        out_dir / "e08_breadth_rows.jsonl",
        ("task_id", "grasp_subset", "action_type", "method"),
        config_hash=cfg.config_hash,
        resume=bool(args.resume),
    )
    n_new = 0
    n_done_tasks = 0
    reload_every = max(1, int(args.reload_robot_every))
    max_new = int(args.max_new_tasks or 0)

    for task in tasks:
        eid = task["endpoint_id"]
        npz = dict(np.load(task["mask_npz"], allow_pickle=False))
        from experiment.ik_branch import require_branch_convention
        require_branch_convention(npz, task["mask_npz"])
        valid40 = np.asarray(npz["valid"], dtype=bool)
        drag40 = np.asarray(npz["drag_valid"], dtype=bool)
        task_new = False
        for subset in subsets:
            idxs = subset_indices(manifest, subset)
            v, d = slice_mode_masks(valid40, drag40, master, idxs)
            mi = ModeIndex(num_grasps=len(idxs), num_families=8)
            for action in actions:
                group_rng = np.random.default_rng(
                    abs(hash((seed, eid, subset, action, "groups"))) % (2**32 - 1)
                )
                groups = select_groups_for_task(
                    task["candidates"], grasp_subset=subset, action_type=action,
                    rng=group_rng, c_star=c_star,
                )
                groups = {k: v for k, v in groups.items() if k in groups_keep}
                for gname, cand in groups.items():
                    if resume_h.has(eid, subset, action, gname):
                        continue
                    se2 = np.asarray(cand["se2"], dtype=np.float64)
                    if cand["traj_type"] == "straight":
                        cv, cd = v, d
                    elif cand.get("mask_npz"):
                        cnpz = dict(np.load(cand["mask_npz"], allow_pickle=False))
                        cv, cd = slice_mode_masks(
                            np.asarray(cnpz["valid"], dtype=bool),
                            np.asarray(cnpz["drag_valid"], dtype=bool),
                            master,
                            idxs,
                        )
                    else:
                        cv = cd = None
                    if c_star == 2.0:
                        if cv is None:
                            continue
                        sk_list = enumerate_cstar2_skeletons(cv, cd, mi, kinds=(action,), max_skeletons=120)
                    elif cand["traj_type"] == "straight":
                        sk_list = enumerate_cstar1_skeletons(v, d, mi, kinds=(action,))
                    elif cv is not None:
                        sk_list = enumerate_cstar1_skeletons(cv, cd, mi, kinds=(action,))
                    else:
                        sk_list = [
                            CStar1Skeleton(**s)
                            for s in ((cand.get("skeleton_stats") or {}).get(subset) or {}).get("skeletons") or []
                            if s.get("kind") == action
                        ]
                    ss = cand["subset_scores"][subset]
                    n_skel = sum(1 for s in sk_list if s.kind == action)
                    rng = np.random.default_rng(
                        abs(hash((seed, eid, subset, action, cand["candidate_id"], "skel")))
                        % (2**32 - 1)
                    )
                    if live:
                        pos_seq, rot_seq = _pose_seq_from_task(task, se2, rm)

                        def plan_one(sk, _pos=pos_seq, _rot=rot_seq):
                            fn = plan_cstar2_skeleton if c_star == 2.0 else plan_release_skeleton
                            return fn(
                                robot=robot,
                                planner=planner,
                                obj_cmodel=obj_cmodel,
                                grasp_by_id=grasp_by_id,
                                grasp_ids=idxs,
                                pos_seq=_pos,
                                rot_seq=_rot,
                                skeleton=sk,
                                mode_index=mi,
                                skip_dense_drag=bool(args.skip_dense_drag),
                                rrt_max_time=float(args.rrt_max_time),
                                tau_joint=float(np.deg2rad(cfg.graph.tau_joint_deg)),
                            )

                        metrics_by_p = success_curve_skeletons(
                            skeletons=sk_list,
                            p_sweep=p_sweep,
                            rng=rng,
                            kind=action,
                            plan_one=plan_one,
                            max_scan=max(40, 10 * max(p_sweep)),
                        )
                    else:
                        metrics_by_p = {
                            int(p): {
                                "success_at_p": bool(n_skel >= 1),
                                "release_success_at_p": bool(n_skel >= 1),
                                "n_attempts": 1 if n_skel >= 1 else 0,
                                "planning_time_s": 0.0,
                                "failure_stage": None if n_skel >= 1 else "no_skeleton",
                            }
                            for p in p_sweep
                        }
                    batch = []
                    for p in p_sweep:
                        metrics = metrics_by_p[int(p)]
                        batch.append(annotate_row({
                            "experiment_id": "e08",
                            "object_id": object_id,
                            "endpoint_id": eid,
                            "task_id": eid,
                            "split": task.get("split", "breadth"),
                            "seed": seed,
                            "method": gname,
                            "lambda_eval": cfg.graph.lambda_eval,
                            "K": len(idxs),
                            "initial_c_star": c_star,
                            "initial_j_shgdp": float(ss["j_shgdp"]),
                            "initial_n_regrasp": ss.get("n_rg_star"),
                            "initial_n_switch": ss.get("n_sw_star"),
                            "downstream_success": metrics["success_at_p"],
                            "num_downstream_attempts": metrics["n_attempts"],
                            "failure_reason": metrics["failure_stage"],
                        }, config_hash=cfg.config_hash, protocol_version="ral_v2_e08") | {
                            "grasp_subset": subset,
                            "action_type": action,
                            "j_shgdp_group": gname,
                            "candidate_id": cand["candidate_id"],
                            "traj_type": cand["traj_type"],
                            "P": p,
                            "success_at_p": metrics["success_at_p"],
                            "release_success_at_p": metrics["release_success_at_p"],
                            "n_attempts": metrics["n_attempts"],
                            "n_skel_total": n_skel,
                            "planning_time_s": metrics["planning_time_s"],
                            "failure_stage": metrics["failure_stage"],
                        })
                    resume_h.commit_many(batch)
                    task_new = True
                    del sk_list, metrics_by_p, batch
                    gc.collect()
        n_done_tasks += 1
        if task_new:
            n_new += 1
            print(f"[e08/breadth] task {n_done_tasks}/{len(tasks)} new={n_new} rows={len(resume_h.rows)}", flush=True)
        if live and n_done_tasks % reload_every == 0:
            robot = planner = obj_cmodel = grasp_by_id = rm = None
            gc.collect()
            robot, planner, obj_cmodel, grasp_by_id, rm = _load_robot_env(object_id)
        if live and max_new > 0 and n_new >= max_new:
            _flush_breadth(out_dir, resume_h.rows, n_tasks=len(tasks), p_sweep=p_sweep, live=live, cfg=cfg, recycled=True)
            raise SystemExit(75)

    _flush_breadth(out_dir, resume_h.rows, n_tasks=len(tasks), p_sweep=p_sweep, live=live, cfg=cfg, recycled=False)


def main():
    ensure_pythonpath()
    args = _parse()
    cfg = load_config(args.config)
    seed = int(cfg.seed if args.seed is None else args.seed)
    out_dir = Path(args.output) if args.output else (
        NEW_EXPERIMENT_ROOT / "experiments" / "e08_downstream_robot" / "results"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "zero_release_validation":
        tasks_path = Path(args.tasks) if args.tasks else NEW_EXPERIMENT_ROOT / "datasets" / "cache" / "zero_release_cohort.json"
        _run_zero_release(cfg, tasks_path, out_dir, seed)
    else:
        pool = Path(args.pool) if args.pool else DRAG_PROJECT_ROOT / "ral_v2" / "bottle" / "e08_pool"
        live = args.mode == "breadth"
        _run_breadth(cfg, pool, out_dir, seed, args, live=live)


if __name__ == "__main__":
    main()
