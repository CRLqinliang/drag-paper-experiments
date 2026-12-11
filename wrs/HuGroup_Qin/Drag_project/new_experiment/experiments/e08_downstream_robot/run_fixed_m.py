"""E08 mechanism study: fixed-budget, existence, or release-quality planning."""
from __future__ import annotations

import argparse
import gc
import json
import random
from pathlib import Path
from typing import Any

import numpy as np

from new_experiment.common.config import load_config
from new_experiment.common.resume import JsonlResume
from new_experiment.common.results_io import annotate_row, load_json, write_csv, write_json, write_parquet
from new_experiment.common.schema import E08_FIXED_M_COLUMNS
from new_experiment.core.cstar1_skeletons import enumerate_cstar1_skeletons
from new_experiment.core.cstar2_skeletons import enumerate_cstar2_skeletons
from new_experiment.core.mode_index import ModeIndex
from new_experiment.experiments.e08_downstream_robot.run import (
    _load_robot_env,
    _pose_seq_from_task,
    equal_cstar_candidates,
    plan_cstar2_skeleton,
    plan_release_skeleton,
    select_groups_for_task,
)
from new_experiment.experiments.e08_downstream_robot.skeleton_order import (
    skeleton_release_proxy,
)
from new_experiment.paths import NEW_EXPERIMENT_ROOT, ensure_pythonpath
from new_experiment.ral_v2.grasp_manifest import load_grasp_manifest, subset_indices
from new_experiment.ral_v2.hash_utils import file_sha1, stable_hash
from new_experiment.ral_v2.straight_bank import slice_mode_masks


def _seed(*parts: Any) -> int:
    return int(stable_hash(parts, n=8), 16)


def _bool(value: Any) -> bool:
    return value in (True, 1, "1", "True", "true")


def fixed_m_scan(
    *,
    skeletons,
    budget: int,
    scan_cap: int,
    rng: np.random.Generator,
    existing: dict[str, dict],
    plan_one,
    commit,
    stop_on_success: bool = False,
    order_mode: str = "random",
    score_fn=None,
) -> int:
    """Scan skeletons in random or heuristic order; checkpoint every plan.

    ``budget<=0`` means unlimited counting attempts. ``scan_cap`` caps how many
    skeletons are considered from the ordered list.
    """
    from new_experiment.experiments.e08_downstream_robot.skeleton_order import order_skeletons

    order = order_skeletons(skeletons, mode=order_mode, rng=rng, score_fn=score_fn)
    order = order[: int(scan_cap)]
    attempts = sum(_bool(r.get("counts_toward_budget")) for r in existing.values())
    if stop_on_success and any(_bool(r.get("skeleton_success")) for r in existing.values()):
        return 0
    n_new = 0
    for rank, idx in enumerate(order, start=1):
        if budget > 0 and attempts >= budget:
            break
        sk = skeletons[int(idx)]
        skeleton_id = stable_hash(sk.signature)
        if skeleton_id in existing:
            continue
        row = plan_one(sk, skeleton_id, rank)
        if score_fn is not None and "heuristic_score" not in row:
            row["heuristic_score"] = float(score_fn(sk))
        row["skel_order_mode"] = order_mode
        commit(row)
        existing[skeleton_id] = row
        attempts += int(_bool(row["counts_toward_budget"]))
        n_new += 1
        if stop_on_success and _bool(row["skeleton_success"]):
            break
    return n_new


def _candidate_masks(task: dict, candidate: dict, master: list[int], idxs: list[int]):
    mask_path = task["mask_npz"] if candidate["traj_type"] == "straight" else candidate["mask_npz"]
    npz = dict(np.load(mask_path, allow_pickle=False))
    return slice_mode_masks(
        np.asarray(npz["valid"], dtype=bool),
        np.asarray(npz["drag_valid"], dtype=bool),
        master,
        idxs,
    )


def _enumerate_skeletons(valid, drag, mi, *, c_star: float, kinds: tuple[str, ...], max_skeletons: int):
    if float(c_star) == 2.0:
        return enumerate_cstar2_skeletons(
            valid, drag, mi, kinds=kinds, max_skeletons=int(max_skeletons),
        )
    return enumerate_cstar1_skeletons(valid, drag, mi, kinds=kinds)


def _select_quality_groups(
    candidates: list[dict],
    *,
    grasp_subset: str,
    action_type: str,
    c_star: float,
    seed: int,
    eid: str,
    replicate: int,
    groups_keep: set[str],
) -> dict[str, dict]:
    """Min/Max/Max-W1 fixed per task; Random redrawn each replicate."""
    fixed_rng = np.random.default_rng(_seed(seed, eid, grasp_subset, action_type, "groups_fixed"))
    fixed = select_groups_for_task(
        candidates,
        grasp_subset=grasp_subset,
        action_type=action_type,
        rng=fixed_rng,
        c_star=c_star,
    )
    rand_rng = np.random.default_rng(
        _seed(seed, eid, grasp_subset, action_type, "groups_random", replicate)
    )
    rand = select_groups_for_task(
        candidates,
        grasp_subset=grasp_subset,
        action_type=action_type,
        rng=rand_rng,
        c_star=c_star,
    )
    out = {}
    for name in groups_keep:
        if name.startswith("Random"):
            if name in rand:
                out[name] = rand[name]
        elif name in fixed:
            out[name] = fixed[name]
    return out


def _flush(out_dir: Path, rows: list[dict], *, protocol_hash: str, budget: int, scan_cap: int):
    write_csv(out_dir / "e08_fixed_m_trials.csv", rows, E08_FIXED_M_COLUMNS)
    write_parquet(out_dir / "e08_fixed_m_trials.parquet", rows, E08_FIXED_M_COLUMNS)
    write_json(out_dir / "e08_fixed_m_summary.json", {
        "protocol": "ral_v2_e08_path_eval",
        "protocol_hash": protocol_hash,
        "skeleton_budget": budget,
        "scan_cap": scan_cap,
        "n_rows": len(rows),
    })


def run(args) -> None:
    ensure_pythonpath()
    cfg = load_config(args.config)
    pool_dir = Path(args.pool)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks_path = pool_dir / "tasks.json"
    tasks = list(load_json(tasks_path).get("tasks") or [])
    if args.max_tasks is not None:
        tasks = tasks[: int(args.max_tasks)]
    object_id = tasks[0]["object_id"] if tasks else args.object_id
    manifest = load_grasp_manifest(object_id)
    master = list(manifest["master_indices"])
    subsets = [s.strip() for s in args.grasp_subsets.split(",") if s.strip()]
    actions = [s.strip() for s in args.action_types.split(",") if s.strip()]
    groups_keep = {s.strip() for s in args.groups.split(",") if s.strip()}
    budget = int(args.skeleton_budget)
    scan_cap = int(args.scan_cap)
    n_replicates = int(args.n_replicates) if args.evaluation_objective == "quality" else 1
    protocol_hash = stable_hash({
        "protocol": "ral_v2_e08_path_eval_v1",
        "pool_sha1": file_sha1(tasks_path),
        "config_hash": cfg.config_hash,
        "subsets": subsets,
        "actions": actions,
        "groups": sorted(groups_keep),
        "c_star": float(args.c_star),
        "budget": budget,
        "scan_cap": scan_cap,
        "evaluation_objective": args.evaluation_objective,
        "skip_dense_drag": bool(args.skip_dense_drag),
        "rrt_max_time": float(args.rrt_max_time),
        "lin_distance": float(args.lin_distance),
        "with_home": bool(args.with_home),
        "max_skeletons": int(args.max_skeletons),
        "n_replicates": n_replicates,
        "seed": int(args.seed),
        "skel_order": str(args.skel_order),
        "count_all_sequences": bool(getattr(args, "count_all_sequences", False)),
    })
    # Resume by config_hash only. Pool expand changes pool_sha1 → protocol_hash
    # (stored as cohort_hash); filtering on it re-plans already-finished tasks.
    resume = JsonlResume(
        out_dir / "e08_fixed_m_trials.jsonl",
        ("task_id", "grasp_subset", "action_type", "method", "replicate", "skeleton_id"),
        config_hash=cfg.config_hash,
        cohort_hash=None,
        resume=bool(args.resume),
    )
    if bool(args.resume) and resume.path.is_file() and not resume.rows:
        resume = JsonlResume(
            out_dir / "e08_fixed_m_trials.jsonl",
            ("task_id", "grasp_subset", "action_type", "method", "replicate", "skeleton_id"),
            config_hash=None,
            cohort_hash=None,
            resume=True,
        )
        print(
            f"[resume] hash-mismatch fallback: loaded={len(resume.rows)} done_keys={len(resume.done)}",
            flush=True,
        )
    if bool(args.resume) and resume.rows:
        # Normalize legacy cohort_hash so later flushes stay on current protocol.
        for r in resume.rows:
            r["cohort_hash"] = protocol_hash
        print(
            f"[resume] using config_hash only; remapped cohort_hash→{protocol_hash[:12]} "
            f"loaded={len(resume.rows)} done_keys={len(resume.done)}",
            flush=True,
        )
    robot, planner, obj_cmodel, grasp_by_id, rm = _load_robot_env(object_id)
    n_new_tasks = 0
    for task_idx, task in enumerate(tasks, start=1):
        task_new = False
        eid = task["endpoint_id"]
        for subset in subsets:
            idxs = subset_indices(manifest, subset)
            mi = ModeIndex(num_grasps=len(idxs), num_families=8)
            for action in actions:
                eligible = equal_cstar_candidates(
                    task["candidates"],
                    grasp_subset=subset,
                    action_type=action,
                    c_star=float(args.c_star),
                )
                if len(eligible) < 2:
                    continue
                js = np.asarray([c["j_shgdp"] for c in eligible], dtype=np.float64)
                j_min = float(js.min())
                j_max = float(js.max())
                if j_max - j_min <= float(args.min_j_spread):
                    continue
                for replicate in range(n_replicates):
                    if args.evaluation_objective == "quality":
                        groups = _select_quality_groups(
                            task["candidates"],
                            grasp_subset=subset,
                            action_type=action,
                            c_star=float(args.c_star),
                            seed=int(args.seed),
                            eid=eid,
                            replicate=replicate,
                            groups_keep=groups_keep,
                        )
                    else:
                        group_rng = np.random.default_rng(
                            _seed(args.seed, eid, subset, action, "groups")
                        )
                        groups = select_groups_for_task(
                            task["candidates"],
                            grasp_subset=subset,
                            action_type=action,
                            rng=group_rng,
                            c_star=float(args.c_star),
                        )
                        groups = {k: v for k, v in groups.items() if k in groups_keep}
                    for method, candidate in groups.items():
                        valid, drag = _candidate_masks(task, candidate, master, idxs)
                        kinds = ("regrasp", "ik_switch") if action == "release" else (action,)
                        skeletons = _enumerate_skeletons(
                            valid, drag, mi,
                            c_star=float(args.c_star),
                            kinds=kinds,
                            max_skeletons=int(args.max_skeletons),
                        )
                        plan_fn = (
                            plan_cstar2_skeleton
                            if float(args.c_star) == 2.0
                            else plan_release_skeleton
                        )
                        # Same candidate => same skeleton order across methods.
                        order_rng = np.random.default_rng(
                            _seed(
                                args.seed, eid, subset, action,
                                candidate["candidate_id"], "skel_order",
                            )
                        )
                        pos_seq, rot_seq = _pose_seq_from_task(
                            task, np.asarray(candidate["se2"]), rm,
                        )
                        effective_scan_cap = (
                            len(skeletons) if scan_cap <= 0 else min(scan_cap, len(skeletons))
                        )
                        previous = {
                            r["skeleton_id"]: r
                            for r in resume.rows
                            if r.get("task_id") == eid
                            and r.get("grasp_subset") == subset
                            and r.get("action_type") == action
                            and r.get("method") == method
                            and int(float(r.get("replicate") or 0)) == int(replicate)
                        }
                        ss = candidate["subset_scores"][subset]
                        order_mode = str(args.skel_order)
                        score_fn = None
                        if order_mode == "heuristic" and float(args.c_star) == 1.0:
                            def score_fn(sk, _pos=pos_seq, _rot=rot_seq):
                                return skeleton_release_proxy(
                                    robot=robot,
                                    obj_cmodel=obj_cmodel,
                                    grasp_by_id=grasp_by_id,
                                    grasp_ids=idxs,
                                    pos_seq=_pos,
                                    rot_seq=_rot,
                                    skeleton=sk,
                                    mode_index=mi,
                                )
                        elif order_mode == "heuristic":
                            order_mode = "random"

                        def plan_one(
                            sk,
                            skeleton_id,
                            rank,
                            _method=method,
                            _candidate=candidate,
                            _replicate=replicate,
                            _ss=ss,
                            _pos=pos_seq,
                            _rot=rot_seq,
                            _skeletons=skeletons,
                            _plan_fn=plan_fn,
                            _effective=effective_scan_cap,
                            _score_fn=score_fn,
                            _order_mode=order_mode,
                        ):
                            trial_seed = _seed(
                                protocol_hash, eid, _candidate["candidate_id"],
                                skeleton_id, _replicate,
                            )
                            np.random.seed(trial_seed)
                            random.seed(trial_seed)
                            result = _plan_fn(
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
                                lin_distance=float(args.lin_distance),
                                with_home=bool(args.with_home),
                            )
                            failure = result.get("failure_type")
                            counts = bool(getattr(args, "count_all_sequences", False)) or failure not in ("ik_src_missing", "ik_dst_missing")
                            heur = None if _score_fn is None else float(_score_fn(sk))
                            return annotate_row({
                                "experiment_id": (
                                    "e08_quality"
                                    if args.evaluation_objective == "quality"
                                    else "e08_fixed_m"
                                ),
                                "object_id": object_id,
                                "endpoint_id": eid,
                                "task_id": eid,
                                "split": task.get("split"),
                                "K": len(idxs),
                                "seed": int(args.seed),
                                "method": _method,
                                "lambda_eval": cfg.graph.lambda_eval,
                                "initial_c_star": float(args.c_star),
                                "initial_j_shgdp": float(_ss["j_shgdp"]),
                                "initial_n_regrasp": _ss.get("n_rg_star"),
                                "initial_n_switch": _ss.get("n_sw_star"),
                                "stretch": _candidate.get("stretch"),
                                "num_downstream_attempts": int(counts),
                                "downstream_success": bool(result.get("success")),
                                "failure_reason": failure,
                            }, config_hash=cfg.config_hash, protocol_version="ral_v2_e08_path_eval") | {
                                "grasp_subset": subset,
                                "action_type": action,
                                "candidate_id": _candidate["candidate_id"],
                                "traj_type": _candidate["traj_type"],
                                "candidate_pool_size": len(eligible),
                                "j_min": j_min,
                                "j_max": j_max,
                                "j_spread": j_max - j_min,
                                "evaluation_objective": args.evaluation_objective,
                                "skeleton_budget": budget,
                                "scan_cap": _effective,
                                "skeleton_id": skeleton_id,
                                "skeleton_rank": rank,
                                "skeleton_kind": sk.kind,
                                "skel_order_mode": _order_mode,
                                "heuristic_score": heur,
                                "counts_toward_budget": counts,
                                "skeleton_success": bool(result.get("success")),
                                "release_success": bool(result.get("release_success")),
                                "n_skel_total": len(_skeletons),
                                "planning_time_s": float(result.get("planning_time_s") or 0.0),
                                "failure_stage": failure,
                                "dense_drag_checked": not bool(args.skip_dense_drag),
                                "cohort_hash": protocol_hash,
                                "planner_seed": trial_seed,
                                "planner_seed_namespace": protocol_hash,
                                "count_all_sequences": bool(getattr(args, "count_all_sequences", False)),
                                "replicate": int(_replicate),
                                "L_rel": result.get("L_rel"),
                                "L_depart": result.get("L_depart"),
                                "L_rrt": result.get("L_rrt"),
                                "L_approach": result.get("L_approach"),
                                "L_drag0": result.get("L_drag0"),
                                "L_drag1": result.get("L_drag1"),
                                "L_full": result.get("L_full"),
                                "n_waypoints": result.get("n_waypoints"),
                                "rrt_direct": result.get("rrt_direct"),
                                "rrt_detour": result.get("rrt_detour"),
                            }

                        n_new = fixed_m_scan(
                            skeletons=skeletons,
                            budget=budget,
                            scan_cap=effective_scan_cap,
                            rng=order_rng,
                            existing=previous,
                            plan_one=plan_one,
                            commit=resume.commit,
                            stop_on_success=args.evaluation_objective == "existence",
                            order_mode=order_mode,
                            score_fn=score_fn,
                        )
                        task_new |= n_new > 0
                        gc.collect()
        if task_new:
            n_new_tasks += 1
            print(
                f"[e08/fixed-m] task {task_idx}/{len(tasks)} new_tasks={n_new_tasks} "
                f"rows={len(resume.rows)}",
                flush=True,
            )
        robot = planner = obj_cmodel = grasp_by_id = rm = None
        gc.collect()
        if args.max_new_tasks is not None and n_new_tasks >= int(args.max_new_tasks):
            _flush(out_dir, resume.rows, protocol_hash=protocol_hash, budget=budget, scan_cap=scan_cap)
            raise SystemExit(75)
        if task_idx < len(tasks):
            robot, planner, obj_cmodel, grasp_by_id, rm = _load_robot_env(object_id)
    _flush(out_dir, resume.rows, protocol_hash=protocol_hash, budget=budget, scan_cap=scan_cap)


def _parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(
        NEW_EXPERIMENT_ROOT / "configs" / "experiment_ral_v2_bottle.yaml"
    ))
    ap.add_argument("--pool", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--object-id", default="bottle")
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--grasp-subsets", default="G20")
    ap.add_argument("--action-types", default="release")
    ap.add_argument("--groups", default="Min-J-C1,Max-J-C1,Random-C1")
    ap.add_argument("--c-star", type=float, default=1.0)
    ap.add_argument(
        "--evaluation-objective",
        choices=("fixed_m", "existence", "quality"),
        default="fixed_m",
    )
    ap.add_argument(
        "--skeleton-budget", type=int, default=10,
        help="Counting attempts; <=0 = unlimited (full scan).",
    )
    ap.add_argument(
        "--scan-cap", type=int, default=100,
        help="Max skeletons from ordered list; <=0 = all.",
    )
    ap.add_argument(
        "--skel-order", choices=("random", "heuristic"), default="random",
        help="Evaluation order before scanning.",
    )
    ap.add_argument("--min-j-spread", type=float, default=0.0)
    ap.add_argument("--rrt-max-time", type=float, default=12.0)
    ap.add_argument("--lin-distance", type=float, default=0.07)
    ap.add_argument("--with-home", action="store_true")
    ap.add_argument("--skip-dense-drag", action="store_true")
    ap.add_argument("--max-tasks", type=int, default=None)
    ap.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--max-new-tasks", type=int, default=1)
    ap.add_argument("--max-skeletons", type=int, default=120)
    ap.add_argument("--n-replicates", type=int, default=3)
    return ap.parse_args()


def main():
    run(_parse())


if __name__ == "__main__":
    main()
