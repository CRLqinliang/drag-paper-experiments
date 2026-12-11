"""Collect one shared endpoint pool: G20 quota, G10 connectivity gate."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from experiment.trajectory_cache.control_point_sampler import sample_bspline_control_points
from new_experiment.common.config import load_config
from new_experiment.common.pool_utils import make_repair_config
from new_experiment.common.workspace_bounds import OPT_SAMPLING_BOUNDS
from new_experiment.core.bspline import resample_once
from new_experiment.core.mode_index import ModeIndex
from new_experiment.core.repair_v2 import _verify_se2
from new_experiment.paths import NEW_EXPERIMENT_ROOT
from new_experiment.ral_v2 import GRASP_SUBSETS, PAIRED_REFINE_N, PAIRED_REPAIR_N
from new_experiment.ral_v2.atomic_io import write_json_atomic, write_npz_atomic
from new_experiment.ral_v2.attach_full40_masks import _pos0_rot0_for_start
from new_experiment.ral_v2.generate_known_feasible_rrt import (
    _bidir_rrt,
    _modes_at,
    _sample_pair,
)
from new_experiment.ral_v2.generate_known_feasible_tasks import _real_pose, _release_heap, _rss_mb
from new_experiment.ral_v2.grasp_io import grasp_by_id, load_master_grasps
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT, load_grasp_manifest, subset_indices
from new_experiment.ral_v2.hash_utils import stable_hash
from new_experiment.ral_v2.objects import get_object
from new_experiment.ral_v2.paired_schema import (
    AUDIT_DIRNAME,
    INPUT_KINDS,
    PROTOCOL,
    assert_nested,
    input_kind,
    quotas,
    release_stratum,
    score_payload,
)
from new_experiment.ral_v2.straight_bank import build_straight_trajectory
from new_experiment.ral_v2.stretch import se2_path_length, stretch_ratio
from data_collection.feasiblegrasp4drag_family_aware import object_hits_environment

OBJECTS = ("bottle", "bunny", "big_screwer", "mug", "pitcher", "big_box", "long_bench")


def _robot_body_cmodels(robot):
    arm = robot.manipulator.jlc
    links = [arm.anchor.lnk_list[0]] + [arm.jnts[k].lnk for k in range(6)]
    models = []
    for lnk in links:
        cm = getattr(lnk, "cmodel", None)
        if cm is not None:
            models.append(cm)
    for cd in getattr(robot.end_effector, "cdelements", []):
        cm = getattr(cd, "cmodel", None)
        if cm is not None:
            models.append(cm)
    return models


def _object_hits_robot_at_home(robot, obj):
    """Object pose is already set. Test the arm mesh while the robot is at home_conf."""
    saved = robot.get_jnt_values()
    robot.goto_home_conf()
    hit = any(obj.is_mcdwith([cm]) for cm in _robot_body_cmodels(robot))
    robot.goto_given_conf(jnt_values=saved)
    return hit


def _pose_hits_env(robot, obj, pos, rot):
    obj.pos = np.asarray(pos, dtype=np.float64).copy()
    obj.rotmat = np.asarray(rot, dtype=np.float64).copy()
    if object_hits_environment(robot, obj):
        return True
    return _object_hits_robot_at_home(robot, obj)


def _g10_gate(robot, obj, grasps, g10, start, goal, pos0, rot0, family_joints):
    """Return 'env' if either endpoint hits the table, the wall, or the robot
    at home_conf, else the number of shared G10 grasp–IK modes."""
    pos_s, rot_s = _real_pose(start, start, pos0, rot0)
    pos_g, rot_g = _real_pose(start, goal, pos0, rot0)
    if _pose_hits_env(robot, obj, pos_s, rot_s) or _pose_hits_env(robot, obj, pos_g, rot_g):
        return "env", 0
    a = _modes_at(robot, obj, grasps, g10, pos_s, rot_s, family_joints)
    b = _modes_at(robot, obj, grasps, g10, pos_g, rot_g, family_joints)
    return "ok", len(set(a) & set(b))


def _load_env(object_id: str):
    from new_experiment.ral_v2.attach_full40_masks import _load_robot_and_object
    robot, obj, _, _, stables, rm = _load_robot_and_object(object_id)
    grasps = grasp_by_id(load_master_grasps(object_id, 40))
    return robot, obj, grasps, stables, rm


def _score(robot, obj, grasps, ids, se2, pos0, rot0, rcfg):
    return _verify_se2(
        robot, obj, grasps, ids, se2, pos0, rot0,
        ModeIndex(len(ids), 8), rcfg, check_mode="fast_binary",
    )


def _counts(rows, q=None):
    q = quotas() if q is None else q
    return {
        kind: {
            s: sum(
                r["g20_input_kind"] == kind
                and r["g20_witness_stratum"] == s
                for r in rows
            )
            for s in q[kind]
        }
        for kind in INPUT_KINDS
    }


def _need(rows, kind, stratum=None, q=None):
    q = quotas() if q is None else q
    c = _counts(rows, q)
    if stratum is not None:
        return c[kind][stratum] < q[kind][stratum]
    return any(c[kind][s] < q[kind][s] for s in q[kind])


def _target_cell(rows, q, rng):
    cells = [
        (kind, stratum, q[kind][stratum] - count)
        for kind, by_stratum in _counts(rows, q).items()
        for stratum, count in by_stratum.items()
        if count < q[kind][stratum]
    ]
    weights = np.asarray([cell[2] for cell in cells], dtype=float)
    kind, stratum, _ = cells[int(rng.choice(len(cells), p=weights / weights.sum()))]
    return kind, stratum


def _sample_witness_subsegment(
    rng, rows, seed_paths, kind, stratum, stables, rm,
):
    parents = [
        row
        for row in rows
        if row["g20_input_kind"] == kind
        and row["g20_witness_stratum"] == stratum
    ]
    if not parents:
        return None
    for _ in range(40):
        parent = parents[int(rng.integers(len(parents)))]
        path = seed_paths[parent["task_id"]]
        if len(path) < 4:
            continue
        edge = max(1, int(0.15 * (len(path) - 1)))
        i = int(rng.integers(0, edge + 1))
        j = int(rng.integers(len(path) - 1 - edge, len(path)))
        if i == 0 and j == len(path) - 1:
            continue
        start = np.asarray(path[i], dtype=float).copy()
        goal = np.asarray(path[j], dtype=float).copy()
        if float(np.linalg.norm(start[:2] - goal[:2])) < 0.15:
            continue
        warm = np.asarray(path[i:j + 1], dtype=float)
        stable_idx = int(parent["stable_idx"])
        pos0, rot0 = _pos0_rot0_for_start(
            start, stables[stable_idx][0], stables[stable_idx][1], rm,
        )
        return (
            start,
            goal,
            stable_idx,
            torch.as_tensor(pos0, dtype=torch.float32),
            torch.as_tensor(rot0, dtype=torch.float32),
            warm,
            parent["task_id"],
        )
    return None


def _witness(
    rng, robot, obj, grasps, g10, g20, start, goal, pos0, rot0, rcfg,
    straight, h10, h20, target_stratum, max_iters, n_modes, n_candidates,
    warm=None, warm_source=None,
):
    if warm is not None:
        h = _score(robot, obj, grasps, g10, warm, pos0, rot0, rcfg)
        if h.hard_pass:
            h_w20 = _score(robot, obj, grasps, g20, warm, pos0, rot0, rcfg)
            if release_stratum(h_w20.c_star) == target_stratum:
                return {
                    "se2": warm,
                    "source": warm_source,
                    "h": h,
                    "h20": h_w20,
                }, -1

    pos_s, rot_s = _real_pose(start, start, pos0, rot0)
    pos_g, rot_g = _real_pose(start, goal, pos0, rot0)
    a = _modes_at(robot, obj, grasps, g10, pos_s, rot_s, rcfg.family_joints)
    b = _modes_at(robot, obj, grasps, g10, pos_g, rot_g, rcfg.family_joints)
    if not a or not b:
        return None, 0
    shared = sorted(set(a) & set(b))
    if h10.hard_pass and release_stratum(h20.c_star) == target_stratum:
        return {
            "se2": np.asarray(straight),
            "source": "straight",
            "h": h10,
            "h20": h20,
        }, len(shared)

    if target_stratum == "c0":
        rng.shuffle(shared)
        for gid, fam in shared[:n_modes]:
            path = _bidir_rrt(
                rng, robot, obj, grasps[gid], gid, fam,
                start, goal, a[(gid, fam)], b[(gid, fam)],
                pos0, rot0, rcfg, max_iters,
            )
            if path is None or len(path) < 2:
                continue
            h = _score(robot, obj, grasps, g10, path, pos0, rot0, rcfg)
            if not h.hard_pass:
                continue
            h_w20 = _score(robot, obj, grasps, g20, path, pos0, rot0, rcfg)
            if release_stratum(h_w20.c_star) == target_stratum:
                return {
                    "se2": np.asarray(path),
                    "source": "same_mode_rrt_raw",
                    "h": h,
                    "h20": h_w20,
                }, len(shared)

    modes = ("mild", "repairable_infeasible", "heavily_infeasible")
    for i in range(n_candidates):
        ctrl = sample_bspline_control_points(
            start, goal, rcfg.n_ctrl, tabletop_bounds=OPT_SAMPLING_BOUNDS,
            mode=modes[i % 3], rng=rng,
        )
        se2 = resample_once(
            ctrl, **rcfg.resample_kwargs, degree=rcfg.degree,
            tabletop_bounds=OPT_SAMPLING_BOUNDS,
        ).se2
        h = _score(robot, obj, grasps, g10, se2, pos0, rot0, rcfg)
        if not h.hard_pass:
            _release_heap()
            continue
        h_w20 = _score(robot, obj, grasps, g20, se2, pos0, rot0, rcfg)
        _release_heap()
        if release_stratum(h_w20.c_star) == target_stratum:
            return {
                "se2": np.asarray(se2),
                "source": f"hard_bspline_{modes[i % 3]}",
                "h": h,
                "h20": h_w20,
            }, len(shared)
    return None, len(shared)


def _shared_endpoint_mode_counts(
    robot, obj, grasps, subsets, start, goal, pos0, rot0, family_joints,
):
    pos_s, rot_s = _real_pose(start, start, pos0, rot0)
    pos_g, rot_g = _real_pose(start, goal, pos0, rot0)
    return {
        subset: len(
            set(
                _modes_at(
                    robot, obj, grasps, grasp_ids, pos_s, rot_s, family_joints
                )
            )
            & set(
                _modes_at(
                    robot, obj, grasps, grasp_ids, pos_g, rot_g, family_joints
                )
            )
        )
        for subset, grasp_ids in subsets.items()
    }


def _exact_by_subset(witness_scores, shared_counts):
    return {
        subset: (
            0.0
            if witness_scores[subset]["c_star"] == 0.0
            else 1.0
            if witness_scores[subset]["c_star"] == 1.0
            and shared_counts[subset] == 0
            else None
        )
        for subset in GRASP_SUBSETS
    }


def _normalize_stratum(row):
    if row.get("g20_witness_stratum") in ("c1", "cge2"):
        row["g20_witness_stratum"] = "cge1"
    return row


def _enrich_missing_certificates(rows, rows_path, robot, obj, grasps, subsets, family_joints, out_dir):
    changed = False
    for row in rows:
        before = row.get("g20_witness_stratum")
        _normalize_stratum(row)
        changed = changed or row.get("g20_witness_stratum") != before
    missing = [
        row for row in rows
        if "shared_endpoint_modes_by_subset" not in row
        or "pair_optimal_c_certified_by_subset" not in row
    ]
    if not missing and not changed:
        return rows
    for row in missing:
        npz = np.load(out_dir / row["npz"])
        shared_counts = _shared_endpoint_mode_counts(
            robot, obj, grasps, subsets,
            np.asarray(row["start"], dtype=float),
            np.asarray(row["goal"], dtype=float),
            torch.as_tensor(npz["pos0"]),
            torch.as_tensor(npz["rot0"]),
            family_joints,
        )
        exact = _exact_by_subset(row["witness_scores"], shared_counts)
        row["shared_endpoint_modes_by_subset"] = shared_counts
        row["pair_optimal_c_certified_by_subset"] = exact
        row["pair_optimal_c_certified"] = exact["G10"]
        _release_heap()
        changed = True
    if changed:
        tmp = rows_path.with_suffix(".jsonl.tmp")
        tmp.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
        tmp.replace(rows_path)
        print(
            f"normalized {len(rows)} rows; enriched {len(missing)} subset certificates",
            flush=True,
        )
    return rows


def generate(
    object_id,
    n_refine,
    n_repair,
    seed,
    max_attempts,
    max_new_attempts,
    max_iters,
    n_modes,
    n_candidates,
    local_proposal_prob,
    out_dir,
    *, cell_targets=None, excluded_ids=(), accept_task=None,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    lock = out_dir / "sampler.lock"
    if lock.is_file():
        pid = int(lock.read_text().strip() or "0")
        try:
            os.kill(pid, 0)
        except OSError:
            pid = 0
        if pid and pid != os.getpid():
            print(f"{object_id}: sampler already running", flush=True)
            return True
    lock.write_text(str(os.getpid()))
    hb = out_dir / "heartbeat.json"
    rows_path = out_dir / "tasks.jsonl"
    rows = [json.loads(l) for l in rows_path.read_text().splitlines() if l.strip()] if rows_path.is_file() else []
    q = quotas(n_refine, n_repair) if cell_targets is None else cell_targets
    summary_p = out_dir / "summary.json"
    attempts = int(json.loads(summary_p.read_text()).get("attempts", 0)) if summary_p.is_file() else 0
    if hb.is_file():
        attempts = max(attempts, int(json.loads(hb.read_text()).get("attempts", 0)))
    complete = not any(_need(rows, kind, q=q) for kind in INPUT_KINDS)
    missing_certificates = any(
        "shared_endpoint_modes_by_subset" not in row
        or "pair_optimal_c_certified_by_subset" not in row
        for row in rows
    )
    if complete and not missing_certificates:
        write_json_atomic(hb, {"attempts": attempts, "n": len(rows), "rss": _rss_mb()})
        print(f"{object_id}: already complete n={len(rows)} after {attempts}", flush=True)
        return True

    cfg = load_config(NEW_EXPERIMENT_ROOT / "configs" / f"experiment_ral_v2_{object_id}.yaml", data_mode="full")
    rcfg = make_repair_config(cfg)
    spec = get_object(object_id)
    man = load_grasp_manifest(object_id)
    subsets = {s: subset_indices(man, s) for s in GRASP_SUBSETS}
    robot, obj, grasps, stables, rm = _load_env(object_id)
    rows = _enrich_missing_certificates(
        rows, rows_path, robot, obj, grasps, subsets, rcfg.family_joints, out_dir,
    )
    ids = {r["task_id"] for r in rows} | set(excluded_ids)
    seed_rows = list(rows)
    seed_paths = {
        row["task_id"]: np.asarray(np.load(out_dir / row["npz"])["witness_se2"])
        for row in seed_rows
    }
    rng = np.random.default_rng(seed + attempts + len(rows))
    t0 = time.perf_counter()
    attempt_limit = attempts + max_new_attempts if max_new_attempts else max_attempts

    while any(_need(rows, kind, q=q) for kind in INPUT_KINDS) and attempts < attempt_limit:
        attempts += 1
        write_json_atomic(hb, {"attempts": attempts, "n": len(rows), "rss": _rss_mb()})
        target_kind, target_stratum = _target_cell(rows, q, rng)
        sampled = None
        proposal_source = "uniform"
        parent_task_id = None
        warm = None
        if rng.random() < local_proposal_prob:
            sampled = _sample_witness_subsegment(
                rng,
                seed_rows,
                seed_paths,
                target_kind,
                target_stratum,
                stables,
                rm,
            )
            if sampled is not None:
                (
                    start,
                    goal,
                    stable_idx,
                    pos0,
                    rot0,
                    warm,
                    parent_task_id,
                ) = sampled
                proposal_source = "witness_subsegment"
        if sampled is None:
            sampled = _sample_pair(rng, stables, rm)
            if sampled is not None:
                start, goal, stable_idx, pos0, rot0 = sampled
                target_kind = None
        if sampled is None:
            continue
        gate, n_pre = _g10_gate(
            robot, obj, grasps, subsets["G10"], start, goal, pos0, rot0, rcfg.family_joints,
        )
        if gate == "env" or n_pre == 0:
            print(
                f"{object_id}: skip {gate if gate == 'env' else 'no-shared-g10'} "
                f"proposal={proposal_source} a={attempts}",
                flush=True,
            )
            _release_heap()
            continue
        straight = build_straight_trajectory(
            start, goal,
            step_xy=float(cfg.straight_sampling.step_xy),
            step_theta=float(cfg.straight_sampling.step_theta),
            object_radius=spec.object_radius,
        )["se2"]
        h20 = _score(robot, obj, grasps, subsets["G20"], straight, pos0, rot0, rcfg)
        kind = input_kind(h20.c_star)
        if (
            kind is None
            or not _need(rows, kind, q=q)
            or target_kind is not None
            and kind != target_kind
        ):
            _release_heap()
            continue
        if target_kind is None:
            missing = [
                stratum
                for stratum in q[kind]
                if _need(rows, kind, stratum, q)
            ]
            target_stratum = missing[int(rng.integers(len(missing)))]
        h10 = _score(robot, obj, grasps, subsets["G10"], straight, pos0, rot0, rcfg)
        wit, n_shared = _witness(
            rng,
            robot,
            obj,
            grasps,
            subsets["G10"],
            subsets["G20"],
            start,
            goal,
            pos0,
            rot0,
            rcfg,
            straight,
            h10,
            h20,
            target_stratum,
            max_iters,
            n_modes,
            n_candidates,
            warm,
            None if parent_task_id is None else f"subsegment_{parent_task_id}",
        )
        _release_heap()
        if wit is None:
            print(
                f"{object_id}: reject no {target_stratum} G10 witness "
                f"{kind} shared={n_shared} proposal={proposal_source} a={attempts}",
                flush=True,
            )
            continue
        straight_scores = {
            "G10": score_payload(h10),
            "G20": score_payload(h20),
            "G40": score_payload(
                _score(
                    robot,
                    obj,
                    grasps,
                    subsets["G40"],
                    straight,
                    pos0,
                    rot0,
                    rcfg,
                )
            ),
        }
        witness_scores = {
            "G10": score_payload(wit["h"]),
            "G20": score_payload(wit["h20"]),
            "G40": score_payload(
                _score(
                    robot,
                    obj,
                    grasps,
                    subsets["G40"],
                    wit["se2"],
                    pos0,
                    rot0,
                    rcfg,
                )
            ),
        }
        assert_nested(straight_scores)
        assert_nested(witness_scores)
        g20_w = release_stratum(witness_scores["G20"]["c_star"])
        if g20_w != target_stratum or not _need(rows, kind, g20_w, q):
            continue
        shared_counts = _shared_endpoint_mode_counts(
            robot, obj, grasps, subsets, start, goal, pos0, rot0,
            rcfg.family_joints,
        )
        exact_by_subset = _exact_by_subset(witness_scores, shared_counts)
        task_id = stable_hash({
            "protocol": PROTOCOL,
            "object_id": object_id,
            "stable_idx": stable_idx,
            "start": np.round(start, 6).tolist(),
            "goal": np.round(goal, 6).tolist(),
        })
        if task_id in ids:
            continue
        cw = float(witness_scores["G20"]["c_star"])
        task = {
            "protocol": PROTOCOL,
            "task_id": task_id,
            "object_id": object_id,
            "stable_idx": stable_idx,
            "start": start.tolist(),
            "goal": goal.tolist(),
            "g20_input_kind": kind,
            "g20_witness_stratum": g20_w,
            "input_kind": kind,
            "straight_scores": straight_scores,
            "witness_scores": witness_scores,
            "witness_source": wit["source"],
            "sampling_proposal": proposal_source,
            "proposal_parent_task_id": parent_task_id,
            "witness_c_star_upper": cw,
            "shared_endpoint_modes": n_shared,
            "shared_endpoint_modes_by_subset": shared_counts,
            "pair_optimal_c_certified": exact_by_subset["G10"],
            "pair_optimal_c_certified_by_subset": exact_by_subset,
            "certificate_scope": "HG-DP graph-valid; release motions not planned",
            "witness_search_budget": {
                "same_mode_rrt_modes": n_modes,
                "same_mode_rrt_iterations": max_iters,
                "hard_bspline_candidates": n_candidates,
            },
            "witness_stretch": float(stretch_ratio(wit["se2"], straight, spec.object_radius)),
            "witness_length": float(se2_path_length(wit["se2"], spec.object_radius)),
            "straight_length": float(se2_path_length(straight, spec.object_radius)),
            "witness_waypoints": int(len(wit["se2"])),
            "npz": f"{task_id}.npz",
        }
        if accept_task is not None and not accept_task(task):
            continue
        write_npz_atomic(
            out_dir / f"{task_id}.npz",
            straight_se2=straight,
            witness_se2=wit["se2"],
            pos0=pos0.numpy(),
            rot0=rot0.numpy(),
            start=start,
            goal=goal,
        )
        prev = rows_path.read_text() if rows_path.is_file() else ""
        tmp = rows_path.with_suffix(".jsonl.tmp")
        tmp.write_text(prev + json.dumps(task, sort_keys=True) + "\n")
        tmp.replace(rows_path)
        rows.append(task)
        ids.add(task_id)
        write_json_atomic(out_dir / "summary.json", {
            "protocol": PROTOCOL,
            "object_id": object_id,
            "n": len(rows),
            "counts": _counts(rows, q),
            "targets": q,
            "attempts": attempts,
        })
        print(
            f"{object_id}: {kind}/{g20_w} Cw={cw:g} n={len(rows)} "
            f"a={attempts} t={time.perf_counter()-t0:.0f}s rss={_rss_mb():.0f}MB",
            flush=True,
        )
    write_json_atomic(out_dir / "summary.json", {
        "protocol": PROTOCOL,
        "object_id": object_id,
        "n": len(rows),
        "counts": _counts(rows, q),
        "targets": q,
        "attempts": attempts,
        "shortfall": {
            k: {s: max(0, q[k][s] - _counts(rows, q)[k][s]) for s in q[k]}
            for k in INPUT_KINDS
        },
    })
    print(f"{object_id}: done n={len(rows)} after {attempts}", flush=True)
    return not any(_need(rows, kind, q=q) for kind in INPUT_KINDS)


def collect_unshared(object_id: str, n_each: int, seed: int, max_attempts: int, *,
                     out_dir=None, targets=None, excluded_ids=(), accept_task=None) -> bool:
    """Append refinement/repair pairs whose G20 endpoints share no grasp--IK mode."""
    from new_experiment.ral_v2.connectivity_policies import cell_of

    out_dir = RAL_V2_ROOT / object_id / AUDIT_DIRNAME if out_dir is None else Path(out_dir)
    targets = {"Rf-P1":n_each,"Rp-P1":n_each} if targets is None else targets
    rows_path = out_dir / "tasks.jsonl"
    rows = [json.loads(l) for l in rows_path.read_text().splitlines() if l.strip()]
    ids = {r["task_id"] for r in rows} | set(excluded_ids)

    def have(cell: str) -> int:
        return sum(1 for r in rows if cell_of(r) == cell)

    if have("Rf-P1") >= targets["Rf-P1"] and have("Rp-P1") >= targets["Rp-P1"]:
        print(f"{object_id}: P1 already Rf={have('Rf-P1')} Rp={have('Rp-P1')}", flush=True)
        return True

    cfg = load_config(NEW_EXPERIMENT_ROOT / "configs" / f"experiment_ral_v2_{object_id}.yaml", data_mode="full")
    rcfg = make_repair_config(cfg)
    spec = get_object(object_id)
    man = load_grasp_manifest(object_id)
    subsets = {s: subset_indices(man, s) for s in GRASP_SUBSETS}
    robot, obj, grasps, stables, rm = _load_env(object_id)
    rng = np.random.default_rng(seed)
    attempts = 0
    while attempts < max_attempts and (
        have("Rf-P1") < targets["Rf-P1"] or have("Rp-P1") < targets["Rp-P1"]
    ):
        attempts += 1
        sampled = _sample_pair(rng, stables, rm)
        if sampled is None:
            continue
        start, goal, stable_idx, pos0, rot0 = sampled
        gate, _ = _g10_gate(
            robot, obj, grasps, subsets["G10"], start, goal, pos0, rot0, rcfg.family_joints,
        )
        if gate == "env":
            continue
        shared_counts = _shared_endpoint_mode_counts(
            robot, obj, grasps, subsets, start, goal, pos0, rot0, rcfg.family_joints,
        )
        if shared_counts["G20"] != 0:
            _release_heap()
            continue
        straight = build_straight_trajectory(
            start, goal,
            step_xy=float(cfg.straight_sampling.step_xy),
            step_theta=float(cfg.straight_sampling.step_theta),
            object_radius=spec.object_radius,
        )["se2"]
        scores = {
            name: score_payload(_score(
                robot, obj, grasps, subsets[name], straight, pos0, rot0, rcfg,
            ))
            for name in ("G10", "G20", "G40")
        }
        kind = input_kind(scores["G20"]["c_star"])
        cell = {"refinement": "Rf-P1", "repair": "Rp-P1"}.get(kind)
        if cell is None or have(cell) >= targets[cell]:
            _release_heap()
            continue
        task_id = stable_hash({
            "protocol": PROTOCOL,
            "object_id": object_id,
            "stable_idx": stable_idx,
            "start": np.round(start, 6).tolist(),
            "goal": np.round(goal, 6).tolist(),
        })
        if task_id in ids:
            continue
        cw = float(scores["G20"]["c_star"])
        task = {
            "protocol": PROTOCOL,
            "task_id": task_id,
            "object_id": object_id,
            "stable_idx": stable_idx,
            "start": start.tolist(),
            "goal": goal.tolist(),
            "g20_input_kind": kind,
            "g20_witness_stratum": release_stratum(cw),
            "input_kind": kind,
            "straight_scores": scores,
            "witness_scores": scores,
            "witness_source": "straight",
            "sampling_proposal": "unshared_g20",
            "proposal_parent_task_id": None,
            "witness_c_star_upper": cw,
            "shared_endpoint_modes": 0,
            "shared_endpoint_modes_by_subset": shared_counts,
            "pair_optimal_c_certified": _exact_by_subset(scores, shared_counts)["G10"],
            "pair_optimal_c_certified_by_subset": _exact_by_subset(scores, shared_counts),
            "certificate_scope": "HG-DP graph-valid; release motions not planned",
            "witness_search_budget": {
                "same_mode_rrt_modes": 0,
                "same_mode_rrt_iterations": 0,
                "hard_bspline_candidates": 0,
            },
            "witness_stretch": 1.0,
            "witness_length": float(se2_path_length(straight, spec.object_radius)),
            "straight_length": float(se2_path_length(straight, spec.object_radius)),
            "witness_waypoints": int(len(straight)),
            "npz": f"{task_id}.npz",
        }
        if accept_task is not None and not accept_task(task):
            continue
        write_npz_atomic(
            out_dir / f"{task_id}.npz",
            straight_se2=straight,
            witness_se2=straight,
            pos0=pos0.numpy(),
            rot0=rot0.numpy(),
            start=start,
            goal=goal,
        )
        prev = rows_path.read_text()
        tmp = rows_path.with_suffix(".jsonl.tmp")
        tmp.write_text(prev + json.dumps(task, sort_keys=True) + "\n")
        tmp.replace(rows_path)
        rows.append(task)
        ids.add(task_id)
        _release_heap()
        print(
            f"{object_id}: P1 {cell} n={have(cell)}/{n_each} a={attempts}",
            flush=True,
        )
    print(
        f"{object_id}: P1 Rf={have('Rf-P1')} Rp={have('Rp-P1')} after {attempts}",
        flush=True,
    )
    return have("Rf-P1") >= targets["Rf-P1"] and have("Rp-P1") >= targets["Rp-P1"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--object-id", choices=OBJECTS, required=True)
    ap.add_argument("--n-refinement", type=int, default=PAIRED_REFINE_N)
    ap.add_argument("--n-repair", type=int, default=PAIRED_REPAIR_N)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--max-attempts", type=int, default=8000)
    ap.add_argument("--max-new-attempts", type=int, default=0)
    ap.add_argument("--max-iters", type=int, default=80)
    ap.add_argument("--n-modes", type=int, default=4)
    ap.add_argument("--n-candidates", type=int, default=24)
    ap.add_argument("--local-proposal-prob", type=float, default=0.9)
    ap.add_argument("--output-dir")
    ap.add_argument("--p1", action="store_true")
    ap.add_argument("--p1-each", type=int, default=10)
    args = ap.parse_args()
    spec = get_object(args.object_id)
    if args.p1:
        ok = collect_unshared(
            args.object_id, args.p1_each,
            int(spec.seed + 9100 if args.seed is None else args.seed),
            args.max_attempts,
        )
        raise SystemExit(0 if ok else 75)
    out = Path(args.output_dir) if args.output_dir else RAL_V2_ROOT / args.object_id / AUDIT_DIRNAME
    complete = generate(
        args.object_id, args.n_refinement, args.n_repair,
        int(spec.seed + 9000 if args.seed is None else args.seed),
        args.max_attempts, args.max_new_attempts,
        args.max_iters, args.n_modes, args.n_candidates,
        args.local_proposal_prob, out,
    )
    raise SystemExit(0 if complete else 75)


if __name__ == "__main__":
    main()
