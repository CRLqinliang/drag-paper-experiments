"""Generate G20 tasks with a fixed-grasp, fixed-IK-family witness."""
from __future__ import annotations

import argparse
import ctypes
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from panda3d.core import RenderState, TransformState

from experiment.hard_check.branch_dp import _valid_q, family_indexed_Q
from experiment.pipelines.core.shared import real_pose_seq_from_se2_torch
from new_experiment.common.config import load_config
from new_experiment.common.pool_utils import make_repair_config
from new_experiment.common.workspace_bounds import OPT_SAMPLING_BOUNDS
from new_experiment.core.hgdp_seeded_continuation import seeded_drag_edge_valid
from new_experiment.core.mode_index import ModeIndex
from new_experiment.core.repair_v2 import _collect_q_at_pose, _verify_se2
from new_experiment.ral_v2.attach_full40_masks import _load_robot_and_object
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT, load_grasp_manifest, subset_indices
from new_experiment.ral_v2.hash_utils import stable_hash
from new_experiment.ral_v2.objects import get_object
from new_experiment.ral_v2.straight_bank import build_straight_trajectory
from new_experiment.ral_v2.stretch import se2_path_length, stretch_ratio

OBJECTS = ("bottle", "bunny", "big_screwer")
PROTOCOL = "known_feasible_g20_v3"
_LIBC = ctypes.CDLL("libc.so.6")


def _release_heap():
    gc.collect()
    TransformState.garbage_collect()
    RenderState.garbage_collect()
    _LIBC.malloc_trim(0)


def _rss_mb():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return float(line.split()[1]) / 1024.0
    return float("nan")


def _real_pose(start, se2, pos0, rot0):
    pair = torch.as_tensor(np.stack([start, se2]), dtype=torch.float32)
    pos, rot = real_pose_seq_from_se2_torch(pair, pos0, rot0)
    return pos[-1].numpy().astype(np.float64), rot[-1].numpy().astype(np.float64)


def _mode_rows(robot, obj, grasps, grasp_ids, pos, rot, family_joints):
    return {
        gid: family_indexed_Q(
            _collect_q_at_pose(robot, obj, grasps[gid], gid, pos, rot),
            family_joints,
        )
        for gid in grasp_ids
    }


def _initial_state(rng, robot, obj, grasps, grasp_ids, stable_pose, rm, family_joints):
    bounds = OPT_SAMPLING_BOUNDS
    start = np.array([
        rng.uniform(bounds["x_min"] + 0.02, bounds["x_max"] - 0.02),
        rng.uniform(bounds["y_min"] + 0.02, bounds["y_max"] - 0.02),
        rng.uniform(0.0, 2.0 * math.pi),
    ])
    stable_pos, stable_rot = stable_pose
    pos0 = np.asarray(stable_pos, dtype=np.float64).copy()
    pos0[:2] = start[:2]
    rot0 = rm.rotmat_from_euler(0.0, 0.0, float(start[2])) @ np.asarray(stable_rot)
    rows = _mode_rows(robot, obj, grasps, grasp_ids, pos0, rot0, family_joints)
    active = {
        (gid, family): row[family].copy()
        for gid, row in rows.items()
        for family in range(8)
        if _valid_q(row[family])
    }
    if not active:
        return None
    return (
        start,
        torch.as_tensor(pos0, dtype=torch.float32),
        torch.as_tensor(rot0, dtype=torch.float32),
        active,
    )


def _advance(robot, obj, grasps, active, pos, rot, family_joints, tau_joint):
    rows = _mode_rows(
        robot, obj, grasps, sorted({gid for gid, _ in active}),
        pos, rot, family_joints,
    )
    next_active = {}
    for (gid, family), q_prev in active.items():
        q_target = rows[gid][family]
        if not _valid_q(q_target):
            continue
        valid, q_next, _ = seeded_drag_edge_valid(
            robot,
            obj,
            grasps[gid],
            pos,
            rot,
            q_prev,
            q_target,
            family_joints=family_joints,
            tau_joint=tau_joint,
            epsilon_q=0.05,
        )
        if valid:
            next_active[(gid, family)] = np.asarray(q_next, dtype=np.float64)
    return next_active


def _unit(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v


def _table_jacobian(robot, q):
    robot.goto_given_conf(jnt_values=np.asarray(q, dtype=np.float64))
    J6 = robot.jacobian(jnt_values=None)
    return np.vstack([J6[0:2, :], J6[5:6, :]])


def _joint_margin(q, ranges):
    q = np.asarray(q, dtype=np.float64)
    return np.minimum(q - ranges[:, 0], ranges[:, 1] - q)


def _tightest_q(active, ranges):
    best, best_m = None, np.inf
    for q in active.values():
        m = float(np.min(_joint_margin(q, ranges)))
        if m < best_m:
            best, best_m = q, m
    return best


def _propose_deltas(robot, q, ranges, rng, step_xy=0.008, step_th=0.035):
    J = _table_jacobian(robot, q)
    scale = np.array([step_xy, step_xy, step_th])
    _, V = np.linalg.eigh(J @ J.T)
    deltas = [_unit(u) * scale for u in (V[:, 0], -V[:, 0], V[:, -1], -V[:, -1])]
    m = _joint_margin(q, ranges)
    i = int(np.argmin(m))
    dq = np.zeros(J.shape[1])
    dq[i] = -1.0 if (q[i] - ranges[i, 0]) < (ranges[i, 1] - q[i]) else 1.0
    dx = J @ dq
    if float(np.linalg.norm(dx)) > 1e-12:
        u = _unit(dx)
        deltas.extend([u * scale, -u * scale])
    dx = J @ rng.normal(size=J.shape[1])
    if float(np.linalg.norm(dx)) > 1e-12:
        deltas.append(_unit(dx) * scale)
    return deltas


def _sample_walk(
    rng,
    robot,
    obj,
    grasps,
    grasp_ids,
    stable_pose,
    rm,
    rcfg,
    min_steps,
    max_steps,
):
    state = _initial_state(
        rng, robot, obj, grasps, grasp_ids, stable_pose, rm, rcfg.family_joints,
    )
    if state is None:
        return None
    start, pos0, rot0, active = state
    path = [start]
    rejected = 0
    target_steps = int(rng.integers(min_steps, max_steps + 1))
    bounds = OPT_SAMPLING_BOUNDS
    ranges = np.asarray(robot.jnt_ranges, dtype=np.float64)

    while len(path) - 1 < target_steps and rejected < 80:
        q_ref = _tightest_q(active, ranges)
        cands = []
        for dxy in _propose_deltas(robot, q_ref, ranges, rng):
            proposal = path[-1].copy()
            proposal[:2] += dxy[:2]
            proposal[2] += dxy[2]
            if not (
                bounds["x_min"] <= proposal[0] <= bounds["x_max"]
                and bounds["y_min"] <= proposal[1] <= bounds["y_max"]
            ):
                continue
            pos, rot = _real_pose(start, proposal, pos0, rot0)
            nxt = _advance(
                robot, obj, grasps, active, pos, rot,
                rcfg.family_joints, rcfg.tau_joint,
            )
            if not nxt:
                continue
            qn = _tightest_q(nxt, ranges)
            margin = float(np.min(_joint_margin(qn, ranges)))
            cands.append((-margin + 0.4 * abs(float(dxy[2])), proposal, nxt))
        if not cands:
            rejected += 1
            continue
        cands.sort(key=lambda t: t[0], reverse=True)
        _, proposal, nxt = cands[0] if rng.random() < 0.75 else cands[int(rng.integers(0, len(cands)))]
        path.append(proposal)
        active = nxt
        rejected = 0
        if (len(path) - 1) % 40 == 0:
            _release_heap()
    if len(path) - 1 < min_steps:
        return None
    return np.asarray(path), pos0, rot0, active


def _certify_walk(raw, active, robot, obj, grasps, grasp_ids, pos0, rot0, cfg, rcfg, mode_index, radius):
    straight = build_straight_trajectory(
        raw[0],
        raw[-1],
        step_xy=float(cfg.straight_sampling.step_xy),
        step_theta=float(cfg.straight_sampling.step_theta),
        object_radius=radius,
    )["se2"]
    gid, family = next(iter(active))
    straight_h = _verify_se2(
        robot, obj, grasps, grasp_ids, straight,
        pos0, rot0, mode_index, rcfg, check_mode="fast_binary",
    )
    c_star = float(straight_h.c_star)
    kind = "zero" if c_star == 0.0 else "repair" if not math.isfinite(c_star) else "refinement"
    return {
        "kind": kind,
        "straight_c_star": c_star,
        "straight_j_shgdp": float(straight_h.j_shgdp),
        "witness_c_star": 0.0,
        "witness_grasp_id": int(gid),
        "witness_family": int(family),
        "witness_stretch": float(stretch_ratio(raw, straight, radius)),
        "witness_length": float(se2_path_length(raw, radius)),
        "straight_length": float(se2_path_length(straight, radius)),
        "raw_walk_steps": int(len(raw) - 1),
        "raw_walk_se2": raw,
        "witness_q": np.asarray(active[(gid, family)], dtype=np.float64),
        "straight_se2": straight,
    }


def _summary(path, object_id, rows, attempts):
    payload = {
        "protocol": PROTOCOL,
        "object_id": object_id,
        "n": len(rows),
        "counts": {
            kind: sum(row["kind"] == kind for row in rows)
            for kind in ("zero", "refinement", "repair")
        },
        "attempts": attempts,
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def generate(object_id, n, seed, max_attempts, min_steps, max_steps, out_dir):
    cfg = load_config(
        f"new_experiment/configs/experiment_ral_v2_{object_id}.yaml",
        data_mode="full",
    )
    rcfg = make_repair_config(cfg)
    spec = get_object(object_id)
    manifest = load_grasp_manifest(object_id)
    grasp_ids = subset_indices(manifest, "G20")
    mode_index = ModeIndex(len(grasp_ids), 8)
    robot, obj, grasps, _, stable_poses, rm = _load_robot_and_object(object_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_path = out_dir / "tasks.jsonl"
    rows = [
        json.loads(line) for line in rows_path.read_text().splitlines() if line.strip()
    ] if rows_path.is_file() else []
    ids = {row["task_id"] for row in rows}
    rng = np.random.default_rng(seed + len(rows))
    attempts = 0
    started = time.perf_counter()

    while len(rows) < n and attempts < max_attempts:
        attempts += 1
        stable_idx = int(rng.integers(0, len(stable_poses)))
        sampled = _sample_walk(
            rng, robot, obj, grasps, grasp_ids, stable_poses[stable_idx], rm,
            rcfg, min_steps, max_steps,
        )
        if sampled is None:
            _release_heap()
            continue
        raw, pos0, rot0, active = sampled
        task = _certify_walk(
            raw, active, robot, obj, grasps, grasp_ids, pos0, rot0,
            cfg, rcfg, mode_index, spec.object_radius,
        )
        _release_heap()
        if task is None or task["kind"] == "zero":
            if attempts % 10 == 0:
                print(
                    f"{object_id}: skip {task['kind'] if task else 'none'} "
                    f"attempts={attempts} rss={_rss_mb():.0f}MB",
                    flush=True,
                )
            continue
        task_id = stable_hash({
            "protocol": PROTOCOL,
            "object_id": object_id,
            "stable_idx": stable_idx,
            "start": np.round(task["straight_se2"][0], 6).tolist(),
            "goal": np.round(task["straight_se2"][-1], 6).tolist(),
        })
        if task_id in ids:
            continue
        arrays = {
            key: task.pop(key)
            for key in ("raw_walk_se2", "witness_q", "straight_se2")
        }
        arrays["pos0"] = pos0.numpy()
        arrays["rot0"] = rot0.numpy()
        np.savez_compressed(out_dir / f"{task_id}.npz", **arrays)
        task.update({
            "task_id": task_id,
            "object_id": object_id,
            "stable_idx": stable_idx,
            "start": arrays["straight_se2"][0].tolist(),
            "goal": arrays["straight_se2"][-1].tolist(),
            "npz": f"{task_id}.npz",
            "protocol": PROTOCOL,
        })
        with rows_path.open("a") as f:
            f.write(json.dumps(task, sort_keys=True) + "\n")
        rows.append(task)
        ids.add(task_id)
        _summary(out_dir / "summary.json", object_id, rows, attempts)
        print(
            f"{object_id}: {len(rows)}/{n} {task['kind']} "
            f"steps={task['raw_walk_steps']} attempts={attempts} "
            f"elapsed={time.perf_counter() - started:.1f}s rss={_rss_mb():.0f}MB",
            flush=True,
        )
    _summary(out_dir / "summary.json", object_id, rows, attempts)
    print(
        f"{object_id}: done {len(rows)}/{n} after {attempts} attempts",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--object-id", choices=OBJECTS, required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--max-attempts", type=int, default=8000)
    ap.add_argument("--min-steps", type=int, default=300)
    ap.add_argument("--max-steps", type=int, default=600)
    ap.add_argument("--output-dir")
    args = ap.parse_args()
    spec = get_object(args.object_id)
    out_dir = (
        Path(args.output_dir)
        if args.output_dir
        else RAL_V2_ROOT / args.object_id / "known_feasible_tasks_v3"
    )
    generate(
        args.object_id,
        args.n,
        int(spec.seed + 7000 if args.seed is None else args.seed),
        args.max_attempts,
        args.min_steps,
        args.max_steps,
        out_dir,
    )


if __name__ == "__main__":
    main()
