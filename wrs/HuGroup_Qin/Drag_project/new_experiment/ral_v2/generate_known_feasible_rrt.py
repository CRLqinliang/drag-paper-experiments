"""Collect refinement/repair pairs with finite-cost HG-DP witnesses."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from experiment.trajectory_cache.control_point_sampler import sample_bspline_control_points
from experiment.hard_check.branch_dp import _valid_q, family_indexed_Q
from new_experiment.common.config import load_config
from new_experiment.common.pool_utils import make_repair_config
from new_experiment.common.workspace_bounds import OPT_SAMPLING_BOUNDS
from new_experiment.core.bspline import fit_initial_spline, resample_once
from new_experiment.core.hgdp_seeded_continuation import seeded_drag_edge_valid
from new_experiment.core.mode_index import ModeIndex
from new_experiment.core.repair_v2 import _collect_q_at_pose, _verify_se2
from new_experiment.ral_v2.attach_full40_masks import _load_robot_and_object, _pos0_rot0_for_start
from new_experiment.ral_v2.generate_known_feasible_tasks import (
    _propose_deltas,
    _real_pose,
    _release_heap,
    _rss_mb,
)
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT, load_grasp_manifest, subset_indices
from new_experiment.ral_v2.hash_utils import stable_hash
from new_experiment.ral_v2.objects import get_object
from new_experiment.ral_v2.straight_bank import build_straight_trajectory
from new_experiment.ral_v2.stretch import se2_path_length, stretch_ratio

OBJECTS = ("bottle", "bunny", "big_screwer", "mug", "pitcher")
SUBSETS = ("G10", "G20", "G40")
INPUT_KINDS = ("refinement", "repair")
WITNESS_STRATA = ("c0", "c1", "cge2")
PROTOCOL = "known_connected_v5"
STEP_XY = 0.01
STEP_TH = 0.05


def _wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _in_bounds(p):
    b = OPT_SAMPLING_BOUNDS
    return b["x_min"] <= p[0] <= b["x_max"] and b["y_min"] <= p[1] <= b["y_max"]


def _se2_dist(a, b):
    return float(np.linalg.norm(a[:2] - b[:2])) + 0.12 * abs(_wrap(a[2] - b[2]))


def _key(p):
    return (round(p[0] / 0.02), round(p[1] / 0.02), round(_wrap(p[2]) / 0.25))


def _steer(src, dst):
    out = src.copy()
    dxy = dst[:2] - src[:2]
    n = float(np.linalg.norm(dxy))
    if n > 1e-12:
        out[:2] += dxy * (min(STEP_XY, n) / n)
    out[2] += float(np.clip(_wrap(dst[2] - src[2]), -STEP_TH, STEP_TH))
    return out


def _modes_at(robot, obj, grasps, grasp_ids, pos, rot, family_joints):
    rows = {
        gid: family_indexed_Q(
            _collect_q_at_pose(robot, obj, grasps[gid], gid, pos, rot),
            family_joints,
        )
        for gid in grasp_ids
    }
    return {
        (gid, fam): rows[gid][fam].copy()
        for gid in grasp_ids
        for fam in range(8)
        if _valid_q(rows[gid][fam])
    }


def _step_mode(robot, obj, grasp, gid, family, q, start, proposal, pos0, rot0, family_joints, tau_joint):
    if not _in_bounds(proposal):
        return None
    pos, rot = _real_pose(start, proposal, pos0, rot0)
    row = family_indexed_Q(
        _collect_q_at_pose(robot, obj, grasp, gid, pos, rot), family_joints,
    )
    q_tgt = row[family]
    if not _valid_q(q_tgt):
        return None
    ok, qn, _ = seeded_drag_edge_valid(
        robot, obj, grasp, pos, rot, q, q_tgt,
        family_joints=family_joints, tau_joint=tau_joint, epsilon_q=0.05,
    )
    if not ok:
        return None
    return proposal.copy(), np.asarray(qn, dtype=np.float64)


def _one_step(robot, obj, grasp, gid, family, node, target, start, pos0, rot0, rcfg, rng, ranges):
    steered = _steer(node[0], target)
    cands = [steered]
    for dxy in _propose_deltas(robot, node[1], ranges, rng, STEP_XY, STEP_TH):
        p = node[0].copy()
        p[:2] += dxy[:2]
        p[2] += dxy[2]
        if _in_bounds(p) and _se2_dist(p, target) < _se2_dist(node[0], target) - 1e-6:
            cands.append(p)
    for p in cands:
        hit = _step_mode(
            robot, obj, grasp, gid, family, node[1], start, p, pos0, rot0,
            rcfg.family_joints, rcfg.tau_joint,
        )
        if hit is not None:
            return hit
    return None


def _connect_toward(robot, obj, grasp, gid, family, node, target, start, pos0, rot0, rcfg, rng, ranges, n_steps=25):
    added = []
    cur = node
    for _ in range(n_steps):
        if _se2_dist(cur[0], target) < 0.016:
            snap = _step_mode(
                robot, obj, grasp, gid, family, cur[1], start, target, pos0, rot0,
                rcfg.family_joints, rcfg.tau_joint,
            )
            if snap is not None:
                added.append(snap)
            break
        hit = _one_step(
            robot, obj, grasp, gid, family, cur, target, start, pos0, rot0, rcfg, rng, ranges,
        )
        if hit is None:
            break
        added.append(hit)
        cur = (hit[0], hit[1], None)
    return added


def _connect(robot, obj, grasp, gid, family, a, b, start, pos0, rot0, rcfg):
    cur_se2, cur_q = a[0].copy(), a[1].copy()
    extra = []
    for _ in range(10):
        if _se2_dist(cur_se2, b[0]) < 0.016:
            hit = _step_mode(
                robot, obj, grasp, gid, family, cur_q, start, b[0], pos0, rot0,
                rcfg.family_joints, rcfg.tau_joint,
            )
            if hit is not None:
                extra.append(hit)
                return extra
            return None
        nxt = _steer(cur_se2, b[0])
        hit = _step_mode(
            robot, obj, grasp, gid, family, cur_q, start, nxt, pos0, rot0,
            rcfg.family_joints, rcfg.tau_joint,
        )
        if hit is None:
            return None
        cur_se2, cur_q = hit
        extra.append(hit)
    return None


def _trace(nodes, idx):
    se2, qs = [], []
    while idx is not None:
        p, q, parent = nodes[idx]
        se2.append(p)
        qs.append(q)
        idx = parent
    se2.reverse()
    qs.reverse()
    return se2, qs


def _bidir_rrt(rng, robot, obj, grasp, gid, family, start, goal, qs, qg, pos0, rot0, rcfg, max_iters):
    ranges = np.asarray(robot.jnt_ranges, dtype=np.float64)
    A = [(start.copy(), qs.copy(), None)]
    B = [(goal.copy(), qg.copy(), None)]
    seen_a, seen_b = {_key(start)}, {_key(goal)}

    def grow(tree, seen, other, sample):
        dists = [_se2_dist(n[0], sample) for n in tree]
        i = int(np.argmin(dists))
        added = _connect_toward(
            robot, obj, grasp, gid, family, tree[i], sample,
            start, pos0, rot0, rcfg, rng, ranges,
        )
        last = None
        parent = i
        for hit in added:
            if _key(hit[0]) in seen:
                continue
            tree.append((hit[0], hit[1], parent))
            seen.add(_key(hit[0]))
            parent = len(tree) - 1
            last = parent
        if last is None:
            return None
        jd = [_se2_dist(n[0], tree[last][0]) for n in other]
        j = int(np.argmin(jd))
        return _connect(
            robot, obj, grasp, gid, family, tree[last], other[j],
            start, pos0, rot0, rcfg,
        ), j

    for it in range(max_iters):
        sample = goal if rng.random() < 0.65 else np.array([
            rng.uniform(OPT_SAMPLING_BOUNDS["x_min"], OPT_SAMPLING_BOUNDS["x_max"]),
            rng.uniform(OPT_SAMPLING_BOUNDS["y_min"], OPT_SAMPLING_BOUNDS["y_max"]),
            rng.uniform(0.0, 2.0 * math.pi),
        ])
        out = grow(A, seen_a, B, sample)
        if out is not None and out[0] is not None:
            bridge, j = out
            sa, qa = _trace(A, len(A) - 1)
            sb, qb = _trace(B, j)
            path = sa + [h[0] for h in bridge] + sb[::-1][1:]
            return np.asarray(path)
        sample_b = start if rng.random() < 0.65 else np.array([
            rng.uniform(OPT_SAMPLING_BOUNDS["x_min"], OPT_SAMPLING_BOUNDS["x_max"]),
            rng.uniform(OPT_SAMPLING_BOUNDS["y_min"], OPT_SAMPLING_BOUNDS["y_max"]),
            rng.uniform(0.0, 2.0 * math.pi),
        ])
        out = grow(B, seen_b, A, sample_b)
        if out is not None and out[0] is not None:
            bridge, j = out
            sb, _ = _trace(B, len(B) - 1)
            sa, _ = _trace(A, j)
            path = sa + [h[0] for h in bridge[::-1][1:]] + sb[::-1][1:]
            return np.asarray(path)
        if (it + 1) % 25 == 0:
            _release_heap()
    return None


def _sample_pair(rng, stables, rm):
    b = OPT_SAMPLING_BOUNDS
    start = np.array([
        rng.uniform(b["x_min"] + 0.02, b["x_max"] - 0.02),
        rng.uniform(b["y_min"] + 0.02, b["y_max"] - 0.02),
        rng.uniform(0.0, 2.0 * math.pi),
    ])
    goal = np.array([
        rng.uniform(b["x_min"] + 0.02, b["x_max"] - 0.02),
        rng.uniform(b["y_min"] + 0.02, b["y_max"] - 0.02),
        rng.uniform(0.0, 2.0 * math.pi),
    ])
    if float(np.linalg.norm(start[:2] - goal[:2])) < 0.15:
        return None
    stable_idx = int(rng.integers(0, len(stables)))
    pos0, rot0 = _pos0_rot0_for_start(start, stables[stable_idx][0], stables[stable_idx][1], rm)
    return start, goal, stable_idx, torch.as_tensor(pos0, dtype=torch.float32), torch.as_tensor(rot0, dtype=torch.float32)


def _bank_pairs(object_id, subset):
    path = RAL_V2_ROOT / object_id / "straight_bank" / "endpoints.json"
    rows = json.loads(path.read_text())
    out = []
    for r in rows:
        if not r.get("start_goal_feasible", False):
            continue
        rec = r.get("subset_scores", {}).get(subset, {})
        c = rec.get("c_star") if rec else None
        if c is None:
            kind, c = None, None
        else:
            c = float(c)
            if c == 0.0:
                continue
            kind = "repair" if not math.isfinite(c) else "refinement"
        out.append((
            np.asarray(r["start"], dtype=np.float64),
            np.asarray(r["goal"], dtype=np.float64),
            int(r["stable_idx"]),
            kind,
            c,
            r["endpoint_id"],
        ))
    return out


def _release_stratum(c_star):
    if c_star == 0.0:
        return "c0"
    if c_star == 1.0:
        return "c1"
    if math.isfinite(c_star):
        return "cge2"
    return None


def _candidate(
    se2, ctrl, source, robot, obj, grasps, grasp_ids, pos0, rot0,
    mode_index, rcfg, straight, radius, stretch_max,
):
    if stretch_ratio(se2, straight, radius) > stretch_max:
        return None
    h = _verify_se2(
        robot, obj, grasps, grasp_ids, se2, pos0, rot0, mode_index, rcfg,
        check_mode="fast_binary",
    )
    if not h.hard_pass:
        return None
    return {"se2": np.asarray(se2), "ctrl": np.asarray(ctrl), "source": source, "h": h}


def _try_witness(
    rng, robot, obj, grasps, grasp_ids, start, goal, pos0, rot0, rcfg,
    mode_index, straight, straight_h, radius, stretch_max, max_iters, n_modes,
    n_candidates,
):
    pos_s, rot_s = _real_pose(start, start, pos0, rot0)
    pos_g, rot_g = _real_pose(start, goal, pos0, rot0)
    a = _modes_at(robot, obj, grasps, grasp_ids, pos_s, rot_s, rcfg.family_joints)
    b = _modes_at(robot, obj, grasps, grasp_ids, pos_g, rot_g, rcfg.family_joints)
    if not a or not b:
        return None, 0
    shared = sorted(set(a) & set(b))
    straight_ctrl = fit_initial_spline(straight, rcfg.n_ctrl, degree=rcfg.degree)
    straight_ctrl[0], straight_ctrl[-1] = start, goal
    best = None
    if straight_h.hard_pass:
        best = {
            "se2": np.asarray(straight),
            "ctrl": straight_ctrl,
            "source": "straight",
            "h": straight_h,
        }
        if straight_h.c_star == 1.0 and not shared:
            return best, 0

    rng.shuffle(shared)
    for gid, fam in shared[:n_modes]:
        path = _bidir_rrt(
            rng, robot, obj, grasps[gid], gid, fam,
            start, goal, a[(gid, fam)], b[(gid, fam)],
            pos0, rot0, rcfg, max_iters,
        )
        if path is None or len(path) < 2:
            continue
        ctrl = fit_initial_spline(path, rcfg.n_ctrl, degree=rcfg.degree)
        ctrl[0], ctrl[-1] = start, goal
        se2 = resample_once(
            ctrl, **rcfg.resample_kwargs, degree=rcfg.degree,
            tabletop_bounds=OPT_SAMPLING_BOUNDS,
        ).se2
        cand = _candidate(
            se2, ctrl, "same_mode_rrt_fit", robot, obj, grasps, grasp_ids,
            pos0, rot0, mode_index, rcfg, straight, radius, stretch_max,
        )
        if cand is not None and (
            best is None
            or (cand["h"].c_star, cand["h"].j_shgdp)
            < (best["h"].c_star, best["h"].j_shgdp)
        ):
            best = cand
        if best is not None and best["h"].c_star == 0.0:
            return best, len(shared)

    modes = ("mild", "repairable_infeasible", "heavily_infeasible")
    for i in range(n_candidates):
        ctrl = sample_bspline_control_points(
            start, goal, rcfg.n_ctrl, tabletop_bounds=OPT_SAMPLING_BOUNDS,
            mode=modes[i % len(modes)], rng=rng,
        )
        se2 = resample_once(
            ctrl, **rcfg.resample_kwargs, degree=rcfg.degree,
            tabletop_bounds=OPT_SAMPLING_BOUNDS,
        ).se2
        cand = _candidate(
            se2, ctrl, f"random_bspline_{modes[i % len(modes)]}",
            robot, obj, grasps, grasp_ids, pos0, rot0, mode_index, rcfg,
            straight, radius, stretch_max,
        )
        if cand is not None and (
            best is None
            or (cand["h"].c_star, cand["h"].j_shgdp)
            < (best["h"].c_star, best["h"].j_shgdp)
        ):
            best = cand
        _release_heap()
        if best is not None and best["h"].c_star == 0.0:
            break
    return best, len(shared)


def _summary(path, object_id, subset, rows, attempts, quotas):
    payload = {
        "protocol": PROTOCOL,
        "object_id": object_id,
        "subset": subset,
        "n": len(rows),
        "counts": {
            kind: {
                stratum: sum(
                    row["input_kind"] == kind and row["witness_stratum"] == stratum
                    for row in rows
                )
                for stratum in WITNESS_STRATA
            }
            for kind in INPUT_KINDS
        },
        "targets": quotas,
        "attempts": attempts,
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _quotas(n):
    q, r = divmod(n, len(WITNESS_STRATA))
    return {s: q + (i < r) for i, s in enumerate(WITNESS_STRATA)}


def _counts(rows):
    return {
        kind: {
            stratum: sum(
                r["input_kind"] == kind and r["witness_stratum"] == stratum
                for r in rows
            )
            for stratum in WITNESS_STRATA
        }
        for kind in INPUT_KINDS
    }


def generate(
    object_id, subset, n_refine, n_repair, seed, max_attempts, max_iters,
    n_modes, n_candidates, from_bank, out_dir,
):
    cfg = load_config(f"new_experiment/configs/experiment_ral_v2_{object_id}.yaml", data_mode="full")
    rcfg = make_repair_config(cfg)
    spec = get_object(object_id)
    grasp_ids = subset_indices(load_grasp_manifest(object_id), subset)
    mode_index = ModeIndex(len(grasp_ids), 8)
    robot, obj, grasps, _, stables, rm = _load_robot_and_object(object_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_path = out_dir / "tasks.jsonl"
    rows = [json.loads(l) for l in rows_path.read_text().splitlines() if l.strip()] if rows_path.is_file() else []
    ids = {r["task_id"] for r in rows}
    rng = np.random.default_rng(seed + len(rows))
    bank = {"refinement": [], "repair": [], "unlabeled": []}
    bank_i = {"refinement": 0, "repair": 0, "unlabeled": 0}
    if from_bank:
        pairs = _bank_pairs(object_id, subset)
        rng.shuffle(pairs)
        for p in pairs:
            bank["unlabeled" if p[3] is None else p[3]].append(p)
    attempts = 0
    started = time.perf_counter()
    quotas = {
        "refinement": _quotas(n_refine),
        "repair": _quotas(n_repair),
    }

    def need(kind, stratum=None):
        c = _counts(rows)
        if stratum is not None:
            return c[kind][stratum] < quotas[kind][stratum]
        return any(c[kind][s] < quotas[kind][s] for s in WITNESS_STRATA)

    def next_bank(kind):
        while bank_i[kind] < len(bank[kind]):
            item = bank[kind][bank_i[kind]]
            bank_i[kind] += 1
            return item
        return None

    while (need("refinement") or need("repair")) and attempts < max_attempts:
        attempts += 1
        eid = None
        item = next_bank("repair") if from_bank and need("repair") else None
        if item is None and from_bank:
            item = next_bank("unlabeled")
        if item is None and from_bank and need("refinement"):
            item = next_bank("refinement")
        if item is not None:
            start, goal, stable_idx, kind, c_star, eid = item
            pos0, rot0 = _pos0_rot0_for_start(start, stables[stable_idx][0], stables[stable_idx][1], rm)
            pos0 = torch.as_tensor(pos0, dtype=torch.float32)
            rot0 = torch.as_tensor(rot0, dtype=torch.float32)
            straight = build_straight_trajectory(
                start, goal,
                step_xy=float(cfg.straight_sampling.step_xy),
                step_theta=float(cfg.straight_sampling.step_theta),
                object_radius=spec.object_radius,
            )["se2"]
        else:
            sampled = _sample_pair(rng, stables, rm)
            if sampled is None:
                continue
            start, goal, stable_idx, pos0, rot0 = sampled
            straight = build_straight_trajectory(
                start, goal,
                step_xy=float(cfg.straight_sampling.step_xy),
                step_theta=float(cfg.straight_sampling.step_theta),
                object_radius=spec.object_radius,
            )["se2"]

        h = _verify_se2(
            robot, obj, grasps, grasp_ids, straight, pos0, rot0, mode_index, rcfg,
            check_mode="fast_binary",
        )
        c_star = float(h.c_star)
        if c_star == 0.0:
            _release_heap()
            continue
        kind = "repair" if not math.isfinite(c_star) else "refinement"
        if not need(kind):
            _release_heap()
            continue
        wit, n_shared = _try_witness(
            rng, robot, obj, grasps, grasp_ids, start, goal, pos0, rot0,
            rcfg, mode_index, straight, h, spec.object_radius,
            float(cfg.stretch_max), max_iters, n_modes, n_candidates,
        )
        _release_heap()
        if wit is None:
            print(
                f"{object_id} {subset}: no finite witness {kind} shared={n_shared} "
                f"attempts={attempts} rss={_rss_mb():.0f}MB",
                flush=True,
            )
            continue
        witness_c = float(wit["h"].c_star)
        stratum = _release_stratum(witness_c)
        if stratum is None or not need(kind, stratum):
            continue
        task_id = stable_hash({
            "protocol": PROTOCOL,
            "object_id": object_id,
            "subset": subset,
            "stable_idx": stable_idx,
            "start": np.round(start, 6).tolist(),
            "goal": np.round(goal, 6).tolist(),
        })
        if task_id in ids:
            continue
        arrays = {
            "witness_se2": wit["se2"],
            "witness_ctrl": wit["ctrl"],
            "straight_se2": straight,
            "pos0": pos0.numpy(),
            "rot0": rot0.numpy(),
        }
        np.savez_compressed(out_dir / f"{task_id}.npz", **arrays)
        optimal_c = (
            0.0 if witness_c == 0.0
            else 1.0 if witness_c == 1.0 and n_shared == 0
            else None
        )
        task = {
            "kind": kind,
            "input_kind": kind,
            "straight_c_star": c_star,
            "straight_j_shgdp": float(h.j_shgdp),
            "witness_c_star_upper": witness_c,
            "witness_stratum": stratum,
            "witness_source": wit["source"],
            "witness_n_rg_star": wit["h"].n_rg_star,
            "witness_n_sw_star": wit["h"].n_sw_star,
            "witness_best_path": wit["h"].best_path,
            "pair_optimal_c_certified": optimal_c,
            "pair_connectivity_certified": True,
            "certificate_scope": "HG-DP graph-valid; release motions not planned",
            "shared_endpoint_modes": n_shared,
            "witness_search_budget": {
                "same_mode_rrt_modes": n_modes,
                "same_mode_rrt_iterations": max_iters,
                "random_bspline_candidates": n_candidates,
            },
            "witness_stretch": float(stretch_ratio(wit["se2"], straight, spec.object_radius)),
            "witness_length": float(se2_path_length(wit["se2"], spec.object_radius)),
            "straight_length": float(se2_path_length(straight, spec.object_radius)),
            "witness_waypoints": int(len(wit["se2"])),
            "task_id": task_id,
            "object_id": object_id,
            "subset": subset,
            "stable_idx": stable_idx,
            "start": start.tolist(),
            "goal": goal.tolist(),
            "npz": f"{task_id}.npz",
            "protocol": PROTOCOL,
        }
        with rows_path.open("a") as f:
            f.write(json.dumps(task, sort_keys=True) + "\n")
        rows.append(task)
        ids.add(task_id)
        _summary(out_dir / "summary.json", object_id, subset, rows, attempts, quotas)
        c = _counts(rows)
        print(
            f"{object_id} {subset}: ref={c['refinement']} rep={c['repair']} "
            f"{kind}/{stratum} Cw={witness_c:g} stretch={task['witness_stretch']:.2f} "
            f"attempts={attempts} elapsed={time.perf_counter()-started:.1f}s rss={_rss_mb():.0f}MB",
            flush=True,
        )
    c = _counts(rows)
    _summary(out_dir / "summary.json", object_id, subset, rows, attempts, quotas)
    print(
        f"{object_id} {subset}: done ref={c['refinement']} rep={c['repair']} "
        f"after {attempts} attempts",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--object-id", choices=OBJECTS, required=True)
    ap.add_argument("--subset", choices=SUBSETS, default="G20")
    ap.add_argument("--n-refinement", type=int, default=100)
    ap.add_argument("--n-repair", type=int, default=100)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--max-attempts", type=int, default=8000)
    ap.add_argument("--max-iters", type=int, default=80)
    ap.add_argument("--n-modes", type=int, default=4)
    ap.add_argument("--n-candidates", type=int, default=24)
    ap.add_argument("--from-bank", action="store_true")
    ap.add_argument("--output-dir")
    args = ap.parse_args()
    spec = get_object(args.object_id)
    out_dir = (
        Path(args.output_dir)
        if args.output_dir
        else RAL_V2_ROOT / args.object_id / f"known_connected_tasks_v5_{args.subset}"
    )
    generate(
        args.object_id, args.subset, args.n_refinement, args.n_repair,
        int(spec.seed + 8000 if args.seed is None else args.seed),
        args.max_attempts, args.max_iters, args.n_modes, args.n_candidates,
        args.from_bank, out_dir,
    )


if __name__ == "__main__":
    main()
