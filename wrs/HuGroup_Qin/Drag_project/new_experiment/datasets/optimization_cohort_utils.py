"""Parent-disjoint optimization cohorts for e04 / e05.

Builds candidate banks from an optimization parent cache that is endpoint-
disjoint from the e01--e03 common_pool, then harvests release-required (e04)
and repairable hard-fail (e05) tasks with exact spline representations.
"""
from __future__ import annotations

import hashlib
import pickle
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from new_experiment.common.cal_hash import (
    cohort_hash_from_manifest,
    cohort_hash_from_tasks,
    partition_hash_from_manifest,
    stable_hash,
)
from new_experiment.common.endpoint_identity import (
    assert_disjoint_parent_sets,
    endpoint_hash,
    endpoint_hash_from_se2,
    endpoint_hash_from_traj,
)
from new_experiment.common.pool_utils import make_repair_config
from new_experiment.common.results_io import load_json, write_json
from new_experiment.common.workspace_bounds import (
    EBM_HARD_BOUNDS,
    assert_se2_in_ebm_domain,
    bounds_hash,
    bounds_meta,
    project_delta_to_bounds,
    se2_in_bounds,
)
from new_experiment.common.wrs_env import load_wrs_env, task_payload
from new_experiment.core.bspline import refine_control_points_by_knot_insertion, resample_once
from new_experiment.core.mode_index import ModeIndex
from new_experiment.core.repair_v2 import verify_se2_with_inputs
from new_experiment.paths import NEW_EXPERIMENT_ROOT


def load_traj_cache(path: Path) -> dict[str, Any]:
    with Path(path).open("rb") as f:
        return pickle.load(f)


def common_pool_parent_hashes(
    pool_task_ids_path: Path,
    cache_path: Path,
) -> set[str]:
    """Endpoint hashes of the frozen e01--e03 common_pool parents."""
    tids = set(load_json(pool_task_ids_path)["task_ids"])
    blob = load_traj_cache(cache_path)
    out: set[str] = set()
    for tr in blob["trajectories"]:
        if tr["trajectory_id"] in tids:
            out.add(endpoint_hash_from_traj(tr))
    return out


def to_protocol_ctrl(ctrl_raw: np.ndarray, *, n_ctrl: int = 13, degree: int = 3) -> np.ndarray:
    """Curve-preserving lift to protocol ``n_ctrl`` (never refit from se2)."""
    c = np.asarray(ctrl_raw, dtype=np.float64)
    if c.shape[0] == n_ctrl:
        return c.copy()
    if c.shape[0] < n_ctrl:
        return refine_control_points_by_knot_insertion(c, target_n_ctrl=n_ctrl, degree=degree)
    # Downsample by evaluating the high-res spline at protocol knots via LS fit
    # of endpoint-fixed interior points is unsafe; require exact protocol dim.
    raise ValueError(f"cannot reduce ctrl {c.shape[0]} -> {n_ctrl}; re-collect parents at n_ctrl={n_ctrl}")


def partition_parents(
    parent_ids: list[str],
    *,
    n_e04_cal: int,
    n_e04_test: int,
    n_e05_cal: int,
    n_e05_test: int,
    seed: int,
) -> dict[str, list[str]]:
    need = n_e04_cal + n_e04_test + n_e05_cal + n_e05_test
    ids = sorted(set(parent_ids))
    if len(ids) < need:
        raise RuntimeError(f"need {need} parents, have {len(ids)}")
    rng = np.random.default_rng(seed)
    order = list(ids)
    rng.shuffle(order)
    i = 0
    parts = {}
    for key, n in (
        ("e04_calibration_parents", n_e04_cal),
        ("e04_test_parents", n_e04_test),
        ("e05_calibration_parents", n_e05_cal),
        ("e05_test_parents", n_e05_test),
    ):
        parts[key] = sorted(order[i: i + n])
        i += n
    assert_disjoint_parent_sets(
        ("e04_cal", set(parts["e04_calibration_parents"])),
        ("e04_test", set(parts["e04_test_parents"])),
        ("e05_cal", set(parts["e05_calibration_parents"])),
        ("e05_test", set(parts["e05_test_parents"])),
    )
    return parts


def write_parent_partition(
    path: Path,
    parts: dict[str, list[str]],
    *,
    excluded: set[str],
    n_cal: int,
    n_test: int,
    config_hash: str,
    parents_hash: str,
) -> dict[str, Any]:
    manifest = {
        "disjoint_policy": "endpoint_hash_cross_cohort_and_split",
        "excluded_common_pool_parents": sorted(excluded),
        "n_calibration": n_cal,
        "n_test": n_test,
        "config_hash": config_hash,
        "parents_hash": parents_hash,
        **bounds_meta(),
        **parts,
    }
    ph = partition_hash_from_manifest(manifest)
    manifest["partition_hash"] = ph
    # Legacy field: partition slot hash (task-level cohort_hash is set at assemble).
    manifest["cohort_hash"] = ph
    write_json(path, manifest)
    return manifest


def is_costly_hard_pass(c: dict[str, Any]) -> bool:
    return bool(c.get("hard_pass")) and 0.0 < float(c["c_star"]) < float("inf")


def count_costly(cands: list[dict[str, Any]]) -> int:
    return sum(1 for c in cands if is_costly_hard_pass(c))


def _linearize_ctrl(ctrl: np.ndarray, strength: float) -> np.ndarray:
    """Pull interior control points toward the straight start--goal chord."""
    out = np.asarray(ctrl, dtype=np.float64).copy()
    n = out.shape[0]
    t = np.linspace(0.0, 1.0, n)[:, None]
    straight = (1.0 - t) * out[0:1] + t * out[-1:]
    dy = (out[-1, 2] - out[0, 2] + np.pi) % (2 * np.pi) - np.pi
    straight[:, 2] = out[0, 2] + t[:, 0] * dy
    out[1:-1] = (1.0 - strength) * out[1:-1] + strength * straight[1:-1]
    return out


def broken_metrics(valid, drag_valid) -> dict[str, float]:
    """Method-agnostic hard-fail difficulty proxies from HG-DP masks."""
    from new_experiment.core.hgdp_diagnostics import hgdp_broken_regions

    v = valid.detach().cpu().numpy() if hasattr(valid, "detach") else np.asarray(valid)
    d = drag_valid.detach().cpu().numpy() if hasattr(drag_valid, "detach") else np.asarray(drag_valid)
    pose_ok = float(v.mean()) if v.size else 0.0
    report = hgdp_broken_regions(v, d)
    n_seg = len(report.broken_segments)
    n_layers = max(1, int(v.shape[0]) - 1)
    return {
        "pose_feasible_ratio": pose_ok,
        "broken_window_ratio": float(n_seg) / float(n_layers),
        "n_broken_segments": int(n_seg),
        "n_broken_waypoints": int(len(report.broken_waypoints)),
    }


def _verify_ctrl(env, grasp_by_id, grasp_ids, pos0, rot0, ctrl, rcfg):
    mode_index = ModeIndex(num_grasps=len(grasp_ids), num_families=8)
    se2 = resample_once(ctrl, **rcfg.resample_kwargs, degree=rcfg.degree).se2
    hres, inputs = verify_se2_with_inputs(
        env.robot, env.obj_cmodel, grasp_by_id, grasp_ids, se2, pos0, rot0, mode_index, rcfg,
    )
    return hres, inputs, se2


def _append_verified_cand(
    rows, *, tid, parent_id, src, std, delta_np, ctrl0, env, grasp_by_id, grasp_ids, pos0, rot0, rcfg,
):
    free = np.ones(len(ctrl0), dtype=bool)
    free[0] = free[-1] = False
    delta_np = project_delta_to_bounds(
        ctrl0, np.asarray(delta_np, dtype=np.float64), free, EBM_HARD_BOUNDS,
    )
    ctrl = ctrl0.copy()
    ctrl[1:-1] = ctrl0[1:-1] + delta_np
    hres, inputs, se2 = _verify_ctrl(env, grasp_by_id, grasp_ids, pos0, rot0, ctrl, rcfg)
    if not se2_in_bounds(se2, EBM_HARD_BOUNDS):
        return False
    metrics = broken_metrics(inputs.valid, inputs.drag_valid)
    rows.append({
        "candidate_id": f"{tid}_c{len(rows)}",
        "trajectory_id": tid,
        "parent_id": parent_id,
        "source": src,
        "perturb_std": float(std),
        "ctrl0": ctrl0.tolist(),
        "delta": np.asarray(delta_np, dtype=np.float64).tolist(),
        "se2": np.asarray(se2, dtype=np.float64).tolist(),
        "hard_pass": bool(hres.hard_pass),
        "c_star": float(hres.c_star),
        "j_shgdp": float(hres.j_shgdp),
        "n_rg_star": hres.n_rg_star,
        "n_sw_star": hres.n_sw_star,
        "bounds_hash": bounds_hash("ebm"),
        **metrics,
    })
    return True


def verify_parent_reference_hard_pass(env, cfg, parent: dict[str, Any]) -> dict[str, Any]:
    """One HG-DP check of the parent reference trajectory (zero perturbation)."""
    rcfg = make_repair_config(cfg)
    tid = parent["trajectory_id"]
    grasp_by_id, grasp_ids, _, pos0, rot0 = task_payload(env, tid)
    ctrl0 = to_protocol_ctrl(np.asarray(parent["control_points"], dtype=np.float64), n_ctrl=rcfg.n_ctrl)
    n_int = int(rcfg.n_ctrl) - 2
    rows: list[dict[str, Any]] = []
    ok = _append_verified_cand(
        rows,
        tid=tid,
        parent_id=parent["parent_id"],
        src="reference",
        std=0.0,
        delta_np=np.zeros((n_int, 3)),
        ctrl0=ctrl0,
        env=env,
        grasp_by_id=grasp_by_id,
        grasp_ids=grasp_ids,
        pos0=pos0,
        rot0=rot0,
        rcfg=rcfg,
    )
    if not ok or not rows:
        return {"hard_pass": False, "c_star": float("inf"), "in_bounds": False}
    ref = rows[0]
    return {
        "hard_pass": bool(ref["hard_pass"]),
        "c_star": float(ref["c_star"]),
        "j_shgdp": float(ref["j_shgdp"]),
        "in_bounds": True,
    }


def build_candidate_bank_for_parent(
    env,
    cfg,
    parent: dict[str, Any],
    *,
    seed: int,
    min_costly: int = 0,
    max_extra: int = 90,
    require_hard_pass_ref: bool = False,
) -> list[dict[str, Any]]:
    """Perturb one parent hard-pass reference; return verified candidate dicts."""
    rcfg = make_repair_config(cfg)
    tid = parent["trajectory_id"]
    grasp_by_id, grasp_ids, _, pos0, rot0 = task_payload(env, tid)
    ctrl0 = to_protocol_ctrl(np.asarray(parent["control_points"], dtype=np.float64), n_ctrl=rcfg.n_ctrl)
    rng = np.random.default_rng(seed)
    n_int = int(rcfg.n_ctrl) - 2
    rows: list[dict[str, Any]] = []
    kw = dict(
        tid=tid, parent_id=parent["parent_id"], ctrl0=ctrl0, env=env,
        grasp_by_id=grasp_by_id, grasp_ids=grasp_ids, pos0=pos0, rot0=rot0, rcfg=rcfg,
    )
    _append_verified_cand(rows, src="reference", std=0.0, delta_np=np.zeros((n_int, 3)), **kw)
    if require_hard_pass_ref and (not rows or not rows[0].get("hard_pass")):
        return rows
    for name, std in cfg.data.perturb_scales.items():
        for k in range(int(cfg.data.perturbations_per_scale)):
            d = rng.normal(0.0, float(std), size=(n_int, 3))
            _append_verified_cand(rows, src=f"{name}_{k}", std=float(std), delta_np=d, **kw)
    def _bins():
        b1 = b2 = b3 = 0
        for c in rows:
            if not is_costly_hard_pass(c):
                continue
            cs = float(c["c_star"])
            if cs == 1.0:
                b1 += 1
            elif cs == 2.0:
                b2 += 1
            elif cs >= 3.0:
                b3 += 1
        return b1, b2, b3

    scale_items = list(cfg.data.perturb_scales.items())
    for j in range(int(max_extra)):
        if min_costly <= 0:
            break
        b1, b2, b3 = _bins()
        # Seek at least min_costly overall and coverage of mid/high bins when possible.
        if count_costly(rows) >= min_costly and b2 >= 1 and b3 >= 1:
            break
        # Bias toward larger scales until mid/high bins appear.
        if b2 < 1 or b3 < 1:
            name, std = scale_items[-(1 + (j % 2))]
        else:
            name, std = scale_items[j % len(scale_items)]
        d = rng.normal(0.0, float(std), size=(n_int, 3))
        _append_verified_cand(rows, src=f"extra_{name}_{j}", std=float(std), delta_np=d, **kw)
    return rows


def synthesize_hard_fail_from_witness(
    env,
    cfg,
    parent: dict[str, Any],
    witness: dict[str, Any],
    *,
    seed: int,
    max_accept: int = 8,
    max_attempts: int = 40,
) -> list[dict[str, Any]]:
    """Fixed-endpoint hard-fail via trajectory_cache local-bump sampling.

    Reuses ``sample_bspline_control_points`` modes ``repairable_infeasible`` /
    ``heavily_infeasible`` (same mechanism as the original near-infeasible
    cache). Endpoints stay on the witness; HG-DP must hard-fail.
    """
    from experiment.trajectory_cache.control_point_sampler import sample_bspline_control_points

    rcfg = make_repair_config(cfg)
    tid = parent["trajectory_id"]
    grasp_by_id, grasp_ids, _, pos0, rot0 = task_payload(env, tid)
    # witness stores ctrl0 (base) + delta; reconstruct full polygon.
    full_w = np.asarray(witness["ctrl0"], dtype=np.float64).copy()
    full_w[1:-1] += np.asarray(witness["delta"], dtype=np.float64)
    p0 = full_w[0].copy()
    pg = full_w[-1].copy()
    bounds = dict(EBM_HARD_BOUNDS)
    if not se2_in_bounds(np.stack([p0[:3], pg[:3]]), bounds):
        return []
    if not se2_in_bounds(np.asarray(witness["se2"], dtype=np.float64), bounds):
        return []
    # Match sample_config_bspline_near_infeasible bump strengths.
    mode_configs = {
        "repairable_infeasible": {
            "lateral_std": 0.075,
            "longitudinal_std": 0.025,
            "theta_std": 0.25,
            "local_bump_prob": 1.0,
            "local_bump_xy_std": 0.20,
            "local_bump_theta_std": 1.0,
            "local_bump_count": 3,
        },
        "heavily_infeasible": {
            "lateral_std": 0.08,
            "longitudinal_std": 0.03,
            "theta_std": 0.8,
            "local_bump_prob": 1.0,
            "local_bump_xy_std": 0.25,
            "local_bump_theta_std": 1.2,
            "local_bump_count": 5,
        },
    }
    rng = np.random.default_rng(seed)
    out = []
    modes = ("repairable_infeasible", "heavily_infeasible")
    for attempt in range(int(max_attempts)):
        mode = modes[attempt % len(modes)]
        from new_experiment.common.workspace_bounds import project_control_xy
        ctrl = sample_bspline_control_points(
            p0, pg,
            num_control_points=int(rcfg.n_ctrl),
            tabletop_bounds=bounds,
            mode=mode,
            rng=rng,
            mode_configs=mode_configs,
        )
        ctrl[0] = p0
        ctrl[-1] = pg
        free = np.ones(len(ctrl), dtype=bool)
        free[0] = free[-1] = False
        ctrl = project_control_xy(ctrl, free_mask=free, bounds=bounds)
        hres, inputs, se2 = _verify_ctrl(env, grasp_by_id, grasp_ids, pos0, rot0, ctrl, rcfg)
        if hres.hard_pass:
            continue
        if not se2_in_bounds(se2, bounds):
            continue
        metrics = broken_metrics(inputs.valid, inputs.drag_valid)
        if int(metrics.get("n_broken_segments") or 0) < 1:
            continue
        delta = ctrl[1:-1] - full_w[1:-1]
        out.append({
            "candidate_id": f"{tid}_fail_{mode}_{attempt:02d}",
            "trajectory_id": tid,
            "parent_id": parent["parent_id"],
            "source": f"bump_{mode}",
            "strength": float(attempt),
            "ctrl0": full_w.tolist(),
            "delta": delta.tolist(),
            "se2": np.asarray(se2, dtype=np.float64).tolist(),
            "hard_pass": False,
            "c_star": float("inf"),
            "j_shgdp": float(hres.j_shgdp),
            "n_rg_star": None,
            "n_sw_star": None,
            "known_candidate_id": witness["candidate_id"],
            "known_feasible_se2": witness["se2"],
            "known_ctrl0": witness["ctrl0"],
            "known_delta": witness["delta"],
            "known_c_star": float(witness["c_star"]),
            "known_j_shgdp": float(witness["j_shgdp"]),
            "bounds_hash": bounds_hash("ebm"),
            **metrics,
        })
        if len(out) >= max_accept:
            break
    return out


def _round_robin(by_parent: dict[str, list[dict]], n: int) -> list[dict]:
    keys = sorted(by_parent)
    out, idx = [], {k: 0 for k in keys}
    while len(out) < n and keys:
        progressed = False
        for k in list(keys):
            i = idx[k]
            if i >= len(by_parent[k]):
                keys.remove(k)
                continue
            out.append(by_parent[k][i])
            idx[k] = i + 1
            progressed = True
            if len(out) >= n:
                break
        if not progressed:
            break
    return out


def _e04_bin_targets(n: int, c_star_bins: tuple[tuple[float, float, float], ...]) -> list[int]:
    targets = [max(0, int(round(n * w))) for _, _, w in c_star_bins]
    while sum(targets) > n:
        targets[int(np.argmax(targets))] -= 1
    while sum(targets) < n:
        targets[int(np.argmin(targets))] += 1
    return targets


def _assign_parents_to_bins(
    parent_bins: list[tuple[str, set[int]]],
    targets: list[int],
) -> dict[str, int]:
    """Assign each parent one bin without exceeding bin quotas (fewest-options-first)."""
    order = sorted(range(len(parent_bins)), key=lambda i: (len(parent_bins[i][1]), parent_bins[i][0]))
    assign: dict[str, int] = {}
    counts = [0] * len(targets)

    def bt(k: int) -> bool:
        if k == len(order):
            return True
        pid, bins = parent_bins[order[k]]
        for b in sorted(bins, key=lambda bb: (-(targets[bb] - counts[bb]), bb)):
            if counts[b] >= targets[b]:
                continue
            counts[b] += 1
            assign[pid] = b
            if bt(k + 1):
                return True
            del assign[pid]
            counts[b] -= 1
        return False

    if not bt(0):
        raise RuntimeError(
            "e04 parent-cover infeasible under c_star bin quotas "
            f"(targets={targets}; replace parents lacking mid/high-C*)"
        )
    return assign


def select_e04_tasks(
    bank_by_parent: dict[str, list[dict]],
    parent_ids: list[str],
    *,
    n: int,
    c_star_bins: tuple[tuple[float, float, float], ...] = ((1.0, 1.0, 0.4), (2.0, 2.0, 0.4), (3.0, 99.0, 0.2)),
    require_all_parents: bool = True,
) -> list[dict]:
    """Strict stratified release-required harvest with parent coverage.

    Selects exactly ``n`` costly hard-pass candidates under hard bin quotas
    (no cross-bin fill). When ``require_all_parents``, first reserves one
    candidate per parent via a quota-feasible bin assignment, then fills the
    remaining slots inside each bin by parent round-robin.
    """
    n_bins = len(c_star_bins)
    pools: dict[str, list[dict]] = defaultdict(list)
    by_bin: dict[str, list[list[dict]]] = {}
    for pid in parent_ids:
        for c in bank_by_parent.get(pid, []):
            if not is_costly_hard_pass(c):
                continue
            pools[pid].append(c)
        pools[pid].sort(key=lambda e: (float(e["c_star"]), str(e["candidate_id"])))
        bins = [[] for _ in range(n_bins)]
        for r in pools[pid]:
            cs = float(r["c_star"])
            for bi, (lo, hi, _) in enumerate(c_star_bins):
                if lo <= cs <= hi:
                    bins[bi].append(r)
                    break
        by_bin[pid] = bins
    empty = [pid for pid in parent_ids if not pools.get(pid)]
    if empty:
        raise RuntimeError(f"e04 parents with zero costly: {empty[:5]} (n={len(empty)})")
    targets = _e04_bin_targets(n, c_star_bins)
    if require_all_parents and len(parent_ids) > n:
        raise RuntimeError(f"e04 require_all_parents but n={n} < n_parents={len(parent_ids)}")

    selected: list[dict] = []
    used: set[str] = set()
    bin_counts = [0] * n_bins

    if require_all_parents:
        parent_opts = [
            (pid, {bi for bi, rows in enumerate(by_bin[pid]) if rows})
            for pid in parent_ids
        ]
        assign = _assign_parents_to_bins(parent_opts, targets)
        for pid in sorted(assign):
            bi = assign[pid]
            r = by_bin[pid][bi][0]
            used.add(r["candidate_id"])
            selected.append(r)
            bin_counts[bi] += 1

    for bi, ((lo, hi, _), want) in enumerate(zip(c_star_bins, targets)):
        need = want - bin_counts[bi]
        if need <= 0:
            continue
        by_p: dict[str, list[dict]] = {}
        for pid in parent_ids:
            cand = [r for r in by_bin[pid][bi] if r["candidate_id"] not in used]
            if cand:
                by_p[pid] = cand
        pick = _round_robin(by_p, need)
        if len(pick) < need:
            raise RuntimeError(
                f"e04 bin [{lo},{hi}] short: got {bin_counts[bi] + len(pick)} need {want} "
                f"(available_parents={len(by_p)} remaining_in_bin="
                f"{sum(len(v) for v in by_p.values())})"
            )
        for r in pick:
            used.add(r["candidate_id"])
            selected.append(r)
            bin_counts[bi] += 1

    if len(selected) != n:
        raise RuntimeError(f"e04 harvest size {len(selected)} != {n}")
    if require_all_parents:
        used_p = {r["parent_id"] for r in selected}
        missing = sorted(set(parent_ids) - used_p)
        if missing:
            raise RuntimeError(
                f"e04 unused parents after harvest n={len(missing)} "
                f"e.g. {missing[:5]} (replace with mid/high-C* parents)"
            )
    return selected


def select_e05_tasks(
    fail_by_parent: dict[str, list[dict]],
    parent_ids: list[str],
    *,
    n: int,
    min_broken_segments: int = 1,
    max_pose_feasible_ratio: float = 0.85,
    min_broken_window_ratio: float = 0.05,
    require_all_parents: bool = True,
) -> list[dict]:
    by_p: dict[str, list[dict]] = {}
    for pid in parent_ids:
        rows = []
        for c in fail_by_parent.get(pid, []):
            if c.get("hard_pass"):
                continue
            if int(c.get("n_broken_segments") or 0) < min_broken_segments:
                continue
            if float(c.get("pose_feasible_ratio") or 1.0) > max_pose_feasible_ratio:
                continue
            if float(c.get("broken_window_ratio") or 0.0) < min_broken_window_ratio:
                continue
            if c.get("known_ctrl0") is None:
                continue
            rows.append(c)
        rows.sort(key=lambda e: (-float(e.get("broken_window_ratio") or 0), str(e["candidate_id"])))
        if rows:
            by_p[pid] = rows
    empty = [pid for pid in parent_ids if pid not in by_p]
    if require_all_parents and empty:
        raise RuntimeError(f"e05 parents with zero eligible fails: {empty[:5]} (n={len(empty)})")
    selected: list[dict] = []
    used: set[str] = set()
    if require_all_parents:
        for pid in sorted(parent_ids):
            r = by_p[pid][0]
            used.add(r["candidate_id"])
            selected.append(r)
    remain = n - len(selected)
    if remain > 0:
        by_rest = {
            pid: [r for r in rows if r["candidate_id"] not in used]
            for pid, rows in by_p.items()
        }
        by_rest = {k: v for k, v in by_rest.items() if v}
        selected.extend(_round_robin(by_rest, remain))
    if len(selected) < n:
        raise RuntimeError(f"e05 harvest short: got {len(selected)} need {n}")
    return selected[:n]


def e04_entry_from_cand(c: dict) -> dict:
    return {
        "task_id": f"{c['trajectory_id']}__{c['candidate_id']}",
        "pool_task_id": c["trajectory_id"],
        "parent_id": c["parent_id"],
        "c_star": float(c["c_star"]),
        "j_shgdp": float(c["j_shgdp"]),
        "n_rg_star": c.get("n_rg_star"),
        "n_sw_star": c.get("n_sw_star"),
        "se2": c["se2"],
        "ctrl0": c["ctrl0"],
        "delta": c["delta"],
        "eligible": True,
        "source_candidate": c["candidate_id"],
        "source": "opt_cohort",
    }


def e05_entry_from_cand(c: dict) -> dict:
    return {
        "task_id": f"{c['trajectory_id']}__{c['candidate_id']}",
        "pool_task_id": c["trajectory_id"],
        "parent_id": c["parent_id"],
        "strength": c.get("strength"),
        "source": "opt_cohort",
        "fail_candidate_id": c["candidate_id"],
        "known_candidate_id": c["known_candidate_id"],
        "known_feasible_se2": c["known_feasible_se2"],
        "known_ctrl0": c["known_ctrl0"],
        "known_delta": c["known_delta"],
        "reference_se2": c["se2"],
        "ctrl0": c["ctrl0"],
        "delta": c["delta"],
        "known_j_shgdp": float(c["known_j_shgdp"]),
        "known_c_star": float(c["known_c_star"]),
        "pose_feasible_ratio": float(c.get("pose_feasible_ratio") or 0.0),
        "broken_window_ratio": float(c.get("broken_window_ratio") or 0.0),
        "n_broken_segments": int(c.get("n_broken_segments") or 0),
    }


def _e04_bin_counts(tasks: list[dict], bins=((1.0, 1.0), (2.0, 2.0), (3.0, 99.0))) -> list[int]:
    out = [0] * len(bins)
    for t in tasks:
        cs = float(t["c_star"])
        for i, (lo, hi) in enumerate(bins):
            if lo <= cs <= hi:
                out[i] += 1
                break
    return out


def assert_cohort_integrity(feasible: dict, infeasible: dict, partition: dict) -> None:
    def parents(blob, split):
        return {t["parent_id"] for t in blob[split]}

    n_cal = int(partition["n_calibration"])
    n_test = int(partition["n_test"])
    assert len(feasible["calibration"]) == n_cal
    assert len(feasible["test"]) == n_test
    assert len(infeasible["calibration"]) == n_cal
    assert len(infeasible["test"]) == n_test
    assert_disjoint_parent_sets(
        ("e04_cal", parents(feasible, "calibration")),
        ("e04_test", parents(feasible, "test")),
        ("e05_cal", parents(infeasible, "calibration")),
        ("e05_test", parents(infeasible, "test")),
    )
    # Every reserved parent must contribute >=1 task.
    for slot, blob, split in (
        ("e04_calibration_parents", feasible, "calibration"),
        ("e04_test_parents", feasible, "test"),
        ("e05_calibration_parents", infeasible, "calibration"),
        ("e05_test_parents", infeasible, "test"),
    ):
        want = set(partition[slot])
        got = parents(blob, split)
        assert got == want, f"{slot}: used={len(got)} reserved={len(want)} missing={sorted(want-got)[:3]}"

    excl = set(partition.get("excluded_common_pool_parents") or [])
    used = parents(feasible, "calibration") | parents(feasible, "test") | parents(infeasible, "calibration") | parents(infeasible, "test")
    assert not (used & excl), "opt cohort overlaps common_pool parents"

    tids = [t["task_id"] for t in feasible["calibration"] + feasible["test"] + infeasible["calibration"] + infeasible["test"]]
    assert len(tids) == len(set(tids)), "duplicate task_id across cohorts"

    bh = bounds_hash("ebm")
    for blob in (feasible, infeasible):
        assert blob.get("bounds_hash") == bh, "cohort bounds_hash missing/mismatch"
        assert blob.get("config_hash"), "cohort config_hash missing"
        assert blob.get("partition_hash") == partition["partition_hash"], "cohort partition_hash mismatch"

    for t in feasible["calibration"] + feasible["test"]:
        assert t.get("ctrl0") is not None and t.get("delta") is not None
        assert 0.0 < float(t["c_star"]) < float("inf")
        assert endpoint_hash_from_se2(t["se2"]) == t["parent_id"]
        assert len(t["ctrl0"]) == 13 and len(t["delta"]) == 11
        assert_se2_in_ebm_domain(np.asarray(t["se2"], dtype=np.float64), name=t["task_id"])
    for t in infeasible["calibration"] + infeasible["test"]:
        assert t.get("ctrl0") is not None and t.get("delta") is not None
        assert t.get("known_ctrl0") is not None and t.get("known_delta") is not None
        assert float(t["known_c_star"]) < float("inf")
        assert endpoint_hash_from_se2(t["reference_se2"]) == t["parent_id"]
        assert endpoint_hash_from_se2(t["known_feasible_se2"]) == t["parent_id"]
        assert len(t["ctrl0"]) == 13 and len(t["delta"]) == 11
        assert_se2_in_ebm_domain(
            np.asarray(t["reference_se2"], dtype=np.float64), name=f"{t['task_id']}:fail",
        )
        assert_se2_in_ebm_domain(
            np.asarray(t["known_feasible_se2"], dtype=np.float64), name=f"{t['task_id']}:witness",
        )

    # Strict e04 C* strata 40/40/20 (exact for n=20 -> 8/8/4, n=100 -> 40/40/20).
    for split, n in (("calibration", n_cal), ("test", n_test)):
        want = [int(round(n * w)) for w in (0.4, 0.4, 0.2)]
        while sum(want) > n:
            want[int(np.argmax(want))] -= 1
        while sum(want) < n:
            want[int(np.argmin(want))] += 1
        got = _e04_bin_counts(feasible[split])
        assert got == want, f"e04 {split} strata {got} != {want}"


DEFAULT_OPT_PARENTS = NEW_EXPERIMENT_ROOT / "datasets" / "cache" / "opt_parents" / "parents.json"
DEFAULT_PARTITION = NEW_EXPERIMENT_ROOT / "datasets" / "cache" / "parent_partition.json"
DEFAULT_BANK = NEW_EXPERIMENT_ROOT / "datasets" / "cache" / "opt_candidate_bank"
