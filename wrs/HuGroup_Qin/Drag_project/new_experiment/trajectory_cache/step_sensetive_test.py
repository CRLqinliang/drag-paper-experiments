"""关节连通性对 max_adjacent_xy_step / max_adjacent_theta_step 的敏感度扫描。

在若干基础物体位姿上，人工施加受控的 xy / theta 扰动（不依赖 B-spline 采样），
对同一 grasp 在扰动前后各求一次 IK，测同一 IK family 内的最优关节 L-inf 距离
``d_min = min_f min_{b0,b1 in f} joint_linf_dist_periodic(b0, b1)``，
再与若干 ``tau_joint`` 阈值比较得到"关节连通"是否成立
（对应 branch_dp.edge_switch_cost 的判定逻辑）。

相邻位姿基座 (pose, grasp) 先做一次"reachable pair 预搜索"（要求基座 IK 非空），
再在此基座上做扰动扫描。这样 ``ik_unreachable`` 只反映"扰动后是否仍可达"，不会
被"随机基座本来就不可达"（约 94%）稀释掉，大幅提高每个 step 值的有效样本量。

用法（随机采样 (pose, grasp) 组合）::

    cd .../Drag_project
    python -m experiment.trajectory_cache.step_sensetive_test \\
        --config experiment/trajectory_cache/sample_config_bspline_near_infeasible.json \\
        --tau_joint_values 0.2,0.3,0.4,0.5 \\
        --xy_steps "0.0:0.12:0.005" --theta_steps "0.0:0.9:0.0375" \\
        --n_valid_pairs 60 --n_dir 12 \\
        --out experiment/trajectory_cache/data/step_sensitivity_bottle_57.csv

穷举模式（覆盖物体所有 stable placement x 在该 placement 下 feasible 的所有 grasp）::

    python -m experiment.trajectory_cache.step_sensetive_test \\
        --exhaustive_stable_grasp --n_positions_per_stable 8 --n_dir 12 \\
        --out experiment/trajectory_cache/data/step_sensitivity_bottle_57_exhaustive.csv

快速烟雾测试（几分钟内跑完）::

    python -m experiment.trajectory_cache.step_sensetive_test \\
        --n_valid_pairs 6 --n_dir 4 \\
        --xy_steps "0.0:0.12:0.03" --theta_steps "0.0:0.9:0.225" \\
        --joint_grid_xy "0.0:0.10:0.05" --joint_grid_theta "0.0:0.8:0.4" \\
        --out experiment/trajectory_cache/data/step_sensitivity_smoke.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

_drag_project = Path(__file__).resolve().parent.parent.parent
if str(_drag_project) not in sys.path:
    sys.path.insert(0, str(_drag_project))

from tqdm import tqdm

from experiment.hard_check.branch_dp import family_ids_for_Qk, joint_linf_dist_periodic
from experiment.hard_check.wrs_exp1 import collect_branches_at_pose, init_wrs, sample_p0_from_fs
from experiment.paths import drag_project_root_containing, ensure_wrs_pythonpath_from_drag_root

_drag = drag_project_root_containing(__file__)
ensure_wrs_pythonpath_from_drag_root(_drag)

import wrs.basis.robot_math as rm


# ---------------------------------------------------------------------------
# Config / CLI helpers
# ---------------------------------------------------------------------------

def _parse_range(spec: str) -> list[float]:
    """'lo:hi:step' -> inclusive list of floats (rounded to avoid fp drift)."""
    lo, hi, step = (float(x) for x in spec.split(":"))
    if step <= 0:
        raise SystemExit(f"range step must be > 0: {spec!r}")
    n = int(round((hi - lo) / step)) + 1
    return [round(lo + i * step, 8) for i in range(n)]


def _parse_xyrange(spec: str) -> tuple:
    return tuple(float(x) for x in spec.split(","))


def load_defaults(config_path: Path) -> dict:
    with open(config_path, encoding="utf-8") as f:
        raw = json.load(f)
    obj = raw.get("object") or {}
    gr = raw.get("grasps") or {}
    env = raw.get("env")
    smp = raw.get("sampling") or {}
    bm = raw.get("benchmark") or {}
    bs = (bm.get("bspline") or {})
    geom = bs.get("geometry_filter") or {}
    ds = bs.get("density_sweep") or {}
    tsx_values = ds.get("target_step_xy_values") or []
    target_step_theta = float(ds.get("target_step_theta", 0.0))
    return {
        "object_mesh_path": obj.get("mesh_path"),
        "grasp_pickle": gr.get("pickle_path"),
        "env": env,
        "xyrange": smp.get("xyrange", "-0.45,0.45,0.1,0.6,0,6.283185307179586"),
        "family_joints": str(smp.get("family_joints", "0,2,4")),
        "tau_joint": float(smp.get("tau_joint", 0.3)),
        "max_adjacent_xy_step": float(geom.get("max_adjacent_xy_step", 0.06)),
        "max_adjacent_theta_step": float(geom.get("max_adjacent_theta_step", 0.45)),
        # density_sweep fields, needed for the category-1/2 config consistency check.
        "target_step_xy": float(tsx_values[0]) if tsx_values else None,
        "target_step_theta": target_step_theta if target_step_theta > 0.0 else None,
        "min_waypoints": int(ds.get("min_waypoints", 10)),
        "max_waypoints": int(ds.get("max_waypoints", 200)),
        "max_path_length": float(geom.get("max_path_length", 1.20)),
        "min_path_length": float(geom.get("min_path_length", 0.12)),
    }


# ---------------------------------------------------------------------------
# Core measurement
# ---------------------------------------------------------------------------

def family_min_dist(Q0: np.ndarray, Q1: np.ndarray, family_joints: tuple) -> float:
    """Best same-family joint L-inf distance between two IK-branch sets.

    Returns math.inf if either set is empty or they share no IK family
    (i.e. no "clean" same-family continuation exists).
    """
    if Q0.size == 0 or Q1.size == 0:
        return math.inf
    f0 = family_ids_for_Qk(Q0, family_joints)
    f1 = family_ids_for_Qk(Q1, family_joints)
    shared = (set(int(x) for x in f0 if x >= 0) & set(int(x) for x in f1 if x >= 0))
    best = math.inf
    for fam in shared:
        idx0 = np.where(f0 == fam)[0]
        idx1 = np.where(f1 == fam)[0]
        for i in idx0:
            for j in idx1:
                d = joint_linf_dist_periodic(Q0[i], Q1[j])
                if d < best:
                    best = d
    return best


def perturbed_pose(pos0: np.ndarray, rot0: np.ndarray, dx: float, dy: float, dtheta: float) -> tuple:
    pos1 = pos0.copy()
    pos1[0] += dx
    pos1[1] += dy
    rot1 = rm.rotmat_from_euler(0, 0, dtheta) @ rot0
    return pos1, rot1


def run_trial(
    robot, obj, grasp, family_joints: tuple,
    Q0: np.ndarray, pos0: np.ndarray, rot0: np.ndarray,
    dx: float, dy: float, dtheta: float,
) -> dict:
    """Perturb pos0/rot0 by (dx, dy, dtheta), IK there, compare against precomputed Q0."""
    pos1, rot1 = perturbed_pose(pos0, rot0, dx, dy, dtheta)
    obj.pos = pos1.copy()
    obj.rotmat = rot1.copy()
    Q1 = collect_branches_at_pose(robot, grasp, pos1, rot1, obj)
    ik_unreachable = bool(Q0.shape[0] == 0 or Q1.shape[0] == 0)
    d_min = math.inf if ik_unreachable else family_min_dist(Q0, Q1, family_joints)
    return {"d_min": d_min, "ik_unreachable": ik_unreachable}


# ---------------------------------------------------------------------------
# Valid-pair pre-search
# ---------------------------------------------------------------------------

def _sample_pose_for_stable_idx(
    fs, xyrange: tuple, rng: np.random.Generator, sidx: int,
) -> tuple:
    """Same as ``sample_p0_from_fs`` but with a caller-fixed stable index."""
    pos0 = fs._poses[sidx][0].copy()
    stable_rot = fs._poses[sidx][1].copy()
    xmin, xmax, ymin, ymax, thmin, thmax = xyrange
    pos0[0], pos0[1] = float(rng.uniform(xmin, xmax)), float(rng.uniform(ymin, ymax))
    th = float(rng.uniform(thmin, thmax))
    rot0 = rm.rotmat_from_euler(0, 0, th) @ stable_rot
    return pos0, rot0


def enumerate_stable_grasp_pairs(
    robot, obj, ogr, fs,
    *,
    xyrange: tuple,
    n_positions_per_stable: int,
    rng: np.random.Generator,
) -> list[dict]:
    """Exhaustively enumerate (stable_placement, feasible_grasp) pairs.

    For every stable placement of the object, sample ``n_positions_per_stable``
    random SE(2) poses within ``xyrange`` and, for each pose, test every grasp
    in the collection. The union (across those positions) of grasps with a
    non-empty base IK is treated as "feasible at this stable placement". Each
    feasible (stable_idx, grasp_id) pair is recorded once, at the first
    position where it was found reachable, so the later perturbation sweep
    has a concrete guaranteed-reachable base pose to perturb around.

    This replaces the fully-random ``search_valid_pairs`` sampling with full
    coverage of every stable placement x feasible grasp combination.
    """
    n_stable = len(fs)
    n_grasps_total = len(ogr._grasp_list)
    pairs: list[dict] = []
    total_checks = n_stable * n_positions_per_stable * n_grasps_total
    pbar = tqdm(total=total_checks, desc="enumerating stable x grasp", dynamic_ncols=False, mininterval=5.0)
    for sidx in range(n_stable):
        found_grasps: set[int] = set()
        for _pos_i in range(n_positions_per_stable):
            pos0, rot0 = _sample_pose_for_stable_idx(fs, xyrange, rng, sidx)
            obj.pos = pos0.copy()
            obj.rotmat = rot0.copy()
            remaining = [g for g in range(n_grasps_total) if g not in found_grasps]
            for gid in remaining:
                grasp = ogr._grasp_list[gid]
                Q0 = collect_branches_at_pose(robot, grasp, pos0, rot0, obj)
                pbar.update(1)
                if Q0.shape[0] == 0:
                    continue
                found_grasps.add(gid)
                pairs.append({
                    "pose_idx": len(pairs), "pos0": pos0, "rot0": rot0,
                    "stable_idx": sidx, "grasp_id": gid, "Q0": Q0,
                })
        print(f"  stable_idx={sidx}: {len(found_grasps)}/{n_grasps_total} grasps feasible "
              f"across {n_positions_per_stable} sampled positions")
    pbar.close()
    print(f"enumerated {len(pairs)} (stable_idx, grasp) pairs across {n_stable} stable placements")
    return pairs


def search_valid_pairs(
    robot, obj, ogr, fs,
    *,
    xyrange: tuple,
    n_valid_pairs: int,
    max_attempts: int,
    rng: np.random.Generator,
) -> list[dict]:
    """Sample (pose, grasp) pairs whose base IK is non-empty (Q0 non-trivial).

    Guaranteeing the base pose is reachable means every perturbation trial's
    ``ik_unreachable`` flag purely reflects whether the *step* broke IK
    reachability, instead of being dominated by "random base was never
    reachable to begin with" (~94% under fully-random pose x grasp).
    """
    n_grasps_total = len(ogr._grasp_list)
    pairs: list[dict] = []
    attempts = 0
    pbar = tqdm(total=n_valid_pairs, desc="searching valid pairs", dynamic_ncols=False, mininterval=5.0)
    while len(pairs) < n_valid_pairs and attempts < max_attempts:
        attempts += 1
        pos0, rot0, sidx = sample_p0_from_fs(fs, xyrange, rng)
        gid = int(rng.integers(0, n_grasps_total))
        grasp = ogr._grasp_list[gid]
        obj.pos = pos0.copy()
        obj.rotmat = rot0.copy()
        Q0 = collect_branches_at_pose(robot, grasp, pos0, rot0, obj)
        if Q0.shape[0] == 0:
            continue
        pairs.append({
            "pose_idx": len(pairs), "pos0": pos0, "rot0": rot0,
            "stable_idx": sidx, "grasp_id": gid, "Q0": Q0,
        })
        pbar.update(1)
    pbar.close()
    if len(pairs) < n_valid_pairs:
        print(f"WARNING: only found {len(pairs)}/{n_valid_pairs} valid (pose, grasp) pairs "
              f"after {attempts} attempts (search_valid_pairs)")
    else:
        print(f"found {len(pairs)} valid pairs in {attempts} attempts "
              f"(hit rate {len(pairs) / attempts:.3f})")
    return pairs


# ---------------------------------------------------------------------------
# Sweep
# ---------------------------------------------------------------------------

_CSV_FIELDS = [
    "axis", "step_xy", "step_theta", "direction",
    "pose_idx", "stable_idx", "grasp_id", "d_min", "ik_unreachable",
]


def run_sweep(
    robot, obj, ogr,
    pairs: list[dict],
    *,
    family_joints: tuple,
    xy_steps: list[float],
    theta_steps: list[float],
    joint_grid_xy: list[float],
    joint_grid_theta: list[float],
    n_dir: int,
    out_csv: Path,
) -> list[dict]:
    """Run the perturbation sweep for each pre-built (pose, grasp) pair.

    ``pairs`` items must have ``pose_idx``, ``stable_idx``, ``grasp_id``,
    ``pos0``, ``rot0``, ``Q0`` (see ``search_valid_pairs`` /
    ``enumerate_stable_grasp_pairs``).
    """
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []

    with open(out_csv, "w", newline="", encoding="utf-8") as fcsv:
        writer = csv.DictWriter(fcsv, fieldnames=_CSV_FIELDS)
        writer.writeheader()

        def emit(row: dict) -> None:
            rows.append(row)
            writer.writerow(row)

        pbar = tqdm(total=len(pairs), desc="pairs", dynamic_ncols=False, mininterval=5.0)
        for pair in pairs:
            pose_idx = pair["pose_idx"]
            stable_idx = pair.get("stable_idx", -1)
            gid = pair["grasp_id"]
            pos0, rot0, Q0 = pair["pos0"], pair["rot0"], pair["Q0"]
            grasp = ogr._grasp_list[gid]
            base = {"pose_idx": pose_idx, "stable_idx": stable_idx, "grasp_id": gid}

            # zero-step anchor (d_min == 0 by construction, no extra IK needed).
            emit({
                "axis": "xy", "step_xy": 0.0, "step_theta": 0.0, "direction": 0,
                "d_min": 0.0, "ik_unreachable": False, **base,
            })

            # --- xy-only axis ---
            for s in xy_steps:
                if s <= 0.0:
                    continue
                for kdir in range(n_dir):
                    phi = 2.0 * math.pi * kdir / n_dir
                    dx, dy = s * math.cos(phi), s * math.sin(phi)
                    res = run_trial(robot, obj, grasp, family_joints, Q0, pos0, rot0, dx, dy, 0.0)
                    emit({
                        "axis": "xy", "step_xy": s, "step_theta": 0.0, "direction": kdir,
                        **base, **res,
                    })

            # --- theta-only axis ---
            for s in theta_steps:
                if s <= 0.0:
                    continue
                for sign in (1, -1):
                    res = run_trial(robot, obj, grasp, family_joints, Q0, pos0, rot0, 0.0, 0.0, sign * s)
                    emit({
                        "axis": "theta", "step_xy": 0.0, "step_theta": sign * s, "direction": sign,
                        **base, **res,
                    })

            # --- joint xy+theta grid (fixed direction phi=0) ---
            for sx in joint_grid_xy:
                for sth in joint_grid_theta:
                    if sx == 0.0 and sth == 0.0:
                        continue
                    res = run_trial(robot, obj, grasp, family_joints, Q0, pos0, rot0, sx, 0.0, sth)
                    emit({
                        "axis": "joint", "step_xy": sx, "step_theta": sth, "direction": 0,
                        **base, **res,
                    })

            pbar.update(1)
        pbar.close()

    return rows


# ---------------------------------------------------------------------------
# Aggregation / reporting
# ---------------------------------------------------------------------------

def _percentiles(xs: list[float], ps: tuple[float, ...] = (0.5, 0.9, 0.95)) -> dict[str, float | None]:
    if not xs:
        return {f"p{int(p * 100)}": None for p in ps}
    arr = np.asarray(xs, dtype=np.float64)
    out = {f"p{int(p * 100)}": float(np.quantile(arr, p)) for p in ps}
    out["mean"] = float(arr.mean())
    out["n"] = int(arr.size)
    return out


def _axis_step_summary(rows: list[dict], axis: str, step_key: str, tau_values: list[float]) -> dict:
    """Group rows by |step| for the given axis; compute ik_unreachable rate,
    d_min percentiles (finite only), and connected_rate per tau_joint value."""
    by_step: dict[float, list[dict]] = defaultdict(list)
    for r in rows:
        if r["axis"] != axis:
            continue
        step = round(abs(float(r[step_key])), 8)
        by_step[step].append(r)

    out: dict[str, Any] = {}
    for step in sorted(by_step.keys()):
        group = by_step[step]
        n = len(group)
        unreach = sum(1 for r in group if r["ik_unreachable"])
        n_reach = n - unreach
        finite_d = [float(r["d_min"]) for r in group if not r["ik_unreachable"] and math.isfinite(float(r["d_min"]))]
        connected_by_tau = {}
        connected_given_reach_by_tau = {}
        for tau in tau_values:
            n_connected = sum(
                1 for r in group
                if not r["ik_unreachable"] and math.isfinite(float(r["d_min"])) and float(r["d_min"]) <= tau
            )
            connected_by_tau[str(tau)] = round(n_connected / n, 4) if n else None
            connected_given_reach_by_tau[str(tau)] = round(n_connected / n_reach, 4) if n_reach else None
        out[str(step)] = {
            "n": n,
            "ik_unreachable_rate": round(unreach / n, 4) if n else None,
            "d_min": _percentiles(finite_d),
            # connected_rate_by_tau: over ALL trials at this step (unreachable counts as not-connected).
            "connected_rate_by_tau": connected_by_tau,
            # connected_rate_given_reachable_by_tau: conditioned on IK still reachable after the
            # perturbation -- the more decision-relevant number for picking max_adjacent_*_step.
            "connected_rate_given_reachable_by_tau": connected_given_reach_by_tau,
        }
    return out


def _fit_slope_through_origin(rows: list[dict], axis: str, step_key: str) -> dict:
    """Least-squares slope a for d_min ~= a * |step|, restricted to finite (reachable) samples."""
    xs, ys = [], []
    for r in rows:
        if r["axis"] != axis or r["ik_unreachable"]:
            continue
        step = abs(float(r[step_key]))
        d = float(r["d_min"])
        if step > 0 and math.isfinite(d):
            xs.append(step)
            ys.append(d)
    if not xs:
        return {"slope": None, "n": 0}
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    slope = float((x @ y) / (x @ x))
    return {"slope": round(slope, 6), "n": len(xs)}


def _joint_grid_summary(rows: list[dict]) -> dict:
    """Mean d_min heatmap over the joint (step_xy, step_theta) grid, plus a rough
    additivity check: mean_d(sx, sth) vs mean_d(sx, 0) + mean_d(0, sth)."""
    cells: dict[tuple[float, float], list[float]] = defaultdict(list)
    for r in rows:
        if r["axis"] != "joint":
            continue
        if r["ik_unreachable"]:
            continue
        d = float(r["d_min"])
        if not math.isfinite(d):
            continue
        cells[(round(float(r["step_xy"]), 6), round(float(r["step_theta"]), 6))].append(d)

    means = {k: float(np.mean(v)) for k, v in cells.items() if v}
    xy_axis_marginal = {sx: means.get((sx, 0.0)) for sx, sth in means.keys() if sth == 0.0}
    theta_axis_marginal = {sth: means.get((0.0, sth)) for sx, sth in means.keys() if sx == 0.0}

    additivity_check = []
    for (sx, sth), m in sorted(means.items()):
        if sx == 0.0 or sth == 0.0:
            continue
        m_add = xy_axis_marginal.get(sx)
        m_th = theta_axis_marginal.get(sth)
        if m_add is None or m_th is None:
            continue
        additivity_check.append({
            "step_xy": sx, "step_theta": sth,
            "d_joint": round(m, 6),
            "d_xy_plus_theta": round(m_add + m_th, 6),
            "ratio": round(m / (m_add + m_th), 4) if (m_add + m_th) > 0 else None,
        })

    return {
        "heatmap_mean_d_min": {f"{sx},{sth}": round(m, 6) for (sx, sth), m in sorted(means.items())},
        "additivity_check": additivity_check,
    }


def build_report(rows: list[dict], tau_values: list[float]) -> dict:
    return {
        "n_rows": len(rows),
        "xy_axis": _axis_step_summary(rows, "xy", "step_xy", tau_values),
        "theta_axis": _axis_step_summary(rows, "theta", "step_theta", tau_values),
        "slope_fit": {
            "a_xy_per_meter": _fit_slope_through_origin(rows, "xy", "step_xy"),
            "a_theta_per_radian": _fit_slope_through_origin(rows, "theta", "step_theta"),
        },
        "joint_grid": _joint_grid_summary(rows),
    }


def print_report(report: dict, tau_values: list[float]) -> None:
    print(f"\n=== Step sensitivity report (n_rows={report['n_rows']}) ===")

    for axis_name, axis_key in (("xy", "xy_axis"), ("theta", "theta_axis")):
        print(f"\n-- axis={axis_name} (conn = P(connected | IK-reachable)) --")
        print(f"{'step':>8} {'n':>6} {'unreach%':>9} {'d_p50':>8} {'d_p90':>8} " +
              " ".join(f"conn@{t}" for t in tau_values))
        for step_str in sorted(report[axis_key].keys(), key=float):
            agg = report[axis_key][step_str]
            d = agg["d_min"]
            p50 = f"{d['p50']:.4f}" if d.get("p50") is not None else "  -   "
            p90 = f"{d['p90']:.4f}" if d.get("p90") is not None else "  -   "
            unreach = f"{agg['ik_unreachable_rate'] * 100:.1f}" if agg["ik_unreachable_rate"] is not None else "-"
            conn_str = " ".join(
                f"{agg['connected_rate_given_reachable_by_tau'].get(str(t), 0.0):.2f}" for t in tau_values
            )
            print(f"{step_str:>8} {agg['n']:>6} {unreach:>9} {p50:>8} {p90:>8} {conn_str}")

    slope = report["slope_fit"]
    a_xy = slope["a_xy_per_meter"]["slope"]
    a_th = slope["a_theta_per_radian"]["slope"]
    print(f"\n-- linear fit d_min ~= a * step (through origin) --")
    print(f"a_xy    (rad joint-motion / m  object-xy):    {a_xy}")
    print(f"a_theta (rad joint-motion / rad object-theta): {a_th}")
    if a_xy and a_th:
        print(f"ratio a_theta / a_xy (per-unit, unit-mismatched but indicative): {a_th / a_xy:.3f}")

    add_check = report["joint_grid"]["additivity_check"]
    if add_check:
        print(f"\n-- joint xy+theta grid additivity check (ratio ~= 1 means roughly additive) --")
        for row in add_check[:10]:
            print(f"  step_xy={row['step_xy']}, step_theta={row['step_theta']}: "
                  f"d_joint={row['d_joint']}, d_xy+d_theta={row['d_xy_plus_theta']}, ratio={row['ratio']}")


def plot_connectivity(report: dict, tau_ref: float, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 5))
    for axis_name, axis_key, style in (("xy step (m)", "xy_axis", "-o"), ("theta step (rad)", "theta_axis", "-s")):
        keys_sorted = sorted(report[axis_key].keys(), key=float)
        steps = [float(k) for k in keys_sorted]
        ys = [report[axis_key][k]["connected_rate_given_reachable_by_tau"].get(str(tau_ref)) for k in keys_sorted]
        ax.plot(steps, ys, style, label=axis_name)

    ax.set_xlabel("step magnitude")
    ax.set_ylabel(f"P(joint-connected | IK-reachable, tau_joint={tau_ref})")
    ax.set_title("Joint connectivity vs. adjacent-waypoint SE(2) step size")
    ax.set_ylim(-0.02, 1.02)
    ax.legend()
    ax.grid(True, alpha=0.3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved plot -> {out_path}")


# ---------------------------------------------------------------------------
# Config consistency check (category 1 direct lookup + category 2 closed-form)
# ---------------------------------------------------------------------------

def _interp_connectivity(axis_report: dict, step: float, tau: float) -> float | None:
    """Linearly interpolate connected_rate_given_reachable_by_tau at an arbitrary step.

    ``axis_report`` is ``report["xy_axis"]`` or ``report["theta_axis"]`` (keyed by
    the step magnitude as string). Values outside the swept range are clamped to
    the nearest endpoint rather than extrapolated.
    """
    points = sorted(((float(k), v) for k, v in axis_report.items()), key=lambda kv: kv[0])
    if not points:
        return None
    steps = [p[0] for p in points]
    vals = [p[1]["connected_rate_given_reachable_by_tau"].get(str(tau)) for p in points]
    if step <= steps[0]:
        return vals[0]
    if step >= steps[-1]:
        return vals[-1]
    for i in range(len(steps) - 1):
        if steps[i] <= step <= steps[i + 1]:
            v0, v1 = vals[i], vals[i + 1]
            if v0 is None or v1 is None:
                return v0 if v0 is not None else v1
            frac = (step - steps[i]) / (steps[i + 1] - steps[i])
            return v0 + frac * (v1 - v0)
    return None


def build_config_consistency_report(
    report: dict, defaults: dict, tau_ref: float, warn_threshold: float = 0.85,
) -> dict:
    """Cross-check density_sweep / geometry_filter config values against the
    already-measured step-sensitivity curve.

    Category 1 (direct lookup): target_step_xy, target_step_theta,
    max_adjacent_xy_step, max_adjacent_theta_step -- each is itself an SE(2)
    step magnitude, so its connectivity is a straight lookup on the curve.

    Category 2 (closed-form consistency check, xy only): min/max_waypoints
    combined with min/max_path_length imply a worst/best-case *average* xy
    step if a trajectory's path_length hits the configured extreme while
    waypoint count is clamped. There is no equivalent max_theta_length field
    to derive an analogous theta bound from config alone -- that side needs
    empirical validation against a real sampled cache (see
    analyze_geometry_stats.py).

    Category 3 (out of scope): dense_waypoints / min_boundary_margin /
    max_smoothness have no direct functional relationship to tau_joint joint
    continuity and are not evaluated here.
    """
    xy_axis = report.get("xy_axis") or {}
    theta_axis = report.get("theta_axis") or {}

    def lookup_xy(step: float) -> float | None:
        return _interp_connectivity(xy_axis, step, tau_ref)

    def lookup_theta(step: float) -> float | None:
        return _interp_connectivity(theta_axis, step, tau_ref)

    cat1: dict[str, Any] = {}
    if defaults.get("target_step_xy") is not None:
        cat1["target_step_xy"] = {
            "value": defaults["target_step_xy"],
            "connected_rate_given_reachable": lookup_xy(defaults["target_step_xy"]),
        }
    if defaults.get("target_step_theta") is not None:
        cat1["target_step_theta"] = {
            "value": defaults["target_step_theta"],
            "connected_rate_given_reachable": lookup_theta(defaults["target_step_theta"]),
        }
    cat1["max_adjacent_xy_step"] = {
        "value": defaults["max_adjacent_xy_step"],
        "connected_rate_given_reachable": lookup_xy(defaults["max_adjacent_xy_step"]),
    }
    cat1["max_adjacent_theta_step"] = {
        "value": defaults["max_adjacent_theta_step"],
        "connected_rate_given_reachable": lookup_theta(defaults["max_adjacent_theta_step"]),
    }

    cat2: dict[str, Any] = {}
    warnings: list[str] = []
    max_wp, min_wp = defaults.get("max_waypoints"), defaults.get("min_waypoints")
    max_pl, min_pl = defaults.get("max_path_length"), defaults.get("min_path_length")
    if max_wp and max_wp > 1 and max_pl:
        worst_xy = float(max_pl) / (int(max_wp) - 1)
        conn = lookup_xy(worst_xy)
        cat2["worst_case_step_xy"] = {
            "formula": "max_path_length / (max_waypoints - 1)",
            "value": round(worst_xy, 6),
            "connected_rate_given_reachable": conn,
        }
        if conn is not None and conn < warn_threshold:
            warnings.append(
                f"worst_case_step_xy={worst_xy:.4f} "
                f"(max_path_length={max_pl} / (max_waypoints-1)={int(max_wp) - 1}) "
                f"has connected_rate|reachable={conn:.3f} < {warn_threshold}: "
                f"consider raising max_waypoints or lowering max_path_length."
            )
    if min_wp and min_wp > 1 and min_pl:
        best_xy = float(min_pl) / (int(min_wp) - 1)
        cat2["best_case_step_xy_lower_bound"] = {
            "formula": "min_path_length / (min_waypoints - 1)",
            "value": round(best_xy, 6),
            "connected_rate_given_reachable": lookup_xy(best_xy),
            "note": "reference only; smaller steps are safer, not a warning condition.",
        }
    cat2["theta_note"] = (
        "No max_theta_length-equivalent config field exists (path_length in "
        "geometry_filters.py is XY-only), so an analogous closed-form worst-case "
        "theta step cannot be derived from density_sweep/geometry_filter alone. "
        "Cross-check empirically via analyze_geometry_stats.py on a real sampled "
        "cache: compare max_step_theta p95/p99 against max_adjacent_theta_step."
    )

    cat3 = {
        "dense_waypoints": (
            "Numerical density of the pre-resample dense B-spline evaluation "
            "(arc-length integration accuracy); unrelated to tau_joint."
        ),
        "min_boundary_margin": (
            "Pure workspace boundary geometry check; unrelated to joint continuity."
        ),
        "max_smoothness": (
            "Global second-difference curvature energy over the whole trajectory; "
            "not a per-step quantity with a direct function of tau_joint."
        ),
    }

    return {
        "tau_joint_ref": tau_ref,
        "category1_direct_lookup": cat1,
        "category2_consistency_check": cat2,
        "category3_out_of_scope": cat3,
        "warnings": warnings,
    }


def print_config_consistency_report(cc: dict) -> None:
    print(f"\n=== Config consistency check (tau_joint_ref={cc['tau_joint_ref']}) ===")

    print("\n-- category 1: direct lookup (target_step_* / max_adjacent_*_step) --")
    for name, info in cc["category1_direct_lookup"].items():
        conn = info["connected_rate_given_reachable"]
        conn_str = f"{conn:.3f}" if conn is not None else "n/a"
        print(f"  {name} = {info['value']}: connected_rate|reachable = {conn_str}")

    print("\n-- category 2: closed-form consistency check (min/max_waypoints x path_length) --")
    c2 = cc["category2_consistency_check"]
    if "worst_case_step_xy" in c2:
        w = c2["worst_case_step_xy"]
        conn = w["connected_rate_given_reachable"]
        conn_str = f"{conn:.3f}" if conn is not None else "n/a"
        print(f"  worst_case_step_xy ({w['formula']}) = {w['value']}: connected_rate|reachable = {conn_str}")
    if "best_case_step_xy_lower_bound" in c2:
        b = c2["best_case_step_xy_lower_bound"]
        conn = b["connected_rate_given_reachable"]
        conn_str = f"{conn:.3f}" if conn is not None else "n/a"
        print(f"  best_case_step_xy_lower_bound ({b['formula']}) = {b['value']}: "
              f"connected_rate|reachable = {conn_str}")
    print(f"  theta_note: {c2['theta_note']}")

    if cc["warnings"]:
        print("\n-- WARNINGS --")
        for w in cc["warnings"]:
            print(f"  WARNING: {w}")
    else:
        print("\n  no warnings.")

    print("\n-- category 3: out of scope for this sensitivity method --")
    for name, reason in cc["category3_out_of_scope"].items():
        print(f"  {name}: {reason}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--config", type=str,
        default=str(Path(__file__).parent / "sample_config_bspline_near_infeasible.json"),
        help="用于取默认 object/grasps/env/xyrange/family_joints/tau_joint",
    )
    ap.add_argument("--object_mesh_path", type=str, default=None)
    ap.add_argument("--grasp_pickle", type=str, default=None)
    ap.add_argument("--tau_joint_values", type=str, default="0.2,0.3,0.4,0.5")
    ap.add_argument("--xy_steps", type=str, default="0.0:0.12:0.005")
    ap.add_argument("--theta_steps", type=str, default="0.0:0.9:0.0375")
    ap.add_argument("--joint_grid_xy", type=str, default="0.0:0.10:0.02")
    ap.add_argument("--joint_grid_theta", type=str, default="0.0:0.8:0.16")
    ap.add_argument("--n_valid_pairs", type=int, default=60,
                     help="随机模式下预搜索多少组基座 (pose, grasp) IK-reachable 的组合")
    ap.add_argument("--pair_search_attempts", type=int, default=6000,
                     help="随机模式下预搜索的最大尝试次数上限")
    ap.add_argument(
        "--exhaustive_stable_grasp", action="store_true",
        help="穷举模式：对物体的每个 stable placement，枚举其在 xyrange 内 "
             "--n_positions_per_stable 个采样位置下所有 feasible grasp，取代随机 "
             "--n_valid_pairs 采样。",
    )
    ap.add_argument(
        "--n_positions_per_stable", type=int, default=8,
        help="穷举模式下，每个 stable placement 采样多少个位置来判定 feasible grasp 集合",
    )
    ap.add_argument("--n_dir", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--out", type=str,
        default=str(Path(__file__).parent / "data" / "step_sensitivity.csv"),
    )
    ap.add_argument("--report_out", type=str, default=None, help="默认 <out>.report.json")
    ap.add_argument("--plot_out", type=str, default=None, help="默认 <out 同名>.png")
    ap.add_argument(
        "--from_report", type=str, default=None,
        help="跳过 IK 扫描，直接对已有 report.json 做 config 一致性检查（复用现有敏感度曲线）",
    )
    args = ap.parse_args()

    defaults = load_defaults(Path(args.config))
    tau_ref = float(defaults["tau_joint"])

    if args.from_report:
        report_path = Path(args.from_report).expanduser().resolve()
        report = json.loads(report_path.read_text(encoding="utf-8"))
        cc = build_config_consistency_report(report, defaults, tau_ref)
        print_config_consistency_report(cc)
        report["config_consistency"] = cc
        out_path = Path(args.report_out) if args.report_out else report_path
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"saved report -> {out_path}")
        return

    object_mesh_path = args.object_mesh_path or defaults["object_mesh_path"]
    grasp_pickle = args.grasp_pickle or defaults["grasp_pickle"]
    env = defaults["env"]
    family_joints = tuple(int(x) for x in defaults["family_joints"].split(","))
    xyrange = _parse_xyrange(defaults["xyrange"])

    print(f"object_mesh_path={object_mesh_path}")
    print(f"grasp_pickle={grasp_pickle}")
    print(f"family_joints={family_joints} xyrange={xyrange} tau_joint(config default)={tau_ref}")
    print(f"config geometry_filter: max_adjacent_xy_step={defaults['max_adjacent_xy_step']} "
          f"max_adjacent_theta_step={defaults['max_adjacent_theta_step']}")

    tau_values = [float(x) for x in args.tau_joint_values.split(",")]
    if tau_ref not in tau_values:
        tau_values = sorted(set(tau_values + [tau_ref]))

    xy_steps = _parse_range(args.xy_steps)
    theta_steps = _parse_range(args.theta_steps)
    joint_grid_xy = _parse_range(args.joint_grid_xy)
    joint_grid_theta = _parse_range(args.joint_grid_theta)

    robot, obj, ogr, _reasoner, fs = init_wrs(object_mesh_path, grasp_pickle, env)
    rng = np.random.default_rng(args.seed)

    if args.exhaustive_stable_grasp:
        pairs = enumerate_stable_grasp_pairs(
            robot, obj, ogr, fs,
            xyrange=xyrange, n_positions_per_stable=args.n_positions_per_stable, rng=rng,
        )
    else:
        pairs = search_valid_pairs(
            robot, obj, ogr, fs,
            xyrange=xyrange, n_valid_pairs=args.n_valid_pairs,
            max_attempts=args.pair_search_attempts, rng=rng,
        )

    out_csv = Path(args.out).expanduser().resolve()
    rows = run_sweep(
        robot, obj, ogr, pairs,
        family_joints=family_joints,
        xy_steps=xy_steps, theta_steps=theta_steps,
        joint_grid_xy=joint_grid_xy, joint_grid_theta=joint_grid_theta,
        n_dir=args.n_dir, out_csv=out_csv,
    )
    print(f"saved raw rows -> {out_csv} (n={len(rows)})")

    report = build_report(rows, tau_values)
    print_report(report, tau_values)

    cc = build_config_consistency_report(report, defaults, tau_ref)
    print_config_consistency_report(cc)
    report["config_consistency"] = cc

    report_out = Path(args.report_out) if args.report_out else out_csv.with_suffix(".report.json")
    report_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"saved report -> {report_out}")

    plot_out = Path(args.plot_out) if args.plot_out else out_csv.with_suffix(".png")
    plot_connectivity(report, tau_ref, plot_out)


if __name__ == "__main__":
    main()
