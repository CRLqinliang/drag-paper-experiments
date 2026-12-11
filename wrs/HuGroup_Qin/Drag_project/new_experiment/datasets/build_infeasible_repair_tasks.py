"""Build initially-infeasible but repairable tasks for E5.

Harvests hard-fail candidates that share a pool task with a hard-pass
reference (hidden from optimizers). Candidate-level harvest reaches the
paper size (20 cal + 100 test).

Usage:
  PYTHONPATH=. python -m new_experiment.datasets.build_infeasible_repair_tasks
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from new_experiment.common.config import load_config
from new_experiment.common.results_io import load_pool_tasks, write_json
from new_experiment.paths import NEW_EXPERIMENT_ROOT, ensure_pythonpath


def _parse():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(NEW_EXPERIMENT_ROOT / "configs" / "experiment_default.yaml"))
    p.add_argument("--pool-dir", default=None)
    p.add_argument("--output", default=None)
    p.add_argument(
        "--from-cache",
        action="store_true",
        help="Slow fallback: linearize trajectory-cache refs until hard-fail",
    )
    p.add_argument(
        "--from-opt",
        action="store_true",
        help="Build from independent opt parent partition (see build_optimization_cohorts)",
    )
    return p.parse_args()


def _round_robin(by_task: dict[str, list[dict]], n: int) -> list[dict]:
    keys = sorted(by_task)
    out, idx = [], {k: 0 for k in keys}
    while len(out) < n and keys:
        progressed = False
        for k in list(keys):
            i = idx[k]
            if i >= len(by_task[k]):
                keys.remove(k)
                continue
            out.append(by_task[k][i])
            idx[k] = i + 1
            progressed = True
            if len(out) >= n:
                break
        if not progressed:
            break
    return out


def _from_pool(pool_dir: Path, need: int) -> list[dict]:
    by_task: dict[str, list[dict]] = {}
    for t in load_pool_tasks(pool_dir):
        pool_tid = t["task_id"]
        fails = [c for c in t["candidates"] if not c["hard_pass"]]
        oks = [c for c in t["candidates"] if c["hard_pass"]]
        if not fails or not oks:
            continue
        ok = next((c for c in oks if float(c.get("c_star", 0.0)) > 0.0), oks[0])
        rows = []
        for fail in fails:
            cid = str(fail.get("candidate_id") or "fail")
            rows.append({
                "task_id": f"{pool_tid}__{cid}",
                "pool_task_id": pool_tid,
                "strength": None,
                "source": "common_pool",
                "fail_candidate_id": cid,
                "known_candidate_id": ok.get("candidate_id"),
                "known_feasible_se2": ok["se2"],
                "reference_se2": fail["se2"],
                # Exact spline representation of the fail input: refitting
                # reference_se2 smooths it enough to make it hard-pass.
                "ctrl0": fail["ctrl0"],
                "delta": fail["delta"],
                "known_j_shgdp": float(ok["j_shgdp"]),
                "known_c_star": float(ok["c_star"]),
            })
        rows.sort(key=lambda e: str(e["fail_candidate_id"]))
        by_task[pool_tid] = rows
    return _round_robin(by_task, need)


def _from_cache(cfg, need: int) -> list[dict]:
    from new_experiment.common.pool_utils import make_repair_config
    from new_experiment.common.wrs_env import load_wrs_env, task_payload
    from new_experiment.core.bspline import fit_initial_spline, resample_once
    from new_experiment.core.mode_index import ModeIndex
    from new_experiment.core.repair_v2 import _verify_se2

    def _linearize_se2(se2: np.ndarray, strength: float) -> np.ndarray:
        out = np.asarray(se2, dtype=np.float64).copy()
        n = out.shape[0]
        if n < 3:
            return out
        t = np.linspace(0.0, 1.0, n)[:, None]
        straight = (1.0 - t) * out[0:1] + t * out[-1:]
        yaw0 = out[0, 2]
        yaw1 = out[-1, 2]
        dy = (yaw1 - yaw0 + np.pi) % (2 * np.pi) - np.pi
        straight[:, 2] = yaw0 + t[:, 0] * dy
        return (1.0 - strength) * out + strength * straight

    env = load_wrs_env(cfg, need_grasp_only=False)
    rcfg = make_repair_config(cfg)
    found = []
    for i, tid in enumerate(env.trajectory_ids):
        if len(found) >= need:
            break
        grasp_by_id, grasp_ids, se2, pos0, rot0 = task_payload(env, tid)
        mode_index = ModeIndex(num_grasps=len(grasp_ids), num_families=8)
        c0 = fit_initial_spline(se2, rcfg.n_ctrl, degree=rcfg.degree)
        known = resample_once(c0, **rcfg.resample_kwargs, degree=rcfg.degree).se2
        h_known = _verify_se2(
            env.robot, env.obj_cmodel, grasp_by_id, grasp_ids, known, pos0, rot0, mode_index, rcfg,
        )
        if not h_known.hard_pass:
            print(f"[ic] skip {tid} known_hard_fail ({i+1} found={len(found)})", flush=True)
            continue
        chosen = None
        for s in np.linspace(0.3, 1.0, 8):
            broken = _linearize_se2(known, float(s))
            cb = fit_initial_spline(broken, rcfg.n_ctrl, degree=rcfg.degree)
            cb[0] = c0[0]
            cb[-1] = c0[-1]
            ref = resample_once(cb, **rcfg.resample_kwargs, degree=rcfg.degree).se2
            h_ref = _verify_se2(
                env.robot, env.obj_cmodel, grasp_by_id, grasp_ids, ref, pos0, rot0, mode_index, rcfg,
            )
            if not h_ref.hard_pass:
                chosen = {
                    "task_id": f"{tid}__lin{float(s):.2f}",
                    "pool_task_id": tid,
                    "strength": float(s),
                    "source": "linearize_cache",
                    "known_feasible_se2": known.tolist(),
                    "reference_se2": ref.tolist(),
                    "known_j_shgdp": float(h_known.j_shgdp),
                    "known_c_star": float(h_known.c_star),
                }
                break
        if chosen is not None:
            found.append(chosen)
            print(f"[ic] accept {tid} strength={chosen['strength']} ({len(found)}/{need})", flush=True)
        else:
            print(f"[ic] keep_pass {tid} ({i+1} found={len(found)})", flush=True)
    return found


def main():
    ensure_pythonpath()
    args = _parse()
    if args.from_opt:
        from new_experiment.datasets.build_optimization_cohorts import main as _opt_main
        import sys
        sys.argv = [
            "build_optimization_cohorts",
            "--config", args.config,
        ]
        if args.output:
            sys.argv += ["--infeasible-out", args.output]
        _opt_main()
        return
    cfg = load_config(args.config)
    out = Path(args.output) if args.output else NEW_EXPERIMENT_ROOT / "datasets" / "cache" / "infeasible_repair.json"
    pool_dir = Path(args.pool_dir) if args.pool_dir else NEW_EXPERIMENT_ROOT / "datasets" / "cache" / "common_pool"
    need = int(cfg.data.calibration_tasks_per_cohort + cfg.data.test_tasks_per_cohort)

    if args.from_cache:
        found = _from_cache(cfg, need)
    else:
        found = _from_pool(pool_dir, need)
        print(f"[ic] pool harvest found={len(found)} need={need}", flush=True)

    n_cal = int(cfg.data.calibration_tasks_per_cohort)
    if len(found) < need:
        print(f"[infeasible] WARNING: only {len(found)} tasks; need {need}", flush=True)
    write_json(out, {
        "calibration": found[:n_cal],
        "test": found[n_cal:n_cal + int(cfg.data.test_tasks_per_cohort)],
        "n_calibration": min(n_cal, len(found)),
        "n_test": max(0, min(int(cfg.data.test_tasks_per_cohort), len(found) - n_cal)),
        "config_hash": cfg.config_hash,
        "source": "linearize_cache" if args.from_cache else "common_pool",
    })
    print(f"[infeasible] cal={min(n_cal, len(found))} test={max(0, len(found)-n_cal)} -> {out}", flush=True)


if __name__ == "__main__":
    main()
