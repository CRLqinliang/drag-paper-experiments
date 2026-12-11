"""Precompute broken waypoints/segments for hard-fail e04/e05 trajectories."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from new_experiment.paths import NEW_EXPERIMENT_ROOT, ensure_pythonpath

ensure_pythonpath()

from new_experiment.common.config import load_config
from new_experiment.common.pool_utils import make_repair_config
from new_experiment.common.wrs_env import load_wrs_env, task_payload
from new_experiment.core.hgdp_diagnostics import hgdp_broken_regions
from new_experiment.core.repair_v2 import ModeIndex, verify_se2_with_inputs

ROOT = NEW_EXPERIMENT_ROOT / "experiments"
CACHE = ROOT / "visualization" / "broken_cache.json"
DEFAULT_TAG = "disc_pilot_recal"


def _se2_key(se2) -> str:
    a = np.ascontiguousarray(np.asarray(se2, dtype=np.float64))
    return hashlib.sha1(a.tobytes()).hexdigest()[:16]


def _load_rows(p: Path, name: str):
    return [json.loads(l) for l in (p / name).read_text().splitlines() if l.strip()]


def _parse():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--tag", default=DEFAULT_TAG,
        help="results_* tag, e.g. disc_pilot_recal or test_recal",
    )
    p.add_argument("--e04-dir", default=None)
    p.add_argument("--e05-dir", default=None)
    p.add_argument("--cache", default=str(CACHE))
    p.add_argument(
        "--config",
        default=str(NEW_EXPERIMENT_ROOT / "configs" / "experiment_calibrated.yaml"),
    )
    p.add_argument("--fresh", action="store_true", help="ignore existing cache entries")
    return p.parse_args()


def main():
    args = _parse()
    e04 = Path(args.e04_dir) if args.e04_dir else (
        ROOT / "e04_feasible_refinement" / f"results_{args.tag}"
    )
    e05 = Path(args.e05_dir) if args.e05_dir else (
        ROOT / "e05_infeasible_repair" / f"results_{args.tag}"
    )
    cache_path = Path(args.cache)
    rows4 = _load_rows(e04, "e04_rows.jsonl") if (e04 / "e04_rows.jsonl").exists() else []
    rows5 = _load_rows(e05, "e05_rows.jsonl") if (e05 / "e05_rows.jsonl").exists() else []
    if not rows4 and not rows5:
        raise FileNotFoundError(f"no rows under {e04} / {e05}")
    jobs = []
    for r in rows4:
        if not r["initial_hard_pass"]:
            jobs.append(("e04", e04, r, "initial"))
        if not r["final_hard_pass"]:
            jobs.append(("e04", e04, r, "final"))
    for r in rows5:
        jobs.append(("e05", e05, r, "initial"))
        if not r["final_hard_pass"]:
            jobs.append(("e05", e05, r, "final"))
    print(f"e04={e04} n={len(rows4)}", flush=True)
    print(f"e05={e05} n={len(rows5)}", flush=True)
    print(f"jobs={len(jobs)}", flush=True)

    cfg = load_config(args.config)
    env = load_wrs_env(cfg, need_grasp_only=False)
    rcfg = make_repair_config(cfg)
    out = {} if args.fresh or not cache_path.exists() else json.loads(cache_path.read_text())
    computed = {}

    def compute(pool_tid, se2):
        h = _se2_key(se2)
        if h in computed:
            return computed[h]
        grasp_by_id, grasp_ids, _, pos0, rot0 = task_payload(env, pool_tid)
        mode_index = ModeIndex(num_grasps=len(grasp_ids), num_families=8)
        t1 = time.perf_counter()
        _hres, inputs = verify_se2_with_inputs(
            env.robot, env.obj_cmodel, grasp_by_id, grasp_ids,
            se2, pos0, rot0, mode_index, rcfg,
        )
        report = hgdp_broken_regions(inputs.valid, inputs.drag_valid)
        res = {
            "hard_pass": bool(report.hard_pass),
            "broken_waypoints": list(report.broken_waypoints),
            "broken_segments": list(report.broken_segments),
            "n_waypoints": int(report.n_waypoints),
            "regions": [
                {"lo": int(rg.waypoint_lo), "hi": int(rg.waypoint_hi), "kinds": list(rg.kinds)}
                for rg in report.regions
            ],
            "se2_hash": h,
            "dt": time.perf_counter() - t1,
        }
        computed[h] = res
        print(
            f"  {pool_tid} T={len(se2)} hard={res['hard_pass']} "
            f"n_wp={len(res['broken_waypoints'])} n_seg={len(res['broken_segments'])} "
            f"dt={res['dt']:.1f}s",
            flush=True,
        )
        return res

    for i, (exp, out_dir, r, which) in enumerate(jobs):
        key = f"{r['trajectory_file']}::{which}"
        if key in out and out[key].get("broken_waypoints") is not None:
            continue
        z = np.load(out_dir / r["trajectory_file"])
        se2 = z["initial_se2"] if which == "initial" else z["final_se2"]
        pool = r.get("pool_task_id") or r["task_id"].split("__")[0]
        print(f"[{i+1}/{len(jobs)}] {exp} {which} seed={r['seed']}", flush=True)
        res = compute(pool, se2)
        out[key] = {
            "experiment_id": exp,
            "task_id": r["task_id"],
            "method": r["method"],
            "seed": int(r["seed"]),
            "which": which,
            "trajectory_file": r["trajectory_file"],
            **{k: res[k] for k in (
                "hard_pass", "broken_waypoints", "broken_segments",
                "n_waypoints", "regions", "se2_hash",
            )},
        }

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(out, indent=2))
    print(f"wrote {cache_path} n={len(out)} unique_se2={len(computed)}")


if __name__ == "__main__":
    main()
