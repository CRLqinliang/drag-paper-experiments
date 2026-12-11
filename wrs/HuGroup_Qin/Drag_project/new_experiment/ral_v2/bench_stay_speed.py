"""ESDP-Stay speed check on the same tasks.

base: full verification, serial shortlist, downstream re-verifies tau*.
fast: stay pruning, parallel shortlist, downstream reuses tau* masks.

    python -m new_experiment.ral_v2.bench_stay_speed --n 2 --workers 10
"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import replace

import numpy as np

from new_experiment.common.config import load_config
from new_experiment.common.pool_utils import make_repair_config
from new_experiment.core.mode_index import ModeIndex
from new_experiment.experiments.e08_downstream_robot.run import _load_robot_env
from new_experiment.paths import NEW_EXPERIMENT_ROOT
from new_experiment.ral_v2.atomic_io import write_json_atomic
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT, load_grasp_manifest, subset_indices
from new_experiment.ral_v2.paired_schema import STRAIGHT_BANK_DIRNAME
from new_experiment.ral_v2 import refinement_run
from new_experiment.ral_v2.refinement_run import run_object
from new_experiment.ral_v2.run_full_plan_paired import _load_tau_star_inputs, _plan, both_success_task_ids

OBJECTS = ("bottle", "bunny", "big_screwer", "mug", "pitcher")
METHOD = "cma_j_esdp_stay"
KIND = "refinement"
CMA_SEED = 12345  # pycma treats seed=0 as time-based, so base and fast would see different proposals

_cma = refinement_run.run_cmaes_surrogate_fixed110
refinement_run.run_cmaes_surrogate_fixed110 = lambda *a, **k: _cma(*a, **{**k, "seed": CMA_SEED})


def bench_object(obj: str, n: int, workers: int) -> list[dict]:
    ids = both_success_task_ids(obj)[:n]
    root = RAL_V2_ROOT / obj / "results" / "bench_stay_speed"
    bank = RAL_V2_ROOT / obj / STRAIGHT_BANK_DIRNAME
    for mode in ("base", "fast"):
        os.environ["STAY_PRUNE"] = "0" if mode == "base" else "1"
        os.environ["ANYTIME_WORKERS"] = "0" if mode == "base" else str(workers)
        run_object(
            obj, split="test", cohort_kind=KIND, methods=[METHOD], n_seeds=1,
            out_dir=root / mode, bank_dir=bank,
            cohorts_path=RAL_V2_ROOT / obj / "paired_cohorts.json",
            grasp_subset="G20", task_ids=ids, task_cohort_key=KIND,
            hard_cap=10, parallel_shortlist=(mode == "fast"),
        )

    cfg = load_config(NEW_EXPERIMENT_ROOT / "configs" / f"experiment_ral_v2_{obj}.yaml", data_mode="full")
    rcfg = replace(make_repair_config(cfg), stay_only=True)
    gsub = subset_indices(load_grasp_manifest(obj), "G20")
    robot, planner, cm, grasp_all, _ = _load_robot_env(obj)
    gmap = {i: grasp_all[g] for i, g in enumerate(gsub)}
    gids = list(range(len(gsub)))
    mi = ModeIndex(len(gsub), 8)

    rows = []
    for mode in ("base", "fast"):
        os.environ["STAY_PRUNE"] = "0" if mode == "base" else "1"
        trials = {
            r["task_id"]: r
            for r in map(json.loads, (root / mode / "trials.jsonl").read_text().splitlines())
        }
        for tid in ids:
            t = trials[tid]
            row = {
                "object_id": obj, "task_id": tid, "mode": mode,
                "selected_id": t["selected_id"],
                "final_c_star": t["final_c_star"], "final_j_shgdp": t["final_j_shgdp"],
                "t_prepare": t["prepare_runtime_s"],
                "t_proposal": t["proposal_runtime_s"] + t["shortlist_runtime_s"],
                "t_verify": t["hard_runtime_s"],
                "t_down": 0.0, "plan_ok": False, "joint_length": None,
            }
            if t["selected_id"]:
                se2 = np.load(root / mode / t["trajectory_npz"])["final_se2"]
                z = np.load(bank / f"{tid}.npz")
                inputs = _load_tau_star_inputs(root / mode, KIND, tid, METHOD, mi) if mode == "fast" else None
                t0 = time.perf_counter()
                p = _plan(robot, planner, cm, gmap, gids, se2, z["pos0"], z["rot0"], mi, rcfg, inputs=inputs)
                row.update(t_down=time.perf_counter() - t0, plan_ok=p["plan_ok"], joint_length=p["joint_length"])
            row["t_total"] = row["t_prepare"] + row["t_proposal"] + row["t_verify"] + row["t_down"]
            rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--objects", nargs="+", default=list(OBJECTS))
    args = ap.parse_args()

    rows = []
    for obj in args.objects:
        rows += bench_object(obj, args.n, args.workers)
    write_json_atomic(RAL_V2_ROOT / "bench_stay_speed.json", {"rows": rows})

    keys = ("t_prepare", "t_proposal", "t_verify", "t_down", "t_total")
    print(f"{'mode':>5} " + " ".join(f"{k:>10}" for k in keys))
    for mode in ("base", "fast"):
        sub = [r for r in rows if r["mode"] == mode]
        print(f"{mode:>5} " + " ".join(f"{np.median([r[k] for r in sub]):>10.2f}" for k in keys))
    base = {(r["object_id"], r["task_id"]): r for r in rows if r["mode"] == "base"}
    same = 0
    for r in rows:
        if r["mode"] != "fast":
            continue
        b = base[(r["object_id"], r["task_id"])]
        ok = all(b[k] == r[k] for k in ("selected_id", "final_c_star", "final_j_shgdp", "plan_ok", "joint_length"))
        same += ok
        if not ok:
            print("DIFF", r["object_id"], r["task_id"], {k: (b[k], r[k]) for k in ("selected_id", "final_c_star", "final_j_shgdp", "plan_ok", "joint_length")})
    print(f"identical results {same}/{len(base)}")
    print("median over tasks, seconds")


if __name__ == "__main__":
    main()
