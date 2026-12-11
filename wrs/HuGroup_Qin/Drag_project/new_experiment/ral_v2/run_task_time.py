"""Task time = planning + execution, release versus detour.

Same 31 Rf-P0 tasks as release_vs_detour.
  release_first:  existing Fix run, first successful skeleton (planning + arm)
  release_best:   replan only the fastest skeleton from release_vs_detour.jsonl
  detour:         replay the saved ESDP-Stay run with pruning, parallel shortlist,
                  and downstream mask reuse; proposal time is taken from the run

Gripper time is not included.

    python -m new_experiment.ral_v2.run_task_time --object-id bottle
    python -m new_experiment.ral_v2.run_task_time --summarize
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from collections import defaultdict
from dataclasses import replace

import numpy as np
import torch

from new_experiment.common.config import load_config
from new_experiment.common.pool_utils import make_repair_config
from new_experiment.core.bspline import resample_once
from new_experiment.core.cstar1_skeletons import enumerate_cstar1_skeletons
from new_experiment.core.hgdp_from_qlists import QlistHgdpInputs
from new_experiment.core.mode_index import ModeIndex
from new_experiment.core.repair_v2 import verify_se2_with_inputs
from new_experiment.experiments.e08_downstream_robot.run import _load_robot_env, plan_release_skeleton
from new_experiment.paths import NEW_EXPERIMENT_ROOT
from new_experiment.ral_v2.campaign import downstream_policy_dir, policy_opt_dir
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT, load_grasp_manifest, subset_indices
from new_experiment.ral_v2.paired_schema import STRAIGHT_BANK_DIRNAME
from new_experiment.ral_v2.refinement_run import _select_j_shgdp
from new_experiment.ral_v2.run_full_plan_paired import _plan, _pose
from new_experiment.ral_v2.run_release_vs_detour import JOBS

OUT = RAL_V2_ROOT / "task_time.jsonl"
SRC = RAL_V2_ROOT / "release_vs_detour.jsonl"
_W: dict = {}


def _init_worker(obj):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["STAY_PRUNE"] = "1"
    gsub = subset_indices(load_grasp_manifest(obj), "G20")
    robot, _, cm, grasp_all, _ = _load_robot_env(obj)
    _W.update(robot=robot, cm=cm, gmap={i: grasp_all[g] for i, g in enumerate(gsub)},
              gids=list(range(len(gsub))), mi=ModeIndex(len(gsub), 8))


def _worker_verify(item):
    cid, se2, pos0, rot0, rcfg = item
    t0 = time.perf_counter()
    h, inputs = verify_se2_with_inputs(
        _W["robot"], _W["cm"], _W["gmap"], _W["gids"], se2,
        torch.as_tensor(pos0, dtype=torch.float32), torch.as_tensor(rot0, dtype=torch.float32),
        _W["mi"], rcfg,
    )
    return {
        "candidate_id": cid, "c_star": float(h.c_star), "j_shgdp": float(h.j_shgdp),
        "hard_pass": bool(h.hard_pass), "hard_runtime_s": time.perf_counter() - t0,
        "valid": inputs.valid.numpy(), "drag_valid": inputs.drag_valid.numpy(),
    }


def _jsonl(path):
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.is_file() else []


def _write(row):
    with OUT.open("a") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")


def _best_release(obj):
    best = {}
    for r in _jsonl(SRC):
        if r["object_id"] != obj or r["kind"] != "release" or not r.get("ok") or r.get("t_arm") is None:
            continue
        if r["task_id"] not in best or r["t_arm"] < best[r["task_id"]]["t_arm"]:
            best[r["task_id"]] = r
    return best


def run_object(obj, campaign, workers):
    done = {r["key"] for r in _jsonl(OUT)}
    best = _best_release(obj)
    exec_dir = downstream_policy_dir(obj, campaign)
    exec_dir = exec_dir.with_name(exec_dir.name + "_exec_cost")
    fix = {
        r["task_id"]: r for r in _jsonl(exec_dir / "full_plan_policies.jsonl")
        if r["policy"] == "fixed_mode" and r.get("plan_ok")
    }
    ids = [tid for tid in best if tid in fix]
    if not ids:
        return
    cfg = load_config(NEW_EXPERIMENT_ROOT / "configs" / f"experiment_ral_v2_{obj}.yaml", data_mode="full")
    rcfg = make_repair_config(cfg)
    stay = replace(rcfg, stay_only=True)
    gsub = subset_indices(load_grasp_manifest(obj), "G20")
    robot, planner, cm, grasp_all, _ = _load_robot_env(obj)
    gmap = {i: grasp_all[g] for i, g in enumerate(gsub)}
    gids = list(range(len(gsub)))
    mi = ModeIndex(len(gsub), 8)
    bank = RAL_V2_ROOT / obj / STRAIGHT_BANK_DIRNAME
    opt = policy_opt_dir(obj, "path_only", campaign)
    trials = {r["task_id"]: r for r in _jsonl(opt / "trials.jsonl")}
    pool = mp.get_context("spawn").Pool(workers, initializer=_init_worker, initargs=(obj,))

    for tid in ids:
        z = np.load(bank / f"{tid}.npz")
        p0 = torch.as_tensor(z["pos0"], dtype=torch.float32)
        r0 = torch.as_tensor(z["rot0"], dtype=torch.float32)

        key = f"{obj}:{tid}:release_first"
        if key not in done:
            f = fix[tid]
            _write({"key": key, "object_id": obj, "task_id": tid, "kind": "release_first",
                    "t_plan": f["downstream_planning_time"], "t_arm": f["t_arm"]})

        key = f"{obj}:{tid}:release_best"
        if key not in done:
            print(obj, tid[:8], "release_best", flush=True)
            t0 = time.perf_counter()
            h, inputs = verify_se2_with_inputs(robot, cm, gmap, gids, np.asarray(z["se2"]), p0, r0, mi, rcfg)
            skels = enumerate_cstar1_skeletons(inputs.valid.numpy(), inputs.drag_valid.numpy(), mi)
            t_graph = time.perf_counter() - t0
            sig = tuple(best[tid]["sig"])
            sk = next(s for s in skels if list(s.signature) == list(sig))
            pos, rot = _pose(z["se2"], z["pos0"], z["rot0"])
            t1 = time.perf_counter()
            out = plan_release_skeleton(
                robot=robot, planner=planner, obj_cmodel=cm, grasp_by_id=gmap, grasp_ids=gids,
                pos_seq=pos, rot_seq=rot, skeleton=sk, mode_index=mi, rrt_max_time=30.0,
                tau_joint=float(rcfg.tau_joint), lin_distance=0.07, with_home=False,
            )
            _write({"key": key, "object_id": obj, "task_id": tid, "kind": "release_best",
                    "ok": bool(out.get("success")), "t_graph": t_graph,
                    "t_plan": t_graph + time.perf_counter() - t1, "t_arm": out.get("t_arm")})

        key = f"{obj}:{tid}:detour"
        if key in done:
            continue
        print(obj, tid[:8], "detour", flush=True)
        tr = trials[tid]
        blob = json.loads((opt / tr["candidate_json"]).read_text())
        npz = np.load(opt / tr["candidate_npz"])
        ctrl = {s["candidate_id"]: npz["soft_ctrl"][i] for i, s in enumerate(blob["soft"])}
        short = [v["candidate_id"] for v in blob["verified"] if v.get("shortlist")]
        se2s = [np.asarray(resample_once(ctrl[c], **rcfg.resample_kwargs, degree=rcfg.degree).se2) for c in short]

        t0 = time.perf_counter()
        h0, _ = verify_se2_with_inputs(robot, cm, gmap, gids, np.asarray(npz["initial_se2"]), p0, r0, mi, stay)
        t_tau0 = time.perf_counter() - t0
        t1 = time.perf_counter()
        res = pool.map(_worker_verify, [(c, s, z["pos0"], z["rot0"], stay) for c, s in zip(short, se2s)], chunksize=1)
        t_short = time.perf_counter() - t1
        cands = [{"candidate_id": "tau0", "c_star": float(h0.c_star), "j_shgdp": float(h0.j_shgdp),
                  "hard_pass": bool(h0.hard_pass)}] + res
        sel = _select_j_shgdp(cands)
        row = {"key": key, "object_id": obj, "task_id": tid, "kind": "detour",
               "t_proposal": tr["proposal_runtime_s"] + tr["shortlist_runtime_s"],
               "t_tau0": t_tau0, "t_shortlist": t_short,
               "t_shortlist_serial": float(sum(r["hard_runtime_s"] for r in res)),
               "selected_id": None if sel is None else sel["candidate_id"],
               "same_selection": (None if sel is None else sel["candidate_id"]) == tr["selected_id"],
               "ok": False}
        if sel is not None and sel["candidate_id"] != "tau0":
            r = res[short.index(sel["candidate_id"])]
            inp = QlistHgdpInputs(mi, torch.as_tensor(r["valid"]), torch.as_tensor(r["drag_valid"]))
            p = _plan(robot, planner, cm, gmap, gids, se2s[short.index(sel["candidate_id"])],
                      z["pos0"], z["rot0"], mi, stay, inputs=inp)
            row.update(ok=bool(p["plan_ok"]), t_down=p["planning_time_s"], t_arm=p.get("t_arm"))
        row["t_plan"] = row["t_proposal"] + row["t_tau0"] + row["t_shortlist"] + row.get("t_down", 0.0)
        _write(row)
    pool.close()
    pool.join()


def summarize():
    rows = _jsonl(OUT)
    by = defaultdict(dict)
    for r in rows:
        by[(r["object_id"], r["task_id"])][r["kind"]] = r
    keys = ("release_first", "release_best", "detour")
    full = [v for v in by.values() if all(k in v and v[k].get("t_arm") is not None for k in keys)]
    print(f"tasks {len(full)}, same detour selection {sum(v['detour']['same_selection'] for v in full)}")
    print(f"{'':14} {'plan':>7} {'arm':>7} {'task':>7}   median s")
    for k in keys:
        plan = np.array([v[k]["t_plan"] for v in full])
        arm = np.array([v[k]["t_arm"] for v in full])
        print(f"{k:14} {np.median(plan):7.2f} {np.median(arm):7.2f} {np.median(plan + arm):7.2f}")
    task = {k: np.array([v[k]["t_plan"] + v[k]["t_arm"] for v in full]) for k in keys}
    for k in ("release_first", "release_best"):
        print(f"detour task shorter than {k}: {int((task['detour'] < task[k]).sum())}/{len(full)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--object-id", default="")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    if not args.summarize:
        os.environ["STAY_PRUNE"] = "1"
        for obj, campaign in JOBS:
            if not args.object_id or obj == args.object_id:
                run_object(obj, campaign, args.workers)
    summarize()


if __name__ == "__main__":
    main()
