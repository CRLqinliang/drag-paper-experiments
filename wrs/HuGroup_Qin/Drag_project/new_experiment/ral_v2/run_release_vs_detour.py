"""Release versus detour execution time.

For each Rf-P0 task where both policies already succeed:
  release: straight tau0, up to 50 C*=1 skeletons, keep every successful plan
  detour:  every graph-verified C*=0 proposal, drag only

Gripper time is not included. Rows append to ral_v2/release_vs_detour.jsonl.

    python -m new_experiment.ral_v2.run_release_vs_detour --object-id bottle
    python -m new_experiment.ral_v2.run_release_vs_detour --summarize
"""
from __future__ import annotations

import argparse
import gc
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from new_experiment.common.config import load_config
from new_experiment.common.pool_utils import make_repair_config
from new_experiment.core.bspline import resample_once
from new_experiment.core.cstar1_skeletons import enumerate_cstar1_skeletons
from new_experiment.core.mode_index import ModeIndex
from new_experiment.core.release_planner import (
    arm_time,
    check_dense_drag_segment,
    resolve_mode_joint,
)
from new_experiment.core.repair_v2 import verify_se2_with_inputs
from new_experiment.experiments.e08_downstream_robot.run import (
    _load_robot_env,
    plan_release_skeleton,
)
from new_experiment.paths import NEW_EXPERIMENT_ROOT
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT, load_grasp_manifest, subset_indices
from new_experiment.ral_v2.objects import get_object
from new_experiment.ral_v2.paired_schema import STRAIGHT_BANK_DIRNAME
from new_experiment.ral_v2.run_full_plan_paired import _pose, both_success_task_ids
from new_experiment.ral_v2.stretch import stretch_ratio

OUT = RAL_V2_ROOT / "release_vs_detour.jsonl"
JOBS = (
    ("bottle", "paired_flat_v1"),
    ("bunny", "paired_flat_v1"),
    ("big_screwer", "paired_flat_v1"),
    ("mug", "paired_flat_v1"),
    ("pitcher", "paired_flat_v1"),
    ("long_bench", "paired_flat_v1"),
    ("big_box", "paired_flat_v1_famgap"),
)
MAX_SKEL = 50


def _done() -> set[str]:
    if not OUT.is_file():
        return set()
    return {json.loads(l)["key"] for l in OUT.read_text().splitlines() if l.strip()}


def _write(row: dict) -> None:
    with OUT.open("a") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")


def _candidate(obj: str, campaign: str, task_id: str) -> Path | None:
    base = RAL_V2_ROOT / obj / "results" / f"RAL_paired_{campaign}_G20_refinement" / "candidates"
    hits = list(base.glob(f"*/{task_id}/cma_j_esdp_seed0.json"))
    return hits[0] if hits else None


def _drag(robot, obj, gmap, gids, se2, pos0, rot0, mi, rcfg):
    h, inputs = verify_se2_with_inputs(
        robot, obj, gmap, gids, se2,
        torch.as_tensor(pos0, dtype=torch.float32),
        torch.as_tensor(rot0, dtype=torch.float32),
        mi, replace(rcfg, stay_only=True),
    )
    if not (h.hard_pass and float(h.c_star) == 0.0):
        return None
    valid = inputs.valid.detach().cpu().numpy()
    drag = inputs.drag_valid.detach().cpu().numpy()
    pos, rot = _pose(se2, pos0, rot0)
    for u in np.flatnonzero(valid[0]):
        if not (valid[:, u].all() and drag[:, u].all()):
            continue
        g, fam = mi.grasp_of(int(u)), mi.family_of(int(u))
        j0 = resolve_mode_joint(robot, obj, gmap[g], pos[0], rot[0], fam)
        if j0 is None:
            continue
        seg = check_dense_drag_segment(
            robot, obj, gmap[g], pos, rot, j0, tau_joint=float(rcfg.tau_joint),
        )
        if seg.get("success"):
            return float(arm_time(seg["jv_list"])), float(seg["L_drag"])
    return None


def _release(robot, planner, cm, gmap, gids, se2, pos0, rot0, mi, rcfg, obj, tid, done):
    h, inputs = verify_se2_with_inputs(
        robot, cm, gmap, gids, se2,
        torch.as_tensor(pos0, dtype=torch.float32),
        torch.as_tensor(rot0, dtype=torch.float32),
        mi, rcfg,
    )
    if not h.hard_pass:
        return
    valid = inputs.valid.detach().cpu().numpy()
    drag = inputs.drag_valid.detach().cpu().numpy()
    skels = enumerate_cstar1_skeletons(valid, drag, mi)
    order = np.random.default_rng(0).permutation(len(skels))[:MAX_SKEL]
    pos, rot = _pose(se2, pos0, rot0)
    for rank, idx in enumerate(order, 1):
        key = f"{obj}:{tid}:release:{rank}"
        if key in done:
            continue
        sk = skels[int(idx)]
        out = plan_release_skeleton(
            robot=robot, planner=planner, obj_cmodel=cm,
            grasp_by_id=gmap, grasp_ids=gids,
            pos_seq=pos, rot_seq=rot, skeleton=sk,
            mode_index=mi, rrt_max_time=30.0, tau_joint=float(rcfg.tau_joint),
            lin_distance=0.07, with_home=False,
        )
        _write({
            "key": key, "object_id": obj, "task_id": tid, "kind": "release",
            "rank": rank, "sig": list(sk.signature), "n_skel": len(skels),
            "ok": bool(out.get("success")),
            "t_arm": out.get("t_arm"), "t_rel": out.get("t_rel"), "t_rel_lb": out.get("t_rel_lb"),
            "L_drag": out.get("L_drag"), "L_rel": out.get("L_rel"), "L_rel_lb": out.get("L_rel_lb"),
        })
        done.add(key)


def run_object(obj: str, campaign: str, max_tasks: int) -> None:
    ids = both_success_task_ids(obj, campaign)
    if max_tasks:
        ids = ids[:max_tasks]
    done = _done()
    cfg = load_config(NEW_EXPERIMENT_ROOT / "configs" / f"experiment_ral_v2_{obj}.yaml", data_mode="full")
    rcfg = make_repair_config(cfg)
    radius = float(get_object(obj).object_radius)
    gsub = subset_indices(load_grasp_manifest(obj), "G20")
    robot, planner, cm, grasp_all, _ = _load_robot_env(obj)
    gmap = {i: grasp_all[g] for i, g in enumerate(gsub)}
    gids = list(range(len(gsub)))
    mi = ModeIndex(len(gsub), 8)
    bank = RAL_V2_ROOT / obj / STRAIGHT_BANK_DIRNAME
    for n, tid in enumerate(ids, 1):
        z = np.load(bank / f"{tid}.npz")
        tau0 = np.asarray(z["se2"])
        print(obj, n, tid[:8], "release", flush=True)
        _release(robot, planner, cm, gmap, gids, tau0, z["pos0"], z["rot0"], mi, rcfg, obj, tid, done)
        cand = _candidate(obj, campaign, tid)
        if cand is None:
            print(obj, tid[:8], "no candidate", flush=True)
            continue
        blob = json.loads(cand.read_text())
        ctrl = np.load(cand.with_suffix(".npz"))["soft_ctrl"]
        by_id = {s["candidate_id"]: ctrl[i] for i, s in enumerate(blob["soft"])}
        zeros = [
            v for v in (blob.get("verified_anytime") or blob["verified"])
            if v.get("hard_pass") and v.get("c_star") == 0.0 and v["candidate_id"] != "tau0"
        ]
        print(obj, n, tid[:8], "detour", len(zeros), flush=True)
        for v in zeros:
            key = f"{obj}:{tid}:detour:{v['candidate_id']}"
            if key in done:
                continue
            se2 = np.asarray(resample_once(
                by_id[v["candidate_id"]], **rcfg.resample_kwargs, degree=rcfg.degree,
            ).se2)
            got = _drag(robot, cm, gmap, gids, se2, z["pos0"], z["rot0"], mi, rcfg)
            _write({
                "key": key, "object_id": obj, "task_id": tid, "kind": "detour",
                "candidate_id": v["candidate_id"], "j_dev": v["j_dev"],
                "stretch": float(stretch_ratio(se2, tau0, radius)),
                "ok": got is not None,
                "t_arm": None if got is None else got[0],
                "L_drag": None if got is None else got[1],
            })
            done.add(key)
        gc.collect()


def summarize() -> None:
    rows = [json.loads(l) for l in OUT.read_text().splitlines() if l.strip()] if OUT.is_file() else []
    tasks = sorted({(r["object_id"], r["task_id"]) for r in rows})
    print(f"{'obj':12} {'task':8} {'rel n':5} {'best rel':8} {'first':8} {'det n':5} {'det min':8} {'det max':8} {'detour faster'}")
    n_faster = n_both = 0
    for obj, tid in tasks:
        rel = [r for r in rows if r["object_id"] == obj and r["task_id"] == tid and r["kind"] == "release" and r.get("ok")]
        det = [r for r in rows if r["object_id"] == obj and r["task_id"] == tid and r["kind"] == "detour" and r.get("ok")]
        if not rel or not det:
            continue
        n_both += 1
        best = min(r["t_arm"] for r in rel)
        first = min(rel, key=lambda r: r["rank"])["t_arm"]
        lo, hi = min(r["t_arm"] for r in det), max(r["t_arm"] for r in det)
        faster = hi < best
        n_faster += faster
        print(f"{obj:12} {tid[:8]:8} {len(rel):5} {best:8.2f} {first:8.2f} {len(det):5} {lo:8.2f} {hi:8.2f} {faster}")
    print(f"slowest detour still faster than best release: {n_faster}/{n_both}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--object-id", default="")
    ap.add_argument("--max-tasks", type=int, default=0)
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    if args.summarize:
        summarize()
        return
    jobs = [j for j in JOBS if not args.object_id or j[0] == args.object_id]
    for obj, campaign in jobs:
        run_object(obj, campaign, args.max_tasks)
    summarize()


if __name__ == "__main__":
    main()
