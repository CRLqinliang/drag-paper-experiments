"""Replay Fig. 6(a-d) verification with 10 workers. Does not rerun CMA.

ESDP-CMA: saved proposal and shortlist time, plus one parallel hard-check
of the top K_s=10. Larger shortlists are not verified.
HGDP-CMA: 11 generations. Each generation is one parallel hard-check of its
10 trajectories. The next generation starts only after that check returns.

The first five objects use the no-wall robot. long_bench and big_box use the wall at y=0.88.
big_box and long_bench ESDP trials live in the famgap campaign. HGDP trials live in paired_flat_v1.

    python -m new_experiment.ral_v2.retime_fig6 --object-id bottle
    python -m new_experiment.ral_v2.retime_fig6 --summarize
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from new_experiment.common.config import load_config
from new_experiment.common.pool_utils import make_repair_config
from new_experiment.core.bspline import resample_once
from experiment.pipelines.core.shared import real_pose_seq_from_se2_torch
from new_experiment.core.hgdp import hgdp_verify
from new_experiment.core.mode_index import ModeIndex, action_matrix
from new_experiment.core.repair_v2 import env_blocked_along, grasp_slice_masks
from new_experiment.paths import NEW_EXPERIMENT_ROOT
from new_experiment.ral_v2.campaign import CAMPAIGN, opt_dir
from new_experiment.ral_v2.grasp_io import load_master_grasps
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT, load_grasp_manifest
from new_experiment.ral_v2.objects import get_object
from new_experiment.ral_v2.paired_schema import STRAIGHT_BANK_DIRNAME
WORKERS = 10
HGDP_TASKS = 10
KS_LIST = (10, 30, 50, 110)
OBJECTS = ("bottle", "bunny", "big_screwer", "mug", "pitcher", "long_bench", "big_box")
OPT_HOME = np.array([0.32, 40.21, -82.64, -50.25, 89.32, -80.69]) * np.pi / 180
WALL_Y = {"long_bench": 0.88, "big_box": 0.88}
OUT = RAL_V2_ROOT / "fig6_ks10_time.jsonl"
_W: dict = {}


def _same(a, b) -> bool:
    return (a == b) or (np.isinf(a) and np.isinf(b))


def _prefer_kill() -> None:
    with open("/proc/self/oom_score_adj", "w") as f:
        f.write("1000")


def _init_worker(obj: str):
    _prefer_kill()
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["STAY_PRUNE"] = "0"
    import wrs.modeling.collision_model as mcm

    if obj in WALL_Y:
        from wrs.HuGroup_Qin.robot_sim.nova2_wrsv3gripper_drag_env_with_wall import nova2_gripper_v3
        robot = nova2_gripper_v3(enable_cc=True)
        p = np.array([0.0, WALL_Y[obj], 0.0])
        robot.body.lnk_list[1].loc_pos = p
        robot.body.loc_flange_pose_list[1][0] = p
    else:
        from wrs.HuGroup_Qin.robot_sim.nova2_wrsv3gripper_regrasp_env_without_wall import nova2_gripper_v3
        robot = nova2_gripper_v3(enable_cc=True)
    robot.home_conf = OPT_HOME.copy()
    robot.goto_home_conf()
    spec = get_object(obj)
    cm = mcm.CollisionModel(initor=str(spec.mesh_path))
    grasps = load_master_grasps(obj, 40)
    gsub = list(load_grasp_manifest(obj)["G20_indices"])
    cfg = load_config(NEW_EXPERIMENT_ROOT / "configs" / f"experiment_ral_v2_{obj}.yaml", data_mode="full")
    _W.update(
        robot=robot, cm=cm,
        gmap={i: grasps[g] for i, g in enumerate(gsub)},
        gids=list(range(len(gsub))),
        mi=ModeIndex(len(gsub), 8),
        rcfg=make_repair_config(cfg),
    )


def _poses(se2, pos0, rot0):
    pos, rot = real_pose_seq_from_se2_torch(
        torch.as_tensor(se2, dtype=torch.float32),
        torch.as_tensor(pos0, dtype=torch.float32),
        torch.as_tensor(rot0, dtype=torch.float32),
    )
    return pos.detach().cpu().numpy().astype(np.float64), rot.detach().cpu().numpy().astype(np.float64)


_BLOCKED: dict = {}


def _grasp_job(item):
    wave, traj_i, ki, se2, pos0, rot0 = item
    pos, rot = _poses(se2, pos0, rot0)
    cached = _BLOCKED.get(wave)
    if cached is None:
        _BLOCKED.clear()
        cached = {}
        _BLOCKED[wave] = cached
    blocked = cached.get(traj_i)
    if blocked is None:
        blocked = env_blocked_along(_W["robot"], _W["cm"], pos, rot)
        cached[traj_i] = blocked
    gid = _W["gids"][ki]
    valid, drag = grasp_slice_masks(
        _W["robot"], _W["cm"], _W["gmap"][gid], gid, pos, rot, _W["rcfg"], blocked,
    )
    return traj_i, ki, valid, drag


def _rcfg(obj: str):
    cfg = load_config(NEW_EXPERIMENT_ROOT / "configs" / f"experiment_ral_v2_{obj}.yaml", data_mode="full")
    return make_repair_config(cfg)


def _se2(ctrl, rcfg) -> np.ndarray:
    se2 = resample_once(np.asarray(ctrl), **dict(rcfg.resample_kwargs), degree=rcfg.degree).se2
    return np.asarray(se2)


def _esdp_top(blob: dict, z, rcfg, k: int) -> list[tuple[str, np.ndarray, float]]:
    index = {s["candidate_id"]: i for i, s in enumerate(blob["soft"])}
    src = [v for v in blob["verified_anytime"] if v["candidate_id"] != "tau0"][:int(k)]
    return [
        (v["candidate_id"], _se2(z["soft_ctrl"][index[v["candidate_id"]]], rcfg), float(v["c_star"]))
        for v in src
    ]


def _hgdp_generations(blob: dict, z, rcfg) -> list[list[tuple[str, np.ndarray, float]]]:
    gens: list[list[tuple[str, np.ndarray, float]]] = []
    batch: list[tuple[str, np.ndarray, float]] = []
    current = None
    for i, h in enumerate(blob["hard"]):
        g = int(h["generation"])
        if current is None:
            current = g
        if g != current:
            gens.append(batch)
            batch = []
            current = g
        batch.append((h["candidate_id"], _se2(z["hard_ctrl"][i], rcfg), float(h["c_star"])))
    if batch:
        gens.append(batch)
    return gens


def _base(obj: str, kind: str, method: str) -> Path:
    # Same campaigns as paper/imgs_program/anytime_cost.py.
    famgap = method == "cma_j_esdp" and obj in ("big_box", "long_bench")
    camp = "paired_flat_v1_famgap" if famgap else CAMPAIGN
    return opt_dir(obj, "G20", kind, camp)


def _rows(obj: str, kind: str, method: str) -> list[dict]:
    path = _base(obj, kind, method) / "trials.jsonl"
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def _ids(obj: str, kind: str, method: str, seed: int) -> list[str]:
    return sorted({
        r["task_id"] for r in _rows(obj, kind, method)
        if r.get("method") == method and int(r["seed"]) == seed
    })


def _latest() -> dict:
    out = {}
    if not OUT.is_file():
        return out
    for line in OUT.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            out[row["key"]] = row
    return out


def _prefix_times(wave_s, wave_n) -> dict:
    """HGDP N_ver time is the sum of generation waves up to that many candidates."""
    out = {}
    acc_n = 0
    acc_t = 0.0
    for dt, n in zip(wave_s, wave_n):
        acc_n += int(n)
        acc_t += float(dt)
        for k in KS_LIST:
            if k not in out and acc_n >= k:
                out[k] = acc_t
    if wave_s and KS_LIST[-1] not in out:
        out[KS_LIST[-1]] = acc_t
    return out


def ks_times(row: dict) -> dict:
    """Total T_opt at 10, 30, 50, 110. Accepts rows written before the four-wave change."""
    if not row:
        return {}
    saved = row.get("ks_runtime")
    if saved:
        return {int(k): float(v) for k, v in saved.items()}
    if row.get("method") == "cma_j_esdp" and int(row.get("n_waves") or 0) == 1:
        return {10: float(row["runtime_s"])}
    if row.get("method") == "cma_hard" and row.get("wave_s"):
        return _prefix_times(row["wave_s"], row["wave_n"])
    return {}


def _write(row: dict) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("a") as f:
        f.write(json.dumps(row) + "\n")


def _score_wave(pool, batch, pos0, rot0, rcfg) -> tuple[float, list]:
    """One parallel hard-check. Tasks are (trajectory, grasp), then HG-DP on the merged masks."""
    t0 = time.perf_counter()
    wave = time.perf_counter_ns()
    jobs = []
    for i, (_c, se2, _c0) in enumerate(batch):
        for ki in range(20):
            jobs.append((wave, i, ki, se2, pos0, rot0))
    parts = pool.map(_grasp_job, jobs)
    mi = ModeIndex(20, 8)
    def amat(mu_rg, mu_sw):
        return action_matrix(mi, mu_rg, mu_sw, dtype=torch.float64)
    by = {}
    for traj_i, ki, valid, drag in parts:
        slot = by.setdefault(traj_i, {})
        slot[ki] = (valid, drag)
    got = []
    for i, (cid, _se2, _c0) in enumerate(batch):
        slot = by[i]
        n_pos = slot[0][0].shape[0]
        valid = np.zeros((n_pos, 20 * 8), dtype=bool)
        drag = np.zeros((n_pos - 1, 20 * 8), dtype=bool)
        for ki in range(20):
            v, d = slot[ki]
            valid[:, ki * 8:(ki + 1) * 8] = v
            drag[:, ki * 8:(ki + 1) * 8] = d
        h = hgdp_verify(
            torch.as_tensor(valid), torch.as_tensor(drag), mi, amat,
            mu_rg=rcfg.mu_rg, mu_sw=rcfg.mu_sw,
            lambda_rg=rcfg.lambda_rg, lambda_sw=rcfg.lambda_sw,
            stay_only=False, compute_path_width=False,
        )
        got.append((cid, float(h.c_star), float(h.j_shgdp)))
    return time.perf_counter() - t0, got


def _mismatches(batch, got) -> list:
    by = {c: cs for c, cs, _js in got}
    bad = []
    for cid, _se2, c0 in batch:
        c1 = by[cid]
        if not _same(c0, c1):
            bad.append((cid, c0, c1))
    return bad


def _pool(ctx, obj):
    return ctx.Pool(WORKERS, initializer=_init_worker, initargs=(obj,))


def _missing(method: str, have: dict) -> list:
    if method == "cma_j_esdp":
        return [] if 10 in have else [10]
    if all(k in have for k in KS_LIST):
        return []
    return ["hgdp"]


def run_object(obj: str, n_tasks: int, seed: int, ctx) -> bool:
    latest = _latest()
    rcfg = _rcfg(obj)
    jobs = []
    for kind in ("refinement", "repair"):
        pending = [("cma_j_esdp", tid) for tid in _ids(obj, kind, "cma_j_esdp", seed)]
        pending += [("cma_hard", tid) for tid in _ids(obj, kind, "cma_hard", seed)[:HGDP_TASKS]]
        for method, tid in pending:
            key = f"{obj}:{kind}:{method}:{tid}:{seed}"
            prev = latest.get(key, {})
            if obj in WALL_Y and prev.get("wall_y") != WALL_Y[obj]:
                prev = {}
            have = ks_times(prev)
            missing = _missing(method, have)
            if missing:
                jobs.append((kind, method, tid, key, have, missing))
    if not jobs:
        return False
    pool = _pool(ctx, obj)
    finished = 0
    for kind, method, tid, key, have, missing in jobs:
        base = _base(obj, kind, method)
        r = next(x for x in _rows(obj, kind, method)
                 if x["task_id"] == tid and x["method"] == method and int(x["seed"]) == seed)
        blob = json.loads((base / r["candidate_json"]).read_text())
        z = np.load(base / r["candidate_npz"])
        bank = np.load(RAL_V2_ROOT / obj / STRAIGHT_BANK_DIRNAME / f"{tid}.npz")
        pos0, rot0 = np.asarray(bank["pos0"]), np.asarray(bank["rot0"])
        prev = latest.get(key, {})
        if obj in WALL_Y and prev.get("wall_y") != WALL_Y[obj]:
            prev = {}
        bad = list(prev.get("c_mismatch") or [])
        if method == "cma_j_esdp":
            base_rt = float(r.get("proposal_runtime_s") or 0.0) + float(r.get("shortlist_runtime_s") or 0.0)
            ks_runtime = {str(k): float(v) for k, v in have.items()}
            ks_n = {str(k): int(v) for k, v in (prev.get("ks_n") or {}).items()}
            if "10" not in ks_n and 10 in have:
                ks_n["10"] = 10
            for k in missing:
                batch = _esdp_top(blob, z, rcfg, k)
                dt, got = _score_wave(pool, batch, pos0, rot0, rcfg)
                ks_runtime[str(k)] = base_rt + dt
                ks_n[str(k)] = len(batch)
                bad.extend([[k, cid, c0, c1] for cid, c0, c1 in _mismatches(batch, got)])
            wave_s = []
            wave_n = []
        else:
            base_rt = 0.0
            waves = _hgdp_generations(blob, z, rcfg)
            wave_s, wave_n = [], []
            for batch in waves:
                dt, got = _score_wave(pool, batch, pos0, rot0, rcfg)
                wave_s.append(dt)
                wave_n.append(len(batch))
                bad.extend(_mismatches(batch, got))
            ks_runtime = {str(k): float(v) for k, v in _prefix_times(wave_s, wave_n).items()}
            ks_n = {}
        _write({
            "key": key, "object_id": obj, "kind": kind, "method": method,
            "task_id": tid, "seed": seed, "env": "wall" if obj in WALL_Y else "nowall",
            "wall_y": WALL_Y.get(obj),
            "n_waves": len(wave_s), "wave_n": wave_n, "wave_s": wave_s,
            "proposal_s": base_rt, "ks_runtime": ks_runtime, "ks_n": ks_n,
            "runtime_s": float(ks_runtime.get("10", ks_runtime.get(str(KS_LIST[-1]), 0.0))),
            "c_mismatch": bad, "ok": not bad,
        })
        print(obj, kind[:3], method, tid[:8],
              " ".join(f"{k}:{round(float(ks_runtime[str(k)]), 1)}" for k in KS_LIST if str(k) in ks_runtime),
              "bad", len(bad), flush=True)
        finished += 1
        if finished % 10 == 0:
            pool.close()
            pool.join()
            pool = _pool(ctx, obj)
    pool.close()
    pool.join()
    return True


def summarize() -> None:
    rows = list(_latest().values())
    from collections import defaultdict
    g = defaultdict(lambda: defaultdict(list))
    for r in rows:
        got = ks_times(r)
        for k in KS_LIST:
            if k in got:
                g[(r["object_id"], r["kind"], r["method"])][k].append(got[k])
    for key in sorted(g):
        parts = []
        for k in KS_LIST:
            vals = g[key][k]
            if vals:
                parts.append(f"{k}:n{len(vals)}:{round(float(np.mean(vals)), 1)}")
        print(key, " ".join(parts))
    print("mismatch", sum(not r["ok"] for r in rows), "/", len(rows))


def main() -> None:
    import multiprocessing as mp
    ap = argparse.ArgumentParser()
    ap.add_argument("--object-id", choices=OBJECTS)
    ap.add_argument("--n-tasks", type=int, default=0, help="<=0 means every paired task")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    if args.summarize:
        summarize()
        return
    _prefer_kill()
    objs = (args.object_id,) if args.object_id else OBJECTS
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    ctx = mp.get_context("spawn")
    did = False
    for obj in objs:
        for seed in seeds:
            did = run_object(obj, args.n_tasks, seed, ctx) or did
    if not did:
        while True:
            time.sleep(3600)


if __name__ == "__main__":
    main()
