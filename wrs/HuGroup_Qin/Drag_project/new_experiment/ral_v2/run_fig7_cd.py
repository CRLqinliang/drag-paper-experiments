"""Fig. 7(c)(d) task time for Table I refinement, ESDP-CMA, K_s=5.

Does not rerun CMA. One parallel hard-check of the saved top 5, then
downstream planning of tau0 and of the lexmin winner. Repair is not included.
Tasks with saved C*(tau0)=0 are not loaded. After the replay, a task is
skipped when the replayed C*(tau0) is not a positive finite release count.

Direct time is dense-drag plus release planning of tau0, plus TOPP-RA.
Optimized time always adds the saved proposal and shortlist time and this
top-5 hard check. The executed trajectory is the lexmin of {tau0} plus the
top 5 under the replayed (C*, J_hgdp). C*=0 plans drag only. A positive C*
plans the remaining releases. If that plan fails, or the winner is tau0,
tau0 is executed and the search time is still counted. The tau0 hard check
is stored and added to neither side. Gripper time is not included.

Each of three draws shuffles up to 10 sequences and plans until the first
success. Planning time includes the failed attempts. Execution time is that
one sequence. A task averages the draws that succeed.

(c) averages plan, execution, and total time over every paired task.
(d) groups pairs whose winner is a new trajectory by that trajectory's C*.
Runs that still execute tau0 are reported separately.

Finished tasks are appended to fig7_cd_ks5.jsonl and skipped on resume.
Before each task, exit when MemAvailable is below 6 GB so the watchdog can
restart later. Workers set oom_score_adj to 1000.

    python -m new_experiment.ral_v2.run_fig7_cd
    python -m new_experiment.ral_v2.run_fig7_cd --summarize
"""
from __future__ import annotations

import argparse
import json
import os
import time
import zlib

import numpy as np
import torch

from experiment.pipelines.core.shared import real_pose_seq_from_se2_torch
from new_experiment.common.config import load_config
from new_experiment.common.pool_utils import make_repair_config
from new_experiment.core.bspline import resample_once
from new_experiment.core.hgdp import hgdp_verify
from new_experiment.core.mode_index import ModeIndex, action_matrix
from new_experiment.core.release_planner import (
    OPEN_JAW,
    arm_time,
    check_dense_drag_segment,
    plan_release_motion,
    resolve_mode_joint,
)
from new_experiment.core.repair_v2 import env_blocked_along, grasp_slice_masks
from new_experiment.paths import NEW_EXPERIMENT_ROOT
from new_experiment.ral_v2.campaign import CAMPAIGN, opt_dir
from new_experiment.ral_v2.grasp_io import load_master_grasps
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT, load_grasp_manifest
from new_experiment.ral_v2.objects import get_object
from new_experiment.ral_v2.paired_schema import STRAIGHT_BANK_DIRNAME

KS = 5
N_SEQ = 10
N_DRAW = 3
POOL_CAP = 40
WORKERS = 10
MEM_START_KB = 6_000_000
OBJECTS = ("bottle", "bunny", "big_screwer", "mug", "pitcher", "long_bench", "big_box")
OPT_HOME = np.array([0.32, 40.21, -82.64, -50.25, 89.32, -80.69]) * np.pi / 180
WALL_Y = {"long_bench": 0.88, "big_box": 0.88}
OUT = RAL_V2_ROOT / "fig7_cd_ks5.jsonl"
_INF = 1e12
_W: dict = {}
_BLOCKED: dict = {}


def _robot(obj: str):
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
    gmap = {i: grasps[g] for i, g in enumerate(gsub)}
    cfg = load_config(NEW_EXPERIMENT_ROOT / "configs" / f"experiment_ral_v2_{obj}.yaml", data_mode="full")
    return robot, cm, gmap, ModeIndex(len(gsub), 8), make_repair_config(cfg)


def _prefer_kill() -> None:
    with open("/proc/self/oom_score_adj", "w") as f:
        f.write("1000")


def _mem_kb() -> int:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1])
    raise RuntimeError("MemAvailable missing")


def _init_worker(obj: str):
    _prefer_kill()
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["STAY_PRUNE"] = "0"
    robot, cm, gmap, mi, rcfg = _robot(obj)
    _W.update(robot=robot, cm=cm, gmap=gmap, mi=mi, rcfg=rcfg)


def _poses(se2, pos0, rot0):
    pos, rot = real_pose_seq_from_se2_torch(
        torch.as_tensor(se2, dtype=torch.float32),
        torch.as_tensor(pos0, dtype=torch.float32),
        torch.as_tensor(rot0, dtype=torch.float32),
    )
    return pos.detach().cpu().numpy().astype(np.float64), rot.detach().cpu().numpy().astype(np.float64)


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
    gid = ki
    valid, drag = grasp_slice_masks(
        _W["robot"], _W["cm"], _W["gmap"][gid], gid, pos, rot, _W["rcfg"], blocked,
    )
    return traj_i, ki, valid, drag


def _rcfg(obj: str):
    cfg = load_config(NEW_EXPERIMENT_ROOT / "configs" / f"experiment_ral_v2_{obj}.yaml", data_mode="full")
    return make_repair_config(cfg)


def _se2(ctrl, rcfg) -> np.ndarray:
    return np.asarray(resample_once(np.asarray(ctrl), **dict(rcfg.resample_kwargs), degree=rcfg.degree).se2)


def _base(obj: str):
    camp = "paired_flat_v1_famgap" if obj in WALL_Y else CAMPAIGN
    return opt_dir(obj, "G20", "refinement", camp)


def _rows(obj: str) -> list[dict]:
    path = _base(obj) / "trials.jsonl"
    out = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("method") == "cma_j_esdp":
            out.append(row)
    return out


def _done() -> set[str]:
    if not OUT.is_file():
        return set()
    return {json.loads(line)["key"] for line in OUT.read_text().splitlines() if line.strip()}


def _write(row: dict) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("a") as f:
        f.write(json.dumps(row) + "\n")


def _score_wave(pool, batch, pos0, rot0, rcfg):
    """One parallel hard-check. Returns wall time and per-trajectory masks."""
    t0 = time.perf_counter()
    wave = time.perf_counter_ns()
    jobs = []
    for i, (_cid, se2, _c0) in enumerate(batch):
        for ki in range(20):
            jobs.append((wave, i, ki, se2, pos0, rot0))
    parts = pool.map(_grasp_job, jobs)
    mi = ModeIndex(20, 8)

    def amat(mu_rg, mu_sw):
        return action_matrix(mi, mu_rg, mu_sw, dtype=torch.float64)

    by = {}
    for traj_i, ki, valid, drag in parts:
        by.setdefault(traj_i, {})[ki] = (valid, drag)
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
        got.append((cid, float(h.c_star), float(h.j_shgdp), bool(h.hard_pass), valid, drag))
    return time.perf_counter() - t0, got


def _min_cost(valid, drag, cost):
    n_pos, n_mode = valid.shape
    best = np.full((n_pos, n_mode), _INF)
    best[0, valid[0]] = 0.0
    carry = valid[1] & drag[0] & valid[0]
    best[1, carry] = 0.0
    for layer in range(1, n_pos - 1):
        release = (best[layer][:, None] + cost).min(axis=0)
        release = np.where(valid[layer], release, _INF)
        nxt = valid[layer + 1] & drag[layer]
        best[layer + 1] = np.where(nxt, release, _INF)
    return best


def _one_path(best, cost, valid, rng):
    n_pos = best.shape[0]
    goal = float(best[-1].min())
    if goal >= _INF / 2:
        return None
    ends = np.flatnonzero(np.abs(best[-1] - goal) < 1e-6)
    mode = int(rng.choice(ends))
    modes = np.empty(n_pos, dtype=int)
    modes[-1] = mode
    for target in range(n_pos - 1, 1, -1):
        layer = target - 1
        here = float(best[target, mode])
        slack = best[layer] + cost[:, mode] - here
        pred = np.flatnonzero(valid[layer] & (best[layer] < _INF / 2) & (np.abs(slack) < 1e-6))
        if pred.size == 0:
            return None
        mode = int(rng.choice(pred))
        modes[layer] = mode
    modes[0] = modes[1]
    return modes


def _changes(modes) -> list:
    out = [[0, int(modes[0])]]
    for i in range(1, len(modes)):
        if modes[i] != modes[i - 1]:
            out.append([int(i), int(modes[i])])
    return out


def _to_plan(modes):
    """Viterbi stores the pre-release mode at the release waypoint.

    Downstream planning stores the post-release mode there, which is one
    waypoint earlier. ``plan_release_skeleton`` uses that encoding.
    """
    out = np.empty_like(modes)
    out[:-1] = modes[1:]
    out[-1] = modes[-1]
    return out


def _sequences(valid, drag, cost, rng):
    """Up to POOL_CAP minimum-release mode paths, in planning order."""
    best = _min_cost(valid, drag, cost)
    goal = float(best[-1].min())
    if goal >= _INF / 2:
        return []
    if goal <= 1e-6:
        stay = np.flatnonzero(best[-1] <= 1e-6)
        rng.shuffle(stay)
        return [np.full(valid.shape[0], int(u), dtype=int) for u in stay]
    found = {}
    for _ in range(800):
        modes = _one_path(best, cost, valid, rng)
        if modes is None:
            continue
        n_rel = int(np.count_nonzero(modes[1:] != modes[:-1]))
        if abs(n_rel - goal) > 1e-6:
            continue
        planned = _to_plan(modes)
        found.setdefault(tuple(tuple(p) for p in _changes(planned)), planned)
        if len(found) >= POOL_CAP:
            break
    return list(found.values())


def _plan_modes(robot, planner, cm, gmap, mi, pos, rot, modes, tau):
    t0 = time.perf_counter()
    n_pos = len(modes)
    points = [0]
    for i in range(1, n_pos):
        if modes[i] != modes[i - 1]:
            points.append(i)
    if points[-1] != n_pos - 1:
        points.append(n_pos - 1)
    t_drag = 0.0
    t_rel = 0.0
    for a, b in zip(points[:-1], points[1:]):
        mode = int(modes[a])
        grasp = gmap[mi.grasp_of(mode)]
        fam = mi.family_of(mode)
        j0 = resolve_mode_joint(robot, cm, grasp, pos[a], rot[a], fam)
        if j0 is None:
            return None
        drag = check_dense_drag_segment(
            robot, cm, grasp, pos[a:b + 1], rot[a:b + 1], j0, tau_joint=tau,
        )
        if not drag.get("success"):
            return None
        t_drag += arm_time(drag.get("jv_list"))
        if int(modes[b]) == mode:
            continue
        mode2 = int(modes[b])
        grasp2 = gmap[mi.grasp_of(mode2)]
        fam2 = mi.family_of(mode2)
        j_src = resolve_mode_joint(robot, cm, grasp, pos[b], rot[b], fam)
        j_dst = resolve_mode_joint(robot, cm, grasp2, pos[b], rot[b], fam2)
        if j_src is None or j_dst is None:
            return None
        cm.pos = pos[b].copy()
        cm.rotmat = rot[b].copy()
        rel = plan_release_motion(
            planner, robot, j_src, j_dst, cm,
            depart_ee_values=OPEN_JAW, approach_ee_values=OPEN_JAW,
            depart_distance=0.07, approach_distance=0.07, max_time=30.0,
        )
        if not rel.get("success"):
            return None
        t_rel += float(rel["t_rel"])
    return {
        "t_seq": time.perf_counter() - t0,
        "t_drag": t_drag,
        "t_rel": t_rel,
        "t_arm": t_drag + t_rel,
    }


def _plan_one(plan, modes, cache, reuse):
    key = tuple(int(m) for m in modes)
    if reuse and key in cache:
        return cache[key]
    t0 = time.perf_counter()
    got = plan(modes)
    item = {"ok": got is not None, "t_try": time.perf_counter() - t0, "sig": _changes(modes)}
    if got is not None:
        item["t_arm"] = float(got["t_arm"])
    if reuse:
        cache[key] = item
    return item


def _time_draws(plan, seqs, rng, reuse: bool):
    cache = {}
    draws = []
    for _ in range(N_DRAW):
        order = list(seqs)
        rng.shuffle(order)
        tried = []
        hit = None
        for modes in order[:N_SEQ]:
            item = _plan_one(plan, modes, cache, reuse)
            tried.append(item)
            if item["ok"]:
                hit = item
                break
        t_plan = float(sum(it["t_try"] for it in tried))
        if hit is None:
            row = {"ok": False, "t_seq": t_plan, "t_arm": 0.0, "n_tries": len(tried)}
        else:
            row = {
                "ok": True, "t_seq": t_plan, "t_arm": hit["t_arm"],
                "n_tries": len(tried), "sig": hit["sig"],
            }
        draws.append([row])
    return draws


def _top5(blob, z, rcfg):
    index = {s["candidate_id"]: i for i, s in enumerate(blob["soft"])}
    src = [v for v in blob["verified_anytime"] if v["candidate_id"] != "tau0"][:KS]
    out = []
    for v in src:
        ctrl = z["soft_ctrl"][index[v["candidate_id"]]]
        out.append({
            "id": v["candidate_id"],
            "se2": _se2(ctrl, rcfg),
            "c": float(v["c_star"]),
            "j": float(v["j_shgdp"]),
            "j_dev": float(v["j_dev"]),
            "hard_pass": bool(v.get("hard_pass")),
        })
    tau0 = next(v for v in blob["verified_anytime"] if v["candidate_id"] == "tau0")
    return out, {
        "id": "tau0",
        "c": float(tau0["c_star"]),
        "j": float(tau0["j_shgdp"]),
        "j_dev": 0.0,
        "hard_pass": bool(tau0.get("hard_pass")),
    }


def _load_parent(obj: str):
    from wrs.HuGroup_Qin.Shared_grasp_project.util.anime_show_shared_grasp_trajectory import (
        PickPlacePlannerFromModel,
    )
    robot, cm, gmap, mi, rcfg = _robot(obj)
    return robot, PickPlacePlannerFromModel(robot), cm, gmap, mi, rcfg


def _plan_graph(robot, planner, cm, gmap, mi, pos, rot, tau, valid, drag, cost, rng, reuse):
    seqs = _sequences(valid, drag, cost, rng)
    draws = _time_draws(
        lambda modes: _plan_modes(robot, planner, cm, gmap, mi, pos, rot, modes, tau),
        seqs, rng, reuse,
    )
    return {"n_seq": len(seqs), "draws": draws}


def _usable(c_star, j_score, hard_pass) -> bool:
    return bool(hard_pass) and bool(np.isfinite(c_star)) and bool(np.isfinite(j_score))


def _lex(cands):
    ok = [c for c in cands if _usable(c["c"], c["j"], c["hard_pass"])]
    if not ok:
        return None
    return min(ok, key=lambda c: (float(c["c"]), float(c["j"]), str(c["id"])))


def _draws_ok(draws) -> bool:
    return any(item.get("ok") for group in draws for item in group)


def _stop_for_memory(pool) -> bool:
    avail = _mem_kb()
    if avail >= MEM_START_KB:
        return False
    if pool is not None:
        pool.close()
        pool.join()
    print("stop for memory", avail, flush=True)
    return True


def run_object(obj: str, seed: int, ctx) -> bool:
    done = _done()
    rcfg = _rcfg(obj)
    rows = [
        r for r in _rows(obj)
        if int(r["seed"]) == seed and float(r.get("initial_c_star", 1)) > 0
        and f"{obj}:{r['task_id']}:{seed}" not in done
    ]
    rows.sort(key=lambda r: r["task_id"])
    if not rows:
        return True
    base = _base(obj)
    mi = ModeIndex(20, 8)
    cost = action_matrix(mi, rcfg.mu_rg, rcfg.mu_sw).detach().cpu().numpy()
    pool = ctx.Pool(WORKERS, initializer=_init_worker, initargs=(obj,))
    for i, r in enumerate(rows):
        if _stop_for_memory(pool):
            return False
        tid = r["task_id"]
        key = f"{obj}:{tid}:{seed}"
        blob = json.loads((base / r["candidate_json"]).read_text())
        z = np.load(base / r["candidate_npz"])
        bank = np.load(RAL_V2_ROOT / obj / STRAIGHT_BANK_DIRNAME / f"{tid}.npz")
        pos0, rot0 = np.asarray(bank["pos0"]), np.asarray(bank["rot0"])
        top, tau0 = _top5(blob, z, rcfg)
        batch = [(c["id"], c["se2"], c["c"]) for c in top]
        wave_s, got = _score_wave(pool, batch, pos0, rot0, rcfg)
        by_id = {cid: (c_star, j_score, hard_pass, valid, drag) for cid, c_star, j_score, hard_pass, valid, drag in got}
        tau0_se2 = np.asarray(z["initial_se2"])
        graph0_s, got0 = _score_wave(pool, [("tau0", tau0_se2, tau0["c"])], pos0, rot0, rcfg)
        c0, j0, hp0, v0, d0 = got0[0][1:]
        proposal_s = float(r.get("proposal_runtime_s") or 0.0) + float(r.get("shortlist_runtime_s") or 0.0)
        measured_opt = r.get("optimization_runtime_s")
        t_opt = float(measured_opt) if measured_opt is not None else proposal_s + wave_s
        pool.close()
        pool.join()
        pool = None
        head = {
            "key": key, "object_id": obj, "task_id": tid, "seed": seed, "ks": KS,
            "env": "wall" if obj in WALL_Y else "nowall", "wall_y": WALL_Y.get(obj),
            "proposal_s": proposal_s, "wave_s": wave_s, "t_opt": t_opt,
            "optimization_preverification_s": r.get("optimization_preverification_s"),
            "downstream_verification_s": wave_s if measured_opt is not None else 0.0,
            "tau0_graph_s": graph0_s, "tau0_c_saved": tau0["c"], "tau0_c": c0,
        }
        if not (hp0 and np.isfinite(c0) and c0 > 0):
            _write({**head, "skip": "tau0"})
            print(obj, tid[:8], "seed", seed, "skip", round(float(c0), 1), flush=True)
        else:
            checked = []
            for c in top:
                rc, rj, hp, valid, drag = by_id[c["id"]]
                checked.append({
                    "id": c["id"], "se2": c["se2"], "c": rc, "j": rj,
                    "hard_pass": hp, "valid": valid, "drag": drag, "c_saved": c["c"],
                })
            robot, planner, cm, gmap, mi_p, rcfg_p = _load_parent(obj)
            rng = np.random.default_rng(zlib.adler32(key.encode()) & 0xFFFFFFFF)
            pos, rot = _poses(tau0_se2, pos0, rot0)
            tau_plan = _plan_graph(
                robot, planner, cm, gmap, mi_p, pos, rot, float(rcfg_p.tau_joint),
                v0, d0, cost, rng, reuse=False,
            )
            tau = {"id": "tau0", "c": c0, "j": j0, "hard_pass": True}
            sel = _lex([tau] + checked)
            winner = None
            fallback = False
            executed = tau
            if sel is not None and sel["id"] != "tau0":
                pos_c, rot_c = _poses(sel["se2"], pos0, rot0)
                winner = _plan_graph(
                    robot, planner, cm, gmap, mi_p, pos_c, rot_c, float(rcfg_p.tau_joint),
                    sel["valid"], sel["drag"], cost, rng, reuse=float(sel["c"]) == 0.0,
                )
                if _draws_ok(winner["draws"]):
                    executed = sel
                else:
                    fallback = True
            _write({
                **head, "skip": None,
                "selected_id": None if sel is None else sel["id"],
                "selected_c": None if sel is None else sel["c"],
                "executed_id": executed["id"], "executed_c": executed["c"],
                "fallback": fallback, "tau0": tau_plan, "winner": winner,
            })
            print(obj, tid[:8], "seed", seed, "Topt", round(t_opt, 1),
                  "run", executed["id"], "C", executed["c"], "back", int(fallback), flush=True)
            del robot, planner, cm, gmap
        if i + 1 < len(rows):
            if _stop_for_memory(None):
                return False
            pool = ctx.Pool(WORKERS, initializer=_init_worker, initargs=(obj,))
    if pool is not None:
        pool.close()
        pool.join()
    return True


def _ok_times(draws, t_search):
    seq = [item["t_seq"] for group in draws for item in group if item.get("ok")]
    arm = [item["t_arm"] for group in draws for item in group if item.get("ok")]
    if not seq:
        return None
    return float(np.mean(seq) + t_search), float(np.mean(arm))


def _bin(c_star) -> str:
    c_star = int(round(float(c_star)))
    return "3+" if c_star >= 3 else str(c_star)


def summarize() -> None:
    rows = [json.loads(line) for line in OUT.read_text().splitlines() if line.strip()] if OUT.is_file() else []
    direct_p, direct_e, opt_p, opt_e = [], [], [], []
    ratios = {}
    for r in rows:
        if r.get("skip") or r.get("tau0") is None:
            continue
        direct = _ok_times(r["tau0"]["draws"], 0.0)
        src = r["tau0"] if r.get("executed_id") == "tau0" else r.get("winner")
        opt = None if src is None else _ok_times(src["draws"], r["t_opt"] + r.get("downstream_verification_s", 0.0))
        if direct is None or opt is None or direct[0] + direct[1] <= 0:
            continue
        direct_p.append(direct[0])
        direct_e.append(direct[1])
        opt_p.append(opt[0])
        opt_e.append(opt[1])
        label = "tau0" if r.get("executed_id") == "tau0" else _bin(r["executed_c"])
        ratios.setdefault(label, []).append((opt[0] + opt[1]) / (direct[0] + direct[1]))
    print("rows", len(rows), "paired", len(direct_p))
    if direct_p:
        a = np.asarray(direct_p) + np.asarray(direct_e)
        b = np.asarray(opt_p) + np.asarray(opt_e)
        print("direct plan/exec/total", np.mean(direct_p), np.mean(direct_e), np.mean(a))
        print("opt    plan/exec/total", np.mean(opt_p), np.mean(opt_e), np.mean(b))
    for label in ("0", "1", "2", "3+", "tau0"):
        vals = ratios.get(label) or []
        if vals:
            print("C*", label, "n", len(vals), "ratio", float(np.mean(vals)))


def main() -> None:
    import multiprocessing as mp
    ap = argparse.ArgumentParser()
    ap.add_argument("--object-id", choices=OBJECTS)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    if args.summarize:
        summarize()
        return
    _prefer_kill()
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["STAY_PRUNE"] = "0"
    objs = (args.object_id,) if args.object_id else OBJECTS
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    ctx = mp.get_context("spawn")
    for obj in objs:
        for seed in seeds:
            if not run_object(obj, seed, ctx):
                raise SystemExit(0)
    while True:
        time.sleep(3600)


if __name__ == "__main__":
    main()
