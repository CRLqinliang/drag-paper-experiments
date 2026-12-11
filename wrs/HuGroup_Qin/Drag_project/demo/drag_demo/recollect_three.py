"""凑满每个 pose pair 3 条不碰撞轨迹。

不动 bottle 的 repair / refinement，也不动 long_bench 的 repair。
其余任务里不足 3 条的 pair，从已有 test 里另选一条能交出 3 条的任务。
"""
import json
import gc
import re
import sys
from pathlib import Path

import numpy as np
import torch

WRS_ROOT = Path("/home/lqin/Desktop/wrs")
DRAG = WRS_ROOT / "wrs/HuGroup_Qin/Drag_project"
sys.path[:0] = [str(WRS_ROOT), str(DRAG), str(DRAG / "paper/imgs_program"), str(DRAG / "0_intro_traj_visulization"), str(Path(__file__).resolve().parent)]

import refinement_repair_traj_anim as anim
import save_preset_home_plans as saver
from new_experiment.lib.trajectory.se2_utils import real_pose_seq_from_se2
from new_experiment.ral_v2.attach_full40_masks import _load_robot_and_object
from new_experiment.ral_v2.generate_paired_endpoints import _pose_hits_env
from new_experiment.ral_v2.grasp_manifest import load_grasp_manifest

DONE = Path(__file__).resolve().parent / "recollect_three_done.json"
LOG = Path(__file__).resolve().parent / "recollect_three.log"
ANIM = DRAG / "paper/imgs_program/refinement_repair_traj_anim.py"
CODE = {
    "bunny": "bn", "big_screwer": "pg", "mug": "mg", "pitcher": "pt",
    "big_box": "bx", "long_bench": "lb",
}
EXEMPT = {("bottle", "repair"), ("bottle", "refinement"), ("long_bench", "repair")}


def _result_dir(oid, kind):
    campaign = "paired_flat_v1_famgap" if oid in ("big_box", "long_bench") else "paired_flat_v1"
    return DRAG / "ral_v2" / oid / "results" / f"RAL_paired_{campaign}_G20_{kind}"


def _right_kind(initial, kind):
    if kind == "repair":
        return initial == float("inf") or initial == "inf"
    return isinstance(initial, (int, float)) and initial > 0 and initial != float("inf")


def candidates(oid, kind):
    rows = []
    trials = _result_dir(oid, kind) / "trials.jsonl"
    bank_dir = DRAG / "ral_v2" / oid / "paired_straight_bank_v1"
    cand_root = _result_dir(oid, kind) / "candidates" / f"{kind}_test"
    for line in trials.read_text().splitlines():
        row = json.loads(line)
        if row.get("method") != "cma_j_esdp" or int(row.get("seed", -1)) != 0:
            continue
        if row.get("final_c_star") != 0:
            continue
        if not _right_kind(row.get("initial_c_star"), kind):
            continue
        tid = row["task_id"]
        if not (bank_dir / f"{tid}.npz").is_file():
            continue
        if not (cand_root / tid / "cma_j_esdp_seed0.npz").is_file():
            continue
        rows.append(tid)
    return rows


def endpoints_clear(robot, obj, oid, tid):
    bank = np.load(DRAG / "ral_v2" / oid / "paired_straight_bank_v1" / f"{tid}.npz", allow_pickle=True)
    pos0 = np.asarray(bank["pos0"], np.float64)
    rot0 = np.asarray(bank["rot0"], np.float64)
    line = np.asarray(bank["se2"], np.float64)
    pos, rot = real_pose_seq_from_se2(line, pos0, rot0)
    if _pose_hits_env(robot, obj, pos[0], rot[0]) or _pose_hits_env(robot, obj, pos[-1], rot[-1]):
        return False
    return True


def patch_preset(name, tid):
    text = ANIM.read_text()
    pat = rf'("{name}": dict\(object="[^"]+", kind="[^"]+", task_id=")[^"]+(", seed=0, note=")[^"]+(")'
    note = "recollect 3 seq under new collision"
    new, n = re.subn(pat, rf"\g<1>{tid}\2{note}\3", text, count=1)
    assert n == 1, name
    ANIM.write_text(new)


def slots():
    out = []
    pairs = {**anim.C0_PAIRS, **anim.C1_PAIRS}
    for name, spec in pairs.items():
        if (spec["object"], spec["kind"]) in EXEMPT:
            continue
        out.append((name, spec))
    return out


def _to_real(path):
    """与 run_drag_demo_fix_printout.wrs_path_to_real 相同。"""
    q = np.atleast_2d(np.asarray(path, np.float64)).copy()
    q[:, 0] -= np.pi
    lo, hi = -2 * np.pi, 2 * np.pi
    for j in (0, 3, 4, 5):
        col = np.unwrap(q[:, j])
        best, margin = None, -1.0
        for k in (0, 1, -1):
            shifted = col + k * 2 * np.pi
            if not np.all((shifted >= lo) & (shifted <= hi)):
                continue
            m = min(float(np.min(shifted - lo)), float(np.min(hi - shifted)))
            if m > margin:
                best, margin = shifted, m
        q[:, j] = best
    return q


def home_spin_hits(robot, obj, home, packed):
    """回到新 home 时多转的那一圈会不会碰到物体。"""
    start = np.asarray(home, np.float64).copy()
    start[0] -= np.pi
    hit = False
    for p in packed:
        goal = _to_real(np.vstack([home, p["jv"]]))[0]
        if np.max(np.abs(goal - start)) < np.deg2rad(1):
            continue
        obj.pos = np.asarray(p["pos"][0], np.float64)
        obj.rotmat = np.asarray(p["rot"][0], np.float64)
        for s in np.linspace(0, 1, 73, endpoint=False):
            real = start + s * (goal - start)
            wrs = real.copy()
            wrs[0] += np.pi
            if not robot.are_jnts_in_ranges(wrs):
                continue
            robot.goto_given_conf(jnt_values=wrs, ee_values=0.104)
            if robot.is_collided(obstacle_list=[obj]):
                hit = True
                break
        if hit:
            break
    robot.goto_given_conf(jnt_values=np.asarray(home, np.float64), ee_values=0.104)
    return hit


def load_tried():
    """同一物体、同一任务里已经规划过或端点碰撞的 task，不再重算。"""
    tried = {}
    inv = {v: k for k, v in CODE.items()}
    kind_of = {"repair": "repair", "refine": "refinement"}
    pat = re.compile(
        r"^c[01]_([a-z]+)_(repair|refine) (?:try ([0-9a-f]+)|([0-9a-f]+) (?:only \d+|endpoint hit))"
    )
    if not LOG.is_file():
        return tried
    for ln in LOG.read_text(errors="replace").splitlines():
        m = pat.match(ln)
        if not m or m.group(1) not in inv:
            continue
        key = (inv[m.group(1)], kind_of[m.group(2)])
        tried.setdefault(key, set()).add(m.group(3) or m.group(4))
    return tried


def main():
    done = json.loads(DONE.read_text()) if DONE.is_file() else {}
    tried = load_tried()
    robots = {}
    used = {}
    for name, spec in slots():
        oid, kind = spec["object"], spec["kind"]
        used.setdefault((oid, kind), set()).add(spec["task_id"])
    for name, spec in slots():
        if name in done:
            print(f"skip done {name}", flush=True)
            continue
        oid, kind = spec["object"], spec["kind"]
        if oid not in robots:
            robot, obj, grasp_by_id, _, _, _ = _load_robot_and_object(oid)
            subset = list(load_grasp_manifest(oid)["G20_indices"])
            robots[oid] = (robot, obj, grasp_by_id, subset)
        robot, obj, grasp_by_id, subset = robots[oid]
        seen = tried.setdefault((oid, kind), set())
        order = [spec["task_id"]] + [t for t in candidates(oid, kind) if t != spec["task_id"]]
        left = [t for t in order if t not in seen and not (t in used[(oid, kind)] and t != spec["task_id"])]
        print(f"{name} left {len(left)}", flush=True)
        picked = None
        for tid in left:
            if not endpoints_clear(robot, obj, oid, tid):
                print(f"{name} {tid} endpoint hit", flush=True)
                seen.add(tid)
                continue
            print(f"{name} try {tid}", flush=True)
            seen.add(tid)
            blob = saver.plan_one(name, dict(spec, task_id=tid), robot, obj, grasp_by_id, subset, row_cap=6)
            if blob["n"] < 3:
                print(f"{name} {tid} only {blob['n']}", flush=True)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue
            if home_spin_hits(robot, obj, robot.home_conf, blob["packed"]):
                print(f"{name} {tid} home spin hit", flush=True)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue
            used[(oid, kind)].discard(spec["task_id"])
            used[(oid, kind)].add(tid)
            saver.save_one(blob)
            patch_preset(name, tid)
            done[name] = tid
            DONE.write_text(json.dumps(done, indent=2))
            picked = tid
            break
        if picked is None:
            print(f"NEED_SAMPLE {name}", flush=True)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
