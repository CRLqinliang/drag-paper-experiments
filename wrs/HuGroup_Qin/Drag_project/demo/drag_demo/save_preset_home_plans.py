"""为 refinement_repair_traj_anim 的 28 条预设规划 home 来回，并写成 npz。

每条预设最多保留 3 条 C*=0 且能从 home_conf 来回的序列。
已有文件会跳过，中断后可接着跑。
"""
import sys
from pathlib import Path

import numpy as np
import torch

WRS_ROOT = Path("/home/lqin/Desktop/wrs")
DRAG = WRS_ROOT / "wrs/HuGroup_Qin/Drag_project"
IMG = DRAG / "paper/imgs_program"
sys.path[:0] = [str(WRS_ROOT), str(DRAG), str(IMG), str(DRAG / "0_intro_traj_visulization")]

import refinement_repair_traj_anim as anim
from new_experiment.lib.trajectory.se2_utils import real_pose_seq_from_se2
from new_experiment.ral_v2.attach_full40_masks import _load_robot_and_object
from new_experiment.ral_v2.grasp_manifest import load_grasp_manifest
from regrasp_ik_switch_motion_visulization import OPEN_JAW

OUT = Path(__file__).resolve().parent / "saved_home_plans"
KEEP = 3


def _result_dir(oid, kind):
    campaign = "paired_flat_v1_famgap" if oid in ("big_box", "long_bench") else "paired_flat_v1"
    return DRAG / "ral_v2" / oid / "results" / f"RAL_paired_{campaign}_G20_{kind}"


def _pack(frames):
    jv, jaw, pos, rot, tag = [], [], [], [], []
    for fr in frames:
        if fr[0] == "drag":
            s = fr[1]
            jv.append(np.asarray(s["jv"], np.float64))
            jaw.append(float(s["grasp"].ee_values))
            pos.append(np.asarray(s["pos"], np.float64))
            rot.append(np.asarray(s["rot"], np.float64))
            tag.append(0)
        else:
            jv.append(np.asarray(fr[1], np.float64))
            jaw.append(float(OPEN_JAW))
            pos.append(np.asarray(fr[3], np.float64))
            rot.append(np.asarray(fr[4], np.float64))
            tag.append(1)
    return {
        "jv": np.stack(jv),
        "jaw": np.asarray(jaw, np.float64),
        "pos": np.stack(pos),
        "rot": np.stack(rot),
        "tag": np.asarray(tag, np.int8),
    }


def plan_one(name, spec, robot, obj, grasp_by_id, subset, row_cap=None):
    kind, tid = spec["kind"], spec["task_id"]
    oid = spec["object"]
    bank = np.load(DRAG / "ral_v2" / oid / "paired_straight_bank_v1" / f"{tid}.npz", allow_pickle=True)
    pos0 = np.asarray(bank["pos0"], np.float64)
    rot0 = np.asarray(bank["rot0"], np.float64)
    cand = _result_dir(oid, kind) / "candidates" / f"{kind}_test" / tid / "cma_j_esdp_seed0.npz"
    se2 = np.asarray(np.load(cand, allow_pickle=True)["final_se2"], np.float64)
    pos, rot = real_pose_seq_from_se2(se2, pos0, rot0)
    mi, _, inputs = anim.live_hgdp(
        robot, obj, grasp_by_id, subset, se2,
        torch.as_tensor(pos0, dtype=torch.float32),
        torch.as_tensor(rot0, dtype=torch.float32),
        required=False,
    )
    valid = inputs.valid.detach().cpu().numpy()
    dragv = inputs.drag_valid.detach().cpu().numpy()
    surface = anim._surface_grasp_ids(obj, grasp_by_id)
    valid, dragv = anim._mask_surface(valid, dragv, mi, subset, surface)
    rows = anim._zero_release_rows(valid, dragv)
    print(f"{name} C*=0 {len(rows)}", flush=True)
    home = np.asarray(robot.home_conf, np.float64)
    packed = []
    texts = []
    for i, (_, _, _, modes) in enumerate(rows):
        if len(packed) >= KEEP:
            break
        if row_cap is not None and i >= row_cap:
            break
        text = anim._seq_text(modes, mi, subset)
        drag_s = anim._ik_seq(modes, mi, subset, grasp_by_id, pos, rot, robot, obj)
        if len(drag_s) != len(pos):
            print(f"  [{i}] IK 不完整", flush=True)
            continue
        to = anim._home_transit(
            robot, obj, home, drag_s[0]["jv"], drag_s[0]["pos"], drag_s[0]["rot"], False,
        )
        back = anim._home_transit(
            robot, obj, drag_s[-1]["jv"], home, drag_s[-1]["pos"], drag_s[-1]["rot"], True,
        )
        if not to or not back:
            print(f"  [{i}] {text} home 失败", flush=True)
            continue
        frames = (
            anim._home_frames(to, drag_s[0]["pos"], drag_s[0]["rot"])
            + anim._frames(drag_s, [])
            + anim._home_frames(back, drag_s[-1]["pos"], drag_s[-1]["rot"])
        )
        if anim._frames_self_hit(robot, frames):
            print(f"  [{i}] {text} 自碰撞", flush=True)
            continue
        packed.append(_pack(frames))
        texts.append(text)
        print(f"  [{i}] {text} 保存 {len(frames)} 帧  {len(packed)}/{KEEP}", flush=True)
    line = np.asarray(bank["se2"], np.float64)
    line_pos, _ = real_pose_seq_from_se2(line, pos0, rot0)
    return {
        "name": name,
        "object": oid,
        "kind": kind,
        "task_id": tid,
        "init_se2": line[0],
        "goal_se2": line[-1],
        "init_xyz": np.asarray(line_pos[0], np.float64),
        "goal_xyz": np.asarray(line_pos[-1], np.float64),
        "n": len(packed),
        "packed": packed,
        "texts": texts,
        "final_se2": se2,
        "pos0": pos0,
        "rot0": rot0,
    }


def save_one(blob):
    data = {
        "n": np.int32(blob["n"]),
        "init_se2": np.asarray(blob["init_se2"], np.float64),
        "goal_se2": np.asarray(blob["goal_se2"], np.float64),
        "init_xyz": blob["init_xyz"],
        "goal_xyz": blob["goal_xyz"],
        "final_se2": blob["final_se2"],
        "pos0": blob["pos0"],
        "rot0": blob["rot0"],
        "texts": np.asarray(blob["texts"], dtype=object),
    }
    for i, p in enumerate(blob["packed"]):
        for k, v in p.items():
            data[f"{k}{i}"] = v
    path = OUT / f"{blob['name']}.npz"
    np.savez(path, **data)
    print(f"wrote {path}  n={blob['n']}", flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pairs = {**anim.C0_PAIRS, **anim.C1_PAIRS}
    robots = {}
    for name, spec in pairs.items():
        dest = OUT / f"{name}.npz"
        if dest.is_file():
            print(f"skip {name}", flush=True)
            continue
        oid = spec["object"]
        if oid not in robots:
            robot, obj, grasp_by_id, _, _, _ = _load_robot_and_object(oid)
            subset = list(load_grasp_manifest(oid)["G20_indices"])
            robots[oid] = (robot, obj, grasp_by_id, subset)
        robot, obj, grasp_by_id, subset = robots[oid]
        save_one(plan_one(name, spec, robot, obj, grasp_by_id, subset))
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
