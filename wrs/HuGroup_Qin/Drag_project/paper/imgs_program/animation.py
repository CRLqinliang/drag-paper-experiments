"""Fig.7(b) 三段动画：C*=1 switch / 轨迹优化 / 最终 drag。

按键: 1=regrasp/ik-switch  2=物体轨迹优化  3=最终 drag

python wrs/HuGroup_Qin/Drag_project/paper/imgs/animation.py --list
python wrs/HuGroup_Qin/Drag_project/paper/imgs/animation.py --preset refine
python wrs/HuGroup_Qin/Drag_project/paper/imgs/animation.py --preset repair0
"""

from __future__ import annotations

import argparse
import atexit
import json
import select
import sys
import termios
import tty
from pathlib import Path

import numpy as np
import torch

WRS_ROOT = Path("/home/lqin/Desktop/wrs")
DRAG = Path("/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project")
sys.path[:0] = [str(WRS_ROOT), str(DRAG)]

import wrs.modeling.geometric_model as mgm
import wrs.modeling.model_collection as mmc
import wrs.basis.constant as bconst
import wrs.visualization.panda.world as wd
from wrs.robot_sim.end_effectors.grippers.wrs_gripper.wrs_gripper_v3 import WRSGripper3

from new_experiment.core.bspline import resample_once
from new_experiment.core.mode_index import ModeIndex, action_matrix, action_type
from new_experiment.core.hgdp import viterbi_best_path
from new_experiment.core.proposal import ProposalWeights
from new_experiment.core.repair_v2 import RepairConfig, verify_se2_with_inputs
from new_experiment.core.transition_prior import prior_lambdas
from new_experiment.hard_check.branch_dp import branch_family_id_from_q
from new_experiment.hard_check.wrs_exp1 import collect_branches_at_pose
from new_experiment.lib.trajectory.se2_utils import real_pose_seq_from_se2
from new_experiment.ral_v2.attach_full40_masks import _load_robot_and_object
from new_experiment.ral_v2.grasp_manifest import load_grasp_manifest
from wrs.HuGroup_Qin.Shared_grasp_project.util.anime_show_shared_grasp_trajectory import (
    PickPlacePlannerFromModel,
)

sys.path.insert(0, str(DRAG / "0_intro_traj_visulization"))
from regrasp_ik_switch_motion_visulization import OPEN_JAW, plan_release_motion  # noqa: E402

BANK_DIR = DRAG / "ral_v2" / "bottle" / "straight_bank"
E03_DIR = DRAG / "ral_v2" / "bottle" / "results" / "RAL_E03_matched_v3"
E04_DIR = DRAG / "ral_v2" / "bottle" / "results" / "RAL_E04_scalar"
RESAMPLE_KW = dict(
    target_step_xy=0.01, target_step_theta=0.05, min_waypoints=20, max_waypoints=300,
)
PRESETS = {
    "fig7b": dict(result_dir=E03_DIR, split="refinement_test", task_id="5858701c6476d60f", seed=2, note="C*1->0"),
    "refine": dict(result_dir=E03_DIR, split="refinement_test", task_id="45b863d5463f5358", seed=1, note="C*1->0 J14.6->3.9"),
    "refine2": dict(result_dir=E03_DIR, split="refinement_test", task_id="10660d314cbe5065", seed=2, note="C*1->0 J12.0->3.9"),
    "repair0": dict(result_dir=E04_DIR, split="repair_test", task_id="3d324ca9a45d5da7", seed=0, note="inf->0"),
    "repair1": dict(result_dir=E04_DIR, split="repair_test", task_id="118dbf2b9a316464", seed=0, note="inf->1 long bend"),
}

BLUE = (0.15, 0.35, 0.95)
RED = (0.90, 0.15, 0.15)
GREEN = (0.10, 0.65, 0.30)
GRAY = (0.55, 0.55, 0.55)
NUM_FAMILIES = 8
FAMILY_JOINTS = (0, 2, 4)
DELAY = {1: 0.03, 2: 0.55, 3: 0.04}


def _hide_table(robot_mesh) -> None:
    if not isinstance(robot_mesh, mmc.ModelCollection) or not robot_mesh.cm_list:
        return
    g = np.asarray(bconst.hug_gray, dtype=np.float64).ravel()
    robot_mesh.cm_list[0].rgba = np.array([g[0], g[1], g[2], 0.0], dtype=np.float64)


def reconstruct_mode_path(valid, drag_valid, num_grasps):
    mi = ModeIndex(num_grasps=int(num_grasps), num_families=NUM_FAMILIES)
    A = action_matrix(mi, mu_rg=1.0, mu_sw=1.0, device="cpu", dtype=torch.float64)
    path, _, n_rg, n_sw = viterbi_best_path(
        torch.as_tensor(valid, dtype=torch.bool),
        torch.as_tensor(drag_valid, dtype=torch.bool),
        A, mi,
    )
    return mi, path, int(n_rg), int(n_sw)


def slice_masks_to_subset(valid, drag_valid, bank_subset, want_subset):
    abs_to_local = {int(g): i for i, g in enumerate(bank_subset)}
    cols = []
    for g in want_subset:
        k = abs_to_local[int(g)]
        for f in range(NUM_FAMILIES):
            cols.append(k * NUM_FAMILIES + f)
    cols = np.asarray(cols, dtype=np.int64)
    return valid[:, cols], drag_valid[:, cols]


def release_layer(mode_path, mi):
    for t in range(1, len(mode_path)):
        if action_type(mi, mode_path[t - 1], mode_path[t]) in ("regrasp", "ik_switch"):
            return int(t)
    return None


def resolve_jv(robot, grasp, pos, rot, obj_cmodel, family_id: int):
    Qt = collect_branches_at_pose(robot, grasp, pos, rot, obj_cmodel)
    if Qt.shape[0] == 0:
        return None
    fams = [branch_family_id_from_q(Qt[k], FAMILY_JOINTS) for k in range(Qt.shape[0])]
    for k, fid in enumerate(fams):
        if int(fid) == int(family_id):
            return Qt[k].copy()
    return None


def lerp_rgb(c0, c1, t: float):
    t = float(np.clip(t, 0.0, 1.0))
    return tuple((1.0 - t) * c0[i] + t * c1[i] for i in range(3))


def attach_path(base, pos_seq, z, rgb, alpha=0.7, thickness=0.003):
    pts = np.array([[p[0], p[1], float(z) + 0.001] for p in pos_seq], dtype=np.float64)
    if len(pts) < 2:
        return None
    edges = np.array([[i, i + 1] for i in range(len(pts) - 1)], dtype=np.int64)
    wf = mgm.gen_wireframe(
        vertices=lambda i: pts[int(i)], edges=edges,
        thickness=thickness, rgb=np.asarray(rgb, dtype=np.float64), alpha=float(alpha),
    )
    wf.attach_to(base)
    return wf


def mesh_robot(robot, jv, ee_w, rgb=None, alpha=0.9):
    robot.goto_given_conf(jnt_values=jv)
    robot.change_jaw_width(float(ee_w))
    if rgb is None:
        rmg = robot.gen_meshmodel(alpha=float(alpha), toggle_tcp_frame=False)
    else:
        rmg = robot.gen_meshmodel(rgb=rgb, alpha=float(alpha), toggle_tcp_frame=False)
    _hide_table(rmg)
    return rmg


def mesh_obj(tmpl, pos, rot, rgb=(0.75, 0.75, 0.75), alpha=0.85):
    obj = tmpl.copy()
    obj.pos = np.asarray(pos, dtype=np.float64).copy()
    obj.rotmat = np.asarray(rot, dtype=np.float64).copy()
    obj.rgba = np.array([rgb[0], rgb[1], rgb[2], float(alpha)], dtype=np.float64)
    return obj


def mesh_grip(gripper, grasp, pos, rot, rgb=None, alpha=0.9, ee_w=None):
    jaw = float(grasp.ee_values if ee_w is None else ee_w)
    gripper.grip_at_by_pose(
        jaw_center_pos=pos + rot @ grasp.ac_pos,
        jaw_center_rotmat=rot @ grasp.ac_rotmat,
        jaw_width=jaw,
    )
    if rgb is None:
        return gripper.gen_meshmodel(alpha=float(alpha), toggle_tcp_frame=False)
    return gripper.gen_meshmodel(rgb=rgb, alpha=float(alpha), toggle_tcp_frame=False)


def plan_switch_path(robot, obj_template, pre, post, act: str):
    planner = PickPlacePlannerFromModel(robot)
    obj = obj_template.copy()
    obj.pos = post["pos"].copy()
    obj.rotmat = post["rot"].copy()
    print(f"[switch] planning {act}: grasp {pre['gid']}→{post['gid']}  family {pre['fid']}→{post['fid']}")
    return plan_release_motion(
        planner, robot, pre["jv"], post["jv"], obj,
        depart_ee_values=OPEN_JAW, approach_ee_values=OPEN_JAW,
    )


def _sample_at(t, mode_path, mi, subset, grasp_by_id, pos_seq, rot_seq, robot, obj_template):
    u = int(mode_path[t])
    gid = int(subset[mi.grasp_of(u)])
    fid = mi.family_of(u)
    grasp = grasp_by_id[gid]
    pos, rot = pos_seq[t], rot_seq[t]
    obj_template.pos = pos.copy()
    obj_template.rotmat = rot.copy()
    jv = resolve_jv(robot, grasp, pos, rot, obj_template, fid)
    if jv is None:
        return None
    return dict(t=int(t), grasp=grasp, jv=jv, pos=pos, rot=rot, gid=gid, fid=fid)


def live_hgdp(robot, obj, grasp_by_id, subset, se2, pos0, rot0):
    g_local = {i: grasp_by_id[g] for i, g in enumerate(subset)}
    mi = ModeIndex(num_grasps=len(subset), num_families=NUM_FAMILIES)
    lam_rg, lam_sw = prior_lambdas(0.25)
    cfg = RepairConfig(
        weights=ProposalWeights(0.0, 0.0, 0.0, 0.0),
        mu_rg=1.0, mu_sw=1.0, lambda_rg=lam_rg, lambda_sw=lam_sw,
        tau_joint=0.3, family_joints=FAMILY_JOINTS,
    )
    print(f"[info] live HG-DP  L={se2.shape[0]} ...")
    hres, _ = verify_se2_with_inputs(
        robot, obj, g_local, list(range(len(subset))), se2,
        torch.as_tensor(pos0, dtype=torch.float32),
        torch.as_tensor(rot0, dtype=torch.float32),
        mi, cfg,
    )
    if hres.best_path is None:
        raise RuntimeError("no hard-valid path")
    return mi, hres.best_path, int(hres.n_rg_star), int(hres.n_sw_star)


def _best_id_trace(soft, selected):
    by_g = {}
    for s in soft:
        cid = str(s["candidate_id"])
        if not cid.startswith("cma_g"):
            continue
        g = int(cid.split("_")[1][1:])
        by_g.setdefault(g, []).append(s)
    ids = ["tau0"]
    best, best_j = None, 1e18
    for g in sorted(by_g):
        ok = [x for x in by_g[g] if x.get("eligible") and x.get("j_pr") is not None]
        if not ok:
            continue
        cand = min(ok, key=lambda x: float(x["j_pr"]))
        if float(cand["j_pr"]) < best_j:
            best_j = float(cand["j_pr"])
            best = str(cand["candidate_id"])
        if best is not None and ids[-1] != best:
            ids.append(best)
    if selected and ids[-1] != selected:
        ids.append(str(selected))
    return ids


def _ik_seq(mode_path, mi, subset, grasp_by_id, pos, rot, robot, obj):
    out = []
    for t in range(len(pos)):
        s = _sample_at(t, mode_path, mi, subset, grasp_by_id, pos, rot, robot, obj)
        if s is not None:
            out.append(s)
    return out


def _plan_switch(robot, obj, subset, grasp_by_id, mode_path, mi, pos, rot, t_rel):
    if t_rel is None:
        return None, None, None, None
    act = action_type(mi, mode_path[t_rel - 1], mode_path[t_rel])
    pre = _sample_at(t_rel - 1, mode_path, mi, subset, grasp_by_id, pos, rot, robot, obj)
    post = _sample_at(t_rel, mode_path, mi, subset, grasp_by_id, pos, rot, robot, obj)
    if pre is None or post is None:
        return act, pre, post, None
    path = plan_switch_path(robot, obj, pre, post, act)
    return act, pre, post, None if path is None else list(path)


def _frames(samples, t_rel, switch, _post):
    if not samples:
        return []
    if t_rel is None or switch is None:
        return [("drag", s, None) for s in samples]
    out = []
    for s in samples:
        if s["t"] < t_rel:
            out.append(("drag", s, BLUE))
    for k, jv in enumerate(switch):
        out.append(("switch", jv, lerp_rgb(BLUE, RED, k / max(1, len(switch) - 1))))
    for s in samples:
        if s["t"] >= t_rel:
            out.append(("drag", s, RED))
    return out


def load_all(args):
    bank = np.load(BANK_DIR / f"{args.task_id}.npz", allow_pickle=True)
    pos0 = np.asarray(bank["pos0"], dtype=np.float64)
    rot0 = np.asarray(bank["rot0"], dtype=np.float64)
    gman = load_grasp_manifest("bottle")
    subset = list(gman[f"{args.grasp_subset}_indices"])

    se2_bank = np.asarray(bank["se2"], dtype=np.float64)
    valid = np.asarray(bank["valid"], dtype=bool)
    drag_valid = np.asarray(bank["drag_valid"], dtype=bool)
    k_bank = valid.shape[1] // NUM_FAMILIES
    bank_key = {10: "G10_indices", 20: "G20_indices", 40: "G40_indices"}[k_bank]
    bank_subset = list(gman[bank_key])
    if len(subset) != k_bank:
        valid, drag_valid = slice_masks_to_subset(valid, drag_valid, bank_subset, subset)
    mi0, path0, n_rg0, n_sw0 = reconstruct_mode_path(valid, drag_valid, len(subset))

    cand = Path(args.result_dir) / "candidates" / args.split / args.task_id / f"{args.method}_seed{args.seed}"
    js = json.loads((cand.with_suffix(".json")).read_text())
    arr = np.load(cand.with_suffix(".npz"), allow_pickle=True)
    selected = str(js["selected_id"])
    se2_0 = np.asarray(arr["initial_se2"] if "initial_se2" in arr.files else se2_bank, dtype=np.float64)
    se2_f = np.asarray(arr["final_se2"], dtype=np.float64)
    soft = js["soft"]
    ids = [str(s["candidate_id"]) for s in soft]
    gen_ids = _best_id_trace(soft, selected)
    gens = []
    for cid in gen_ids:
        if cid == "tau0":
            se2 = se2_0
        else:
            se2 = np.asarray(resample_once(arr["soft_ctrl"][ids.index(cid)], **RESAMPLE_KW).se2)
        pos, rot = real_pose_seq_from_se2(se2, pos0, rot0)
        gens.append((cid, pos, rot))

    robot, obj, grasp_by_id, _, _, _ = _load_robot_and_object("bottle")
    gripper = WRSGripper3()
    pos0s, rot0s = real_pose_seq_from_se2(se2_0, pos0, rot0)
    posf, rotf = real_pose_seq_from_se2(se2_f, pos0, rot0)

    t0 = None if path0 is None else release_layer(path0, mi0)
    c0 = None if path0 is None else n_rg0 + n_sw0
    print(f"tau0  L={se2_0.shape[0]}  C*={c0}  release_at={t0}")
    act0, pre0, post0, sw0 = None, None, None, None
    if path0 is not None and t0 is not None:
        act0, pre0, post0, sw0 = _plan_switch(
            robot, obj, subset, grasp_by_id, path0, mi0, pos0s, rot0s, t0,
        )
        print(f"[switch tau0] {act0}  path_len={None if sw0 is None else len(sw0)}")
    if path0 is not None:
        drag0 = _ik_seq(path0, mi0, subset, grasp_by_id, pos0s, rot0s, robot, obj)
        init_frames = _frames(drag0, t0, sw0, post0)
    else:
        init_frames = [("obj", p, r) for p, r in zip(pos0s, rot0s)]
        print("[tau0] no graph path (repair)")

    mi_f, path_f, n_rg_f, n_sw_f = live_hgdp(robot, obj, grasp_by_id, subset, se2_f, pos0, rot0)
    tf = release_layer(path_f, mi_f)
    print(f"final({selected})  L={se2_f.shape[0]}  C*={n_rg_f + n_sw_f}  release_at={tf}")
    actf, pref, postf, swf = None, None, None, None
    if tf is not None:
        actf, pref, postf, swf = _plan_switch(
            robot, obj, subset, grasp_by_id, path_f, mi_f, posf, rotf, tf,
        )
        print(f"[switch final] {actf}  path_len={None if swf is None else len(swf)}")
    dragf = _ik_seq(path_f, mi_f, subset, grasp_by_id, posf, rotf, robot, obj)
    if not dragf:
        raise RuntimeError("no IK along final traj")
    final_frames = _frames(dragf, tf, swf, postf)

    return dict(
        robot=robot, obj=obj, gripper=gripper,
        z=float(pos0[2]), pos0s=pos0s, posf=posf,
        post=post0 or postf, act=act0 or actf or "stay",
        gens=gens, init_frames=init_frames, final_frames=final_frames,
        c0=c0, cf=n_rg_f + n_sw_f,
    )


class Player:
    def __init__(self, base, d, hud):
        self.base = base
        self.d = d
        self.hud = hud
        self.stage = 1
        self.i = 0
        self.gen_i = -1
        self.dyn = []
        self.static = []
        self._set_stage(1)

    def _clear(self, bag):
        for m in bag:
            m.detach()
        bag.clear()

    def _show(self, mesh, bag):
        if mesh is None:
            return None
        mesh.attach_to(self.base)
        bag.append(mesh)
        return mesh

    def set_stage(self, k: int):
        self._set_stage(k)

    def _set_stage(self, k: int):
        self.stage = int(k)
        self.i = 0
        self.gen_i = -1
        self._clear(self.dyn)
        self._clear(self.static)
        d, z = self.d, self.d["z"]
        if k == 1:
            self.hud.setText(f"[1] init C*={d['c0']}  {d['act']}   g / space / d")
            self._show(attach_path(self.base, d["pos0s"], z, GRAY), self.static)
        elif k == 2:
            self.hud.setText("[2] traj iter   g / space / d")
        else:
            self.hud.setText(f"[3] final C*={d['cf']}   g / space / d")
            self._show(attach_path(self.base, d["posf"], z, GREEN), self.static)
        self.step()

    def _play_frame(self, fr):
        d = self.d
        if fr[0] == "obj":
            _, pos, rot = fr
            self._show(mesh_obj(d["obj"], pos, rot), self.dyn)
        elif fr[0] == "drag":
            _, s, rgb = fr
            self._show(mesh_obj(d["obj"], s["pos"], s["rot"], rgb or (0.75, 0.75, 0.75), 0.85), self.dyn)
            self._show(mesh_robot(d["robot"], s["jv"], s["grasp"].ee_values, rgb, 0.9), self.dyn)
            self._show(mesh_grip(d["gripper"], s["grasp"], s["pos"], s["rot"], rgb), self.dyn)
        else:
            _, jv, rgb = fr
            post = d["post"]
            self._show(mesh_obj(d["obj"], post["pos"], post["rot"]), self.dyn)
            self._show(mesh_robot(d["robot"], jv, OPEN_JAW, rgb, 0.9), self.dyn)

    def step(self):
        self._clear(self.dyn)
        d = self.d
        if self.stage == 1:
            seq = d["init_frames"]
            if seq:
                self._play_frame(seq[self.i])
                self.i = (self.i + 1) % len(seq)
            return
        if self.stage == 2:
            gens = d["gens"]
            n = len(gens)
            if self.gen_i < 0 or self.gen_i >= n:
                self._clear(self.static)
                self.gen_i = 0
            cid, pos, _ = gens[self.gen_i]
            t = self.gen_i / max(1, n - 1)
            rgb = lerp_rgb(BLUE, GREEN, t)
            last = self.gen_i == n - 1
            self._show(attach_path(self.base, pos, d["z"], rgb, 0.95 if last else 0.4, 0.005 if last else 0.0025), self.static)
            self.hud.setText(f"[2] iter {self.gen_i}/{n-1}  {cid}   g / space / d")
            self.gen_i += 1
            return
        seq = d["final_frames"]
        self._play_frame(seq[self.i])
        self.i = (self.i + 1) % len(seq)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--preset", default="refine", choices=list(PRESETS))
    p.add_argument("--list", action="store_true")
    p.add_argument("--task_id", default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--method", default="cma_j_esdp")
    p.add_argument("--split", default=None)
    p.add_argument("--result_dir", default=None)
    p.add_argument("--grasp_subset", default="G20")
    return p.parse_args()


def _apply_preset(args):
    if args.list:
        for k, v in PRESETS.items():
            print(f"  {k:8s}  {v['task_id']}  seed={v['seed']}  {v['split']}  {v['note']}")
        raise SystemExit(0)
    pr = PRESETS[args.preset]
    args.result_dir = Path(args.result_dir or pr["result_dir"])
    args.split = args.split or pr["split"]
    args.task_id = args.task_id or pr["task_id"]
    args.seed = pr["seed"] if args.seed is None else args.seed
    print(f"preset={args.preset}  {args.task_id}  seed={args.seed}  {args.split}")


def main():
    args = parse_args()
    _apply_preset(args)
    d = load_all(args)
    cxy = d["posf"][:, :2].mean(axis=0)
    z = d["z"]
    # lookat = [float(cxy[0]), float(cxy[1]), z]
    # cam = [float(cxy[0] + 0.95), float(cxy[1] - 0.95), 0.90]

    cam    = (-0.15, 1.50, 0.60)
    lookat = (-0.12, 0.35, 0.08)

    base = wd.World(cam_pos=cam, lookat_pos=lookat)
    mgm.gen_frame().attach_to(base)
    g = np.asarray(bconst.hug_gray, dtype=np.float64).ravel()
    tbl = d["robot"].body.gen_meshmodel(
        rgb=(float(g[0]), float(g[1]), float(g[2])),
        alpha=1.0, name="table", toggle_root_frame=False, toggle_flange_frame=False,
    )
    tbl.attach_to(base)
    hud = base.show_text("", pos=(-1.25, 0.90), scale=0.045, color=(0.1, 0.1, 0.1, 1))
    player = Player(base, d, hud)
    last = [0.0]
    im = base.inputmgr
    # keys already wired by WRS InputManager
    km_stage = {"g": 1, "space": 2, "d": 3}
    extra = {"1": 1, "2": 2, "3": 3, "q": 1, "e": 2, "t": 3}
    held = {k: False for k in list(km_stage) + list(extra) + ["mouse3"]}

    def _setk(k, v):
        im.keymap[k] = v

    for k in extra:
        im.keymap[k] = False
        im.accept(k, _setk, [k, True])
        im.accept(k + "-up", _setk, [k, False])

    fd = sys.stdin.fileno()
    old_tty = termios.tcgetattr(fd)
    tty.setcbreak(fd)
    atexit.register(lambda: termios.tcsetattr(fd, termios.TCSADRAIN, old_tty))
    term_map = {"g": 1, " ": 2, "d": 3, "1": 1, "2": 2, "3": 3, "q": 1, "e": 2, "t": 3}

    def _go(k):
        print(f"[key] stage {k}")
        player.set_stage(k)

    def tick(task):
        for name, st in {**km_stage, **extra}.items():
            down = bool(im.keymap.get(name))
            if down and not held[name]:
                _go(st)
            held[name] = down
        m3 = bool(im.keymap.get("mouse3"))
        if m3 and not held["mouse3"]:
            _go(player.stage % 3 + 1)
        held["mouse3"] = m3
        if select.select([sys.stdin], [], [], 0)[0]:
            ch = sys.stdin.read(1)
            if ch in term_map:
                _go(term_map[ch])
        if task.time - last[0] < DELAY[player.stage]:
            return task.cont
        last[0] = task.time
        player.step()
        return task.cont

    base.taskMgr.add(tick, "anime")
    print("g=C*1 drag  space=opt  d=final   (or type in this terminal / right-click cycle)")
    base.run()


if __name__ == "__main__":
    main()
