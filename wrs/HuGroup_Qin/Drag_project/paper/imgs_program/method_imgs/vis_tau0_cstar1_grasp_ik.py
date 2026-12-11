"""Visualize grasp–IK ghosts for Fig.7(b) τ⁰ / final τ* / gen-10 soft best.

Design:
  - Sample N_SHOW equally spaced waypoints
  - Force-include release±1 if C*>0
  - Only those two: pre-release blue, post-release red (alpha=0.9)
  - Other robot meshes: original color, alpha=0.9

Usage:
  python .../vis_tau0_cstar1_grasp_ik.py                 # τ⁰ (C*=1)
  python .../vis_tau0_cstar1_grasp_ik.py --traj final    # hard-selected τ*
  python .../vis_tau0_cstar1_grasp_ik.py --release_only
  python .../vis_tau0_cstar1_grasp_ik.py --switch_snap --n_switch_snap 3
"""

from __future__ import annotations

import argparse
import json
import sys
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
from wrs.HuGroup_Qin.robot_sim.nova2_wrsv3gripper_regrasp_env_without_wall import (
    attach_sample_xy_bbox,
)
from wrs.HuGroup_Qin.Shared_grasp_project.util.anime_show_shared_grasp_trajectory import (
    PickPlacePlannerFromModel,
)

sys.path.insert(0, str(DRAG / "0_intro_traj_visulization"))
from regrasp_ik_switch_motion_visulization import OPEN_JAW, plan_release_motion  # noqa: E402

BANK_DIR = DRAG / "ral_v2" / "bottle" / "straight_bank"
FIG7B_DIR = DRAG / "paper" / "imgs" / "method_imgs" / "fig7b_zero_release"
RESAMPLE_KW = dict(
    target_step_xy=0.01, target_step_theta=0.05, min_waypoints=20, max_waypoints=300,
)

BLUE = (0.15, 0.35, 0.95)
RED = (0.90, 0.15, 0.15)
SEG_ALPHA = 0.9
NUM_FAMILIES = 8
FAMILY_JOINTS = (0, 2, 4)


def _reset_table_rgba(robot_mesh, *, alpha: float = 1.0) -> None:
    if not isinstance(robot_mesh, mmc.ModelCollection) or not robot_mesh.cm_list:
        return
    g = np.asarray(bconst.hug_gray, dtype=np.float64).ravel()
    robot_mesh.cm_list[0].rgba = np.array(
        [g[0], g[1], g[2], float(alpha)], dtype=np.float64
    )


def _hide_table(robot_mesh) -> None:
    _reset_table_rgba(robot_mesh, alpha=0.0)


def reconstruct_mode_path(valid: np.ndarray, drag_valid: np.ndarray, num_grasps: int):
    mi = ModeIndex(num_grasps=int(num_grasps), num_families=NUM_FAMILIES)
    A = action_matrix(mi, mu_rg=1.0, mu_sw=1.0, device="cpu", dtype=torch.float64)
    path, cost, n_rg, n_sw = viterbi_best_path(
        torch.as_tensor(valid, dtype=torch.bool),
        torch.as_tensor(drag_valid, dtype=torch.bool),
        A,
        mi,
    )
    return mi, path, float(cost), int(n_rg), int(n_sw)


def slice_masks_to_subset(valid, drag_valid, bank_subset, want_subset):
    abs_to_local = {int(g): i for i, g in enumerate(bank_subset)}
    cols = []
    for g in want_subset:
        k = abs_to_local[int(g)]
        for f in range(NUM_FAMILIES):
            cols.append(k * NUM_FAMILIES + f)
    cols = np.asarray(cols, dtype=np.int64)
    return valid[:, cols], drag_valid[:, cols]


def release_layer(mode_path, mi) -> int | None:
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


def sample_indices(
    n_wp: int, n_show: int, t_rel: int | None, *, release_only: bool = False,
) -> np.ndarray:
    if release_only:
        if t_rel is None:
            raise RuntimeError("--release_only needs a release (C*>0)")
        return np.asarray(
            [max(0, int(t_rel) - 1), min(n_wp - 1, int(t_rel))], dtype=int
        )
    if n_show <= 1:
        idxs = [0]
    else:
        idxs = list(np.linspace(0, n_wp - 1, int(n_show), dtype=int))
    if t_rel is not None:
        idxs.append(max(0, int(t_rel) - 1))
        idxs.append(min(n_wp - 1, int(t_rel)))
    return np.unique(np.asarray(idxs, dtype=int))


def lerp_rgb(c0, c1, t: float):
    t = float(np.clip(t, 0.0, 1.0))
    return tuple((1.0 - t) * c0[i] + t * c1[i] for i in range(3))


def draw_ghost(robot, gripper, grasp, jv, pos, rot, obj_template, base, *, rgb=None, alpha=0.9,
               draw_obj: bool = True, ee_values=None):
    jaw = float(grasp.ee_values if ee_values is None else ee_values)
    if draw_obj:
        obj = obj_template.copy()
        obj.pos = pos.copy()
        obj.rotmat = rot.copy()
        if rgb is None:
            obj.rgba = np.array([0.75, 0.75, 0.75, float(alpha)], dtype=np.float64)
        else:
            obj.rgba = np.array([rgb[0], rgb[1], rgb[2], float(alpha)], dtype=np.float64)
        obj.show_local_frame()
        obj.attach_to(base)

    robot.goto_given_conf(jnt_values=jv)
    robot.change_jaw_width(jaw)
    if rgb is None:
        rmg = robot.gen_meshmodel(alpha=float(alpha), toggle_tcp_frame=False)
    else:
        rmg = robot.gen_meshmodel(rgb=rgb, alpha=float(alpha), toggle_tcp_frame=False)
    _hide_table(rmg)
    rmg.attach_to(base)

    gpos = pos + rot @ grasp.ac_pos
    grot = rot @ grasp.ac_rotmat
    gripper.grip_at_by_pose(jaw_center_pos=gpos, jaw_center_rotmat=grot, jaw_width=jaw)
    if rgb is None:
        gripper.gen_meshmodel(alpha=float(alpha), toggle_tcp_frame=False).attach_to(base)
    else:
        gripper.gen_meshmodel(rgb=rgb, alpha=float(alpha), toggle_tcp_frame=False).attach_to(base)


def draw_robot_only(robot, jv, ee_w, base, *, rgb, alpha=0.9, dx: float = 0.0):
    """Transit snapshot: robot(+built-in EE) only; optional world-x shift."""
    robot.goto_given_conf(jnt_values=jv)
    robot.change_jaw_width(float(ee_w))
    rmg = robot.gen_meshmodel(rgb=rgb, alpha=float(alpha), toggle_tcp_frame=False)
    _hide_table(rmg)
    _shift_x(rmg, dx)
    rmg.attach_to(base)


def _shift_x(mesh, dx: float) -> None:
    """Translate a GeometricModel / ModelCollection along world +x."""
    if abs(float(dx)) < 1e-12:
        return
    off = np.array([float(dx), 0.0, 0.0], dtype=np.float64)
    if isinstance(mesh, mmc.ModelCollection):
        for cm in mesh.cm_list:
            cm.pos = np.asarray(cm.pos, dtype=np.float64) + off
        for gm in mesh.gm_list:
            gm.pos = np.asarray(gm.pos, dtype=np.float64) + off
        return
    mesh.pos = np.asarray(mesh.pos, dtype=np.float64) + off


def plan_switch_path(robot, obj_template, pre, post, act: str):
    """Plan regrasp / ik_switch motion between release±1 using intro planner."""
    planner = PickPlacePlannerFromModel(robot)
    # obstacle at release (post) pose; empty-hand transit
    obj = obj_template.copy()
    obj.pos = post["pos"].copy()
    obj.rotmat = post["rot"].copy()
    print(f"[switch] planning {act}: grasp {pre['gid']}→{post['gid']}  family {pre['fid']}→{post['fid']}")
    path = plan_release_motion(
        planner, robot, pre["jv"], post["jv"], obj,
        depart_ee_values=OPEN_JAW,
        approach_ee_values=OPEN_JAW,
    )
    return path


def load_traj(args):
    """Return (label, se2, mode_path, mi, subset, n_rg, n_sw)."""
    bank = np.load(BANK_DIR / f"{args.task_id}.npz", allow_pickle=True)
    pos0 = np.asarray(bank["pos0"], dtype=np.float64)
    rot0 = np.asarray(bank["rot0"], dtype=np.float64)
    gman = load_grasp_manifest("bottle")
    subset = list(gman[f"{args.grasp_subset}_indices"])

    if args.traj == "tau0":
        se2 = np.asarray(bank["se2"], dtype=np.float64)
        valid = np.asarray(bank["valid"], dtype=bool)
        drag_valid = np.asarray(bank["drag_valid"], dtype=bool)
        k_bank = valid.shape[1] // NUM_FAMILIES
        bank_key = {10: "G10_indices", 20: "G20_indices", 40: "G40_indices"}[k_bank]
        bank_subset = list(gman[bank_key])
        if len(subset) != k_bank:
            valid, drag_valid = slice_masks_to_subset(valid, drag_valid, bank_subset, subset)
            print(f"[info] sliced {bank_key} -> {args.grasp_subset}")
        mi, mode_path, _, n_rg, n_sw = reconstruct_mode_path(valid, drag_valid, len(subset))
        if mode_path is None:
            raise RuntimeError("no hard-valid path for tau0")
        return "tau0", se2, mode_path, mi, subset, n_rg, n_sw, pos0, rot0

    arr = np.load(FIG7B_DIR / "arrays.npz", allow_pickle=True)
    ids = [str(x) for x in arr["soft_ids"]]
    if args.traj == "final":
        cand = json.loads((FIG7B_DIR / "optimization_process.json").read_text())[
            "trial_meta"
        ]["selected_id"]
        se2 = np.asarray(arr["final_se2"], dtype=np.float64)
        label = f"final({cand})"
    else:  # gen10
        opt = json.loads((FIG7B_DIR / "optimization_process.json").read_text())
        cand = opt["optimization_process"]["per_generation"][10]["best_candidate_id"]
        i = ids.index(str(cand))
        ctrl = np.asarray(arr["soft_ctrl"][i], dtype=np.float64)
        se2 = np.asarray(resample_once(ctrl, **RESAMPLE_KW).se2, dtype=np.float64)
        label = f"gen10({cand})"

    # live HG-DP on refined SE2 (bank masks do not apply)
    robot, obj, g_all, _, _, _ = _load_robot_and_object("bottle")
    grasp_by_id = {i: g_all[g] for i, g in enumerate(subset)}
    grasp_ids = list(range(len(subset)))
    mi = ModeIndex(num_grasps=len(subset), num_families=NUM_FAMILIES)
    lam_rg, lam_sw = prior_lambdas(0.25)
    cfg = RepairConfig(
        weights=ProposalWeights(0.0, 0.0, 0.0, 0.0),
        mu_rg=1.0, mu_sw=1.0, lambda_rg=lam_rg, lambda_sw=lam_sw,
        tau_joint=0.3, family_joints=FAMILY_JOINTS,
    )
    print(f"[info] live HG-DP on {label}  L={se2.shape[0]} ...")
    hres, _ = verify_se2_with_inputs(
        robot, obj, grasp_by_id, grasp_ids, se2,
        torch.as_tensor(pos0, dtype=torch.float32),
        torch.as_tensor(rot0, dtype=torch.float32),
        mi, cfg,
    )
    if hres.best_path is None:
        raise RuntimeError(f"no hard-valid path for {label}")
    return (
        label, se2, hres.best_path, mi, subset,
        int(hres.n_rg_star), int(hres.n_sw_star), pos0, rot0,
    )


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--task_id", default="5858701c6476d60f")
    p.add_argument(
        "--traj", choices=("tau0", "final", "gen10"), default="tau0",
        help="tau0=bank initial; final=hard-selected τ*; gen10=CMA gen-10 soft best",
    )
    p.add_argument("--n_show", type=int, default=6)
    p.add_argument(
        "--release_only", type=bool, default=False,
        help="only draw the 2 robot meshes at release±1 (needs C*>0)",
    )
    p.add_argument(
        "--switch_snap", type=bool, default=True,
        help="plan regrasp/ik_switch between release±1 and draw N snapshots (color BLUE→RED)",
    )
    p.add_argument(
        "--n_switch_snap", type=int, default=6,
        help="number of robot meshes along the planned switch path (default 3)",
    )
    p.add_argument(
        "--switch_snap_dx", type=float, default=0.2,
        help="world-x spacing between consecutive switch snapshots [m]",
    )
    p.add_argument("--alpha", type=float, default=SEG_ALPHA)
    p.add_argument("--grasp_subset", default="G20")
    return p.parse_args()


def _sample_at(t, mode_path, mi, subset, grasp_by_id, pos_seq, rot_seq, robot, obj_template, t_rel):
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
    if t_rel is not None and int(t) == int(t_rel) - 1:
        role = "pre"
    elif t_rel is not None and int(t) == int(t_rel):
        role = "post"
    else:
        role = "normal"
    return dict(t=int(t), grasp=grasp, jv=jv, pos=pos, rot=rot, role=role, gid=gid, fid=fid)


def main():
    args = parse_args()
    label, se2, mode_path, mi, subset, n_rg, n_sw, pos0, rot0 = load_traj(args)
    t_rel = release_layer(mode_path, mi)
    print(
        f"traj={label}  L={se2.shape[0]}  {args.grasp_subset}  "
        f"C*={n_rg + n_sw} (N_rg*={n_rg}, N_sw*={n_sw})  release_at={t_rel}"
    )

    robot, obj_template, grasp_by_id, _, _, _ = _load_robot_and_object("bottle")
    gripper = WRSGripper3()
    pos_seq, rot_seq = real_pose_seq_from_se2(se2, pos0, rot0)

    cxy = se2[:, :2].mean(axis=0)
    z = float(pos0[2])
    # set cam once at World() — do NOT call change_lookatpos/change_campos later
    # (those recreate InputManager and stack mouse handlers; change_campos also skips lookAt)
    if bool(args.switch_snap):
        n_cam = max(2, int(args.n_switch_snap))
        dx_cam = float(args.switch_snap_dx)
        mid_x = float(cxy[0] + 0.5 * (n_cam - 1) * dx_cam)
        lookat = [mid_x, float(cxy[1]), z]
        cam = [mid_x + 1.2, float(cxy[1]) - 1.2, 1.0]
    else:
        lookat = [float(cxy[0]), float(cxy[1]), z]
        cam = [float(cxy[0] + 0.9), float(cxy[1] - 0.9), 0.85]
    base = wd.World(cam_pos=cam, lookat_pos=lookat)
    mgm.gen_frame().attach_to(base)
    # attach_sample_xy_bbox(base, thickness=0.01)

    pts = np.array([[p[0], p[1], z + 0.001] for p in pos_seq], dtype=np.float64)
    if len(pts) >= 2:
        edges = np.array([[i, i + 1] for i in range(len(pts) - 1)], dtype=np.int64)
        mgm.gen_wireframe(
            vertices=lambda i: pts[int(i)],
            edges=edges,
            thickness=0.003,
            # rgb=np.array([1, 0, 0]),
            rgb=np.array([1, 1, 1]),
            alpha=0.7,
        ).attach_to(base)

    if args.switch_snap:
        if t_rel is None:
            raise RuntimeError("--switch_snap needs a release (C*>0)")
        act = action_type(mi, mode_path[t_rel - 1], mode_path[t_rel])
        pre = _sample_at(
            t_rel - 1, mode_path, mi, subset, grasp_by_id, pos_seq, rot_seq,
            robot, obj_template, t_rel,
        )
        post = _sample_at(
            t_rel, mode_path, mi, subset, grasp_by_id, pos_seq, rot_seq,
            robot, obj_template, t_rel,
        )
        if pre is None or post is None:
            raise RuntimeError("failed to resolve pre/post IK for switch_snap")

        path = plan_switch_path(robot, obj_template, pre, post, act)
        if path is None:
            raise RuntimeError(f"switch motion planning failed ({act})")
        path = list(path)
        n = max(2, int(args.n_switch_snap))
        snap_idx = np.linspace(0, len(path) - 1, n, dtype=int)
        dx = float(args.switch_snap_dx)
        print(f"[switch] path_len={len(path)}  snapshots={list(snap_idx)}  dx={dx}")

        # each snap: object + robot, spaced along world +x
        for k, i in enumerate(snap_idx):
            t = k / max(1, n - 1)
            rgb = lerp_rgb(BLUE, RED, t)
            xoff = k * dx
            obj = obj_template.copy()
            obj.pos = post["pos"].copy() + np.array([xoff, 0.0, 0.0], dtype=np.float64)
            obj.rotmat = post["rot"].copy()
            obj.rgba = np.array([0.75, 0.75, 0.75, float(args.alpha)], dtype=np.float64)
            obj.show_local_frame()
            obj.attach_to(base)
            draw_robot_only(
                robot, path[int(i)], OPEN_JAW, base,
                rgb=rgb, alpha=float(0.6), dx=xoff,
            )
            print(
                f"  [snap {k}/{n-1}] path_i={int(i)}  dx={xoff:.3f}  "
                f"rgb=({rgb[0]:.2f},{rgb[1]:.2f},{rgb[2]:.2f})"
            )

        base.run()
        return

    idxs = sample_indices(
        len(pos_seq), args.n_show, t_rel, release_only=bool(args.release_only),
    )
    samples = []
    for t in idxs:
        s = _sample_at(
            t, mode_path, mi, subset, grasp_by_id, pos_seq, rot_seq,
            robot, obj_template, t_rel,
        )
        if s is None:
            print(f"[skip] t={t} no IK")
            continue
        samples.append(s)

    print(f"drawing {len(samples)} / {len(idxs)} ghosts")
    for s in samples:
        rgb = BLUE if s["role"] == "pre" else RED if s["role"] == "post" else None
        draw_ghost(
            robot, gripper, s["grasp"], s["jv"], s["pos"], s["rot"],
            obj_template, base, rgb=rgb, alpha=float(args.alpha),
        )
        print(f"  [{s['role']:6s}] t={s['t']:3d}  grasp={s['gid']}  family={s['fid']}")

    base.run()


if __name__ == "__main__":
    main()
