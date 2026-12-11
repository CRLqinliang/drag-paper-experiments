"""不同物体的 refinement / repair 三段动画。

按键: 0 = init/goal 直线插值    g 或 1 = 初始轨迹    space 或 2 = 轨迹迭代    d 或 3 = 从 home 出发、拖拽、回到 home    4 = 最终动作快照
      n = 下一条 mode sequence（只在 3 / 4）

python wrs/HuGroup_Qin/Drag_project/paper/imgs_program/refinement_repair_traj_anim.py --list
python wrs/HuGroup_Qin/Drag_project/paper/imgs_program/refinement_repair_traj_anim.py --preset c0_mg_repair
python wrs/HuGroup_Qin/Drag_project/paper/imgs_program/refinement_repair_traj_anim.py --preset c0_lb_refine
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
from new_experiment.core.hgdp import _count_actions, viterbi_best_path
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
from regrasp_ik_switch_motion_visulization import (  # noqa: E402
    OPEN_JAW, _RETREATS, _retreat_dirs, _set_ee_extcd, plan_release_motion,
)

RESAMPLE_KW = dict(
    target_step_xy=0.01, target_step_theta=0.05, min_waypoints=20, max_waypoints=300,
)


def _result_dir(oid: str, kind: str) -> Path:
    campaign = "paired_flat_v1_famgap" if oid in ("big_box", "long_bench") else "paired_flat_v1"
    return DRAG / "ral_v2" / oid / "results" / f"RAL_paired_{campaign}_G20_{kind}"


def _cohort_ids(object_id: str, kind: str) -> list[str]:
    path = DRAG / "ral_v2" / object_id / "paired_cohorts.json"
    if not path.is_file():
        raise SystemExit(f"missing {path}")
    ids = json.loads(path.read_text()).get(f"{kind}_test")
    if not ids:
        raise SystemExit(f"{object_id} has no {kind}_test tasks")
    return list(ids)


def _cstar_note(object_id: str, kind: str, task_id: str, seed: int, method: str) -> str:
    path = _result_dir(object_id, kind) / "trials.jsonl"
    if not path.is_file():
        return ""
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("task_id") == task_id and int(row.get("seed", -1)) == int(seed) and row.get("method") == method:
            return f"{row.get('initial_c_star')}->{row.get('final_c_star')}"
    return ""


# Wall at y=0.88. Straight line is broken or C*>0; ESDP final has >=3 zero-release sequences.
C0_PAIRS = {
    "c0_bt_repair": dict(object="bottle", kind="repair", task_id="8ca0b5dbb169beca", seed=0, note="n=11 straight inf, 1 broken -> 4 seq"),
    "c0_bt_refine": dict(object="bottle", kind="refinement", task_id="49d307dbe0d0d37c", seed=0, note="n=27 straight C*=1 -> 4 seq"),
    "c0_bn_repair": dict(object="bunny", kind="repair", task_id="3777016ada7e4ceb", seed=0, note="straight inf -> 6 seq, closed 5/5"),
    "c0_bn_refine": dict(object="bunny", kind="refinement", task_id="d0855d920a2299b2", seed=0, note="recollect 3 seq under new collision"),
    "c0_pg_repair": dict(object="big_screwer", kind="repair", task_id="5bae166938af8f88", seed=0, note="recollect 3 seq under new collision"),
    "c0_pg_refine": dict(object="big_screwer", kind="refinement", task_id="a2a86e6d330995de", seed=0, note="recollect 3 seq under new collision"),
    "c0_mg_repair": dict(object="mug", kind="repair", task_id="fe67c8a43858413b", seed=0, note="recollect 3 seq under new collision"),
    "c0_mg_refine": dict(object="mug", kind="refinement", task_id="475d6f1b9327a2a4", seed=0, note="recollect 3 seq under new collision"),
    "c0_pt_repair": dict(object="pitcher", kind="repair", task_id="372735a6efdb98e7", seed=0, note="recollect 3 seq under new collision"),
    "c0_pt_refine": dict(object="pitcher", kind="refinement", task_id="12171f0e34f46a17", seed=0, note="recollect 3 seq under new collision"),
    "c0_bx_repair": dict(object="big_box", kind="repair", task_id="1fe413cee0b5637c", seed=0, note="recollect 3 seq under new collision"),
    "c0_bx_refine": dict(object="big_box", kind="refinement", task_id="481530d815224cae", seed=0, note="recollect 3 seq under new collision"),
    "c0_lb_repair": dict(object="long_bench", kind="repair", task_id="e2f340ff80c74860", seed=0, note="straight inf -> 4 seq, closed 4/4"),
    "c0_lb_refine": dict(object="long_bench", kind="refinement", task_id="3db10af1075eb103", seed=0, note="recollect 3 seq under new collision"),
}

# Second pair per object and task. Final C*=0, and home_conf round trip plans.
C1_PAIRS = {
    "c1_bt_repair": dict(object="bottle", kind="repair", task_id="d55e2f24c94c6169", seed=0, note="straight inf -> C*=0, home round trip, clear of robot"),
    "c1_bt_refine": dict(object="bottle", kind="refinement", task_id="36e35bb9c0a80a6a", seed=0, note="straight C*=2 -> C*=0, home round trip"),
    "c1_bn_repair": dict(object="bunny", kind="repair", task_id="e07fd341b8f77bac", seed=0, note="straight inf -> C*=0, home round trip"),
    "c1_bn_refine": dict(object="bunny", kind="refinement", task_id="ec6c693b8ae48361", seed=0, note="straight C*=1 -> C*=0, home round trip"),
    "c1_pg_repair": dict(object="big_screwer", kind="repair", task_id="7b1cca42d6f58f09", seed=0, note="recollect 3 seq under new collision"),
    "c1_pg_refine": dict(object="big_screwer", kind="refinement", task_id="8eddb1ee23f8bacc", seed=0, note="recollect 3 seq under new collision"),
    "c1_mg_repair": dict(object="mug", kind="repair", task_id="7f72291c1a1f0808", seed=0, note="recollect 3 seq under new collision"),
    "c1_mg_refine": dict(object="mug", kind="refinement", task_id="729caccbd90d52cc", seed=0, note="recollect 3 seq under new collision"),
    "c1_pt_repair": dict(object="pitcher", kind="repair", task_id="727c96dc4027421d", seed=0, note="recollect 3 seq under new collision"),
    "c1_pt_refine": dict(object="pitcher", kind="refinement", task_id="1fa376d6cac08797", seed=0, note="recollect 3 seq under new collision"),
    "c1_bx_repair": dict(object="big_box", kind="repair", task_id="259f954a4f9420a5", seed=0, note="recollect 3 seq under new collision"),
    "c1_bx_refine": dict(object="big_box", kind="refinement", task_id="f77551061becf97c", seed=0, note="recollect 3 seq under new collision"),
    "c1_lb_repair": dict(object="long_bench", kind="repair", task_id="b6ef6421e5d91692", seed=0, note="straight inf -> C*=0, home round trip"),
    "c1_lb_refine": dict(object="long_bench", kind="refinement", task_id="6259f435a45fe0d6", seed=0, note="recollect 3 seq under new collision"),
}

PRESETS = {
    "bt_refine": dict(object="bottle", kind="refinement", task_id="a1e94a8d9f22ba76", seed=0, note="C*=1"),
    "bn_refine": dict(object="bunny", kind="refinement", task_id="9a864230e059e891", seed=0, note="fig7"),
    "pg_refine": dict(object="big_screwer", kind="refinement", task_id="8ca186e65f5cebf7", seed=0, note="fig7"),
    "mg_refine": dict(object="mug", kind="refinement", task_id="d35492514f5150f5", seed=0, note="fig7"),
    "pt_refine": dict(object="pitcher", kind="refinement", task_id="3a75da17f882636f", seed=0, note="C*=1"),
    "bt_repair": dict(object="bottle", kind="repair", task_id="48ab17d16dd7df1e", seed=0, note="fig7"),
    "bn_repair": dict(object="bunny", kind="repair", task_id="45c4267ccabd6352", seed=0, note="C*=inf"),
    "pg_repair": dict(object="big_screwer", kind="repair", task_id="c3b2366fa485c1fa", seed=0, note="fig7"),
    "mg_repair": dict(object="mug", kind="repair", task_id="46234e89a71a587c", seed=0, note="fig7"),
    "pt_repair": dict(object="pitcher", kind="repair", task_id="3fd8ebf5afda8c22", seed=0, note="C*=inf"),
    **C0_PAIRS,
    **C1_PAIRS,
}

BLUE = (0.15, 0.35, 0.95)
RED = (0.90, 0.15, 0.15)
GREEN = (0.10, 0.65, 0.30)
GRAY = (0.55, 0.55, 0.55)
INIT_RGB = (0.20, 0.45, 0.90)
GOAL_RGB = (0.90, 0.45, 0.10)
NUM_FAMILIES = 8
FAMILY_JOINTS = (0, 2, 4)
DELAY = {0: 0.03, 1: 0.03, 2: 0.55, 3: 0.04, 4: 1.0}
SNAP_STRIDE = 100
STRAIGHT_STRIDE = 10
GHOST_STRIDE = 8
MAX_SEQ = 5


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


def mesh_robot(robot, jv, ee_w, rgb=None, alpha=1.0):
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


def mesh_grip(gripper, grasp, pos, rot, rgb=None, alpha=1.0, ee_w=None):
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


def _sample_mode(u, mi, subset, grasp_by_id, pos, rot, robot, obj_template):
    gid = int(subset[mi.grasp_of(int(u))])
    fid = mi.family_of(int(u))
    grasp = grasp_by_id[gid]
    obj_template.pos = pos.copy()
    obj_template.rotmat = rot.copy()
    jv = resolve_jv(robot, grasp, pos, rot, obj_template, fid)
    if jv is None:
        return None
    return dict(grasp=grasp, jv=jv, pos=pos, rot=rot, gid=gid, fid=fid)


def _sample_at(t, mode_path, mi, subset, grasp_by_id, pos_seq, rot_seq, robot, obj_template):
    s = _sample_mode(
        mode_path[t], mi, subset, grasp_by_id, pos_seq[t], rot_seq[t], robot, obj_template,
    )
    if s is None:
        return None
    s["t"] = int(t)
    return s


def live_hgdp(robot, obj, grasp_by_id, subset, se2, pos0, rot0, required=True):
    g_local = {i: grasp_by_id[g] for i, g in enumerate(subset)}
    mi = ModeIndex(num_grasps=len(subset), num_families=NUM_FAMILIES)
    lam_rg, lam_sw = prior_lambdas(0.25)
    cfg = RepairConfig(
        weights=ProposalWeights(0.0, 0.0, 0.0, 0.0),
        mu_rg=1.0, mu_sw=1.0, lambda_rg=lam_rg, lambda_sw=lam_sw,
        tau_joint=0.3, family_joints=FAMILY_JOINTS,
    )
    print(f"[info] live HG-DP  L={se2.shape[0]} ...")
    hres, inputs = verify_se2_with_inputs(
        robot, obj, g_local, list(range(len(subset))), se2,
        torch.as_tensor(pos0, dtype=torch.float32),
        torch.as_tensor(rot0, dtype=torch.float32),
        mi, cfg,
    )
    if hres.best_path is None and required:
        raise RuntimeError("no hard-valid path")
    return mi, hres, inputs


def _schedule(modes, mi, subset):
    out, prev = [], None
    for u in modes:
        u = int(u)
        if u == prev:
            continue
        prev = u
        out.append((int(subset[mi.grasp_of(u)]), int(mi.family_of(u))))
    return tuple(out)


def _sched_text(modes, mi, subset):
    return "  ".join(f"g{g}/f{f}" for g, f in _schedule(modes, mi, subset))


def _mesh_signed_distance(mesh, pts):
    """正值在网格外，负值在网格内。不依赖 trimesh.proximity。"""
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    tri = verts[faces]
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    ab, ac = b - a, c - a
    dist = np.empty(len(pts), dtype=np.float64)
    inside = np.zeros(len(pts), dtype=bool)
    for i, p in enumerate(pts):
        pa = p - a
        d00 = np.einsum("ij,ij->i", ab, ab)
        d01 = np.einsum("ij,ij->i", ab, ac)
        d11 = np.einsum("ij,ij->i", ac, ac)
        d20 = np.einsum("ij,ij->i", pa, ab)
        d21 = np.einsum("ij,ij->i", pa, ac)
        denom = d00 * d11 - d01 * d01
        v = (d11 * d20 - d01 * d21) / np.maximum(denom, 1e-18)
        w = (d00 * d21 - d01 * d20) / np.maximum(denom, 1e-18)
        on_face = (v >= 0.0) & (w >= 0.0) & (v + w <= 1.0)
        proj = a + v[:, None] * ab + w[:, None] * ac
        face_d = np.linalg.norm(proj - p, axis=1)
        edge_d = np.empty(3, dtype=object)
        for k, (p0, p1) in enumerate(((a, b), (a, c), (b, c))):
            d = p1 - p0
            t = np.einsum("ij,ij->i", p - p0, d) / np.maximum(np.einsum("ij,ij->i", d, d), 1e-18)
            q = p0 + np.clip(t, 0.0, 1.0)[:, None] * d
            edge_d[k] = np.linalg.norm(q - p, axis=1)
        edge = np.minimum(np.minimum(edge_d[0], edge_d[1]), edge_d[2])
        dist[i] = np.minimum(np.where(on_face, face_d, np.inf), edge).min()
        e1, e2 = b - a, c - a
        h = np.stack([np.zeros(len(e2)), -e2[:, 2], e2[:, 1]], axis=1)
        det = np.einsum("ij,ij->i", e1, h)
        ok = np.abs(det) > 1e-9
        inv = np.zeros_like(det)
        inv[ok] = 1.0 / det[ok]
        s = p - a
        u = inv * np.einsum("ij,ij->i", s, h)
        q = np.cross(s, e1)
        vv = inv * q[:, 0]
        tt = inv * np.einsum("ij,ij->i", e2, q)
        hit = ok & (u >= 0.0) & (u <= 1.0) & (vv >= 0.0) & (u + vv <= 1.0) & (tt > 1e-9)
        inside[i] = np.count_nonzero(hit) % 2 == 1
    sd = dist.copy()
    sd[inside] *= -1.0
    return sd


def _surface_grasp_ids(obj, grasp_by_id, depth=0.05):
    """夹爪中心离网格表面超过 depth 的抓取不算贴住物体。"""
    gids = list(grasp_by_id)
    pts = np.stack([np.asarray(grasp_by_id[i].ac_pos, dtype=np.float64) for i in gids])
    sd = np.abs(_mesh_signed_distance(obj.trm_mesh, pts))
    ok = {gid for gid, s in zip(gids, sd) if float(s) <= float(depth)}
    print(f"[grasp] on surface {len(ok)}/{len(gids)}")
    return ok


def _mask_surface(valid, drag, mi, subset, surface):
    valid = np.array(valid, copy=True)
    drag = np.array(drag, copy=True)
    for u in range(valid.shape[1]):
        if int(subset[mi.grasp_of(u)]) not in surface:
            valid[:, u] = False
            if u < drag.shape[1]:
                drag[:, u] = False
    return valid, drag


def _zero_release_rows(valid, drag):
    """One sequence per mode that can drag the whole trajectory without a release."""
    valid = np.asarray(valid, dtype=bool)
    drag = np.asarray(drag, dtype=bool)
    n = valid.shape[0]
    stay = np.flatnonzero(valid.all(0) & drag[: n - 1].all(0))
    return [(0, 0, 0, [int(u)] * n) for u in stay]


def list_sequences(valid, drag_valid, mi, subset, limit=MAX_SEQ, skip=()):
    """Up to `limit` hard-valid sequences with distinct grasp/family schedules."""
    valid = np.asarray(valid, dtype=bool)
    drag = np.asarray(drag_valid, dtype=bool)
    n, U = valid.shape
    found = []
    seen = set(skip)
    visits = [0]

    def rec(modes):
        visits[0] += 1
        if len(found) >= limit or visits[0] > 200000:
            return
        l = len(modes)
        if l == n:
            key = _schedule(modes, mi, subset)
            if key in seen:
                return
            seen.add(key)
            found.append(list(modes))
            return
        if l == 0:
            for u in range(U):
                if valid[0, u]:
                    rec([u])
            return
        if l == 1:
            u = modes[0]
            if valid[1, u] and drag[0, u]:
                rec(modes + [u])
            return
        for v in range(U):
            if valid[l - 1, v] and valid[l, v] and drag[l - 1, v]:
                rec(modes + [v])

    rec([])
    ranked = []
    for modes in found:
        n_rg, n_sw = _count_actions(modes, mi)
        ranked.append((n_rg + n_sw, n_rg, n_sw, modes))
    ranked.sort(key=lambda row: (row[0], row[1], tuple(row[3])))
    return ranked


def _seq_text(modes, mi, subset):
    parts = []
    for t, u in enumerate(modes):
        if t and modes[t] == modes[t - 1]:
            continue
        gid = int(subset[mi.grasp_of(int(u))])
        fid = int(mi.family_of(int(u)))
        parts.append(f"@{t}:g{gid}/f{fid}")
    return " ".join(parts)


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


def _thin_path(path, limit=240):
    if not path or len(path) <= limit:
        return path
    step = max(1, (len(path) - 1) // (limit - 1))
    idx = list(range(0, len(path), step))
    if idx[-1] != len(path) - 1:
        idx.append(len(path) - 1)
    return [path[i] for i in idx]


def _rrt_open(planner, robot, start, goal, obj, max_time=100):
    saved = robot.get_ee_values()
    robot.change_ee_values(ee_values=OPEN_JAW)
    _set_ee_extcd(robot, True)
    transit = planner.rrtc_planner.plan(
        start_conf=np.asarray(start, dtype=np.float64),
        goal_conf=np.asarray(goal, dtype=np.float64),
        obstacle_list=[obj],
        ext_dist=0.1,
        max_time=max_time,
    )
    _set_ee_extcd(robot, False)
    robot.change_ee_values(ee_values=saved)
    return None if transit is None else list(transit.jv_list)


def _hover_blocked(planner, robot, conf, obj):
    saved = robot.get_ee_values()
    robot.change_ee_values(ee_values=OPEN_JAW)
    _set_ee_extcd(robot, True)
    hit = planner.rrtc_planner._is_collided(np.asarray(conf, dtype=np.float64), [obj])
    _set_ee_extcd(robot, False)
    robot.change_ee_values(ee_values=saved)
    return bool(hit)


def _lin_ee_clear(planner, robot, jvs, grasp_jv, obj):
    """直线离开物体时，除了贴住物体的那一帧，夹爪不能再碰到物体。"""
    saved = robot.get_ee_values()
    robot.change_ee_values(ee_values=OPEN_JAW)
    _set_ee_extcd(robot, True)
    grasp = np.asarray(grasp_jv, dtype=np.float64)
    clear = True
    for q in jvs:
        q = np.asarray(q, dtype=np.float64)
        if np.allclose(q, grasp, atol=1e-3):
            continue
        if planner.rrtc_planner._is_collided(q, [obj]):
            clear = False
            break
    _set_ee_extcd(robot, False)
    robot.change_ee_values(ee_values=saved)
    return clear


def _join_paths(parts):
    out = []
    for part in parts:
        if not part:
            continue
        chunk = [np.asarray(q, dtype=np.float64) for q in part]
        if out and np.allclose(out[-1], chunk[0]):
            out.extend(chunk[1:])
        else:
            out.extend(chunk)
    return out


def _frames_self_hit(robot, frames):
    for fr in frames:
        if fr[0] == "drag":
            s = fr[1]
            robot.goto_given_conf(jnt_values=np.asarray(s["jv"], dtype=np.float64), ee_values=float(s["grasp"].ee_values))
        else:
            robot.goto_given_conf(jnt_values=np.asarray(fr[1], dtype=np.float64), ee_values=OPEN_JAW)
        if robot.is_collided():
            return True
    return False


def _path_self_hit(robot, jvs):
    saved = robot.get_ee_values()
    for q in jvs:
        robot.goto_given_conf(jnt_values=np.asarray(q, dtype=np.float64), ee_values=OPEN_JAW)
        if robot.is_collided():
            robot.change_ee_values(ee_values=saved)
            return True
    robot.change_ee_values(ee_values=saved)
    return False


def _home_transit(robot, obj_template, start_jv, goal_jv, pos, rot, to_home):
    """Grasp 端直线离开/接近，退不开就换方向。home 端直接用 home_conf。"""
    planner = PickPlacePlannerFromModel(robot)
    obj = obj_template.copy()
    obj.pos = np.asarray(pos, dtype=np.float64).copy()
    obj.rotmat = np.asarray(rot, dtype=np.float64).copy()
    grasp_jv = start_jv if to_home else goal_jv
    home = goal_jv if to_home else start_jv
    rrt_n = 0
    for name, dist in _RETREATS:
        ddir, adir = _retreat_dirs(name, robot, grasp_jv, grasp_jv)
        _set_ee_extcd(robot, False)
        if to_home:
            lin = planner.gen_linear_depart_from_given_conf(
                start_jnt_values=grasp_jv, direction=ddir, distance=dist,
                ee_values=OPEN_JAW, obstacle_list=[obj],
            )
            hover = None if lin is None else lin.jv_list[-1]
        else:
            lin = planner.gen_linear_approach_to_given_conf(
                goal_jnt_values=grasp_jv, direction=adir, distance=dist,
                ee_values=OPEN_JAW, obstacle_list=[obj],
            )
            hover = None if lin is None else lin.jv_list[0]
        _set_ee_extcd(robot, False)
        if lin is None or _hover_blocked(planner, robot, hover, obj):
            continue
        if name != "tool" and not _lin_ee_clear(planner, robot, lin.jv_list, grasp_jv, obj):
            continue
        rrt_n += 1
        if to_home:
            rrt = _rrt_open(planner, robot, hover, home, obj, max_time=30)
            parts = [list(lin.jv_list), rrt, [home]] if rrt is not None else None
        else:
            rrt = _rrt_open(planner, robot, home, hover, obj, max_time=30)
            parts = [[home], rrt, list(lin.jv_list)] if rrt is not None else None
        if parts is None:
            if rrt_n >= 4:
                break
            continue
        path = _thin_path(_join_paths(parts))
        if _path_self_hit(robot, path):
            continue
        print(f"[home] retreat {name} {dist:.2f}")
        return path
    print("[home] no collision-free retreat")
    return None


def _home_frames(path, pos, rot):
    if not path:
        return []
    return [("switch", jv, None, pos, rot) for jv in path]


def _build_seq_frames(d, modes):
    mi, subset = d["mi"], d["subset"]
    pos, rot = d["posf"], d["rotf"]
    robot, obj, grasps = d["robot"], d["obj"], d["grasp_by_id"]
    switches = []
    for t in range(1, len(modes)):
        if action_type(mi, modes[t - 1], modes[t]) not in ("regrasp", "ik_switch"):
            continue
        act, _, _, sw = _plan_switch(robot, obj, subset, grasps, modes, mi, pos, rot, t)
        switches.append((t, sw))
        print(f"[switch final] @{t} {act}  path_len={None if sw is None else len(sw)}")
    drag = _ik_seq(modes, mi, subset, grasps, pos, rot, robot, obj)
    if not drag:
        raise RuntimeError("no IK along final traj")
    frames = _frames(drag, switches)
    home = np.asarray(robot.home_conf, dtype=np.float64)
    print("[home] planning home -> start")
    to = _home_transit(robot, obj, home, drag[0]["jv"], drag[0]["pos"], drag[0]["rot"], to_home=False)
    print(f"[home] home -> start path_len={None if to is None else len(to)}")
    print("[home] planning end -> home")
    back = _home_transit(robot, obj, drag[-1]["jv"], home, drag[-1]["pos"], drag[-1]["rot"], to_home=True)
    print(f"[home] end -> home path_len={None if back is None else len(back)}")
    return (
        _home_frames(to, drag[0]["pos"], drag[0]["rot"])
        + frames
        + _home_frames(back, drag[-1]["pos"], drag[-1]["rot"])
    )


def _frames(samples, switches):
    """switches: list of (t_rel, joint_path or None)."""
    if not samples:
        return []
    ready = [(t, path) for t, path in switches if path]
    if not ready:
        return [("drag", s, None) for s in samples]
    first = ready[0][0]
    out = []
    for s in samples:
        for t_rel, path in ready:
            if s["t"] != t_rel:
                continue
            for k, jv in enumerate(path):
                out.append((
                    "switch", jv,
                    lerp_rgb(BLUE, RED, k / max(1, len(path) - 1)),
                    s["pos"], s["rot"],
                ))
        rgb = BLUE if s["t"] < first else RED
        out.append(("drag", s, rgb))
    return out


SAVED_PLANS = DRAG / "demo/drag_demo/saved_home_plans"


def _saved_seqs(preset):
    """演示程序提前存好的 home→drag→home。没有存档就返回 None。"""
    path = SAVED_PLANS / f"{preset}.npz"
    if not path.is_file():
        return None
    from types import SimpleNamespace
    z = np.load(path, allow_pickle=True)
    seqs = []
    for i in range(int(z["n"])):
        jv, jaw = z[f"jv{i}"], z[f"jaw{i}"]
        pos, rot, tag = z[f"pos{i}"], z[f"rot{i}"], z[f"tag{i}"]
        frames = []
        for t in range(len(jv)):
            if int(tag[t]) == 0:
                frames.append(("drag", {
                    "jv": jv[t], "pos": pos[t], "rot": rot[t],
                    "grasp": SimpleNamespace(ee_values=float(jaw[t])),
                }, None))
            else:
                frames.append(("switch", jv[t], None, pos[t], rot[t]))
        text = str(z["texts"][i])
        seqs.append({
            "modes": None, "cost": 0, "text": text, "sched": text, "frames": frames,
        })
    print(f"[saved] {path.name}  {len(seqs)} seq  " + "  ".join(s["text"] for s in seqs))
    return seqs


def load_all(args):
    bank = np.load(
        DRAG / "ral_v2" / args.object / "paired_straight_bank_v1" / f"{args.task_id}.npz",
        allow_pickle=True,
    )
    pos0 = np.asarray(bank["pos0"], dtype=np.float64)
    rot0 = np.asarray(bank["rot0"], dtype=np.float64)
    gman = load_grasp_manifest(args.object)
    subset = list(gman[f"{args.grasp_subset}_indices"])
    se2_bank = np.asarray(bank["se2"], dtype=np.float64)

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

    robot, obj, grasp_by_id, _, _, _ = _load_robot_and_object(args.object)
    gripper = WRSGripper3()
    pos0s, rot0s = real_pose_seq_from_se2(se2_0, pos0, rot0)
    posf, rotf = real_pose_seq_from_se2(se2_f, pos0, rot0)
    pos_line, rot_line = real_pose_seq_from_se2(se2_bank, pos0, rot0)
    for name, se2, pos in (
        ("init", se2_bank[0], pos_line[0]),
        ("goal", se2_bank[-1], pos_line[-1]),
    ):
        print(
            f"{name}  se2=({se2[0]:.4f}, {se2[1]:.4f}, {se2[2]:.4f})"
            f"  xyz=({pos[0]:.4f}, {pos[1]:.4f}, {pos[2]:.4f})"
        )

    mi0, hres0, inputs0 = live_hgdp(
        robot, obj, grasp_by_id, subset, se2_0, pos0, rot0, required=False,
    )
    path0 = None if hres0.best_path is None else hres0.best_path
    valid0 = inputs0.valid.detach().cpu().numpy()
    broken0 = ~valid0.any(axis=1)
    act0 = "stay"
    c0 = None if path0 is None else sum(_count_actions(path0, mi0))
    t0 = None if path0 is None else release_layer(path0, mi0)
    print(f"{args.object} tau0  L={se2_0.shape[0]}  C*={c0}  release_at={t0}  broken={int(broken0.sum())}")
    release_pairs = []
    if path0 is not None:
        for t in range(1, len(path0) - 1):
            if action_type(mi0, path0[t - 1], path0[t]) not in ("regrasp", "ik_switch"):
                continue
            pos, rot = pos0s[t - 1], rot0s[t - 1]
            pre = _sample_mode(path0[t - 1], mi0, subset, grasp_by_id, pos, rot, robot, obj)
            post = _sample_mode(path0[t], mi0, subset, grasp_by_id, pos, rot, robot, obj)
            release_pairs.append((t - 1, pre, post))
            act0 = action_type(mi0, path0[t - 1], path0[t])
    init_samples = []
    for t in range(len(pos0s)):
        if path0 is not None:
            init_samples.append(
                _sample_at(t, path0, mi0, subset, grasp_by_id, pos0s, rot0s, robot, obj)
            )
        else:
            hit = None
            for u in np.flatnonzero(valid0[t]):
                hit = _sample_mode(u, mi0, subset, grasp_by_id, pos0s[t], rot0s[t], robot, obj)
                if hit is not None:
                    break
            init_samples.append(hit)

    mi_f, hres_f, inputs_f = live_hgdp(
        robot, obj, grasp_by_id, subset, se2_f, pos0, rot0,
    )
    valid_f = inputs_f.valid.detach().cpu().numpy()
    drag_f = inputs_f.drag_valid.detach().cpu().numpy()
    surface = _surface_grasp_ids(obj, grasp_by_id)
    valid_f, drag_f = _mask_surface(valid_f, drag_f, mi_f, subset, surface)
    zeros = _zero_release_rows(valid_f, drag_f)
    ranked = zeros[:MAX_SEQ]
    if len(ranked) < MAX_SEQ:
        seen = {_schedule(modes, mi_f, subset) for _, _, _, modes in ranked}
        best = [int(u) for u in hres_f.best_path]
        best_key = _schedule(best, mi_f, subset)
        on_surface = all(int(subset[mi_f.grasp_of(u)]) in surface for u in best)
        if best_key not in seen and on_surface:
            n_rg_b, n_sw_b = _count_actions(best, mi_f)
            ranked.append((n_rg_b + n_sw_b, n_rg_b, n_sw_b, best))
            seen.add(best_key)
        if len(ranked) < MAX_SEQ:
            ranked.extend(list_sequences(
                valid_f, drag_f, mi_f, subset, limit=MAX_SEQ - len(ranked), skip=seen,
            ))
    print(f"final({selected})  L={se2_f.shape[0]}  J={hres_f.j_shgdp:.3f}  sequences={len(ranked)}")
    seqs = []
    for i, (cost, n_rg, n_sw, modes) in enumerate(ranked):
        text = _seq_text(modes, mi_f, subset)
        print(f"  [{i}] C={cost}  rg={n_rg} sw={n_sw}  {text}")
        seqs.append({
            "modes": modes, "cost": int(cost), "text": text,
            "sched": _sched_text(modes, mi_f, subset), "frames": None,
        })
    saved = None
    pr = PRESETS.get(args.preset)
    if pr is not None and args.task_id == pr["task_id"] and int(args.seed) == int(pr["seed"]):
        saved = _saved_seqs(args.preset)
    if saved is not None:
        seqs = saved
    if args.seq < 0 or args.seq >= len(seqs):
        raise SystemExit(f"--seq {args.seq} is outside 0..{len(seqs) - 1}")
    print(f"[seq] {'saved' if saved is not None else 'planning'} {args.seq}")
    ctx = dict(
        robot=robot, obj=obj, gripper=gripper, mi=mi_f, subset=subset,
        grasp_by_id=grasp_by_id, posf=posf, rotf=rotf, seqs=seqs, seq_i=args.seq,
        z=float(pos0[2]), pos0s=pos0s, rot0s=rot0s,
        pos_line=pos_line, rot_line=rot_line,
        init_pose=(pos_line[0], rot_line[0]),
        goal_pose=(pos_line[-1], rot_line[-1]),
        kind=args.kind, act=act0,
        gens=gens, init_samples=init_samples, broken0=broken0,
        release_pairs=release_pairs, c0=c0,
    )
    if saved is None:
        seqs[args.seq]["frames"] = _build_seq_frames(ctx, seqs[args.seq]["modes"])
    return ctx


class Player:
    def __init__(self, base, d, hud):
        self.base = base
        self.d = d
        self.hud = hud
        self.stage = 0
        self.i = 0
        self.seq_i = int(d["seq_i"])
        self.gen_i = -1
        self.dyn = []
        self.static = []
        self.ends = []
        self.snap_stride = GHOST_STRIDE
        self._show_ends()
        self._set_stage(0)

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

    def _show_ends(self):
        d = self.d
        for (pos, rot), rgb in (
            (d["init_pose"], INIT_RGB),
            (d["goal_pose"], GOAL_RGB),
        ):
            self._show(mesh_obj(d["obj"], pos, rot, rgb, 0.5), self.ends)
            frame = mgm.gen_frame(
                pos=np.asarray(pos, dtype=np.float64),
                rotmat=np.asarray(rot, dtype=np.float64),
                ax_length=0.08, ax_radius=0.003,
            )
            frame.attach_to(self.base)
            self.ends.append(frame)

    def set_stage(self, k: int):
        self._set_stage(k)

    def _set_stage(self, k: int):
        self.stage = int(k)
        self.i = 0
        self.gen_i = -1
        self._clear(self.dyn)
        self._clear(self.static)
        d, z = self.d, self.d["z"]
        if k == 0:
            self.hud.setText("[0] init / goal / straight   0 / g / space / d")
            self._show_straight()
        elif k == 1:
            self.hud.setText(f"[1] init C*={d['c0']}  {d['act']}   0 / g / space / d")
            self._show(attach_path(self.base, d["pos0s"], z, GRAY), self.static)
            self._show_init_static()
        elif k == 2:
            self.hud.setText("[2] traj iter   0 / g / space / d / 4")
        elif k == 4:
            self._show(attach_path(self.base, d["posf"], z, GREEN), self.static)
            self._hud_seq(self._show_ghosts())
        else:
            self._show(attach_path(self.base, d["posf"], z, GREEN), self.static)
            self._hud_seq()
        self.step()

    def _cur(self):
        return self.d["seqs"][self.seq_i]

    def _hud_seq(self, snaps=None):
        row = self._cur()
        i, n = self.seq_i + 1, len(self.d["seqs"])
        if snaps is None:
            self.hud.setText(f"[3] home→drag→home  seq {i}/{n} C={row['cost']}  {row['sched']}   n next")
        else:
            self.hud.setText(f"[4] home→drag→home  seq {i}/{n} C={row['cost']}  snapshots {snaps}  {row['sched']}   n next")

    def next_seq(self):
        if self.stage not in (3, 4):
            return
        seqs = self.d["seqs"]
        if len(seqs) <= 1:
            print("only 1 mode sequence")
            return
        self.seq_i = (self.seq_i + 1) % len(seqs)
        row = self._cur()
        if row["frames"] is None:
            print(f"[seq] planning {self.seq_i}  {row['text']}")
            row["frames"] = _build_seq_frames(self.d, row["modes"])
        print(f"[seq] {self.seq_i + 1}/{len(seqs)}  {row['text']}")
        self.i = 0
        self._clear(self.dyn)
        if self.stage == 4:
            self._clear(self.static)
            self._show(attach_path(self.base, self.d["posf"], self.d["z"], GREEN), self.static)
            self._hud_seq(self._show_ghosts())
        else:
            self._hud_seq()

    def _show_obj(self, pos, rot, rgb=(0.75, 0.75, 0.75), alpha=0.85):
        self._show(mesh_obj(self.d["obj"], pos, rot, rgb, alpha), self.dyn)
        frame = mgm.gen_frame(
            pos=np.asarray(pos, dtype=np.float64),
            rotmat=np.asarray(rot, dtype=np.float64),
            ax_length=0.08, ax_radius=0.003,
        )
        frame.attach_to(self.base)
        self.dyn.append(frame)

    def _paint_frame(self, fr, bag, robot_alpha=1.0, obj_alpha=0.9, show_frame=True):
        d = self.d
        if fr[0] == "drag":
            _, s, rgb = fr
            pos, rot = s["pos"], s["rot"]
            self._show(mesh_obj(d["obj"], pos, rot, rgb or (0.75, 0.75, 0.75), obj_alpha), bag)
            self._show(mesh_robot(d["robot"], s["jv"], s["grasp"].ee_values, rgb, robot_alpha), bag)
            if hasattr(s["grasp"], "ac_pos"):
                self._show(mesh_grip(d["gripper"], s["grasp"], pos, rot, rgb, robot_alpha), bag)
        elif fr[0] == "switch":
            _, jv, rgb, pos, rot = fr
            self._show(mesh_obj(d["obj"], pos, rot, (0.75, 0.75, 0.75), obj_alpha), bag)
            self._show(mesh_robot(d["robot"], jv, OPEN_JAW, rgb, robot_alpha), bag)
        else:
            _, pos, rot = fr
            self._show(mesh_obj(d["obj"], pos, rot, (0.75, 0.75, 0.75), obj_alpha), bag)
        if show_frame:
            frame = mgm.gen_frame(
                pos=np.asarray(pos, dtype=np.float64),
                rotmat=np.asarray(rot, dtype=np.float64),
                ax_length=0.08, ax_radius=0.003,
            )
            frame.attach_to(self.base)
            bag.append(frame)

    def _play_frame(self, fr):
        self._paint_frame(fr, self.dyn, robot_alpha=1.0, obj_alpha=0.9, show_frame=True)

    def _ghost_indices(self, frames):
        n = len(frames)
        if n == 0:
            return []
        stride = max(1, int(self.snap_stride))
        keep = set(range(0, n, stride))
        keep.add(0)
        keep.add(n - 1)
        return sorted(keep)

    def _show_ghosts(self):
        frames = self._cur()["frames"]
        idxs = self._ghost_indices(frames)
        for i in idxs:
            self._paint_frame(frames[i], self.static, robot_alpha=0.5, obj_alpha=0.9, show_frame=False)
        return len(idxs)

    def _arm(self, s, rgb, alpha, bag):
        d = self.d
        self._show(mesh_robot(d["robot"], s["jv"], s["grasp"].ee_values, rgb, alpha), bag)
        if hasattr(s["grasp"], "ac_pos"):
            self._show(mesh_grip(d["gripper"], s["grasp"], s["pos"], s["rot"], rgb, alpha), bag)

    def _show_straight(self):
        d = self.d
        pos, rot = d["pos_line"], d["rot_line"]
        n = len(pos)
        keep = set(range(0, n, STRAIGHT_STRIDE))
        keep.discard(0)
        keep.discard(n - 1)
        if not keep and n > 2:
            keep.add(n // 2)
        obj_rgb = (0.75, 0.75, 0.75)
        for t in sorted(keep):
            self._show(mesh_obj(d["obj"], pos[t], rot[t], obj_rgb, 0.3), self.static)
            frame = mgm.gen_frame(
                pos=np.asarray(pos[t], dtype=np.float64),
                rotmat=np.asarray(rot[t], dtype=np.float64),
                ax_length=0.08, ax_radius=0.003,
            )
            frame.attach_to(self.base)
            self.static.append(frame)

    def _show_init_static(self):
        d = self.d
        release_at = {t for t, _, _ in d["release_pairs"]}
        n = len(d["init_samples"])
        keep = set(range(0, n, SNAP_STRIDE))
        keep.add(n - 1)
        keep.update(release_at)
        broken = {int(t) for t in np.flatnonzero(d["broken0"])}
        for t, s in enumerate(d["init_samples"]):
            pos = d["pos0s"][t]
            rot = d["rot0s"][t]
            if t in broken:
                self._show(mesh_obj(d["obj"], pos, rot, RED, 0.8), self.static)
                frame = mgm.gen_frame(
                    pos=np.asarray(pos, dtype=np.float64),
                    rotmat=np.asarray(rot, dtype=np.float64),
                    ax_length=0.08, ax_radius=0.003,
                )
                frame.attach_to(self.base)
                self.static.append(frame)
            if d["kind"] != "repair" and t in keep and s is not None and t not in release_at:
                self._arm(s, None, 0.3, self.static)
        if d["kind"] == "repair":
            self._show(mesh_robot(d["robot"], d["robot"].home_conf, OPEN_JAW), self.static)
        else:
            for t, pre, post in d["release_pairs"]:
                if t not in broken:
                    pos, rot = d["pos0s"][t], d["rot0s"][t]
                    self._show(mesh_obj(d["obj"], pos, rot, (0.75, 0.75, 0.75), 0.9), self.static)
                    frame = mgm.gen_frame(
                        pos=np.asarray(pos, dtype=np.float64),
                        rotmat=np.asarray(rot, dtype=np.float64),
                        ax_length=0.08, ax_radius=0.003,
                    )
                    frame.attach_to(self.base)
                    self.static.append(frame)
                if pre is not None:
                    self._arm(pre, BLUE, 0.8, self.static)
                if post is not None:
                    self._arm(post, RED, 0.8, self.static)

    def step(self):
        if self.stage in (0, 1, 4):
            return
        self._clear(self.dyn)
        d = self.d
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
        seq = self._cur()["frames"]
        if not seq:
            return
        self._play_frame(seq[self.i])
        self.i = (self.i + 1) % len(seq)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--preset", default="mg_refine", choices=list(PRESETS))
    p.add_argument("--list", action="store_true")
    p.add_argument("--object", default=None)
    p.add_argument("--kind", choices=("refinement", "repair"), default=None)
    p.add_argument("--n", type=int, default=None, help="1-based index into the test tasks; use instead of --task_id")
    p.add_argument("--task_id", default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--method", default="cma_j_esdp")
    p.add_argument("--split", default=None)
    p.add_argument("--result_dir", default=None)
    p.add_argument("--grasp_subset", default="G20")
    p.add_argument("--seq", type=int, default=0, help="which of the up to 5 mode sequences to show first")
    p.add_argument("--snap", type=int, default=GHOST_STRIDE, help="stage 4 keeps every Nth final-motion frame")
    return p.parse_args()


def _apply_preset(args):
    if args.list and not args.object:
        for k, v in PRESETS.items():
            print(f"  {k:10s}  {v['object']:12s}  {v['kind']:11s}  {v['task_id']}  {v['note']}")
        raise SystemExit(0)
    pr = PRESETS[args.preset]
    args.object = args.object or pr["object"]
    kind = args.kind or pr["kind"]
    args.kind = kind
    args.result_dir = Path(args.result_dir or _result_dir(args.object, kind))
    args.split = args.split or f"{kind}_test"
    args.seed = pr["seed"] if args.seed is None else args.seed
    ids = _cohort_ids(args.object, kind) if (args.n is not None or args.list) else None
    if args.list:
        for i, task_id in enumerate(ids, start=1):
            note = _cstar_note(args.object, kind, task_id, args.seed, args.method)
            print(f"{i:3d}  {note}")
        raise SystemExit(0)
    if args.n is not None:
        if not 1 <= args.n <= len(ids):
            raise SystemExit(f"--n {args.n} is outside 1..{len(ids)}")
        args.task_id = ids[args.n - 1]
    else:
        args.task_id = args.task_id or pr["task_id"]
    print(f"{args.object}  {kind}  n={args.n}  {args.task_id}  seed={args.seed}  {args.result_dir.name}")


def main():
    args = parse_args()
    _apply_preset(args)
    d = load_all(args)
    cam = [-3.1831, 0.5455, 2.3071]
    lookat = [-0.2128, 0.3585, 0.2182]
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
    player.snap_stride = max(1, int(args.snap))
    last = [0.0]
    im = base.inputmgr
    held = {"mouse3": False}
    win_map = {
        "0": 0, "1": 1, "2": 2, "3": 3, "4": 4,
        "g": 1, "q": 1, "space": 2, "e": 2, "d": 3, "t": 3,
    }

    fd = sys.stdin.fileno()
    old_tty = termios.tcgetattr(fd)
    tty.setcbreak(fd)
    atexit.register(lambda: termios.tcsetattr(fd, termios.TCSADRAIN, old_tty))
    term_map = {"0": 0, "g": 1, " ": 2, "d": 3, "1": 1, "2": 2, "3": 3, "4": 4, "q": 1, "e": 2, "t": 3}

    def _go(k):
        print(f"[key] stage {k}")
        player.set_stage(k)

    def _next():
        print("[key] next seq")
        player.next_seq()

    def _bind(key, fn):
        base.accept(key, fn)
        if len(key) == 1 and key.isalpha():
            base.accept(key.upper(), fn)

    for key, stage in win_map.items():
        _bind(key, lambda k=stage: _go(k))
    _bind("n", _next)

    def tick(task):
        m3 = bool(im.keymap.get("mouse3"))
        if m3 and not held["mouse3"]:
            _go((player.stage + 1) % 5)
        held["mouse3"] = m3
        if select.select([sys.stdin], [], [], 0)[0]:
            ch = sys.stdin.read(1)
            if ch == "n":
                _next()
            elif ch in term_map:
                _go(term_map[ch])
        if task.time - last[0] < DELAY[player.stage]:
            return task.cont
        last[0] = task.time
        player.step()
        return task.cont

    base.taskMgr.add(tick, "anime")
    print("0=init/goal straight  g=init traj  space=opt  d=final  4=snapshots  n=next mode sequence   (or type in this terminal / right-click cycle)")
    base.run()


if __name__ == "__main__":
    main()
