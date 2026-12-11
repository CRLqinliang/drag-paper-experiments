"""
用参数曲线（平面 SE2 路点）代替 D_path 里的一条 segment，可视化单个 grasp 沿轨迹的 IK 多分支.

依赖与 visualize_d_path / feasiblegrasp4drag_path_collection 一致: nova2, GraspCollection, 物体 mesh.

曲线约定: 路点 t=0..H 的 rot 均为 R_z(α_t) @ rot0, pos 的 z 与 p0 相同; 由此反推与 recurse_poses 一致的 eps_seq.
bezier: 平面三次 Bézier, 控制点 P0..P3 为相对 p0 的 xy 偏移 (m); 朝向仍用 α=s·dtheta.
circle: 圆心 (circle_cx,circle_cy) 为**世界 xy**, 半径 circle_r; 要求起点 p0 在圆上 (||p0-C||=r), 从 p0 起沿圆弧扫过 circle_sweep (rad).

物体 mesh / grasp 数据与位姿在 data_visualization.json 的 object 中配置; 曲线块与 "active" 选类型; 命令行可覆盖.
"""
import argparse
import json
import os
import pickle
import sys
import numpy as np

sys.path.append("/home/lqin/Desktop/wrs")
_DIR = os.path.dirname(os.path.abspath(__file__))
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)
import wrs.basis.robot_math as rm
import wrs.modeling.collision_model as mcm
import wrs.modeling.geometric_model as mgm
import wrs.visualization.panda.world as wd
from wrs.HuGroup_Qin.robot_sim.nova2_wrsv3gripper_regrasp_env import nova2_gripper_v3
from wrs.manipulation.placement.flatsurface import FSReferencePoses
from data_collection.feasiblegrasp4drag_family_aware import (
    branch_family_id_from_q,
    collect_branches_at_pose,
    recurse_poses,
)
from visualize_d_path import FAMILY_COLORS, visualize_path_segment_ik


def wrap_pi(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def _plan_R_rel(Rt, R0):
    R = np.asarray(Rt, dtype=np.float64) @ np.asarray(R0, dtype=np.float64).T
    return float(np.arctan2(R[1, 0], R[0, 0]))


def cubic_bezier2d(p0, p1, p2, p3, s):
    """标准三次 Bézier, pi 为 length-2, s in [0,1]."""
    p0, p1, p2, p3 = (np.asarray(x, dtype=np.float64).reshape(2) for x in (p0, p1, p2, p3))
    u = 1.0 - float(s)
    t = float(s)
    return (u**3) * p0 + 3.0 * (u**2) * t * p1 + 3.0 * u * (t**2) * p2 + (t**3) * p3


def sample_curve_waypoints(p0, rot0, H, mode, amp=0.04, line_Lx=0.12, line_Ly=0.0, dtheta=0.25, sin_freq=1.0, **bezier):
    """p0(3), rot0(3,3) -> 长度 H+1 的 (pos, rot) 列. mode: line|sine|arc|bezier|circle."""
    p0 = np.asarray(p0, dtype=np.float64).reshape(3)
    R0 = np.asarray(rot0, dtype=np.float64).reshape(3, 3)
    s = np.linspace(0.0, 1.0, H + 1)
    out = []
    for t in range(H + 1):
        st = s[t]
        if mode == "line":
            dx, dy = st * line_Lx, st * line_Ly
            alpha = st * dtheta
        elif mode == "sine":
            dx = st * line_Lx
            dy = float(amp * np.sin(2.0 * np.pi * sin_freq * st))
            alpha = st * dtheta
        elif mode == "arc":
            r, phi1 = 0.12, float(np.deg2rad(55))
            phi = st * phi1
            dx, dy = r * (1.0 - np.cos(phi)), r * np.sin(phi)
            alpha = st * dtheta
        elif mode == "bezier":
            bp0, bp1, bp2, bp3 = bezier["bez_P0"], bezier["bez_P1"], bezier["bez_P2"], bezier["bez_P3"]
            o = cubic_bezier2d(bp0, bp1, bp2, bp3, st)
            dx, dy = float(o[0]), float(o[1])
            alpha = st * dtheta
        elif mode == "circle":
            c2 = np.array(
                [float(bezier["circle_cx"]), float(bezier["circle_cy"])], dtype=np.float64,
            )
            r_geom = float(bezier["circle_r"])
            sweep = float(bezier["circle_sweep"])
            if r_geom < 1e-9:
                raise ValueError("circle: circle_r 须为正")
            d0 = float(np.hypot(p0[0] - c2[0], p0[1] - c2[1]))
            if abs(d0 - r_geom) > 1e-3:
                raise ValueError(
                    "circle: 起点 p0 须在圆上, 应满足 ||p0_xy - (circle_cx,circle_cy)|| == circle_r; "
                    f"现距离={d0:.6f}, r={r_geom:.6f}",
                )
            phi0 = float(np.arctan2(p0[1] - c2[1], p0[0] - c2[0]))
            phi = phi0 + st * sweep
            pos_xy = c2 + r_geom * np.array([np.cos(phi), np.sin(phi)], dtype=np.float64)
            dx, dy = float(pos_xy[0] - p0[0]), float(pos_xy[1] - p0[1])
            alpha = st * dtheta
        else:
            raise ValueError("mode 应为 line|sine|arc|bezier|circle")
        pos = np.array([p0[0] + dx, p0[1] + dy, p0[2]], dtype=np.float64)
        rot = rm.rotmat_from_euler(0, 0, alpha) @ R0
        out.append((pos, rot))
    return out


def waypoints_to_eps_seq(waypoints):
    """(pos,rot) 长度 H+1 -> (H,3) eps, 与 feasiblegrasp4drag_path_collection.recurse_poses 一致."""
    H = len(waypoints) - 1
    p0, R0 = waypoints[0]
    eps = np.zeros((H, 3), dtype=np.float64)
    for t in range(H):
        p0_, R0_ = waypoints[t]
        p1, R1 = waypoints[t + 1]
        eps[t, 0] = float(p1[0] - p0_[0])
        eps[t, 1] = float(p1[1] - p0_[1])
        a0, a1 = _plan_R_rel(R0_, R0), _plan_R_rel(R1, R0)
        eps[t, 2] = wrap_pi(a1 - a0)
    pos_chk, rot_chk, _ = recurse_poses(p0, R0, eps)
    for t in range(H):
        e_p = float(np.max(np.abs(pos_chk[t] - waypoints[t + 1][0])))
        e_r = float(np.linalg.norm(rot_chk[t] - waypoints[t + 1][1]))
        if e_p > 1e-5 or e_r > 1e-4:
            raise RuntimeError("eps 与路点不一致: 检查路点是否均为 R_z(α)@R0 且仅平面平移 + 绕 z.")
    return eps


def load_visualization_config(config_path):
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_curve_params(pos0, j, cli_curve=None):
    """j 为全量 JSON, 用 cli_curve 或 j[\"active\"] 选类型, 返回 (mode, H, curve_kw)."""
    mode = (cli_curve or j.get("active", "")).strip().lower()
    if mode not in ("line", "sine", "arc", "bezier", "circle"):
        raise ValueError(f'curve 应为 line|sine|arc|bezier|circle, 当前: {mode!r}')
    p = j.get(mode, {})
    p0 = np.asarray(pos0, dtype=np.float64).reshape(3)
    H = int(j.get("H", 6))
    lx = float(p.get("line_Lx", 0.4))
    ly = float(p.get("line_Ly", 0.4))
    dth = float(p.get("dtheta", 3.14))
    if mode == "bezier":
        ex = lx if p.get("bez_ex") is None else float(p["bez_ex"])
        ey = ly if p.get("bez_ey") is None else float(p["bez_ey"])
        bx1 = (lx / 3.0) if p.get("bez_x1") is None else float(p["bez_x1"])
        by1 = (ly + 0.06) if p.get("bez_y1") is None else float(p["bez_y1"])
        bx2 = (2.0 * lx / 3.0) if p.get("bez_x2") is None else float(p["bez_x2"])
        by2 = (ly - 0.04) if p.get("bez_y2") is None else float(p["bez_y2"])
        curve_kw = {
            "dtheta": dth,
            "bez_P0": np.array([0.0, 0.0], dtype=np.float64),
            "bez_P1": np.array([bx1, by1], dtype=np.float64),
            "bez_P2": np.array([bx2, by2], dtype=np.float64),
            "bez_P3": np.array([ex, ey], dtype=np.float64),
        }
    elif mode == "circle":
        cr = float(p.get("circle_r", 0.2))
        if cr < 1e-9:
            raise ValueError("circle: circle_r 须 > 0")
        cxa, cya = p.get("circle_cx"), p.get("circle_cy")
        if cxa is not None and cya is not None:
            cwx, cwy = float(cxa), float(cya)
        elif cxa is None and cya is None:
            cwx, cwy = float(p0[0]), float(p0[1] + cr)
        else:
            raise ValueError("circle: circle_cx 与 circle_cy 须同时填或同时省略")
        curve_kw = {
            "dtheta": dth,
            "circle_cx": cwx,
            "circle_cy": cwy,
            "circle_r": cr,
            "circle_sweep": float(p.get("circle_sweep", 6.283185307)),
        }
    else:
        curve_kw = {
            "amp": float(p.get("sine_amp", 0.2)),
            "line_Lx": lx,
            "line_Ly": ly,
            "dtheta": dth,
            "sin_freq": float(p.get("sine_freq", 2.0)),
        }
    return mode, H, curve_kw


def make_record_for_visualize(gc, gid, obj_cmodel, robot, p0, rot0, H, mode, family_joints, curve_kw):
    grasp = gc._grasp_list[int(gid)]
    w = sample_curve_waypoints(p0, rot0, H, mode, **curve_kw)
    obj_cmodel.pos = np.asarray(p0, dtype=np.float64)
    obj_cmodel.rotmat = np.asarray(rot0, dtype=np.float64)
    Q0 = collect_branches_at_pose(robot, grasp, p0, rot0, obj_cmodel)
    Q0_fam = (
        np.array([branch_family_id_from_q(q, family_joints) for q in Q0], dtype=np.int64)
        if Q0.shape[0] > 0
        else np.zeros((0,), dtype=np.int64)
    )
    eps_seq = waypoints_to_eps_seq(w)
    steps_Q, steps_Q_fam, steps_ok = [], [], np.zeros(H, dtype=bool)
    for t in range(H):
        pos_t, rot_t = w[t + 1]
        obj_cmodel.pos = pos_t.copy()
        obj_cmodel.rotmat = rot_t.copy()
        Qt = collect_branches_at_pose(robot, grasp, pos_t, rot_t, obj_cmodel)
        if Qt.shape[0] > 0:
            fam = np.array([branch_family_id_from_q(q, family_joints) for q in Qt], dtype=np.int64)
            steps_ok[t] = True
        else:
            fam = np.zeros((0,), dtype=np.int64)
        steps_Q.append(Qt)
        steps_Q_fam.append(fam)
    _, _, se2_seq = recurse_poses(p0, rot0, eps_seq)
    rec = {
        "pose_id": 0,
        "stable_idx": 0,
        "p0_pos": np.asarray(p0, dtype=np.float64),
        "p0_rotmat": np.asarray(rot0, dtype=np.float64),
        "p0_se2": np.array([p0[0], p0[1], float(np.arctan2(rot0[1, 0], rot0[0, 0]))], dtype=np.float64),
        "grasps": {
            int(gid): {
                "Q0": Q0,
                "Q0_family": Q0_fam,
                "segments": [
                    {
                        "eps_seq": eps_seq,
                        "target_se2_seq": se2_seq,
                        "tag": f"param_{mode}",
                        "steps_Q": steps_Q,
                        "steps_Q_family": steps_Q_fam,
                        "steps_ok": steps_ok,
                    }
                ],
            }
        },
    }
    return rec


def branch_feasibility_matrix(rec, gid, seg_idx=0, n_branch=8):
    """从已算好的 rec 取各时刻 IK family 0..7 是否出现, 不重复做 IK.

    列: t=0 对应起点 Q0; t=1..H 对应 steps_Q_family[0]..[H-1] (与 waypoints[1]..[H] 对齐).
    返回 shape (n_branch, H+1) 的 bool.
    """
    g = rec["grasps"][int(gid)]
    Q0_fam = np.asarray(g["Q0_family"], dtype=np.int64)
    seg = g["segments"][int(seg_idx)]
    steps_fam = seg["steps_Q_family"]
    h = len(steps_fam)
    m = np.zeros((n_branch, 1 + h), dtype=bool)
    for b in Q0_fam:
        b = int(b)
        if 0 <= b < n_branch:
            m[b, 0] = True
    for t, fam in enumerate(steps_fam):
        for b in np.asarray(fam, dtype=np.int64).reshape(-1):
            b = int(b)
            if 0 <= b < n_branch:
                m[b, t + 1] = True
    return m


def plot_branch_feasibility_vs_t(M, save_path=None, show=False, title="IK family 0–7 可行 (列=t)"):
    """M: (8, T) bool, 行=family, 列=时刻. 用与 3D 一致的颜色显示可行格."""
    import matplotlib

    if save_path and not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nb, t = M.shape
    img = np.ones((nb, t, 3), dtype=np.float64)
    for b in range(nb):
        for j in range(t):
            if M[b, j]:
                img[b, j, :] = FAMILY_COLORS[b]
    _fig, ax = plt.subplots(figsize=(max(12.0, t * 0.35), 4.5))
    ax.imshow(img, aspect="auto", interpolation="nearest", origin="lower", extent=(-0.5, t - 0.5, -0.5, nb - 0.5))
    ax.set_xlabel("Step", fontsize=24)
    ax.set_ylabel("IK Family ID", fontsize=24)
    ax.set_yticks(np.arange(nb))
    ax.set_xticks(np.arange(t))
    ax.tick_params(axis="x", labelsize=24)
    ax.tick_params(axis="y", labelsize=24)
    ax.set_title("Feasible IK Branches vs Step", fontsize=24)
    _fig.tight_layout()
    if save_path is not None:
        save_dir = os.path.dirname(os.path.abspath(save_path))
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        _fig.savefig(save_path, dpi=300)
    if show:
        plt.show()
    plt.close(_fig)


def parse_args():
    p = argparse.ArgumentParser(description="任意参数曲线 + 单 grasp IK 分支可视化 (仿 D_path segment)")
    p.add_argument(
        "--object_mesh_path", type=str, default=None,
        help="物体 mesh, 不填则使用 JSON object.mesh_path",
    )
    p.add_argument(
        "--grasp_data_path", type=str, default=None,
        help="GraspCollection pickle, 不填则使用 JSON object.grasp_data_path",
    )
    p.add_argument("--gid", type=int, default=None, help="不填则使用 JSON object.gid (默认 6)")
    p.add_argument(
        "--config", type=str, default=None,
        help="JSON 配置路径 (默认脚本同目录 data_visualization.json)",
    )
    p.add_argument(
        "--curve", type=str, default=None,
        choices=["line", "sine", "arc", "bezier", "circle"],
        help="覆盖 JSON 的 active, 不填则用 JSON",
    )
    p.add_argument("--stable_idx", type=int, default=None, help="不填则 JSON object.stable_idx (默认 4)")
    p.add_argument("--x", type=float, default=None, help="不填则 JSON object.x")
    p.add_argument("--y", type=float, default=None, help="不填则 JSON object.y")
    p.add_argument("--theta", type=float, default=None, help="不填则 JSON object.theta (rad)")
    p.add_argument(
        "--obj_alpha", type=float, default=0.8,
        help="0~1 物体不透明度, 与 obj_cmodel.alpha 相乘(未改模板时 cmodel=1 即本值).",
    )
    p.add_argument(
        "--robot_alpha", type=float, default=1.0,
        help="0~1 机械臂(含夹爪)与场景单独桌子的不透明度.",
    )
    p.add_argument("--play", action="store_true")
    p.add_argument("--play_fps", type=float, default=1.5)
    p.add_argument("--no_xy_path", action="store_true", help="不画物体 (x,y) 平面折线 (默认在 z=xy_path_z).")
    p.add_argument("--xy_path_z", type=float, default=0.01, help="平面折线世界 z 高度 (m), 略高桌面便于观察.")
    p.add_argument(
        "--family_joints", type=str, default="0,2,4",
    )
    p.add_argument(
        "--win_w", type=int, default=2560, help="Panda3D 窗口宽度 (像素), 对应 wrs World(w=).",
    )
    p.add_argument(
        "--win_h", type=int, default=1440, help="Panda3D 窗口高度 (像素), 对应 wrs World(h=).",
    )
    p.add_argument(
        "--feasibility_fig",
        type=str,
        default=None,
        help="将各 family 随 t 可行热力图存成图片路径 (如 out.png). 不填则不绘图.",
    )
    p.add_argument(
        "--feasibility_show", action="store_true", help="弹窗显示 family–t 热力图 (先于 3D 窗口).",
    )
    return p.parse_args()


def _merge_object_args(args, o):
    """o: JSON 的 object 段; CLI 非 None 时覆盖."""
    mesh = args.object_mesh_path or o.get("mesh_path") or o.get("object_mesh_path")
    grasp = args.grasp_data_path or o.get("grasp_data_path")
    if not mesh or not (str(mesh).strip()):
        raise ValueError("未指定 object mesh: 设 JSON object.mesh_path 或 --object_mesh_path")
    if not grasp or not (str(grasp).strip()):
        raise ValueError("未指定 grasp 数据: 设 JSON object.grasp_data_path 或 --grasp_data_path")
    gid = int(args.gid) if args.gid is not None else int(o.get("gid", 6))
    stable_idx = int(args.stable_idx) if args.stable_idx is not None else int(o.get("stable_idx", 4))
    x = float(args.x) if args.x is not None else float(o.get("x", 0.0))
    y = float(args.y) if args.y is not None else float(o.get("y", 0.25))
    theta = float(args.theta) if args.theta is not None else float(o.get("theta", 0.0))
    return str(mesh), str(grasp), gid, stable_idx, x, y, theta


def main():
    args = parse_args()
    fam_j = tuple(int(x) for x in args.family_joints.split(","))
    base = wd.World(
        cam_pos=[2, 2, 2], lookat_pos=[0, 0.4, 0.3], w=args.win_w, h=args.win_h
    )
    
    mgm.gen_frame().attach_to(base)

    cfg_path = args.config or os.path.join(_DIR, "data_visualization.json")
    cfg = load_visualization_config(cfg_path)
    o = cfg.get("object") or {}
    mesh_path, grasp_path, gid_u, st_u, x_u, y_u, th_u = _merge_object_args(args, o)

    obj_cmodel = mcm.CollisionModel(initor=mesh_path)
    # 物体不透明度: obj_cmodel.alpha * --obj_alpha (模板默认 1, 可在此改 cmodel 再与 CLI 相乘)
    fs = FSReferencePoses(obj_cmodel=obj_cmodel)
    pos0 = fs._poses[st_u][0].copy()
    stable_r = fs._poses[st_u][1].copy()
    pos0[0], pos0[1] = x_u, y_u
    rot0 = rm.rotmat_from_euler(0, 0, th_u) @ stable_r

    with open(grasp_path, "rb") as f:
        gc = pickle.load(f)

    robot = nova2_gripper_v3(enable_cc=True)
    init_jnv = np.array([-90, -18.1839, 136.3675, -28.1078, -90.09, -350.7043]) * np.pi / 180.0
    robot.goto_given_conf(jnt_values=init_jnv)
    gripper = robot.end_effector

    mode, h_use, curve_kw = load_curve_params(pos0, cfg, cli_curve=args.curve)
    rec = make_record_for_visualize(gc, gid_u, obj_cmodel, robot, pos0, rot0, h_use, mode, fam_j, curve_kw)

    if args.feasibility_fig is not None or args.feasibility_show:
        fam_m = branch_feasibility_matrix(rec, gid_u, 0)
        plot_branch_feasibility_vs_t(
            fam_m, save_path=args.feasibility_fig, show=bool(args.feasibility_show), title="IK branch (family) vs t",
        )

    oa = float(np.clip(args.obj_alpha, 0.0, 1.0))
    rba = float(np.clip(args.robot_alpha, 0.0, 1.0))
    visualize_path_segment_ik(
        rec, int(gid_u), 0, robot, gripper, obj_cmodel, gc, base,
        obj_alpha=oa, robot_alpha=rba, play=bool(args.play), play_fps=max(0.1, float(args.play_fps)), toggle_run=True,
        show_xy_path=not args.no_xy_path, xy_path_z=float(args.xy_path_z),
    )


if __name__ == "__main__":
    main()
