"""
DP 最优 regrasp / IK-switch 可视化

给定：
  - 物体轨迹（同 visualized_random_path.py 的 sample_curve_waypoints）
  - 指定的 grasp index list

用 branch_dp.solve_global_grasp_family_dp_topk 求 top-k 路径
（字典序最小化 regrasp, IK switch），再逐条尝试 motion planning。

用法：
  python visualized_random_path_dp.py --gids 0,8,12,54 --topk 5 --play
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
_BRANCH_DP_DIR = os.path.join(_DIR, "..", "experiment", "hard_check")
if _BRANCH_DP_DIR not in sys.path:
    sys.path.insert(0, _BRANCH_DP_DIR)

import wrs.basis.robot_math as rm
import wrs.modeling.collision_model as mcm
import wrs.modeling.geometric_model as mgm
import wrs.visualization.panda.world as wd
import wrs.motion.probabilistic.rrt_connect as rrtc
from wrs.HuGroup_Qin.robot_sim.nova2_wrsv3gripper_regrasp_env import nova2_gripper_v3
from wrs.manipulation.placement.flatsurface import FSReferencePoses
from wrs.HuGroup_Qin.Shared_grasp_project.util.anime_show_shared_grasp_trajectory import PickPlacePlannerFromModel
from experiment.hard_check.branch_dp import solve_global_grasp_family_dp_topk
from data_collection.feasiblegrasp4drag_family_aware import (
    branch_family_id_from_q,
    collect_branches_at_pose,
)
from visualized_random_path import (
    sample_curve_waypoints,
    load_curve_params,
    load_visualization_config,
    _merge_object_args,
)
from visualize_d_path import FAMILY_COLORS, _reset_regrasp_table_rgba

DEFAULT_TAU_JOINT = 5


# ─── DP 核心 ──────────────────────────────────────────────────────────────────

def collect_all_branches(robot, gc, gid_list, waypoints, obj_cmodel, family_joints=(0, 2, 4)):
    """对每个时刻 t 和每个 gid，收集所有 collision-free IK 分支。

    返回 steps: list[dict]，长度 = len(waypoints)
      steps[t][gid] = list of (family_id: int, jnt_values: np.ndarray)
    """
    steps = []
    for t, (pos_t, rot_t) in enumerate(waypoints):
        obj_cmodel.pos = pos_t.copy()
        obj_cmodel.rotmat = rot_t.copy()
        step_entry = {}
        for gid in gid_list:
            grasp = gc._grasp_list[int(gid)]
            Qt = collect_branches_at_pose(robot, grasp, pos_t, rot_t, obj_cmodel)
            if Qt.shape[0] == 0:
                step_entry[gid] = []
            else:
                fams = [branch_family_id_from_q(Qt[k], family_joints) for k in range(Qt.shape[0])]
                seen = {}
                for fid, jv in zip(fams, Qt):
                    if fid < 0:
                        continue
                    if fid not in seen:
                        seen[fid] = jv.copy()
                step_entry[gid] = list(seen.items())
        steps.append(step_entry)
    return steps


def steps_to_qlists(steps, gid_list):
    """steps -> Qlists[gid][t] = (K, dof) IK 解数组，供 branch_dp 使用。"""
    Qlists = {int(gid): [] for gid in gid_list}
    for step_entry in steps:
        for gid in gid_list:
            items = step_entry.get(gid, [])
            if items:
                Q = np.stack([jv for _, jv in items], axis=0)
            else:
                Q = np.zeros((0, 6), dtype=np.float64)
            Qlists[int(gid)].append(Q)
    return Qlists


def _jv_lookup(steps):
    """steps[t][gid][family_id] -> jnt_values"""
    lut = []
    for step_entry in steps:
        t_lut = {}
        for gid, items in step_entry.items():
            t_lut[int(gid)] = {int(fid): jv for fid, jv in items}
        lut.append(t_lut)
    return lut


def run_dp(steps, gid_list, k=1, tau_joint=DEFAULT_TAU_JOINT, family_joints=(0, 2, 4)):
    """调用 branch_dp 的 per-state top-K DP，返回 top-k 路径。

    返回 list of (path, (regrasp_count, ik_switch_total))，按字典序升序。
    path: list[(gid, family_id, jnt_values)]
    """
    Qlists = steps_to_qlists(steps, gid_list)
    result = solve_global_grasp_family_dp_topk(
        Qlists, gid_list,
        tau_joint=float(tau_joint),
        family_joints=family_joints,
        K=int(k),
    )
    if not result["reachable"]:
        return []

    jv_lut = _jv_lookup(steps)
    dp_results = []
    for p in result["paths"]:
        path = []
        for t in range(len(p["grasp_seq"])):
            gid = int(p["grasp_seq"][t])
            fid = int(p["family_per_pose"][t])
            jv = jv_lut[t][gid][fid]
            path.append((gid, fid, jv))
        cost = (int(p["regrasp_count"]), float(p["ik_switch_total"]))
        dp_results.append((path, cost))
    return dp_results


# ─── 运动规划 transition ──────────────────────────────────────────────────────

def plan_transitions(best_path, waypoints, gc, robot, obj_cmodel):
    """预规划所有 regrasp / ik_switch 的 transition 运动。

    物体放在 t-1 位置（作为障碍物）。
    返回 dict {t: jv_list}，规划失败的 t 不包含在内。
    """
    planner = PickPlacePlannerFromModel(robot)
    transitions = {}
    T = len(best_path)
    for t in range(1, T):
        ev = _event_type(best_path, t)
        if ev not in ("regrasp", "ik_switch"):
            continue

        gid_prev, _, jnv_prev = best_path[t - 1]
        gid_cur,  _, jnv_cur  = best_path[t]
        grasp_prev = gc._grasp_list[int(gid_prev)]
        grasp_cur  = gc._grasp_list[int(gid_cur)]
        pos_obj, rot_obj = waypoints[t - 1]

        obj_cmodel.pos    = pos_obj.copy()
        obj_cmodel.rotmat = rot_obj.copy()
        robot.goto_given_conf(jnt_values=jnv_prev)
        robot.change_jaw_width(grasp_prev.ee_values)

        print(f"  [plan] t={t} {ev} …", end=" ", flush=True)

        # 线性撤离
        lin_dep = planner.gen_linear_depart_from_given_conf(
            start_jnt_values=jnv_prev, obstacle_list=[obj_cmodel], distance=0.03)
        if lin_dep is None:
            print("depart failed")
            continue

        if ev == "ik_switch":
            # RRTC 直接到达另一个 IK 解
            rrt = rrtc.RRTConnect(robot)
            transit = rrt.plan(
                start_conf=lin_dep.jv_list[-1], goal_conf=jnv_cur,
                obstacle_list=[obj_cmodel], other_robot_list=[],
                ext_dist=0.1, max_time=60)
            if transit is None:
                print("rrtc failed")
                continue
            jv_list = lin_dep.jv_list + transit.jv_list

        else:  # regrasp
            # RRTC + 线性逼近新 grasp
            pos_B = pos_obj + rot_obj @ grasp_cur.ac_pos
            rot_B = rot_obj @ grasp_cur.ac_rotmat
            mot_to_B = planner.gen_approach(
                goal_tcp_pos=pos_B, goal_tcp_rotmat=rot_B,
                start_jnt_values=lin_dep.jv_list[-1],
                obstacle_list=[obj_cmodel], object_list=[], use_rrt=True)
            if mot_to_B is None:
                print("approach failed")
                continue
            jv_list = lin_dep.jv_list + mot_to_B.jv_list

        print(f"ok ({len(jv_list)} frames)")
        transitions[t] = jv_list

    return transitions


def _build_anim_frames(best_path, transitions, branch_colors):
    """构建动画帧序列：("step", t) 或 ("trans", jv, wp_idx, rgb, grasp_idx)"""
    frames = []
    for t in range(len(best_path)):
        ev = _event_type(best_path, t)
        if ev in ("regrasp", "ik_switch") and t in transitions:
            rgb = branch_colors[t]  # transition 目标 branch 颜色
            gid = best_path[t][0]
            for jv in transitions[t]:
                frames.append(("trans", jv, t - 1, rgb, gid))
        frames.append(("step", t))
    return frames


# ─── 可视化 ──────────────────────────────────────────────────────────────────

def _event_type(path, t):
    """返回 t 处的事件类型: 'start'|'cont'|'ik_switch'|'regrasp'"""
    if t == 0:
        return "start"
    gid_prev, fid_prev, _ = path[t - 1]
    gid_cur, fid_cur, _ = path[t]
    if gid_prev != gid_cur:
        return "regrasp"
    if fid_prev != fid_cur:
        return "ik_switch"
    return "cont"


def _branch_rgb(fid):
    c = FAMILY_COLORS[int(fid) % len(FAMILY_COLORS)]
    return (float(c[0]), float(c[1]), float(c[2]))


def _path_colors(best_path):
    """颜色只跟 IK branch (family_id) 有关，与 grasp pose 无关。"""
    return [_branch_rgb(fid) for _, fid, _ in best_path]


def _draw_robot(robot, jv, rgb, alpha, base):
    robot.goto_given_conf(jnt_values=jv)
    rmg = robot.gen_meshmodel(rgb=rgb, alpha=float(alpha), toggle_tcp_frame=False)
    _reset_regrasp_table_rgba(rmg, float(alpha))
    rmg.attach_to(base)
    return rmg


def _draw_gripper(gripper, grasp, pos_t, rot_t, rgb, alpha, base):
    goal_pos = pos_t + rot_t @ grasp.ac_pos
    goal_rot = rot_t @ grasp.ac_rotmat
    gripper.grip_at_by_pose(jaw_center_pos=goal_pos, jaw_center_rotmat=goal_rot,
                            jaw_width=grasp.ee_values)
    gm = gripper.gen_meshmodel(rgb=rgb, alpha=float(alpha))
    gm.attach_to(base)
    return gm


def visualize_dp_result(
    best_path, waypoints, gc, robot, gripper, obj_cmodel, base,
    obj_alpha=0.8, robot_alpha=0.9,
    play=False, play_fps=1.5,
    transitions=None,
):
    """可视化 DP 结果。

    play=False: 静态 ghost（所有帧叠加，transition 路径用半透明路径显示）
    play=True:  动画循环（普通步直接跳，transition 插入规划动作帧）
    """
    T = len(best_path)
    branch_colors = _path_colors(best_path)
    transitions = transitions or {}

    # 画物体轨迹折线
    pts = np.array([[p[0], p[1], 0.01] for (p, _) in waypoints])
    edges = np.array([[i, i + 1] for i in range(len(pts) - 1)], dtype=np.int64)
    if len(pts) >= 2:
        mgm.gen_wireframe(
            vertices=lambda i: pts[int(i)], edges=edges,
            thickness=0.003, rgb=np.array([0.5, 0.5, 0.5]), alpha=0.6,
        ).attach_to(base)

    # 统计事件
    n_ik_switch = sum(1 for t in range(T) if _event_type(best_path, t) == "ik_switch")
    n_regrasp = sum(1 for t in range(T) if _event_type(best_path, t) == "regrasp")
    print(f"[DP] T={T}, IK switch={n_ik_switch}, regrasp={n_regrasp}")
    for t in range(T):
        ev = _event_type(best_path, t)
        if ev in ("ik_switch", "regrasp"):
            gid, fid, _ = best_path[t]
            planned = "✓" if t in transitions else "✗(failed)"
            print(f"  t={t:2d}  {ev.upper():<10}  grasp={gid}  family={fid}  plan={planned}")

    if play:
        # 构建动画帧序列
        anim_frames = _build_anim_frames(best_path, transitions, branch_colors)
        state = {"i": 0, "nodes": []}

        def _clear():
            for n in state["nodes"]:
                n.detach()
            state["nodes"] = []

        def _render_frame(frame):
            _clear()
            if frame[0] == "step":
                _, t = frame
                pos_t, rot_t = waypoints[t]
                obj_t = obj_cmodel.copy()
                obj_t.pos = pos_t.copy()
                obj_t.rotmat = rot_t.copy()
                obj_t.rgba = np.array([*rm.const.silver[:3], obj_alpha])
                obj_t.show_local_frame()
                obj_t.attach_to(base)
                state["nodes"].append(obj_t)

                gid, fid, jv = best_path[t]
                grasp = gc._grasp_list[int(gid)]
                rgb = branch_colors[t]

                rmg = _draw_robot(robot, jv, rgb, robot_alpha, base)
                state["nodes"].append(rmg)

                gm = _draw_gripper(gripper, grasp, pos_t, rot_t, rgb, robot_alpha, base)
                state["nodes"].append(gm)

            else:  # "trans"
                _, jv, wp_idx, rgb, gid = frame
                pos_t, rot_t = waypoints[wp_idx]
                grasp = gc._grasp_list[int(gid)]
                obj_t = obj_cmodel.copy()
                obj_t.pos = pos_t.copy()
                obj_t.rotmat = rot_t.copy()
                obj_t.rgba = np.array([*rm.const.silver[:3], obj_alpha])
                obj_t.show_local_frame()
                obj_t.attach_to(base)
                state["nodes"].append(obj_t)

                rmg = _draw_robot(robot, jv, rgb, robot_alpha, base)
                state["nodes"].append(rmg)

                gm = _draw_gripper(gripper, grasp, pos_t, rot_t, rgb, robot_alpha, base)
                state["nodes"].append(gm)

        def step(task):
            _render_frame(anim_frames[state["i"]])
            state["i"] = (state["i"] + 1) % len(anim_frames)
            return task.again

        base.taskMgr.doMethodLater(1.0 / play_fps, step, "dp_anime")

    else:
        # 静态 ghost 模式
        for t in range(T):
            pos_t, rot_t = waypoints[t]
            obj_t = obj_cmodel.copy()
            obj_t.pos = pos_t.copy()
            obj_t.rotmat = rot_t.copy()
            obj_t.rgba = np.array([*rm.const.silver[:3], obj_alpha * 0.5])
            obj_t.show_local_frame()
            obj_t.attach_to(base)

            gid, fid, jv = best_path[t]
            grasp = gc._grasp_list[int(gid)]
            ev = _event_type(best_path, t)
            rgb = branch_colors[t]
            alpha_r = float(robot_alpha) if ev in ("ik_switch", "regrasp", "start") else float(robot_alpha) * 0.35

            _draw_robot(robot, jv, rgb, alpha_r, base)
            _draw_gripper(gripper, grasp, pos_t, rot_t, rgb, alpha_r, base)

        # 静态模式下叠加 transition 路径 ghost（用目标 branch 颜色）
        for t, jv_list in transitions.items():
            rgb = branch_colors[t]
            for k in range(0, len(jv_list), max(1, len(jv_list) // 10)):
                _draw_robot(robot, jv_list[k], rgb, robot_alpha * 0.15, base)


# ─── 主函数 ──────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="DP 最优 regrasp/IK-switch 可视化")
    p.add_argument("--config", type=str, default=None)
    p.add_argument("--object_mesh_path", type=str, default=None)
    p.add_argument("--grasp_data_path", type=str, default=None)
    p.add_argument("--gid", type=int, default=None)
    p.add_argument("--curve", type=str, default='circle',
                   choices=["line", "sine", "arc", "bezier", "circle"])
    p.add_argument("--gids", type=str, default=None,
                   help="逗号分隔的 grasp index list，不填则用 JSON object.gid_list 或单个 gid")
    p.add_argument("--stable_idx", type=int, default=None)
    p.add_argument("--x", type=float, default=None)
    p.add_argument("--y", type=float, default=None)
    p.add_argument("--theta", type=float, default=None)
    p.add_argument("--family_joints", type=str, default="0,2,4")
    p.add_argument("--tau_joint", type=float, default=DEFAULT_TAU_JOINT,
                   help="同 family 连边关节 L_inf 阈值 (rad)，与 branch_dp 一致")
    p.add_argument("--topk", type=int, default=20, help="最多尝试 top-k 条 DP 路径")
    p.add_argument("--pick", type=int, default=None,
                   help="指定可视化第几条 DP 解 (1-based)；指定后跳过自动搜索，规划失败也可视化")
    p.add_argument("--play", action="store_true")
    p.add_argument("--play_fps", type=float, default=1.5)
    p.add_argument("--obj_alpha", type=float, default=0.8)
    p.add_argument("--robot_alpha", type=float, default=1)
    p.add_argument("--win_w", type=int, default=2560)
    p.add_argument("--win_h", type=int, default=1440)
    return p.parse_args()


def main():
    args = parse_args()

    cfg_path = args.config or os.path.join(_DIR, "data_visualization.json")
    cfg = load_visualization_config(cfg_path)
    o = cfg.get("object") or {}

    # 解析物体配置
    mesh_path, grasp_path, gid_default, st_u, x_u, y_u, th_u = _merge_object_args(args, o)

    # 解析 gid_list
    if args.gids is not None:
        gid_list = [int(x) for x in args.gids.split(",")]
    elif "gid_list" in o:
        gid_list = [int(x) for x in o["gid_list"]]
    else:
        gid_list = [gid_default]

    fam_j = tuple(int(x) for x in args.family_joints.split(","))

    print(f"[DP] grasp list: {gid_list}")
    print(f"[DP] tau_joint={args.tau_joint}, topk={args.topk}")

    # 场景
    base = wd.World(cam_pos=[2, 2, 2], lookat_pos=[0, 0.4, 0.3],
                    w=args.win_w, h=args.win_h)
    mgm.gen_frame().attach_to(base)

    obj_cmodel = mcm.CollisionModel(initor=mesh_path)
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

    # 生成轨迹路点
    mode, H, curve_kw = load_curve_params(pos0, cfg, cli_curve=args.curve)
    waypoints = sample_curve_waypoints(pos0, rot0, H, mode, **curve_kw)
    print(f"[DP] 轨迹长度 H={H}, 路点数={len(waypoints)}")

    # 收集各步 IK 分支
    print("[DP] 收集 IK 分支…")
    steps = collect_all_branches(robot, gc, gid_list, waypoints, obj_cmodel, fam_j)

    # 统计可行性
    feasible_counts = [sum(len(v) for v in s.values()) for s in steps]
    print(f"[DP] 各步可行状态数: {feasible_counts}")
    if all(c == 0 for c in feasible_counts):
        print("[DP] 无任何可行状态，退出。")
        base.run()
        return

    # 跑 DP，返回 top-k 路径
    print(f"[DP] 运行 branch_dp top-{args.topk}…")
    dp_results = run_dp(steps, gid_list, k=args.topk,
                        tau_joint=args.tau_joint, family_joints=fam_j)
    if not dp_results:
        print("[DP] DP 无解（轨迹中存在断点），退出。")
        base.run()
        return
    print(f"[DP] 得到 {len(dp_results)} 条候选路径 (请求 top-{args.topk})")
    for rank, (_, cost) in enumerate(dp_results):
        rg, sw = cost
        print(f"  [{rank+1}] regrasp={rg}, ik_switch={sw:.0f}")

    def _plan_and_vis(path, cost, label):
        n_events = sum(1 for t in range(len(path))
                       if _event_type(path, t) in ("regrasp", "ik_switch"))
        rg, sw = cost
        print(f"\n[DP] {label} (regrasp={rg}, ik_switch={sw:.0f}, events={n_events})…")
        trans = plan_transitions(path, waypoints, gc, robot, obj_cmodel)
        ok = len(trans) == n_events
        if ok:
            print(f"[DP] transition 全部成功 ({len(trans)}/{n_events})")
        else:
            print(f"[DP] transition 部分失败 ({len(trans)}/{n_events})，仍可视化")
        visualize_dp_result(
            path, waypoints, gc, robot, gripper, obj_cmodel, base,
            obj_alpha=args.obj_alpha, robot_alpha=args.robot_alpha,
            play=args.play, play_fps=args.play_fps,
            transitions=trans,
        )
        base.run()

    if args.pick is not None:
        idx = int(args.pick) - 1
        if not (0 <= idx < len(dp_results)):
            print(f"[DP] --pick {args.pick} 超出范围 [1, {len(dp_results)}]，退出。")
            base.run()
            return
        path, cost = dp_results[idx]
        _plan_and_vis(path, cost, f"--pick {args.pick}")
        return

    # 自动搜索：第一条 transition 全成功的路径
    for rank, (path, cost) in enumerate(dp_results):
        n_events = sum(1 for t in range(len(path))
                       if _event_type(path, t) in ("regrasp", "ik_switch"))
        rg, sw = cost
        print(f"\n[DP] 尝试第 {rank+1} 条路径 (regrasp={rg}, ik_switch={sw:.0f}, events={n_events})…")
        trans = plan_transitions(path, waypoints, gc, robot, obj_cmodel)
        if len(trans) == n_events:
            print(f"[DP] 第 {rank+1} 条路径全部 transition 规划成功，开始可视化。")
            visualize_dp_result(
                path, waypoints, gc, robot, gripper, obj_cmodel, base,
                obj_alpha=args.obj_alpha, robot_alpha=args.robot_alpha,
                play=args.play, play_fps=args.play_fps,
                transitions=trans,
            )
            base.run()
            return
        print(f"[DP] 第 {rank+1} 条路径规划失败 ({len(trans)}/{n_events})，尝试下一条。")

    print("[DP] top-k 内所有路径 transition 均失败，退出。")
    print(f"[DP] 可用 --pick N (1~{len(dp_results)}) 强制可视化某条 DP 解。")
    base.run()


if __name__ == "__main__":
    main()
