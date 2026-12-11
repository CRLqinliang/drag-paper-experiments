"""
可视化两个场景：
  1. regrasp   – 固定物体姿态下，grasp_A conf → grasp_B conf
  2. ik_switch – 固定物体姿态与 grasp，IK_sol_i → IK_sol_j

统一动作序列（given conf）：
  linear depart(start) → RRT-Connect → linear approach(goal)

用法：
  python regrasp_ik_switch_motion_visulization.py           # regrasp
  python regrasp_ik_switch_motion_visulization.py ik_switch # ik_switch
  设 PLAY_ANIME=False 只显示 init/goal，不规划、不播动画
"""

import sys
import pickle
import numpy as np
from itertools import combinations, product

sys.path.append("/home/lqin/Desktop/wrs")
sys.path.insert(0, "/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project/data_collection")

import wrs.basis.robot_math as rm
import wrs.modeling.collision_model as mcm
import wrs.modeling.geometric_model as mgm
import wrs.visualization.panda.world as wd
from wrs.HuGroup_Qin.robot_sim.nova2_wrsv3gripper import nova2_gripper_v3
from wrs.robot_sim.end_effectors.grippers.wrs_gripper.wrs_gripper_v3 import WRSGripper3
from wrs.HuGroup_Qin.Shared_grasp_project.util.anime_show_shared_grasp_trajectory import PickPlacePlannerFromModel
from visualize_d_path import FAMILY_COLORS

# ── 路径配置 ───────────────────────────────────────────────────────────────
MESH_PATH  = "/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/objects/meshes/bottle.stl"
GRASP_PATH = "/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Shared_grasp_project/grasps/Bottle/bottle_grasp_57.pickle"

# ── 物体姿态（世界坐标系） ────────────────────────────────────────────────
OBJ_POS    = np.array([0.4, 0.0, 0.1])
OBJ_ROTMAT = rm.rotmat_from_euler(0, 0, 0)
HOME_JNV   = np.zeros(6)
OPEN_JAW   = 0.104  # WRSGripper3 全开，regrasp 空载 transit 用

PLAY_ANIME = True
ANIME_DELAY = 0.05


def load_grasps():
    with open(GRASP_PATH, "rb") as f:
        return pickle.load(f)


def grasp_tcp_pose(grasp, obj_pos, obj_rotmat):
    pos    = obj_rotmat @ grasp.ac_pos + obj_pos
    rotmat = obj_rotmat @ grasp.ac_rotmat
    return pos, rotmat


def solve_ik_multiple(robot, grasp, obj_pos, obj_rotmat):
    pos, rotmat = grasp_tcp_pose(grasp, obj_pos, obj_rotmat)
    sols = robot._ik(tgt_pos=pos, tgt_rotmat=rotmat,
                     seed_jnt_values=HOME_JNV, option='multiple')
    if sols is None:
        return []
    return list(sols)


def show_ghost(robot, jnv, grasp, base, rgb, alpha=0.35):
    robot.goto_given_conf(jnt_values=jnv)
    robot.change_jaw_width(grasp.ee_values)
    robot.gen_meshmodel(rgb=rgb, alpha=alpha,
                        toggle_tcp_frame=True, toggle_jnt_frames=False).attach_to(base)


def show_gripper(gripper, grasp, obj_pos, obj_rotmat, base, rgb, alpha=0.5):
    pos, rotmat = grasp_tcp_pose(grasp, obj_pos, obj_rotmat)
    gripper.grip_at_by_pose(jaw_center_pos=pos, jaw_center_rotmat=rotmat,
                            jaw_width=grasp.ee_values)
    gripper.gen_meshmodel(rgb=rgb, alpha=alpha, toggle_tcp_frame=True).attach_to(base)


def _set_ee_extcd(robot, on: bool):
    """只开关夹爪 external CD；避免 toggle_on_eecd 误加 bitmask_ext 污染后续 IK。"""
    ids = robot.cc.dynamic_ext_list
    if on:
        robot.cc.enable_extcd_by_id_list(id_list=ids, type="from")
    else:
        robot.cc.disable_extcd_by_id_list(id_list=ids, type="from")


# 先用原来的 7 cm 沿工具轴。回退点在夹爪碰撞下碰了，再试更短、更长、竖直向上，最后沿工具 x 抽出。
_RETREATS = (
    ("tool", 0.07),
    ("tool", 0.05),
    ("tool", 0.03),
    ("tool", 0.10),
    ("tool", 0.15),
    ("tool", 0.20),
    ("up", 0.07),
    ("up", 0.10),
    ("up", 0.15),
    ("up", 0.20),
    ("tx", 0.15),
    ("tx", 0.20),
)


def _retreat_dirs(name, robot, start_jnv, goal_jnv):
    if name == "tool":
        return None, None
    if name == "up":
        return np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -1.0])
    _, start_rot = robot.fk(jnt_values=start_jnv)
    _, goal_rot = robot.fk(jnt_values=goal_jnv)
    return -np.asarray(start_rot[:, 0], dtype=np.float64), np.asarray(goal_rot[:, 0], dtype=np.float64)


def plan_release_motion(planner, robot, start_jnv, goal_jnv, obj_cmodel,
                        depart_ee_values, approach_ee_values,
                        depart_distance=0.07, approach_distance=0.07,
                        max_time=100):
    """linear depart → RRT → linear approach，目标为 given conf。

    - linear：object 进 obstacle_list，EE ext CD 关，只查手臂 vs object。
    - RRT：EE ext CD 开；返回前务必关掉，避免污染后续 IK。
    回退点用和 RRT 相同的夹爪碰撞检查。depart_distance / approach_distance 仍作首选距离。
    """
    obstacles = [obj_cmodel]
    order = (("tool", float(depart_distance)),) + tuple(
        item for item in _RETREATS if abs(item[1] - float(depart_distance)) > 1e-9 or item[0] != "tool"
    )
    if abs(float(approach_distance) - float(depart_distance)) > 1e-9:
        order = (("tool", float(approach_distance)),) + tuple(
            item for item in order if abs(item[1] - float(approach_distance)) > 1e-9 or item[0] != "tool"
        )

    def blocked(conf):
        saved = robot.get_ee_values()
        robot.change_ee_values(ee_values=approach_ee_values)
        _set_ee_extcd(robot, True)
        hit = planner.rrtc_planner._is_collided(conf, obstacles)
        _set_ee_extcd(robot, False)
        robot.change_ee_values(ee_values=saved)
        return bool(hit)

    deps, apps = [], []
    tried = set()
    rrt_n = 0
    for name, dist in order:
        ddir, adir = _retreat_dirs(name, robot, start_jnv, goal_jnv)
        if len(deps) < 4:
            _set_ee_extcd(robot, False)
            mot = planner.gen_linear_depart_from_given_conf(
                start_jnt_values=start_jnv,
                direction=ddir,
                distance=dist,
                ee_values=depart_ee_values,
                obstacle_list=obstacles,
            )
            _set_ee_extcd(robot, False)
            if mot is not None and not blocked(mot.jv_list[-1]):
                deps.append((name, dist, mot))
        if len(apps) < 4:
            _set_ee_extcd(robot, False)
            mot = planner.gen_linear_approach_to_given_conf(
                goal_jnt_values=goal_jnv,
                direction=adir,
                distance=dist,
                ee_values=approach_ee_values,
                obstacle_list=obstacles,
            )
            _set_ee_extcd(robot, False)
            if mot is not None and not blocked(mot.jv_list[0]):
                apps.append((name, dist, mot))
        for i, dep in enumerate(deps):
            for j, app in enumerate(apps):
                if (i, j) in tried or rrt_n >= 4:
                    continue
                tried.add((i, j))
                rrt_n += 1
                ee_bk = robot.get_ee_values()
                robot.change_ee_values(ee_values=approach_ee_values)
                _set_ee_extcd(robot, True)
                transit = planner.rrtc_planner.plan(
                    start_conf=dep[2].jv_list[-1],
                    goal_conf=app[2].jv_list[0],
                    obstacle_list=obstacles,
                    ext_dist=0.1,
                    max_time=max_time,
                )
                _set_ee_extcd(robot, False)
                robot.change_ee_values(ee_values=ee_bk)
                if transit is not None:
                    if dep[0] != "tool" or app[0] != "tool" or abs(dep[1] - 0.07) > 1e-9 or abs(app[1] - 0.07) > 1e-9:
                        print(f"[plan] retreat depart {dep[0]} {dep[1]:.2f} approach {app[0]} {app[1]:.2f}")
                    return dep[2].jv_list + transit.jv_list + app[2].jv_list
        if rrt_n >= 4:
            break

    _set_ee_extcd(robot, False)
    if not deps:
        print("[plan] linear depart 失败")
    elif not apps:
        print("[plan] linear approach 失败")
    else:
        print("[plan] RRT transit 失败")
    return None


def find_multi_ik_grasps(robot, grasps, obj_pos, obj_rotmat):
    multi = []
    for gi, g in enumerate(grasps):
        sols = solve_ik_multiple(robot, g, obj_pos, obj_rotmat)
        if sols is not None and len(sols) >= 2:
            multi.append((gi, g, sols))
    return multi


def play_animation(base, robot, path_jv):
    state = {"i": 0, "prev": None}

    def step(task):
        if state["prev"] is not None:
            state["prev"].detach()
        if state["i"] >= len(path_jv):
            state["i"] = 0
        robot.goto_given_conf(jnt_values=path_jv[state["i"]])
        m = robot.gen_meshmodel(alpha=0.9, toggle_tcp_frame=False)
        m.attach_to(base)
        state["prev"] = m
        state["i"] += 1
        return task.again

    base.taskMgr.doMethodLater(ANIME_DELAY, step, "anime")


def setup_scene(title):
    base = wd.World(cam_pos=[1.5, 1.5, 1.0], lookat_pos=[0.4, 0, 0.1])
    mgm.gen_frame().attach_to(base)
    obj = mcm.CollisionModel(initor=MESH_PATH, rgb=rm.const.silver, alpha=0.8)
    obj.pos    = OBJ_POS
    obj.rotmat = OBJ_ROTMAT
    obj.attach_to(base)
    mgm.gen_frame(pos=OBJ_POS, rotmat=OBJ_ROTMAT, ax_length=0.08).attach_to(base)
    print(f"\n{'='*50}\n{title}\n{'='*50}")
    robot   = nova2_gripper_v3(enable_cc=True)
    gripper = WRSGripper3()
    return base, robot, gripper, obj


# ═══════════════════════════════════════════════════════════════════════════
# Scene 1 – regrasp: grasp_A conf → grasp_B conf
#   linear(A→pre_A) + RRTC(pre_A→pre_B) + linear(pre_B→B)
# ═══════════════════════════════════════════════════════════════════════════
def demo_regrasp():
    base, robot, gripper, obj_cmodel = setup_scene("Scene 1: Regrasp (grasp_A → grasp_B)")
    grasps = load_grasps()
    planner = PickPlacePlannerFromModel(robot)

    GRASP_A_IDX = 0
    GRASP_B_IDX = 8

    grasp_A = grasps[GRASP_A_IDX]
    grasp_B = grasps[GRASP_B_IDX]
    sols_A = solve_ik_multiple(robot, grasp_A, OBJ_POS, OBJ_ROTMAT)
    sols_B = solve_ik_multiple(robot, grasp_B, OBJ_POS, OBJ_ROTMAT)
    if len(sols_A) == 0 or len(sols_B) == 0:
        print("[regrasp] IK 无解，请换 index。")
        base.run()
        return

    jnv_A, jnv_B = sols_A[0], sols_B[0]
    for jnv, grasp, color in [(jnv_A, grasp_A, FAMILY_COLORS[0]),
                               (jnv_B, grasp_B, FAMILY_COLORS[1])]:
        show_ghost(robot, jnv, grasp, base, rgb=color[:3], alpha=0.35)
        show_gripper(gripper, grasp, OBJ_POS, OBJ_ROTMAT, base, rgb=color[:3], alpha=0.6)

    if not PLAY_ANIME:
        print("[regrasp] PLAY_ANIME=False，仅显示 init/goal。")
        base.run()
        return

    # 空载 transit：全开；目标停在 grasp_B 的 given conf
    path = None
    chosen = None
    for ia, ib in product(range(len(sols_A)), range(len(sols_B))):
        path = plan_release_motion(
            planner, robot, sols_A[ia], sols_B[ib], obj_cmodel,
            depart_ee_values=OPEN_JAW,
            approach_ee_values=OPEN_JAW,
        )
        if path is not None:
            chosen = (ia, ib)
            break
        print(f"  solA[{ia}]→solB[{ib}] 失败")

    if path is None:
        print("[regrasp] 未找到可行路径。")
        base.run()
        return

    print(f"[regrasp] solA[{chosen[0]}]→solB[{chosen[1]}] 成功, 帧数={len(path)}")
    play_animation(base, robot, path)
    base.run()


# ═══════════════════════════════════════════════════════════════════════════
# Scene 2 – ik_switch: 同 grasp 的 IK_sol_i → IK_sol_j
#   linear(sol_i→pre_i) + RRTC(pre_i→pre_j) + linear(pre_j→sol_j)
# ═══════════════════════════════════════════════════════════════════════════
def demo_ik_switch():
    base, robot, gripper, obj_cmodel = setup_scene("Scene 2: IK Switch (all multi-solution grasps)")
    grasps = load_grasps()
    planner = PickPlacePlannerFromModel(robot)

    multi_grasps = find_multi_ik_grasps(robot, grasps, OBJ_POS, OBJ_ROTMAT)
    if not multi_grasps:
        print("[ik_switch] 没有多解 grasp，退出。")
        base.run()
        return

    print(f"[ik_switch] 共 {len(multi_grasps)} 个多解 grasp，找到第一条成功路径即停止")

    for gi, grasp, sols in multi_grasps:
        print(f"\n--- grasp[{gi}] : {len(sols)} 个 IK 解 ---")
        for i, j in combinations(range(len(sols)), 2):
            path = plan_release_motion(
                planner, robot, sols[i], sols[j], obj_cmodel,
                depart_ee_values=OPEN_JAW,
                approach_ee_values=OPEN_JAW,
            )
            if path is None:
                print(f"  sol[{i}]→sol[{j}] 失败")
                continue

            print(f"  sol[{i}]→sol[{j}] 成功, 帧数={len(path)}")
            show_gripper(gripper, grasp, OBJ_POS, OBJ_ROTMAT, base,
                         rgb=rm.const.gold[:3], alpha=0.7)
            show_ghost(robot, sols[i], grasp, base, rgb=FAMILY_COLORS[0][:3], alpha=0.35)
            show_ghost(robot, sols[j], grasp, base, rgb=FAMILY_COLORS[1][:3], alpha=0.35)
            if PLAY_ANIME:
                play_animation(base, robot, path)
            else:
                print("[ik_switch] PLAY_ANIME=False，仅显示 init/goal。")
            base.run()
            return

    print("[ik_switch] 未找到可行路径。")
    base.run()


if __name__ == "__main__":
    mode = "ik_switch"
    if mode == "regrasp":
        demo_regrasp()
    else:
        demo_ik_switch()
