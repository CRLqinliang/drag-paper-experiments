"""
可视化 D_path 中某一条 segment 的 H 步 IK 分支.

- 在 t=0..H 共 H+1 步上分别画: 物体 + gripper + 所有存活 IK 分支 (按 family id 上色)
- 物体不透明度用 obj_alpha（可与 obj_cmodel.alpha 相乘）; 夹爪 / 整臂 / 单独桌 mesh 用 robot_alpha
- ok=False / 无分支的步, 只画物体 + gripper, 不画整臂; regrasp 桌子在可视化开始时**始终**用 robot.body 画一次, 与 IK 是否有解无关
- 默认在 z=xy_path_z 处画一条物体参考 (x,y) 平面折线 (与 segment 的 p0→p_H 一致)

作为函数供 notebook / 其他脚本调用, 也可直接 CLI.
  默认: 所有时间步叠画.  加 --play: 按 play_fps 循环播放单帧 (仍 base.run()).
    python visualize_d_path.py \
    --data_path /home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project/data_collection/bottle_dpath_57_H2_n5.pkl \
    --object_mesh_path /home/lqin/Desktop/wrs/wrs/HuGroup_Qin/objects/meshes/bottle.stl \
    --grasp_data_path /home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Shared_grasp_project/grasps/Bottle/bottle_grasp_57.pickle \
    --pose_id 4 \
    --gid 8 \
    --segment_idx 0 \
    --play --play_fps 2
"""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.append("/home/lqin/Desktop/wrs")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from d_path_pickle import load_d_path_records
import wrs.basis.constant as bconst
import wrs.basis.robot_math as rm
import wrs.modeling.collision_model as mcm
import wrs.modeling.geometric_model as mgm
import wrs.modeling.model_collection as mmc
import wrs.visualization.panda.world as wd


FAMILY_COLORS = np.array(
    [
        [0.90, 0.10, 0.10],  # 0 red
        [0.10, 0.40, 0.90],  # 1 blue
        [0.10, 0.75, 0.30],  # 2 green
        [0.95, 0.60, 0.10],  # 3 orange
        [0.65, 0.20, 0.85],  # 4 purple
        [0.10, 0.80, 0.80],  # 5 cyan
        [0.90, 0.85, 0.15],  # 6 yellow
        [0.55, 0.35, 0.15],  # 7 brown
    ],
    dtype=np.float64,
)


def _recurse_poses(pos0, rotmat0, eps_seq):
    """p_0 + eps_{1:H} => (pos_seq, rot_seq) 每步 H 个 (pos, rotmat)."""
    H = eps_seq.shape[0]
    pos_seq = np.zeros((H, 3), dtype=np.float64)
    rot_seq = np.zeros((H, 3, 3), dtype=np.float64)
    cum_theta = 0.0
    cur_pos = np.asarray(pos0, dtype=np.float64).copy()
    for t in range(H):
        cur_pos = cur_pos + np.array([eps_seq[t, 0], eps_seq[t, 1], 0.0])
        cum_theta += float(eps_seq[t, 2])
        pos_seq[t] = cur_pos
        rot_seq[t] = rm.rotmat_from_euler(0, 0, cum_theta) @ rotmat0
    return pos_seq, rot_seq


def _reset_regrasp_table_rgba(robot_mesh_model, alpha):
    """nova2_wrsv3gripper: gen_meshmodel tints the whole model with the same rgb; the first
    cm in the collection is the base table (regrasp_table_env.stl). Keep it hug_gray."""
    if not isinstance(robot_mesh_model, mmc.ModelCollection) or not robot_mesh_model.cm_list:
        return
    g = np.asarray(bconst.hug_gray, dtype=np.float64).ravel()
    r, green, b_ = g[0], g[1], g[2]
    robot_mesh_model.cm_list[0].rgba = np.array([r, green, b_, float(alpha)], dtype=np.float64)


def _reparent_geom(geom, target_np):
    """After attach_to(ShowBase), reparent visual nodes under target (for play-mode clear)."""
    if isinstance(geom, mmc.ModelCollection):
        for cm in geom.cm_list:
            cm.pdndp.reparentTo(target_np)
        for gm in geom.gm_list:
            gm.pdndp.reparentTo(target_np)
    else:
        geom.pdndp.reparentTo(target_np)


def _object_rgba_for_draw(obj_cmodel, obj_rgb, obj_alpha):
    """物体每帧 rgba: RGB 用 obj_rgb, A = obj_cmodel.alpha * obj_alpha."""
    rgb = np.asarray(obj_rgb, dtype=np.float64).ravel()[:3]
    oa = float(np.clip(float(getattr(obj_cmodel, "alpha", 1.0)), 0.0, 1.0))
    ua = float(np.clip(float(obj_alpha), 0.0, 1.0))
    return np.array([rgb[0], rgb[1], rgb[2], oa * ua], dtype=np.float64)


def _attach_regrasp_table_only(robot, base, alpha):
    """nova2 整臂 mesh 含桌子; 无 IK 时不 gen_meshmodel 会缺 table。只画与 body 同源的桌子."""
    g = np.asarray(bconst.hug_gray, dtype=np.float64).ravel()
    tbl = robot.body.gen_meshmodel(
        rgb=(float(g[0]), float(g[1]), float(g[2])),
        alpha=float(alpha),
        name="regrasp_table_env_only",
        toggle_root_frame=False,
        toggle_flange_frame=False,
    )
    tbl.attach_to(base)


def _attach_object_xy_path_polyline(base, p0_pos, pos_seq, z=0.1, rgb=None, alpha=0.95, thickness=0.0035):
    """在固定高度 z 画物体位姿的平面 (x,y) 折线; pos_seq 为 _recurse_poses 的 (H,3)。"""
    p0 = np.asarray(p0_pos, dtype=np.float64).ravel()[:3]
    pos_seq = np.asarray(pos_seq, dtype=np.float64)
    if pos_seq.size == 0:
        nextra = 0
    else:
        nextra = int(pos_seq.shape[0])
    n = 1 + nextra
    if n < 2:
        return
    pts = np.zeros((n, 3), dtype=np.float64)
    pts[0, 0] = p0[0]
    pts[0, 1] = p0[1]
    pts[0, 2] = float(z)
    for t in range(nextra):
        pts[1 + t, 0] = float(pos_seq[t, 0])
        pts[1 + t, 1] = float(pos_seq[t, 1])
        pts[1 + t, 2] = float(z)
    edges = np.array([[i, i + 1] for i in range(n - 1)], dtype=np.int64)
    r = np.array([0.1, 0.85, 0.2], dtype=np.float64) if rgb is None else np.asarray(rgb, dtype=np.float64).ravel()[:3]

    def v_at(i):
        return pts[int(i)]

    wf = mgm.gen_wireframe(vertices=v_at, edges=edges, thickness=thickness, rgb=r, alpha=float(alpha))
    wf.attach_to(base)


def _draw_snap_frame(
    snapshots, idx, obj_cmodel, grasp, robot, gripper, base, parent_np,
    obj_alpha, robot_alpha, obj_rgb, infeasible_rgb=None,
):
    pos_t, rot_t, Qt, fam_t, ok = snapshots[idx]
    obj_t = obj_cmodel.copy()
    obj_t.pos = np.asarray(pos_t, dtype=np.float64)
    obj_t.rotmat = np.asarray(rot_t, dtype=np.float64)
    step_rgb = obj_rgb if (ok or infeasible_rgb is None) else infeasible_rgb
    obj_t.rgba = _object_rgba_for_draw(obj_cmodel, step_rgb, obj_alpha)
    obj_t.show_local_frame()
    obj_t.attach_to(base)
    _reparent_geom(obj_t, parent_np)

    goal_ac_pos = pos_t + rot_t @ grasp.ac_pos
    goal_ac_rotmat = rot_t @ grasp.ac_rotmat
    gripper.grip_at_by_pose(
        jaw_center_pos=goal_ac_pos, jaw_center_rotmat=goal_ac_rotmat, jaw_width=grasp.ee_values,
    )
    gmesh = gripper.gen_meshmodel(
        rgb=rm.const.hug_blue, alpha=float(robot_alpha), toggle_cdprim=False,
    )
    gmesh.attach_to(base)
    _reparent_geom(gmesh, parent_np)

    if not ok or Qt.shape[0] == 0:
        return
    ra = float(robot_alpha)
    for b in range(Qt.shape[0]):
        robot.goto_given_conf(jnt_values=Qt[b])
        color = FAMILY_COLORS[int(fam_t[b]) % len(FAMILY_COLORS)]
        rmg = robot.gen_meshmodel(rgb=color, alpha=ra)
        _reset_regrasp_table_rgba(rmg, ra)
        rmg.attach_to(base)
        _reparent_geom(rmg, parent_np)


def visualize_path_segment_ik(
    record, gid, seg_idx,
    robot, gripper, obj_cmodel, object_feasible_grasps, base,
    obj_alpha=0.9,
    robot_alpha=0.9,
    obj_rgb=(0.5, 0.5, 0.5),
    infeasible_rgb=(0.9, 0.1, 0.1),
    play=False, play_fps=2.0,
    toggle_run=True,
    show_xy_path=True,
    xy_path_z=0.1,
    xy_path_rgb=None,
):
    """沿 segment 的 H+1 个位姿画物体 / gripper / 多 IK 分支.

    play=False: 所有时间步叠在同一场景 (ghosting).
    play=True: 仅显示当前步, 按 play_fps 循环播放, 仍通过 base.run() 进入主循环.

    Args:
        record: D_path 中的一个 record (dict).
        gid: 选哪个 grasp.
        seg_idx: 选该 grasp 下第几条 segment.
        robot: 机器人实例 (用于 goto_given_conf + gen_meshmodel).
        gripper: 夹爪实例 (用于 grip_at_by_pose + gen_meshmodel); 可传 robot.end_effector.
        obj_cmodel: 物体 CollisionModel 模板; 每步通过 .copy() 复制一份摆到 p_t.
        object_feasible_grasps: GraspCollection, 通过 ._grasp_list[gid] 查 grasp.
        base: wd.World 实例 (用于 attach_to).
        obj_alpha: 0~1, 与 obj_cmodel.alpha 相乘为物体不透明度. robot_alpha: 0~1, 用于夹爪/整臂/单独桌 mesh.
        infeasible_rgb: ok=False 的步物体改用此颜色 (默认红); 传 None 则始终用 obj_rgb.
        play, play_fps: 播放模式与每秒切帧数 (时间步循环: 0..H, 0..H, ...).
        toggle_run: True 则结束时调 base.run() 阻塞.
        show_xy_path: 是否在固定高度画物体参考位姿的平面 (x,y) 折线.
        xy_path_z: 折线所在世界 z (m); 默认 0.1 略高于桌面.
        xy_path_rgb: 折线 rgb, 默认绿系.
    """
    if gid not in record["grasps"]:
        raise KeyError(f"gid {gid} not in record (available: {list(record['grasps'].keys())[:10]}...)")
    gentry = record["grasps"][gid]
    segments = gentry["segments"]
    if not (0 <= seg_idx < len(segments)):
        raise IndexError(f"seg_idx {seg_idx} out of range [0, {len(segments)})")
    seg = segments[seg_idx]

    p0_pos = np.asarray(record["p0_pos"], dtype=np.float64)
    p0_rotmat = np.asarray(record["p0_rotmat"], dtype=np.float64)
    eps_seq = np.asarray(seg["eps_seq"], dtype=np.float64)
    H = eps_seq.shape[0]

    pos_seq, rot_seq = _recurse_poses(p0_pos, p0_rotmat, eps_seq)

    Q0 = np.asarray(gentry["Q0"], dtype=np.float64)
    Q0_fam = np.asarray(gentry["Q0_family"], dtype=np.int64)
    steps_Q = [np.asarray(q, dtype=np.float64) if q is not None else np.zeros((0, 6)) for q in seg["steps_Q"]]
    steps_fam = [np.asarray(f, dtype=np.int64) if f is not None else np.zeros((0,), dtype=np.int64)
                 for f in seg["steps_Q_family"]]
    steps_ok = np.asarray(seg["steps_ok"], dtype=bool)

    ok0 = bool(Q0.size and Q0.shape[0] > 0)
    snapshots = [(p0_pos, p0_rotmat, Q0, Q0_fam, ok0)]
    for t in range(H):
        snapshots.append((pos_seq[t], rot_seq[t], steps_Q[t], steps_fam[t], bool(steps_ok[t])))

    oa = float(np.clip(obj_alpha, 0.0, 1.0))
    ra = float(np.clip(robot_alpha, 0.0, 1.0))
    _attach_regrasp_table_only(robot, base, ra)
    if show_xy_path:
        _attach_object_xy_path_polyline(
            base, p0_pos, pos_seq, z=float(xy_path_z), rgb=xy_path_rgb, alpha=min(1.0, oa + 0.1),
        )

    T = len(snapshots)
    grasp = object_feasible_grasps._grasp_list[gid]
    obj_rgb = np.asarray(obj_rgb, dtype=np.float64)

    if play:
        play_root = base.render.attachNewNode("dpath_play_root")
        last_step = [-1]

        def _play_task(task):
            step = int(task.time * float(play_fps))
            if step == last_step[0]:
                return task.cont
            last_step[0] = step
            idx = step % T
            for ch in play_root.getChildren():
                ch.removeNode()
            _draw_snap_frame(
                snapshots, idx, obj_cmodel, grasp, robot, gripper, base, play_root,
                oa, ra, obj_rgb, infeasible_rgb,
            )
            return task.cont

        base.taskMgr.add(_play_task, "dpath_play")
    else:
        for idx in range(T):
            pos_t, rot_t, Qt, fam_t, ok = snapshots[idx]
            obj_t = obj_cmodel.copy()
            obj_t.pos = np.asarray(pos_t, dtype=np.float64)
            obj_t.rotmat = np.asarray(rot_t, dtype=np.float64)
            step_rgb = obj_rgb if (ok or infeasible_rgb is None) else infeasible_rgb
            obj_t.rgba = _object_rgba_for_draw(obj_cmodel, step_rgb, oa)
            obj_t.attach_to(base)

            goal_ac_pos = pos_t + rot_t @ grasp.ac_pos
            goal_ac_rotmat = rot_t @ grasp.ac_rotmat
            gripper.grip_at_by_pose(
                jaw_center_pos=goal_ac_pos, jaw_center_rotmat=goal_ac_rotmat, jaw_width=grasp.ee_values,
            )
            gripper.gen_meshmodel(
                rgb=rm.const.hug_blue, alpha=ra, toggle_cdprim=False,
            ).attach_to(base)

            if not ok or Qt.shape[0] == 0:
                continue
            for b in range(Qt.shape[0]):
                robot.goto_given_conf(jnt_values=Qt[b])
                color = FAMILY_COLORS[int(fam_t[b]) % len(FAMILY_COLORS)]
                rmg = robot.gen_meshmodel(rgb=color, alpha=ra)
                _reset_regrasp_table_rgba(rmg, ra)
                rmg.attach_to(base)

    if toggle_run:
        base.run()


def _parse_args():
    ap = argparse.ArgumentParser(description="Visualize one H-step segment of a grasp from D_path.")
    ap.add_argument("--data_path", required=True, help="D_path pickle 路径")
    ap.add_argument("--object_mesh_path", required=True)
    ap.add_argument("--grasp_data_path", required=True, help="GraspCollection pickle 路径")
    ap.add_argument("--pose_id", type=int, required=True, help="按 record['pose_id'] 选 record")
    ap.add_argument("--gid", type=int, required=True)
    ap.add_argument("--segment_idx", type=int, required=True, help="按 record['grasps'][gid]['segments'][seg_idx] 选 segment")
    ap.add_argument(
        "--obj_alpha", type=float, default=0.9,
        help="0~1 物体: 与 obj_cmodel.alpha 相乘; 与机器人分开。",
    )
    ap.add_argument(
        "--robot_alpha", type=float, default=0.9,
        help="0~1 夹爪/整臂/单独桌 mesh 的不透明度。",
    )
    ap.add_argument("--play", action="store_true", help="Time-sequence one frame at a time; loop 0..H at --play_fps.")
    ap.add_argument("--play_fps", type=float, default=2.0, help="Frame advances per second of wall time (default 2).")
    ap.add_argument("--no_xy_path", action="store_true", help="不画物体 (x,y) 平面折线 (默认 z=xy_path_z=0.1 处).")
    ap.add_argument("--xy_path_z", type=float, default=0.1, help="平面折线所在世界 z (m).")
    return ap.parse_args()


def main():
    args = _parse_args()

    base = wd.World(cam_pos=[2, -2, 2], lookat_pos=[0, 0.4, 0.3])
    mgm.gen_frame().attach_to(base)

    d_path = load_d_path_records(args.data_path)
    matches = [r for r in d_path if int(r["pose_id"]) == args.pose_id]
    if not matches:
        raise ValueError(f"no record with pose_id={args.pose_id}")
    record = matches[0]

    with open(args.grasp_data_path, "rb") as f:
        gc_obj = pickle.load(f)

    from wrs.HuGroup_Qin.robot_sim.nova2_wrsv3gripper_regrasp_env import nova2_gripper_v3

    robot = nova2_gripper_v3(enable_cc=True)
    init_jnv = np.array([-90, -18.1839, 136.3675, -28.1078, -90.09, -350.7043]) * np.pi / 180
    robot.goto_given_conf(jnt_values=init_jnv)
    gripper = robot.end_effector

    obj_cmodel = mcm.CollisionModel(initor=args.object_mesh_path)

    play_fps = max(args.play_fps, 0.1)
    visualize_path_segment_ik(
        record, args.gid, args.segment_idx,
        robot, gripper, obj_cmodel, gc_obj, base,
        obj_alpha=float(np.clip(args.obj_alpha, 0.0, 1.0)),
        robot_alpha=float(np.clip(args.robot_alpha, 0.0, 1.0)),
        play=args.play, play_fps=play_fps, toggle_run=True,
        show_xy_path=not args.no_xy_path, xy_path_z=float(args.xy_path_z),
    )


if __name__ == "__main__":
    main()
