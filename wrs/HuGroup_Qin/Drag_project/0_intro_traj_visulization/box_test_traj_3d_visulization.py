"""读取 boxes_3d：3D 轨迹 + 世界/物体 RGB 坐标轴 (gen_rgb_frame) + 可选半透明盒。"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.append("/home/lqin/Desktop/wrs")
import wrs.basis.robot_math as rm
import wrs.modeling.geometric_model as mgm
import wrs.visualization.panda.world as wd

_DIR = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_JSON = os.path.join(_DIR, "box_test_video_results.json")


def load_boxes_3d(path, track_id=None):
    with open(path, "r", encoding="utf-8") as f:
        j = json.load(f)
    tr = j["tracks"]
    if track_id is None:
        tid = sorted(tr.keys(), key=lambda x: int(x))[0]
    else:
        tid = str(track_id)
    boxes = np.asarray(tr[tid]["boxes_3d"], dtype=np.float64)
    if boxes.ndim != 2 or boxes.shape[1] != 10:
        raise ValueError(
            "boxes_3d 应为 (N,10)，与管线一致: [cx,cy,cz, w,l,h, qr,qi,qj,qk]（相机系；米； scipy 四元数 x,y,z,w）",
        )
    return boxes


def box_row_to_pose(row):
    """单帧 10 元组: 中心、宽长高、四元数 (qr,qi,qj,qk)。gen_box 的 xyz_lengths 按体轴与 w,l,h 对齐传入。"""
    pos = np.asarray(row[:3], dtype=np.float64)
    w, l, h = (float(x) for x in row[3:6])
    wlh = np.array([w, l, h], dtype=np.float64)
    qr, qi, qj, qk = (float(x) for x in row[6:10])
    rot = rm.rotmat_from_quaternion(np.array([qi, qj, qk, qr], dtype=np.float64))
    return pos, rot, wlh


def attach_center_path_3d(base, centers, rgb=(0.1, 0.85, 0.2), alpha=0.95, thickness=0.004):
    n = int(centers.shape[0])
    if n < 2:
        return
    c = np.asarray(centers, dtype=np.float64)

    def v_at(i):
        p = c[int(i)]
        return float(p[0]), float(p[1]), float(p[2])

    edges = np.array([[i, i + 1] for i in range(n - 1)], dtype=np.int64)
    r = np.asarray(rgb, dtype=np.float64).ravel()[:3]
    mgm.gen_wireframe(vertices=v_at, edges=edges, thickness=thickness, rgb=r, alpha=float(alpha)).attach_to(base)


def attach_oriented_boxes_stride(base, boxes, stride, alpha):
    n = boxes.shape[0]
    for i in range(0, n, max(1, int(stride))):
        pos, rot, wlh = box_row_to_pose(boxes[i])
        mgm.gen_box(
            xyz_lengths=np.maximum(wlh, 1e-6),
            pos=pos,
            rotmat=rot,
            rgb=np.array([0.45, 0.55, 0.95], dtype=np.float64),
            alpha=float(alpha),
        ).attach_to(base)


def attach_world_rgb_frame(base, pos, ax_length, ax_radius):
    mgm.gen_rgb_frame(
        pos=np.asarray(pos, dtype=np.float64).ravel()[:3],
        rotmat=np.eye(3, dtype=np.float64),
        ax_length=float(ax_length),
        ax_radius=float(ax_radius),
    ).attach_to(base)


def attach_pose_rgb_frames_stride(base, boxes, stride, ax_length, ax_radius):
    n = boxes.shape[0]
    st = max(1, int(stride))
    for i in range(0, n, st):
        pos, rot, _wlh = box_row_to_pose(boxes[i])
        mgm.gen_rgb_frame(
            pos=pos,
            rotmat=rot,
            ax_length=float(ax_length),
            ax_radius=float(ax_radius),
        ).attach_to(base)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=str, default=_DEFAULT_JSON)
    ap.add_argument("--track", type=str, default=None)
    ap.add_argument("--box_stride", type=int, default=25, help="每隔多少帧画半透明盒; 0 不画")
    ap.add_argument("--play", action="store_true", help="单盒沿轨迹播放")
    ap.add_argument("--play_fps", type=float, default=30.0)
    ap.add_argument("--win_w", type=int, default=1280)
    ap.add_argument("--win_h", type=int, default=720)
    ap.add_argument(
        "--frame_stride",
        type=int,
        default=40,
        help="沿轨迹每隔多少帧画物体坐标系 (gen_rgb_frame); 0 不画",
    )
    ap.add_argument("--ax_world", type=float, default=None, help="世界系箭头长 (m); 默认按场景尺度估")
    ap.add_argument("--ax_pose", type=float, default=None, help="轨迹上各姿态箭头长; 默认按盒尺寸估")
    ap.add_argument("--no_world_frame", action="store_true", help="不画轨迹中心处的世界 RGB 坐标系")
    args = ap.parse_args()

    boxes = load_boxes_3d(args.json, args.track)
    centers = boxes[:, :3]
    cmean = centers.mean(axis=0)
    span = float(np.max(np.linalg.norm(centers - cmean, axis=1))) + 0.35
    mean_l = float(np.mean(np.max(boxes[:, 3:6], axis=1)))  # max(w,l,h) 每帧，再对帧平均
    ax_w = float(args.ax_world) if args.ax_world is not None else max(0.06, 0.22 * span)
    ax_p = float(args.ax_pose) if args.ax_pose is not None else max(0.03, min(0.12 * span, 0.55 * mean_l))
    rad_w = max(0.002, 0.014 * ax_w)
    rad_p = max(0.002, 0.014 * ax_p)

    base = wd.World(
        cam_pos=[float(cmean[0] + span), float(cmean[1] - span), float(cmean[2] + 0.4 * span)],
        lookat_pos=cmean,
        w=int(args.win_w),
        h=int(args.win_h),
    )
    if not args.no_world_frame:
        attach_world_rgb_frame(base, cmean, ax_w, rad_w)
    attach_center_path_3d(base, centers)
    if int(args.frame_stride) > 0:
        attach_pose_rgb_frames_stride(base, boxes, int(args.frame_stride), ax_p, rad_p)
    if int(args.box_stride) > 0 and not args.play:
        attach_oriented_boxes_stride(base, boxes, int(args.box_stride), alpha=0.22)

    if args.play:
        fps = max(0.5, float(args.play_fps))
        n = int(boxes.shape[0])
        root = base.render.attachNewNode("box_play")
        last = [-1]

        def _play_task(task):
            step = int(task.time * fps)
            if step == last[0]:
                return task.cont
            last[0] = step
            idx = step % n
            for ch in root.getChildren():
                ch.removeNode()
            pos, rot, wlh = box_row_to_pose(boxes[idx])
            box = mgm.gen_box(
                xyz_lengths=np.maximum(wlh, 1e-6),
                pos=pos,
                rotmat=rot,
                rgb=np.array([0.95, 0.45, 0.15], dtype=np.float64),
                alpha=0.85,
            )
            box.attach_to(base)
            box.pdndp.reparentTo(root)
            fr = mgm.gen_rgb_frame(pos=pos, rotmat=rot, ax_length=ax_p, ax_radius=rad_p)
            fr.attach_to(base)
            fr.pdndp.reparentTo(root)
            return task.cont

        base.taskMgr.add(_play_task, "box_traj_play")

    base.run()


if __name__ == "__main__":
    main()
