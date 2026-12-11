"""现场拖拽演示。按键都在相机窗口 track 里，不要在终端里按。

  python wrs/HuGroup_Qin/Drag_project/demo/drag_demo/run_drag_demo.py --object bottle

  --object: bottle, bunny, pentagon, mug, pitcher, big_box, long_bench
  pentagon 就是正文里的 Pentagon。

流程:
  1. 在图像上框出物体，开始跟踪。
  2. 按 S 记下 goal，再按 S 记下 init。这对位姿只采一次。
  3. 直线插值。C*=∞ 是 repair，0<C*<∞ 是 refinement，C*=0 是已经连通。
  4. 需要时跑 ESDP，得到拖拽轨迹。
  5. 对这条轨迹做 HG-DP，列出 C*=0 的抓取序列，并检查能否从 home_conf 出发再回去。
  6. 终端报告这对位姿里有多少条可行的 C*=0。窗口播放当前这一条。
  7. N 换下一条并播放。B 重播，P 暂停。
  8. 按 E 执行当前正在播放的这一条。

其他:
  X 丢掉 goal 和 init，重新采集
  R 重新框掩码
  C 保存当前 WRS 视角
  Q 退出

不用相机、不重新规划，播放已经存好的 28 条轨迹:

  python wrs/HuGroup_Qin/Drag_project/demo/drag_demo/run_drag_demo_fix_printout.py --preset c1_bt_repair

  终端会打印这条的 init 和 goal。把物体摆好后，点击 WRS 窗口再按:
  N 或右方向键或右键：下一条。B 或左方向键：重播。空格：暂停画面，执行中也是暂停和继续。回车：执行。Q：退出。
  中文输入法会吃掉字母。不要在终端里按。轨迹来自 saved_home_plans/，不使用 FoundationPose。
"""
import os
import sys
import argparse
import signal
import importlib.util
import json
import multiprocessing as mp
import queue
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
os.environ["XMODIFIERS"] = "@im=none"
os.environ["GTK_IM_MODULE"] = "none"
os.environ["QT_IM_MODULE"] = "none"
import cv2
import pyrealsense2 as rs

WRS_ROOT = Path("/home/lqin/Desktop/wrs")
DRAG = WRS_ROOT / "wrs/HuGroup_Qin/Drag_project"
FP_DIR = DRAG / "demo/FoundationPose"
WRS_PYTHON = Path("/home/lqin/miniconda3/envs/wrs/bin/python")
IMG_DIR = DRAG / "paper/imgs_program"
VIS_DIR = DRAG / "0_intro_traj_visulization"
sys.path[:0] = [str(WRS_ROOT), str(DRAG), str(IMG_DIR), str(VIS_DIR), str(FP_DIR)]


def _load_anim():
    for p in (str(WRS_ROOT), str(DRAG), str(IMG_DIR), str(VIS_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)
    name = "refinement_repair_traj_anim"
    if name in sys.modules:
        return sys.modules[name]
    path = IMG_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

T_BASE_CAM = np.load(Path(__file__).with_name("T_base_cam.npy")).astype(np.float64)
_CORR2 = Path(__file__).with_name("T_cam_corr2.npy")
if _CORR2.is_file():
    T_BASE_CAM = np.load(_CORR2).astype(np.float64) @ T_BASE_CAM
    print("use T_cam_corr2.npy @ T_base_cam.npy")
_TABLE_CORR = Path(__file__).with_name("T_world_table_corr.npy")
if _TABLE_CORR.is_file():
    # opt-in: table-plane correction (world frame); delete/rename the file to revert
    _C_TABLE = np.load(_TABLE_CORR).astype(np.float64)
    T_BASE_CAM = _C_TABLE @ T_BASE_CAM
    print("[calib] table-plane correction applied (dz=%.1fmm, tilt=%.2fdeg)" % (
        (_C_TABLE @ np.array([0.0, 0.5, 0.0, 1.0]))[2] * 1e3,   # lift at workspace center (0, 0.5)
        np.degrees(np.arccos(np.clip((np.trace(_C_TABLE[:3, :3]) - 1) / 2, -1, 1)))))
CAM_FILE = Path(__file__).with_name("wrs_cam.json")

PLAN_AHEAD = 3          # 同时在后台规划的候选轨迹数
MAX_SEQ = 60            # 每条轨迹最多尝试的 grasp-IK mode 序列数
N_C0 = 3                # 满足 home 来回和碰撞的 C*=0 序列，够这个数就停
SEQ_EXTRA = 2            # 序列 release 数允许比最小值多几次
MOTION_WORKERS = 8       # 运动规划进程数（每个约 0.8 GB）
RRT_TRIES = 3            # 单个 switch / home 规划的最大尝试次数，只有超时才重试
RRT_TIME = 8             # 每次 RRT 的时间上限，秒
STEP_XY = 0.01           # SE(2) 直线插值的平移步长，米
STEP_THETA = 0.05        # SE(2) 直线插值的转角步长，弧度
ESDP_S_MAX = 3.2         # ESDP 允许的路径伸长倍数。标定文件里是 1.3
INIT_RGB = (0.20, 0.45, 0.90)   # 记录的 init 位姿颜色
GOAL_RGB = (0.90, 0.45, 0.10)   # 记录的 goal 位姿颜色
GRAY = (0.55, 0.55, 0.55)       # 初始直线轨迹颜色
GREEN = (0.10, 0.65, 0.30)      # 可行 / 最终轨迹颜色
BLUE = (0.15, 0.35, 0.95)       # release 前机械臂颜色
RED = (0.90, 0.15, 0.15)        # release 后机械臂 / broken 位姿颜色
SNAP = 10                # 诊断显示时沿轨迹的采样间隔，每隔这么多点画一个物体

MESH_OFFSET = np.zeros(3, dtype=np.float64)
TO_ORIGIN = np.eye(4)
MESH_POSE_OVERRIDE = None
YAWFIX_DISABLED = False   # True if demo_data/<object>/no_yawfix exists
T_WORLD_Z = np.eye(4)
T_WORLD_Z[2, 3] = 0.0


_SCREEN_W = []


def top_right(name, width):
    """把 OpenCV 窗口放到屏幕右上角。"""
    if not _SCREEN_W:
        import tkinter as tk
        root = tk.Tk()
        _SCREEN_W.append(root.winfo_screenwidth())
        root.destroy()
    cv2.moveWindow(name, _SCREEN_W[0] - int(width) - 50, 0)


def draw_polygon_mask(color):
    pts = []
    vis = color.copy()

    def redraw():
        vis[:] = color
        for i, p in enumerate(pts):
            cv2.circle(vis, p, 4, (0, 255, 0), -1)
            if i > 0:
                cv2.line(vis, pts[i - 1], p, (0, 255, 0), 2)
        if len(pts) >= 3:
            overlay = vis.copy()
            cv2.fillPoly(overlay, [np.asarray(pts, np.int32)], (0, 255, 0))
            cv2.addWeighted(overlay, 0.35, vis, 0.65, 0, vis)
            cv2.line(vis, pts[-1], pts[0], (0, 255, 0), 2)
        tip = 'ENTER confirm (>=3 pts)' if len(pts) >= 3 else f'click pts ({len(pts)}/3)'
        show = vis[..., ::-1].copy()
        cv2.putText(show, tip, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow('mask', show)

    def on_mouse(event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        pts.append((x, y))
        redraw()

    cv2.namedWindow('mask')
    top_right('mask', color.shape[1])
    cv2.setMouseCallback('mask', on_mouse)
    redraw()
    while True:
        key = cv2.waitKey(10) & 0xFF
        if key == 13 and len(pts) >= 3:
            break
        if key == ord('c'):
            pts.clear()
            redraw()
    mask = np.zeros(color.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.asarray(pts, np.int32)], 1)
    cv2.destroyWindow('mask')
    return mask.astype(bool)


def make_depth_filters():
    spatial = rs.spatial_filter()
    spatial.set_option(rs.option.filter_magnitude, 2)
    spatial.set_option(rs.option.filter_smooth_alpha, 0.5)
    spatial.set_option(rs.option.filter_smooth_delta, 20)
    temporal = rs.temporal_filter()
    temporal.set_option(rs.option.filter_smooth_alpha, 0.3)
    temporal.set_option(rs.option.filter_smooth_delta, 40)
    return spatial, temporal


def filter_depth(depth_frame, filters):
    for f in filters:
        depth_frame = f.process(depth_frame)
    return depth_frame


def keys(*xs):
    print("keys:", "   ".join(xs), flush=True)


_PLAY_KEYS = ("b", "n", "p", "e", "q")


def default_cam():
    cxy = T_BASE_CAM[:3, 3]
    return {
        "cam_pos": [float(cxy[0]) + 0.9, float(cxy[1]) - 0.4, float(cxy[2]) + 0.35],
        "lookat_pos": [0.35, 0.45, 0.05],
    }


def load_wrs_cam():
    if not CAM_FILE.is_file():
        return default_cam()
    data = json.loads(CAM_FILE.read_text())
    print(f"load cam {CAM_FILE}  pos={data['cam_pos']}  lookat={data['lookat_pos']}")
    return data


def save_wrs_cam(base):
    pos = base.cam.getPos()
    look = base.inputmgr.lookatpos_pdv3
    data = {
        "cam_pos": [float(pos[0]), float(pos[1]), float(pos[2])],
        "lookat_pos": [float(look[0]), float(look[1]), float(look[2])],
    }
    CAM_FILE.write_text(json.dumps(data, indent=2))
    print(f"saved cam {CAM_FILE}  pos={data['cam_pos']}  lookat={data['lookat_pos']}", flush=True)
    return data


def cstar_kind(c_star):
    c = float(c_star)
    if not np.isfinite(c):
        return "repair"
    if c == 0.0:
        return "no-release"
    return "refinement"


def load_cjk_font(loader):
    path = Path(__file__).with_name("wqy-microhei.ttc")
    font = loader.loadFont(str(path))
    if font is None or not font.isValid():
        print(f"CJK font failed: {path}")
        return None
    font.setPixelsPerUnit(48)
    font.setPageSize(1024, 1024)
    print(f"HUD font {path.name}")
    return font


def cstar_text(c):
    if c is None:
        return "?"
    c = float(c)
    if not np.isfinite(c):
        return "+inf"
    return f"{c:.0f}"


def load_mesh_offset(object_id):
    path = Path(__file__).resolve().parent / "demo_data" / object_id / "offset_trans.txt"
    if not path.is_file():
        print(f"{object_id}: no {path.name}, mesh offset = 0")
        return np.zeros(3, dtype=np.float64)
    offset = np.loadtxt(path, dtype=np.float64).reshape(3)
    print(f"{object_id} mesh offset {offset.tolist()}  ({path})")
    return offset


def load_mesh_pose_override(object_id):
    """Optional demo_data/<object>/offset_pose.txt: 4x4 T_mesh_cad (CAD/STL frame expressed in the mesh file frame).
    If present, pose_cam = pose_fp @ T_mesh_cad and the OBB-frame (TO_ORIGIN + translation offset) logic is bypassed."""
    path = Path(__file__).resolve().parent / "demo_data" / object_id / "offset_pose.txt"
    if not path.is_file():
        return None
    T = np.loadtxt(path, dtype=np.float64).reshape(4, 4)
    print(f"{object_id} mesh->CAD pose override {T.tolist()}  ({path})")
    return T


def mesh_pose_cam(pose_fp):
    if MESH_POSE_OVERRIDE is not None:
        pose_cam = np.asarray(pose_fp, dtype=np.float64) @ MESH_POSE_OVERRIDE
        return np.linalg.inv(T_BASE_CAM) @ T_WORLD_Z @ T_BASE_CAM @ pose_cam
    trans = np.eye(4)
    trans[:3, 3] = MESH_OFFSET
    pose_cam = np.asarray(pose_fp, dtype=np.float64) @ np.linalg.inv(TO_ORIGIN) @ trans
    return np.linalg.inv(T_BASE_CAM) @ T_WORLD_Z @ T_BASE_CAM @ pose_cam


YAWFIX_MARGIN = 0.02


def _mask_iou_bbox(a, b):
    ys, xs = np.nonzero(a | b)
    if len(ys) == 0:
        return 0.0
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    a = a[y0:y1, x0:x1]
    b = b[y0:y1, x0:x1]
    return float((a & b).sum()) / max(1.0, float((a | b).sum()))


def yaw_disambiguate(est, estimater, pose_cam, K, color, depth, mask, refine_iter=2, settle_iters=2):
    """Only used when MESH_POSE_OVERRIDE is not None. pose_cam: pose of the mesh file frame in camera (as returned by
    est.register). Compare silhouette IoU (+ depth residual, logged) of pose_cam and its 180deg flip about the
    CAD vertical (z) axis through the CAD origin; if the flip is clearly better, switch to it and update
    est.pose_last (centered-mesh convention: pose_last = pose_cam @ inv(tf_to_centered_mesh))."""
    import torch
    try:
        O = MESH_POSE_OVERRIDE
        Fz = np.diag([-1.0, -1.0, 1.0, 1.0])
        pose_keep = np.asarray(pose_cam, dtype=np.float64)
        pose_flip = pose_keep @ O @ Fz @ np.linalg.inv(O)
        H, W = color.shape[:2]
        tf_c = est.get_tf_to_centered_mesh().double().cpu().numpy()
        cands = np.stack([pose_keep @ np.linalg.inv(tf_c), pose_flip @ np.linalg.inv(tf_c)])  # centered-mesh poses
        ob_in_cams = torch.as_tensor(cands, device="cuda", dtype=torch.float)
        _, rdepth, _ = estimater.nvdiffrast_render(
            K=K, H=H, W=W, ob_in_cams=ob_in_cams, glctx=est.glctx, mesh_tensors=est.mesh_tensors)
        rdepth = rdepth.detach().cpu().numpy()
        m = np.asarray(mask) > 0
        d = np.asarray(depth, dtype=np.float32)
        ious, resid = [], []
        for i in range(2):
            sil = rdepth[i] > 0.001
            ious.append(_mask_iou_bbox(sil, m))
            both = sil & m & (d > 0.001)
            resid.append(float(np.abs(rdepth[i][both] - d[both]).mean()) if both.sum() > 20 else float("nan"))
        flip = ious[1] > ious[0] + YAWFIX_MARGIN
        print(f"[yawfix] IoU keep={ious[0]:.3f} flip={ious[1]:.3f} depth_resid keep={resid[0]*1000:.1f}mm "
              f"flip={resid[1]*1000:.1f}mm -> chosen={'flip' if flip else 'keep'}", flush=True)
        if not flip:
            return pose_cam
        est.pose_last = torch.as_tensor(cands[1], device="cuda", dtype=torch.float)
        out = pose_flip
        for _ in range(settle_iters):
            out = est.track_one(rgb=color, depth=depth, K=K, iteration=refine_iter)
        # final IoU after settling
        ob = torch.as_tensor((out @ np.linalg.inv(tf_c))[None], device="cuda", dtype=torch.float)
        _, rd2, _ = estimater.nvdiffrast_render(K=K, H=H, W=W, ob_in_cams=ob, glctx=est.glctx, mesh_tensors=est.mesh_tensors)
        print(f"[yawfix] flipped pose settled, IoU={_mask_iou_bbox(rd2[0].detach().cpu().numpy() > 0.001, m):.3f}", flush=True)
        return np.asarray(out, dtype=np.float64)
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"[yawfix] failed ({e}); keeping original pose", flush=True)
        return pose_cam


YAWSWEEP_STEP = 2.0
YAWSWEEP_J_MARGIN = 0.03


def _ys_J(iou_, cham, res):
    res = 0.03 if not np.isfinite(res) else res
    return iou_ - 0.03 * cham - 3.0 * res


def _ys_chamfer(sil, mask):
    def edge(m):
        m = m.astype(np.uint8)
        return (m - cv2.erode(m, np.ones((3, 3), np.uint8))) > 0
    es, em = edge(sil), edge(mask)
    if es.sum() == 0 or em.sum() == 0:
        return 99.0
    dm = cv2.distanceTransform((~em).astype(np.uint8), cv2.DIST_L2, 3)
    ds = cv2.distanceTransform((~es).astype(np.uint8), cv2.DIST_L2, 3)
    return float(0.5 * (dm[es].mean() + ds[em].mean()))


def _ys_eval(est, estimater, K, H, W, centered_poses, mask, depth, bs=36):
    import torch
    out = []
    for i in range(0, len(centered_poses), bs):
        ob = torch.as_tensor(np.asarray(centered_poses[i:i + bs]), device="cuda", dtype=torch.float)
        _, d, _ = estimater.nvdiffrast_render(K=K, H=H, W=W, ob_in_cams=ob, glctx=est.glctx, mesh_tensors=est.mesh_tensors)
        d = d.detach().cpu().numpy()
        for k in range(len(d)):
            sil = d[k] > 0.001
            both = sil & mask & (depth > 0.001) & (d[k] > 0.001)
            res = float(np.abs(d[k][both] - depth[both]).mean()) if both.sum() > 20 else float("nan")
            inter = float((sil & mask).sum())
            iou_ = inter / max(1.0, float((sil | mask).sum()))
            out.append(_ys_J(iou_, _ys_chamfer(sil, mask), res))
    return np.array(out)


def _ys_tighten_mask(depth, K, mask, h_thr=0.012, ring=(18, 45)):
    """Loose polygon mask -> depth-tight mask: keep pixels > h_thr above the support plane (RANSAC plane on a ring around the mask)."""
    H, W = depth.shape
    m8 = mask.astype(np.uint8)
    k = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    ringm = (cv2.dilate(m8, k(ring[1])) > 0) & ~(cv2.dilate(m8, k(ring[0])) > 0) & (depth > 0.001)
    ys, xs = np.nonzero(ringm)
    z = depth[ys, xs]
    pts = np.stack([(xs - K[0, 2]) / K[0, 0] * z, (ys - K[1, 2]) / K[1, 1] * z, z], -1)
    if len(pts) < 200:
        return mask
    rng = np.random.default_rng(0)
    best = None
    for _ in range(300):
        q = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(q[1] - q[0], q[2] - q[0])
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n /= nn
        inl = np.abs(pts @ n - n @ q[0]) < 0.004
        if best is None or inl.sum() > best[0]:
            best = (inl.sum(), n, n @ q[0])
    if best is None:
        return mask
    inl = np.abs(pts @ best[1] - best[2]) < 0.004
    A = pts[inl]
    c = A.mean(0)
    n = np.linalg.svd(A - c, full_matrices=False)[2][2]
    if n[2] > 0:
        n = -n
    Y, X = np.mgrid[0:H, 0:W]
    P = np.stack([(X - K[0, 2]) / K[0, 0] * depth, (Y - K[1, 2]) / K[1, 1] * depth, depth], -1)
    height = (P - c) @ n
    t = mask & (depth > 0.001) & (height > h_thr)
    t = cv2.morphologyEx(t.astype(np.uint8), cv2.MORPH_CLOSE, k(3))
    t = cv2.morphologyEx(t, cv2.MORPH_OPEN, k(1))
    n_, lab, st, _ = cv2.connectedComponentsWithStats(t)
    if n_ <= 1:
        return mask
    keep = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])
    t = lab == keep
    t = cv2.morphologyEx(t.astype(np.uint8), cv2.MORPH_CLOSE, k(6)) > 0
    return t & mask


def refine_yaw_after_register(est, estimater, K, color, depth, mask, pose_cam, refine_iter=2):
    """Only used when MESH_POSE_OVERRIDE is not None. pose_cam = est.register(...) (mesh-file frame).
    Dense yaw sweep (every YAWSWEEP_STEP deg) about the CAD vertical (z) axis through the CAD origin, scored by
    silhouette IoU + contour chamfer + depth residual against a depth-tightened mask; top-3 distinct basins are
    refined with est.track_one and the best is accepted only if its J beats the FoundationPose pose's J by
    YAWSWEEP_J_MARGIN. Falls back to the original pose on any error. Sets est.pose_last accordingly."""
    import torch
    t0 = time.time()
    try:
        O = MESH_POSE_OVERRIDE
        pose_keep = np.asarray(pose_cam, dtype=np.float64)
        H, W = color.shape[:2]
        depth = np.asarray(depth, dtype=np.float32)
        m = _ys_tighten_mask(depth, K, np.asarray(mask) > 0)
        tf_c = est.get_tf_to_centered_mesh().double().cpu().numpy()
        tf_ci = np.linalg.inv(tf_c)
        Oi = np.linalg.inv(O)

        def rz(a):
            t = np.deg2rad(a)
            T = np.eye(4)
            T[:2, :2] = [[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]
            return T

        yaws = np.arange(0, 360, YAWSWEEP_STEP)
        cands = np.stack([(pose_keep @ O @ rz(a) @ Oi) @ tf_ci for a in yaws])  # centered-mesh poses
        j0 = float(_ys_eval(est, estimater, K, H, W, (pose_keep @ tf_ci)[None], m, depth)[0])
        j1 = _ys_eval(est, estimater, K, H, W, cands, m, depth)
        order = np.argsort(-j1)
        pick = []
        for o in order:
            if all(min(abs(yaws[o] - yaws[p]) % 360, 360 - abs(yaws[o] - yaws[p]) % 360) > 20 for p in pick):
                pick.append(o)
            if len(pick) == 3:
                break
        best = None
        for o in pick:
            est.pose_last = torch.as_tensor(cands[o], device="cuda", dtype=torch.float)
            for _ in range(2):
                est.track_one(rgb=color, depth=depth, K=K, iteration=refine_iter)
            pc = est.pose_last.double().cpu().numpy().reshape(4, 4)
            jj = float(_ys_eval(est, estimater, K, H, W, pc[None], m, depth)[0])
            if best is None or jj > best[0]:
                best = (jj, pc, yaws[o])
        # yaw delta of the winner relative to the FoundationPose pose, measured about the CAD z axis
        pose_new = best[1] @ tf_c
        rel = np.linalg.inv(pose_keep @ O) @ (pose_new @ O)
        dyaw = float(np.degrees(np.arctan2(rel[1, 0], rel[0, 0])))
        accept = best[0] > j0 + YAWSWEEP_J_MARGIN
        print(f"[yawfix] sweep {time.time() - t0:.1f}s: FP J={j0:.3f}, best J={best[0]:.3f} (basin yaw {best[2]:.0f}deg, "
              f"final delta={dyaw:+.1f}deg) -> {'ACCEPT swept pose' if accept else 'keep FoundationPose pose'}", flush=True)
        if accept:
            est.pose_last = torch.as_tensor(best[1], device="cuda", dtype=torch.float)
            return pose_new
        est.pose_last = torch.as_tensor(pose_keep @ tf_ci, device="cuda", dtype=torch.float)
        return pose_cam
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"[yawfix] failed ({e}); keeping original pose", flush=True)
        try:
            est.pose_last = torch.as_tensor(np.asarray(pose_cam, dtype=np.float64) @ np.linalg.inv(est.get_tf_to_centered_mesh().double().cpu().numpy()), device="cuda", dtype=torch.float)
        except Exception:
            pass
        return pose_cam


def pose_in_base(pose_fp):
    return T_BASE_CAM @ mesh_pose_cam(pose_fp)


def _xy_heading(R, col):
    return float(np.arctan2(R[1, col], R[0, col]))


def _heading_col(Ra, Rb):
    from new_experiment.lib.trajectory.se2_utils import wrap_pi
    best, col = np.pi, 0
    for j in range(3):
        if np.hypot(Ra[0, j], Ra[1, j]) < 0.5 or np.hypot(Rb[0, j], Rb[1, j]) < 0.5:
            continue
        d = abs(float(wrap_pi(_xy_heading(Rb, j) - _xy_heading(Ra, j))))
        if d < best:
            best, col = d, j
    return col


def _pose_se2(pos, R, col):
    p = np.asarray(pos, dtype=np.float64).reshape(3)
    return np.array([p[0], p[1], _xy_heading(R, col)], dtype=np.float64)


def lift_goal_to_init_plane(init_pose, goal_pose):
    from new_experiment.lib.trajectory.se2_utils import real_pose_seq_from_se2

    p0 = np.asarray(init_pose[:3, 3], dtype=np.float64)
    r0 = np.asarray(init_pose[:3, :3], dtype=np.float64)
    rg = np.asarray(goal_pose[:3, :3], dtype=np.float64)
    col = _heading_col(r0, rg)
    se2 = np.vstack([_pose_se2(p0, r0, col), _pose_se2(goal_pose[:3, 3], rg, col)])
    pos, rot = real_pose_seq_from_se2(se2, p0, r0)
    out = np.eye(4)
    out[:3, 3] = pos[-1]
    out[:3, :3] = rot[-1]
    return out, col


def _rz(theta):
    c, s = np.cos(float(theta)), np.sin(float(theta))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _rot_angle(R):
    c = (float(np.trace(R)) - 1.0) * 0.5
    return float(np.arccos(np.clip(c, -1.0, 1.0)))


def _best_yaw(R_obs, R_stable):
    """R_obs ≈ Rz(yaw) @ R_stable. yaw 使残差旋转角最小。"""
    A = np.asarray(R_obs, dtype=np.float64) @ np.asarray(R_stable, dtype=np.float64).T
    yaw = float(np.arctan2(A[1, 0] - A[0, 1], A[0, 0] + A[1, 1]))
    R_fit = _rz(yaw) @ np.asarray(R_stable, dtype=np.float64)
    return yaw, _rot_angle(R_fit.T @ np.asarray(R_obs, dtype=np.float64)), R_fit


def _pose_on_stable(pose, stable_pos, R_fit):
    out = np.eye(4)
    out[:3, :3] = R_fit
    out[0, 3] = float(pose[0, 3])
    out[1, 3] = float(pose[1, 3])
    out[2, 3] = float(stable_pos[2])
    return out


def snap_pair_to_stable(init_pose, goal_pose, fs_poses):
    """同一稳定面。只采用相机的 x, y 和绕世界 z 的转角。"""
    best = None
    for i, (sp, sr) in enumerate(fs_poses):
        _, ei, _ = _best_yaw(init_pose[:3, :3], sr)
        _, eg, _ = _best_yaw(goal_pose[:3, :3], sr)
        score = ei + eg
        if best is None or score < best[0]:
            best = (score, i, ei, eg)
    _, idx, ei, eg = best
    sp, sr = fs_poses[idx]
    yi, _, ri = _best_yaw(init_pose[:3, :3], sr)
    yg, _, rg = _best_yaw(goal_pose[:3, :3], sr)
    return (
        _pose_on_stable(init_pose, sp, ri),
        _pose_on_stable(goal_pose, sp, rg),
        idx, ei, eg, yi, yg,
    )


def lift_runs(modes, jvs, rng):
    """同 mode 的连续段做 2π 展开并平移进真机限位(j0 真机=WRS-π，故下限 -π)，
    段内相邻帧必须绝对连续(<=π)。做不到返回 None。"""
    out = np.array(jvs, dtype=np.float64)
    lo, hi = rng[:, 0].copy(), rng[:, 1].copy()
    lo[0] = max(lo[0], -np.pi)
    s = 0
    for e in range(1, len(modes) + 1):
        if e < len(modes) and modes[e] == modes[s]:
            continue
        seg = out[s:e]
        seg[:, [0, 3, 4, 5]] = np.unwrap(seg[:, [0, 3, 4, 5]], axis=0)
        for j in range(6):
            ks = [k for k in (0, 1, -1, 2, -2) if np.all((seg[:, j] + 2 * np.pi * k >= lo[j]) & (seg[:, j] + 2 * np.pi * k <= hi[j]))]
            if not ks:
                return None
            seg[:, j] += 2 * np.pi * ks[0]
        if len(seg) > 1 and np.abs(np.diff(seg, axis=0)).max() > np.pi:
            return None
        s = e
    return out


def enum_mode_seqs(valid, drag, limit, extra, seed=0):
    """按 release 数分层随机采样 mode 序列：min .. min+extra，去重，release 少的在前。

    转移规则与 list_sequences 一致：层 1 必须沿用层 0 的 mode，
    之后层 l 选 v 需要 valid[l-1,v] & valid[l,v] & drag[l-1,v]，v 与上一层不同记一次 release。
    """
    valid = np.asarray(valid, dtype=bool)
    drag = np.asarray(drag, dtype=bool)
    n, U = valid.shape
    kmax = 8
    cond = np.zeros((n, U), dtype=bool)
    cond[1:] = valid[:-1] & valid[1:] & drag[: n - 1]
    # F[l, u, k]: 第 l 层选 u，剩余最多 k 次 release 能否走到终点
    F = np.zeros((n, U, kmax + 1), dtype=bool)
    F[-1] = True
    for l in range(n - 2, -1, -1):
        L = l + 1
        F[l] = cond[L][:, None] & F[L]
        if L >= 2:
            for k in range(1, kmax + 1):
                g = (cond[L] & F[L][:, k - 1]).astype(int)
                F[l][:, k] |= (g.sum() - g) > 0
        F[l] = np.logical_or.accumulate(F[l], axis=1)
    starts = np.flatnonzero(valid[0])
    ok = [k for k in range(kmax + 1) if F[0][starts, k].any()]
    if not ok:
        return []
    kmin = ok[0]
    rng = np.random.default_rng(seed)
    per = max(1, limit // (extra + 1))
    out, seen = [], set()
    for b in range(kmin, min(kmax, kmin + extra) + 1):
        got = 0
        for _ in range(per * 20):
            if got >= per:
                break
            u = int(rng.choice(starts[F[0][starts, b]]))
            modes, rem = [u], b
            for L in range(1, n):
                stay = bool(cond[L][u] and F[L][u][rem])
                sw = np.zeros(0, dtype=int)
                if L >= 2 and rem >= 1:
                    sw = np.flatnonzero(cond[L] & F[L][:, rem - 1])
                    sw = sw[sw != u]
                if len(sw) and (not stay or rng.random() < rem / (n - L)):
                    u = int(rng.choice(sw))
                    rem -= 1
                modes.append(u)
            key = tuple(modes)
            if key in seen:
                continue
            seen.add(key)
            out.append(modes)
            got += 1
    out.sort(key=lambda m: sum(a != b for a, b in zip(m, m[1:])))
    return out


def gen_best_traces(soft):
    by_g = {}
    for s in soft:
        cid = str(s["candidate_id"])
        if not cid.startswith("cma_g"):
            continue
        g = int(cid.split("_")[1][1:])
        by_g.setdefault(g, []).append(s)
    traces = []
    for g in sorted(by_g):
        ok = [x for x in by_g[g] if x.get("eligible", True) and x.get("j_pr") is not None]
        if not ok:
            ok = by_g[g]
        traces.append(min(ok, key=lambda x: float(x["j_pr"])))
    return traces


def wrs_path_to_real(path):
    """WRS joint 0 比真机多 180°，整段减去 π。

    HG-DP 按周期距离判断拖动连续，相邻帧可能差 ±2π（WRS 里看不出，真机会转一圈），
    所以 ±2π 限位的关节逐帧 unwrap。能放进 [-360, 360] 的整圈里，选离限位最远的一圈。
    """
    q = np.atleast_2d(np.asarray(path, dtype=np.float64)).copy()
    q[:, 0] -= np.pi
    lo, hi = -2 * np.pi, 2 * np.pi
    for j in (0, 3, 4, 5):
        col = np.unwrap(q[:, j])
        best, best_margin = None, -1.0
        for k in (0, 1, -1):
            shifted = col + k * 2 * np.pi
            if not np.all((shifted >= lo) & (shifted <= hi)):
                continue
            margin = min(float(np.min(shifted - lo)), float(np.min(hi - shifted)))
            if margin > best_margin:
                best, best_margin = shifted, margin
        if best is None:
            raise ValueError(
                f"joint {j} out of [-360, 360] deg after unwrap: "
                f"[{np.rad2deg(col.min()):.1f}, {np.rad2deg(col.max()):.1f}]"
            )
        q[:, j] = best
    return q


SERVO_DT = 0.03                                    # 插值周期 = servoj 的 t = 发送周期（Dobot 建议 >=30ms）
MAX_JV = np.deg2rad([60, 60, 60, 90, 90, 120])     # TOPPRA 关节速度上限
MAX_JA = np.deg2rad([120, 120, 120, 180, 180, 240])  # TOPPRA 关节加速度上限


def _hold_pause(pause):
    while pause is not None and pause():
        time.sleep(0.05)


def servo_path(arm, path, dt=SERVO_DT, scale=0.2, pause=None):
    import wrs.motion.trajectory.piecewisepoly_toppra as pwp

    path = [np.asarray(q, dtype=np.float64) for q in path]
    if len(path) < 2:
        return
    qs = pwp.PiecewisePolyTOPPRA().interpolate_by_max_spdacc(
        path=path, ctrl_freq=dt, max_vels=MAX_JV * scale, max_accs=MAX_JA * scale, toggle_debug=False,
    )
    t_next = time.perf_counter()
    for q in qs[1:]:
        _hold_pause(pause)
        t_next = time.perf_counter()
        arm._arm_x.servoj(arm.angle_wrs2arm(q), t=dt)
        t_next += dt
        time.sleep(max(0.0, t_next - time.perf_counter()))


def execute_frames(frames, home_jv, speed=20, pause=None):
    """按 mid_pose_generation_and_planning.execute_trajectory_on_robot 的方式执行：

    joint 0 先换成真机角度，再张开夹爪并 move_j 回到 home，
    然后按夹爪开合切段，每段用 TOPPRA 插值后按固定周期发 servoj。
    """
    from wrs.HuGroup_Qin.robot_con.nova2_gripper import Nova2Gripper
    from regrasp_ik_switch_motion_visulization import OPEN_JAW

    rows = []
    for fr in frames:
        if fr[0] == "drag":
            s = fr[1]
            rows.append((np.asarray(s["jv"], dtype=np.float64), float(s["grasp"].ee_values)))
        elif fr[0] == "switch":
            rows.append((np.asarray(fr[1], dtype=np.float64), float(OPEN_JAW)))
    if not rows:
        print("no frames to execute")
        return

    cuts = [0]
    for i in range(1, len(rows)):
        a, b = rows[i - 1][1], rows[i][1]
        if (a < OPEN_JAW) != (b < OPEN_JAW):
            cuts.append(i)
    cuts.append(len(rows))

    raw = np.stack([np.asarray(home_jv, dtype=np.float64)] + [jv for jv, _ in rows])
    raw_jump = np.rad2deg(np.abs(np.diff(raw, axis=0))).max(axis=0)
    print("raw max step per joint deg", np.round(raw_jump, 1))
    real = wrs_path_to_real(raw)
    home = real[0]
    rows = [(real[i + 1], jaw) for i, (_, jaw) in enumerate(rows)]
    print(f"real joint 0: home {np.rad2deg(home[0]):.1f} deg, "
          f"path [{np.rad2deg(real[1:, 0].min()):.1f}, {np.rad2deg(real[1:, 0].max()):.1f}] deg")
    jump = np.rad2deg(np.abs(np.diff(real, axis=0))).max(axis=1)
    print(f"max joint step {jump.max():.1f} deg at row {int(jump.argmax())}")

    scale = max(int(speed), 1) / 100.0
    arm = Nova2Gripper(ip="192.168.5.100", has_gripper=True, init_enable_rbt=True)
    arm.set_speed(int(speed))
    _hold_pause(pause)
    arm.gripper_x.open_gripper(grasp_force=150)
    _hold_pause(pause)
    arm.move_j(home)
    for a, b in zip(cuts, cuts[1:]):
        _hold_pause(pause)
        closing = rows[a][1] < OPEN_JAW
        # 接近段的最后一帧可能还没到抓取姿态。先张着走到那一帧再闭合。
        if a > 0 and closing and not np.allclose(rows[a - 1][0], rows[a][0]):
            servo_path(arm, [rows[a - 1][0], rows[a][0]], scale=scale, pause=pause)
        if closing:
            arm.gripper_x.close_gripper(grasp_force=150)
            path = [jv for jv, _ in rows[a:b]]
        else:
            arm.gripper_x.open_gripper(grasp_force=150)
            path = [home if a == 0 else rows[a - 1][0]] + [jv for jv, _ in rows[a:b]]
        servo_path(arm, path, scale=scale, pause=pause)
    print("execution done")


class Demo:
    def __init__(self, args, robot, obj, grasp_by_id, subset, ctrl_out=None, fs_poses=None):
        import wrs.basis.constant as bconst
        import wrs.modeling.geometric_model as mgm
        import wrs.visualization.panda.world as wd
        from wrs.robot_sim.end_effectors.grippers.wrs_gripper.wrs_gripper_v3 import WRSGripper3
        anim = _load_anim()

        self.args = args
        self.robot = robot
        self.obj = obj
        self.grasp_by_id = grasp_by_id
        self.subset = subset
        self.fs_poses = list(fs_poses or [])
        self.anim = anim
        self.mgm = mgm
        self.gripper = WRSGripper3()
        self.home_jv = np.asarray(robot.home_conf, dtype=np.float64).copy()
        self.ctrl_out = ctrl_out
        self.inbox = queue.Queue()
        self.ends = []
        self.static = []
        self.dyn = []
        self.live_obj = None
        self.home_arm = None
        self.abort = False
        self.executing = False
        self.exec_pause = False
        self.exec_note = None
        self.saved = []
        self.saved_i = 0
        self._t = 0.0
        self._mpool = None
        self.pending = []
        self.cur_item = None

        cam = load_wrs_cam()
        self.base = wd.World(cam_pos=cam["cam_pos"], lookat_pos=cam["lookat_pos"])
        mgm.gen_frame().attach_to(self.base)
        g = np.asarray(bconst.hug_gray, dtype=np.float64).ravel()
        tbl = robot.body.gen_meshmodel(
            rgb=(float(g[0]), float(g[1]), float(g[2])),
            alpha=1.0, name="table", toggle_root_frame=False, toggle_flange_frame=False,
        )
        tbl.attach_to(self.base)
        self._ensure_home()
        self.hud = self.base.show_text(
            "waiting GOAL from camera", pos=(-1.25, 0.90), scale=0.045,
            color=(0.1, 0.1, 0.1, 1), font=load_cjk_font(self.base.loader),
        )
        im = self.base.inputmgr
        self.key_down = {}
        self._key_at = {}
        self._held = {}
        bound = _PLAY_KEYS if getattr(args, "preset", "") else ("q", "r", "n", "e", "s", "a", "p", "c", "x", "b", "m")
        for k in bound:
            im.ignore(k)
            im.ignore(k + "-up")
            self.base.accept(k, self._on_key, [k])
            if len(k) == 1 and k.isalpha():
                self.base.accept(k.upper(), self._on_key, [k])
        if getattr(args, "preset", ""):
            from panda3d.core import ButtonThrower, ModifierButtons, KeyboardButton
            mk = self.base.buttonThrowers[0].getParent().getParent()
            raw = mk.attachNewNode(ButtonThrower("keys-always"))
            mods = ModifierButtons()
            mods.addButton(KeyboardButton.shift())
            mods.addButton(KeyboardButton.control())
            mods.addButton(KeyboardButton.alt())
            raw.node().setModifierButtons(mods)
            self.base.buttonThrowers[0].node().setKeystrokeEvent("keystroke")
            self.base.accept("keystroke", self._on_keystroke)
        self._reset_state()
        if not getattr(args, "preset", ""):
            self._ensure_pool()
        self.base.taskMgr.add(self.tick, "drag_demo")

    def _poll_play_keys(self):
        from panda3d.core import ButtonHandle, KeyboardButton
        mw = self.base.mouseWatcherNode
        names = {
            "b": "b", "n": "n", "p": "p", "e": "e", "q": "q",
            "arrow_left": "b", "arrow_right": "n", "space": "p", "enter": "e", "escape": "q",
        }
        for src, dst in names.items():
            btn = KeyboardButton.asciiKey(src.encode()) if len(src) == 1 else ButtonHandle(src)
            down = bool(mw.isButtonDown(btn))
            if down and not self._held.get(src):
                self._on_key(dst)
            self._held[src] = down
        m3 = bool(self.base.inputmgr.keymap.get("mouse3"))
        if m3 and not self._held.get("mouse3"):
            self._on_key("n")
        self._held["mouse3"] = m3

    def _on_key(self, key):
        now = time.perf_counter()
        if now - self._key_at.get(key, 0.0) < 0.2:
            return
        self._key_at[key] = now
        self.key_down[key] = True
        if getattr(self.args, "preset", ""):
            print(f"按键 {key}", flush=True)

    def _on_keystroke(self, ch):
        if isinstance(ch, int):
            if ch <= 0 or ch > 127:
                return
            ch = chr(ch)
        k = str(ch).lower()
        if k in _PLAY_KEYS:
            self._on_key(k)

    def _ctrl(self, event, **kw):
        if self.ctrl_out is None:
            return
        msg = {"event": event}
        msg.update(kw)
        self.ctrl_out.write(json.dumps(msg) + "\n")
        self.ctrl_out.flush()

    def _hit(self, key):
        if not self.key_down.get(key):
            return False
        self.key_down[key] = False
        return True

    def _clear(self, bag):
        for m in bag:
            m.detach()
        bag.clear()

    def _keep(self, mesh, bag):
        if mesh is None:
            return
        mesh.attach_to(self.base)
        bag.append(mesh)

    def _ensure_home(self):
        if self.home_arm is not None:
            return
        from regrasp_ik_switch_motion_visulization import OPEN_JAW
        self.home_arm = self.anim.mesh_robot(self.robot, self.robot.get_jnt_values(), OPEN_JAW)
        self.home_arm.attach_to(self.base)

    def _reset_state(self):
        self._cancel_all()
        self._clear(self.ends)
        self._clear(self.static)
        self._clear(self.dyn)
        if self.live_obj is not None:
            self.live_obj.detach()
            self.live_obj = None
        self.phase = "wait"
        self.goal_base = None
        self.goal_raw = None
        self.init_base = None
        self.kind = None
        self.init_ok = None
        self.goal_ok = None
        self.c0 = None
        self.cf = None
        self.se2_line = None
        self.pos0 = None
        self.rot0 = None
        self.final_se2 = None
        self.hres = None
        self.mi = None
        self.inputs = None
        self.traces = []
        self.trace_i = 0
        self.queue = []
        self.queue_i = 0
        self.chosen = None
        self.frames = []
        self.frame_i = 0
        self.paused = False
        self.asked = False
        self.abort = False
        self._ensure_home()
        self.hud.setText("waiting GOAL from camera")

    def _release_cuda(self, why):
        import gc
        import torch
        self.inputs = None
        self.hres = None
        self.mi = None
        for item in self.queue:
            item["mi"] = item["hres"] = item["inputs"] = None
        gc.collect()
        if not torch.cuda.is_available():
            return
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info()
        print(f"WRS GPU free ({why})  {free / 1e9:.2f}/{total / 1e9:.2f} GB", flush=True)

    def _restart(self, keep_goal=False):
        self._release_cuda("recapture")
        goal = self.goal_raw if keep_goal else None
        print("recapture init (goal kept)" if keep_goal else "recapture goal / init")
        self.key_down.clear()
        self._reset_state()
        self._ctrl("restart", keep_goal=keep_goal)
        if goal is None:
            keys("S record GOAL", "R remask", "Q quit")
            return
        self.goal_base = self.goal_raw = goal
        self._show_pose(goal, GOAL_RGB, 0.55, self.ends)
        self.hud.setText("goal kept   S = init")
        keys("S record INIT", "R remask", "Q quit")

    def _move_live(self, pose):
        pos = np.asarray(pose[:3, 3], dtype=np.float64)
        rot = np.asarray(pose[:3, :3], dtype=np.float64)
        rgb = (0.75, 0.75, 0.75) if self.goal_base is None else (0.95, 0.85, 0.35)
        if self.live_obj is None:
            self.live_obj = self.anim.mesh_obj(self.obj, pos, rot, rgb, 0.9)
            self.live_obj.show_local_frame()
            self.live_obj.attach_to(self.base)
        self.live_obj.pos = pos
        self.live_obj.rotmat = rot
        self.live_obj.rgba = np.array([rgb[0], rgb[1], rgb[2], 0.9], dtype=np.float64)
        _ = self.live_obj.pdndp

    def _show_pose(self, pose, rgb, alpha, bag):
        self._keep(self.anim.mesh_obj(self.obj, pose[:3, 3], pose[:3, :3], rgb, alpha), bag)
        frame = self.mgm.gen_frame(pos=pose[:3, 3].copy(), rotmat=pose[:3, :3].copy(), ax_length=0.08, ax_radius=0.003)
        frame.attach_to(self.base)
        bag.append(frame)

    def _arm(self, s, rgb, alpha, bag):
        self._keep(self.anim.mesh_robot(self.robot, s["jv"], s["grasp"].ee_values, rgb, alpha), bag)
        self._keep(self.anim.mesh_grip(self.gripper, s["grasp"], s["pos"], s["rot"], rgb, alpha), bag)

    def _capture(self, name, pose):
        print(f"{name} base xyz={np.asarray(pose)[:3, 3]}")
        if name == "goal":
            self.goal_base = self.goal_raw = pose
            self._show_pose(pose, GOAL_RGB, 0.55, self.ends)
            self.hud.setText("goal recorded   S = init")
            keys("S record INIT", "R remask", "Q quit")
            return
        raw = self.goal_raw
        if not self.fs_poses:
            self.init_base = pose
            self.goal_base, col = lift_goal_to_init_plane(pose, raw)
            print(f"no stable pose, SE(2) lift dxyz={(self.goal_base[:3, 3] - raw[:3, 3]).round(4)}  heading=obj {'xyz'[col]}")
        else:
            self.init_base, self.goal_base, idx, ei, eg, yi, yg = snap_pair_to_stable(pose, raw, self.fs_poses)
            print(
                f"snap stable[{idx}]/{len(self.fs_poses)}  "
                f"tilt init={np.degrees(ei):.1f}deg goal={np.degrees(eg):.1f}deg  "
                f"dz init={(self.init_base[2, 3] - pose[2, 3]) * 1e3:+.1f}mm "
                f"goal={(self.goal_base[2, 3] - raw[2, 3]) * 1e3:+.1f}mm  "
                f"dyaw={np.degrees((yg - yi + np.pi) % (2 * np.pi) - np.pi):.1f}deg"
            )
            if max(ei, eg) > np.deg2rad(20.0):
                print("snap tilt > 20deg, stable face may be wrong")
        self._clear(self.ends)
        self._show_pose(self.goal_base, GOAL_RGB, 0.55, self.ends)
        self._show_pose(self.init_base, INIT_RGB, 0.55, self.ends)
        self.hud.setText("init recorded   HG-DP ...")
        if self.live_obj is not None:
            self.live_obj.detach()
            self.live_obj = None
        self.phase = "hgdp_arm"

    def _do_hgdp(self):
        import torch
        from new_experiment.lib.trajectory.se2_utils import real_pose_seq_from_se2
        from new_experiment.ral_v2.stretch import straight_se2

        r0 = self.init_base[:3, :3]
        rg = self.goal_base[:3, :3]
        col = _heading_col(r0, rg)
        init_se2 = _pose_se2(self.init_base[:3, 3], r0, col)
        goal_se2 = _pose_se2(self.goal_base[:3, 3], rg, col)
        print(f"SE(2) heading obj {'xyz'[col]}  dth={np.degrees((goal_se2[2]-init_se2[2]+np.pi)%(2*np.pi)-np.pi):.1f}deg")
        self.pos0 = self.init_base[:3, 3].astype(np.float64).copy()
        self.rot0 = self.init_base[:3, :3].astype(np.float64).copy()
        self.se2_line = straight_se2(init_se2, goal_se2, step_xy=STEP_XY, step_theta=STEP_THETA)
        pos, rot = real_pose_seq_from_se2(self.se2_line, self.pos0, self.rot0)
        print(f"straight L={self.se2_line.shape[0]}  step_xy={STEP_XY} step_theta={STEP_THETA}")
        self._keep(self.anim.attach_path(self.base, pos, float(self.pos0[2]), GRAY), self.static)
        self.mi, hres, self.inputs = self.anim.live_hgdp(
            self.robot, self.obj, self.grasp_by_id, self.subset,
            self.se2_line,
            torch.as_tensor(self.pos0, dtype=torch.float32),
            torch.as_tensor(self.rot0, dtype=torch.float32),
            required=False,
        )
        self.c0 = float("inf") if hres.best_path is None else float(hres.c_star)
        self.kind = cstar_kind(self.c0)
        self.hres = hres
        self.final_se2 = self.se2_line
        valid = self.inputs.valid.detach().cpu().numpy()
        self.init_ok = bool(valid[0].any())
        self.goal_ok = bool(valid[-1].any())
        print(
            f"straight C*={self.c0}  kind={self.kind}  "
            f"init={'feasible' if self.init_ok else 'INFEASIBLE'}  "
            f"goal={'feasible' if self.goal_ok else 'INFEASIBLE'}"
        )
        self._show_diagnosis(pos, rot)
        ep = f"init={'ok' if self.init_ok else 'X'}  goal={'ok' if self.goal_ok else 'X'}"
        self._ctrl("status", lines=[f"C*={cstar_text(self.c0)}  {self.kind}", ep])
        if self.kind != "no-release" and self._ebm_block():
            return
        if self.kind == "no-release":
            self.final_se2 = np.asarray(self.se2_line, dtype=np.float64)
            self.cf = 0.0
            self.phase = "c0_arm"
            self.hud.setText("直线 C*=0，列举序列并检查 home ...")
        elif self.kind == "repair" and not (self.init_ok and self.goal_ok):
            self.phase = "review"
            self.hud.setText(f"C*=+inf  {ep}   A ESDP   R recapture")
            keys("A continue ESDP", "R recapture", "Q quit")
        else:
            self.phase = "opt_arm"
            self.hud.setText(f"straight C*={cstar_text(self.c0)}  {self.kind}  {ep}")
            keys("R recapture", "Q quit")

    def _show_diagnosis(self, pos, rot):
        from new_experiment.core.mode_index import action_type

        valid = self.inputs.valid.detach().cpu().numpy()
        broken = ~valid.any(axis=1)
        path = None if self.hres.best_path is None else list(self.hres.best_path)
        n = len(pos)
        if self.kind == "repair":
            keep = set(int(t) for t in np.flatnonzero(broken))
            keep.update((0, n - 1))
            keep.update(range(0, n, max(1, SNAP)))
            for t in sorted(keep):
                if t == 0:
                    rgb, a = (GREEN, 0.85) if self.init_ok else (RED, 0.9)
                elif t == n - 1:
                    rgb, a = (GREEN, 0.85) if self.goal_ok else (RED, 0.9)
                else:
                    rgb, a = (RED, 0.8) if broken[t] else ((0.75, 0.75, 0.75), 0.3)
                self._show_pose(_pose(pos[t], rot[t]), rgb, a, self.static)
            print(
                f"broken {int(broken.sum())}/{n}  "
                f"init={'feasible' if self.init_ok else 'INFEASIBLE'}  "
                f"goal={'feasible' if self.goal_ok else 'INFEASIBLE'}"
            )
            return
        if self.kind != "refinement" or path is None:
            return
        pairs = []
        for t in range(1, len(path)):
            if action_type(self.mi, path[t - 1], path[t]) not in ("regrasp", "ik_switch"):
                continue
            pre = self.anim._sample_at(t - 1, path, self.mi, self.subset, self.grasp_by_id, pos, rot, self.robot, self.obj)
            post = self.anim._sample_at(t, path, self.mi, self.subset, self.grasp_by_id, pos, rot, self.robot, self.obj)
            pairs.append((t, pre, post))
        release_at = {t - 1 for t, _, _ in pairs}
        keep = set(range(0, n, max(1, SNAP)))
        keep.add(n - 1)
        keep.update(release_at)
        for t in sorted(keep):
            rgb, a = (GREEN, 0.8) if t in release_at else ((0.75, 0.75, 0.75), 0.3)
            self._show_pose(_pose(pos[t], rot[t]), rgb, a, self.static)
        for t, pre, post in pairs:
            if pre is not None:
                self._arm(pre, BLUE, 0.8, self.static)
            if post is not None:
                self._arm(post, RED, 0.8, self.static)
            print(f"release @{t}")

    def _ebm_block(self):
        from new_experiment.common.workspace_bounds import EBM_HARD_BOUNDS, xy_in_bounds

        ok = xy_in_bounds(self.se2_line[:, :2])
        if bool(ok.all()):
            return False
        i = int(np.flatnonzero(~ok)[0])
        b = EBM_HARD_BOUNDS
        xy = self.se2_line[i, :2]
        msg = (
            f"out of EBM  xy=({xy[0]:.3f},{xy[1]:.3f})  "
            f"x[{b['x_min']},{b['x_max']}] y[{b['y_min']},{b['y_max']}]  "
            f"{int((~ok).sum())}/{len(ok)} pts"
        )
        print(msg)
        self.phase = "review"
        self.hud.setText(msg + "   R recapture")
        keys("R recapture", "Q quit")
        return True

    def _do_opt(self):
        if self._ebm_block():
            return
        import torch
        from new_experiment.common.config import load_config
        from new_experiment.core.ebm_bridge import load_calibrated_runtime, load_grasp_features
        from new_experiment.ral_v2.objects import get_object
        from new_experiment.ral_v2.refinement_run import (
            _prepare_task, load_e02_sum_scales, run_trial,
        )

        oid = self.args.wrs_object
        cfg = load_config(DRAG / "new_experiment/configs" / f"experiment_ral_v2_{oid}.yaml")
        spec = get_object(oid)
        fa_rt, h_e, t_e = load_calibrated_runtime(cfg.paths.family_aware_checkpoint, torch.device(cfg.device))
        go_rt, go_h_e, go_t_e = load_calibrated_runtime(
            cfg.paths.grasp_only_checkpoint, torch.device(cfg.device),
        )
        grasp_feat = torch.as_tensor(load_grasp_features(str(spec.grasp_fps40_path)), dtype=torch.float32)
        g_local = {i: self.grasp_by_id[g] for i, g in enumerate(self.subset)}
        env_pack = {
            "robot": self.robot, "obj_cmodel": self.obj,
            "grasp_by_id": g_local, "grasp_ids": list(range(len(self.subset))),
            "fa_rt": fa_rt, "h_e": h_e, "t_e": t_e,
            "go_rt": go_rt, "go_h_e": go_h_e, "go_t_e": go_t_e,
            "grasp_feat_sub": grasp_feat[self.subset],
            "object_radius": float(spec.object_radius),
            "pos0": torch.as_tensor(self.pos0, dtype=torch.float32),
            "rot0": torch.as_tensor(self.rot0, dtype=torch.float32),
            "anytime_pool": None,
        }
        scales = load_e02_sum_scales(oid)
        s_max = float(ESDP_S_MAX)
        print(f"ESDP-CMA  kind={self.kind}  s_max={s_max}")
        prepared = _prepare_task(env_pack, cfg, "cma_j_esdp", self.se2_line, s_max, scales)
        prepared["hard_cap"] = int(self.args.hard_cap)
        out = run_trial(env_pack, prepared, "cma_j_esdp", int(self.args.seed))
        self.final_se2 = np.asarray(out["final_se2"], dtype=np.float64)
        self.cf = float(out["hres"].c_star) if out["hres"].best_path is not None else float("inf")
        print(f"optimized C*={self.cf}  selected={out['selected_id']}")
        self._build_queue(out)
        self.hres = out["hres"]
        self.traces = [("tau0", self.se2_line, self.c0)]
        for s in gen_best_traces(out["soft"]):
            self.traces.append((s["candidate_id"], np.asarray(s["se2"], dtype=np.float64), None))
        self.traces.append((str(out.get("selected_id") or "final"), self.final_se2, self.cf))
        self.trace_i = 0
        self._clear(self.static)
        del fa_rt, go_rt, env_pack, prepared, out
        self._release_cuda("after ESDP")
        self.phase = "c0_arm"
        self.hud.setText(
            f"ESDP {self.kind}  C* {cstar_text(self.c0)}->{cstar_text(self.cf)}  列举 C*=0 ..."
        )
        self._ctrl("status", lines=[
            f"C*: {cstar_text(self.c0)} -> {cstar_text(self.cf)}",
            "列举 C*=0 并检查 home",
        ])

    def _build_queue(self, out):
        seen = set()
        items = []
        if np.isfinite(self.c0):
            items.append(dict(
                cid="tau0", se2=self.se2_line, c_star=float(self.c0), j_pr=0.0,
                mi=self.mi, hres=self.hres, inputs=self.inputs,
            ))
            seen.add("tau0")
        verified = {v["candidate_id"]: v for v in (out.get("verified_anytime") or out.get("verified") or [])}
        for s in out.get("soft") or []:
            if not s.get("eligible", False):
                continue
            cid = str(s["candidate_id"])
            fp = str(s.get("fingerprint") or cid)
            if fp in seen or cid in seen:
                continue
            seen.add(fp)
            seen.add(cid)
            v = verified.get(cid)
            c = float(v["c_star"]) if v is not None else None
            if c is not None and not np.isfinite(c):
                continue
            items.append(dict(
                cid=cid, se2=np.asarray(s["se2"], dtype=np.float64),
                c_star=c, j_pr=float(s["j_pr"]),
                mi=None, hres=None, inputs=None,
            ))
        sel = out.get("selected_id")
        if sel and str(sel) not in seen:
            items.append(dict(
                cid=str(sel), se2=np.asarray(out["final_se2"], dtype=np.float64),
                c_star=self.cf, j_pr=0.0, mi=None, hres=None, inputs=None,
            ))
        known = [x for x in items if x["c_star"] is not None]
        unknown = [x for x in items if x["c_star"] is None]
        known.sort(key=lambda x: (float(x["c_star"]), float(x["j_pr"]), x["cid"]))
        unknown.sort(key=lambda x: (float(x["j_pr"]), x["cid"]))
        self.queue = known + unknown
        self.queue_i = 0
        cnt = {}
        for x in known:
            k = cstar_text(x["c_star"])
            cnt[k] = cnt.get(k, 0) + 1
        self.cstar_summary = "  ".join(f"C*={k}:{cnt[k]}" for k in sorted(cnt, key=float)) + f"  unverified:{len(unknown)}"
        print(f"plan queue {len(self.queue)}  known={len(known)} unknown={len(unknown)}  [{self.cstar_summary}]")

    def _step_gen(self):
        if self.trace_i >= len(self.traces):
            self.phase = "plan_arm"
            return
        cid, se2, c = self.traces[self.trace_i]
        from new_experiment.lib.trajectory.se2_utils import real_pose_seq_from_se2
        pos, _ = real_pose_seq_from_se2(se2, self.pos0, self.rot0)
        t = self.trace_i / max(1, len(self.traces) - 1)
        rgb = self.anim.lerp_rgb(BLUE, GREEN, t)
        last = self.trace_i == len(self.traces) - 1
        self._keep(
            self.anim.attach_path(self.base, pos, float(self.pos0[2]), rgb, 0.95 if last else 0.35, 0.005 if last else 0.002),
            self.static,
        )
        tip = f"opt {self.trace_i}/{len(self.traces) - 1}  {cid}"
        if c is not None:
            tip += f"  C*: {cstar_text(self.c0)}->{cstar_text(c)}"
        self.hud.setText(tip)
        print(f"[opt] {cid}  L={se2.shape[0]}")
        self.trace_i += 1

    def _plan_one(self):
        if self.abort or self.base.inputmgr.keymap.get("q"):
            self.abort = True
            self._cancel_all()
            self.hud.setText("planning aborted   Q quit")
            self.phase = "fail"
            return
        for item in list(self.pending):
            r = self._poll(item)
            if r:
                return
            if r is False:
                self._drop_item(item)
        if len(self.pending) < PLAN_AHEAD and self.queue_i < len(self.queue):
            item = self._prep(self.queue[self.queue_i])
            self.queue_i += 1
            if item is not None:
                self.pending.append(item)
            return
        if self.pending or self.queue_i < len(self.queue):
            return
        self.frames = []
        self.phase = "fail"
        self.hud.setText("no feasible plan   R recapture   Q quit")
        self._ctrl("status", lines=[f"C*: {cstar_text(self.c0)} -> fail", "no feasible plan"])
        keys("R recapture", "Q quit")

    def _prep(self, cand):
        from new_experiment.lib.trajectory.se2_utils import real_pose_seq_from_se2

        print(f"[plan] try {cand['cid']}  C*={cstar_text(cand['c_star'])}  j={cand['j_pr']}")
        self.hud.setText(
            f"planning {self.queue_i + 1}/{len(self.queue)}  {cand['cid']}  "
            f"in flight {len(self.pending)}   Q quit"
        )
        if cand["hres"] is None:
            mi, hres, inputs = self.anim.live_hgdp(
                self.robot, self.obj, self.grasp_by_id, self.subset, cand["se2"],
                self.pos0, self.rot0, required=False,
            )
            cand["mi"], cand["hres"], cand["inputs"] = mi, hres, inputs
            cand["c_star"] = float("inf") if hres.best_path is None else float(hres.c_star)
        if cand["hres"].best_path is None or not np.isfinite(cand["c_star"]):
            print(f"[plan] skip {cand['cid']}  C*=+inf")
            return None
        pos, rot = real_pose_seq_from_se2(cand["se2"], self.pos0, self.rot0)
        seqs = self._make_seqs(cand, pos, rot)
        if not seqs:
            print(f"[plan] {cand['cid']} no IK sequence")
            return None
        self._ensure_pool()
        futs = {}

        def submit(key, args):
            if key not in futs:
                futs[key] = self._mpool.submit(_motion_job, *args)
            return key

        for s in seqs:
            s["keys"] = [submit(k, a) for k, a in s["sw_jobs"]]
            first, last = s["drag_s"][0], s["drag_s"][-1]
            s["hk"] = (
                submit(("w", first["t"], s["modes"][first["t"]]),
                       (self.home_jv, first["jv"], first["pos"], first["rot"])),
                submit(("b", last["t"], s["modes"][last["t"]]),
                       (last["jv"], self.home_jv, last["pos"], last["rot"])),
            )
        print(f"[plan] submit {cand['cid']}  seqs={len(seqs)} unique jobs={len(futs)}", flush=True)
        return dict(cand=cand, pos=pos, rot=rot, seqs=seqs, futs=futs, t0=time.time())

    def _poll(self, item):
        """True: accepted; False: all sequences failed; None: still running."""
        cand, futs = item["cand"], item["futs"]
        alive = False
        died = False
        for s in item["seqs"]:
            if s.get("dead"):
                continue
            rs = [futs[k] for k in s["keys"] + list(s["hk"])]
            if any(r.done() and r.result() is None for r in rs):
                s["dead"] = died = True
                print(f"[plan] {cand['cid']} seq#{s['idx']} fail")
                continue
            if not all(r.done() for r in rs):
                alive = True
                continue
            paths = [futs[k].result() for k in s["keys"]]
            to_work, to_home = [futs[k].result() for k in s["hk"]]
            mid = self.anim._frames(s["drag_s"], list(zip(s["ts"], paths)))
            frames = self._wrap_home(s["drag_s"], mid, to_work, to_home)
            print(f"[plan] {cand['cid']} seq#{s['idx']} ok in {time.time() - item['t0']:.1f}s")
            s["dead"] = True
            self._accept(cand, item, frames, s)
            return True
        if died:
            need = {k for s in item["seqs"] if not s.get("dead") for k in s["keys"] + list(s["hk"])}
            for k, f in futs.items():
                if k not in need:
                    f.cancel()
        if alive:
            return None
        print(f"[plan] motion fail {cand['cid']}  after {time.time() - item['t0']:.1f}s")
        return False

    def _drop_item(self, item):
        for f in item["futs"].values():
            f.cancel()
        self.pending.remove(item)
        cand = item["cand"]
        cand["mi"] = cand["hres"] = cand["inputs"] = None

    def _cancel_all(self):
        for item in self.pending + ([self.cur_item] if self.cur_item else []):
            for f in item["futs"].values():
                f.cancel()
        self.pending = []
        self.cur_item = None

    def _accept(self, cand, item, frames, seq):
        # 其他在跑的候选先取消，放回队列等 M 时再试；当前候选继续算剩下的序列，供 N 用
        for p in reversed([p for p in self.pending if p is not item]):
            for f in p["futs"].values():
                f.cancel()
            self.queue.insert(self.queue_i, p["cand"])
        self.pending = []
        self.cur_item = item
        n_sw = seq["n_sw"]
        pos = item["pos"]
        self.chosen = cand
        self.final_se2 = cand["se2"]
        self.mi, self.hres, self.inputs = cand["mi"], cand["hres"], cand["inputs"]
        self.cf = float(cand["c_star"])
        self.frames = frames
        self.frame_i = 0
        self.paused = False
        self.asked = False
        self._clear(self.static)
        self._keep(self.anim.attach_path(self.base, pos, float(self.pos0[2]), GREEN), self.static)
        self.hud.setText(
            f"play {cand['cid']} seq#{seq['idx']}  C*: {cstar_text(self.c0)}->{cstar_text(self.cf)}  "
            f"rel={n_sw}   N next seq  M next traj  E exec"
        )
        self._ctrl("status", lines=[
            f"C*: {cstar_text(self.c0)} -> {cstar_text(self.cf)}",
            f"{cand['cid']} seq#{seq['idx']}  releases={n_sw}  plan ok",
        ])
        print(f"[plan] ok {cand['cid']} seq#{seq['idx']}  C*={self.cf}  releases={n_sw}  frames={len(frames)}")
        self.phase = "play"
        keys("P pause", "B replay", "N next mode seq", "M next trajectory", "E execute", "R recapture", "Q quit")

    def _ensure_pool(self):
        from concurrent.futures import ProcessPoolExecutor

        if self._mpool is not None:
            return
        n = min(MOTION_WORKERS, os.cpu_count() or MOTION_WORKERS)
        print(f"[plan] motion pool {n} workers", flush=True)
        env = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                               "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                                               "CUDA_VISIBLE_DEVICES")}
        _single_thread_env()
        self._mpool = ProcessPoolExecutor(
            max_workers=n, mp_context=mp.get_context("spawn"),
            initializer=_init_motion_worker, initargs=(self.args.wrs_object,),
        )
        for _ in range(n):
            self._mpool.submit(_warm_job)
        for k, v in env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def _shutdown_pool(self):
        self._cancel_all()
        if self._mpool is None:
            return
        procs = list(self._mpool._processes.values())
        self._mpool.shutdown(wait=False, cancel_futures=True)
        for p in procs:
            p.kill()
        self._mpool = None

    def _make_seqs(self, cand, pos, rot):
        from new_experiment.core.mode_index import action_type

        hres, inputs, mi = cand["hres"], cand["inputs"], cand["mi"]
        path = list(hres.best_path)
        valid = inputs.valid.detach().cpu().numpy()
        drag = inputs.drag_valid.detach().cpu().numpy()
        ordered = [path]
        for modes in enum_mode_seqs(valid, drag, MAX_SEQ, SEQ_EXTRA):
            if modes != path:
                ordered.append(modes)
        rel = [sum(a != b for a, b in zip(m, m[1:])) for m in ordered]
        print(f"[plan] {cand['cid']} mode seqs={len(ordered)}  releases {min(rel)}..{max(rel)}")
        fq = inputs.family_q
        memo = {}

        def at(t, modes):
            u = int(modes[t])
            k = (t, u)
            if k not in memo:
                jv = fq[t, u]
                if np.isnan(jv).any() or not self.robot.are_jnts_in_ranges(jv):
                    memo[k] = None
                else:
                    gid = int(self.subset[mi.grasp_of(u)])
                    memo[k] = dict(
                        grasp=self.grasp_by_id[gid], jv=jv.copy(), pos=pos[t], rot=rot[t],
                        gid=gid, fid=int(mi.family_of(u)), t=int(t),
                    )
            return memo[k]

        seqs = []
        for modes in ordered:
            ts, acts, sw_jobs = [], [], []
            bad = False
            base = [at(t, modes) for t in range(len(modes))]
            lifted = None if any(b is None for b in base) else lift_runs(
                modes, np.stack([b["jv"] for b in base]), self.robot.jnt_ranges)
            if lifted is None:
                continue
            smp = [dict(b, jv=lifted[t]) for t, b in enumerate(base)]
            for t in range(1, len(modes)):
                act = action_type(mi, modes[t - 1], modes[t])
                if act not in ("regrasp", "ik_switch"):
                    continue
                pre, post = smp[t - 1], smp[t]
                if pre is None or post is None:
                    bad = True
                    break
                ts.append(t)
                acts.append(act)
                sw_jobs.append((
                    ("s", t, int(modes[t - 1]), int(modes[t])),
                    (
                        np.asarray(pre["jv"], dtype=np.float64),
                        np.asarray(post["jv"], dtype=np.float64),
                        np.asarray(post["pos"], dtype=np.float64),
                        np.asarray(post["rot"], dtype=np.float64),
                    ),
                ))
            if bad:
                continue
            drag_s = smp
            seqs.append(dict(
                idx=len(seqs), modes=modes, n_sw=len(ts), ts=ts, acts=acts,
                drag_s=drag_s, sw_jobs=sw_jobs,
            ))
        return seqs

    def _path_frames(self, jvs, pos, rot, rgb0, rgb1):
        n = max(1, len(jvs) - 1)
        return [
            ("switch", jv, self.anim.lerp_rgb(rgb0, rgb1, k / n), pos, rot)
            for k, jv in enumerate(jvs)
        ]

    def _wrap_home(self, drag_s, mid, to_work, to_home):
        first, last = drag_s[0], drag_s[-1]
        print(f"[plan] home->{len(to_work)}  work  {len(to_home)}<-home")
        return (
            self._path_frames(to_work, first["pos"], first["rot"], GRAY, BLUE)
            + list(mid)
            + self._path_frames(to_home, last["pos"], last["rot"], RED, GRAY)
        )

    def _play(self):
        if not self.frames:
            return
        if self.home_arm is not None:
            self.home_arm.detach()
            self.home_arm = None
        self._clear(self.dyn)
        fr = self.frames[self.frame_i]
        if fr[0] == "drag":
            _, s, rgb = fr
            self._keep(self.anim.mesh_obj(self.obj, s["pos"], s["rot"], rgb or (0.75, 0.75, 0.75), 0.85), self.dyn)
            self._keep(self.anim.mesh_robot(self.robot, s["jv"], s["grasp"].ee_values), self.dyn)
            if getattr(s["grasp"], "ac_pos", None) is not None:
                self._keep(self.anim.mesh_grip(self.gripper, s["grasp"], s["pos"], s["rot"]), self.dyn)
        else:
            from regrasp_ik_switch_motion_visulization import OPEN_JAW
            _, jv, _, pos, rot = fr
            self._keep(self.anim.mesh_obj(self.obj, pos, rot), self.dyn)
            self._keep(self.anim.mesh_robot(self.robot, jv, OPEN_JAW), self.dyn)
        self.frame_i = (self.frame_i + 1) % len(self.frames)

    def _collect_c0(self):
        """优化后的拖拽轨迹上，列出 C*=0 序列，并检查 home_conf 来回。"""
        import torch
        from new_experiment.lib.trajectory.se2_utils import real_pose_seq_from_se2

        anim = self.anim
        se2 = np.asarray(self.final_se2, dtype=np.float64)
        pos, rot = real_pose_seq_from_se2(se2, self.pos0, self.rot0)
        mi, _, inputs = anim.live_hgdp(
            self.robot, self.obj, self.grasp_by_id, self.subset, se2,
            torch.as_tensor(self.pos0, dtype=torch.float32),
            torch.as_tensor(self.rot0, dtype=torch.float32),
            required=False,
        )
        valid = inputs.valid.detach().cpu().numpy()
        drag = inputs.drag_valid.detach().cpu().numpy()
        surface = anim._surface_grasp_ids(self.obj, self.grasp_by_id)
        valid, drag = anim._mask_surface(valid, drag, mi, self.subset, surface)
        rows = anim._zero_release_rows(valid, drag)
        print(f"HG-DP 得到 C*=0 序列 {len(rows)} 条，检查 home_conf 来回，凑够 {N_C0} 条即停")
        home = np.asarray(self.home_jv, dtype=np.float64)
        saved = []
        checked = 0
        for i, (_, _, _, modes) in enumerate(rows):
            checked = i + 1
            text = anim._seq_text(modes, mi, self.subset)
            drag_s = anim._ik_seq(
                modes, mi, self.subset, self.grasp_by_id, pos, rot, self.robot, self.obj,
            )
            if len(drag_s) != len(pos):
                print(f"  [{i}] {text}  IK 不完整")
                continue
            print(f"  [{i}] {text}  检查 home")
            to = anim._home_transit(
                self.robot, self.obj, home, drag_s[0]["jv"],
                drag_s[0]["pos"], drag_s[0]["rot"], False,
            )
            back = anim._home_transit(
                self.robot, self.obj, drag_s[-1]["jv"], home,
                drag_s[-1]["pos"], drag_s[-1]["rot"], True,
            )
            if not to or not back:
                print(f"  [{i}] home 来回失败")
                continue
            frames = (
                anim._home_frames(to, drag_s[0]["pos"], drag_s[0]["rot"])
                + anim._frames(drag_s, [])
                + anim._home_frames(back, drag_s[-1]["pos"], drag_s[-1]["rot"])
            )
            saved.append({"frames": frames, "text": text})
            print(f"  [{i}] home 来回可行  frames={len(frames)}  {len(saved)}/{N_C0}")
            if len(saved) >= N_C0:
                break
        self.saved = saved
        self.saved_i = 0
        msg = f"这对位姿可行的 C*=0：{len(saved)} 条，检查了 {checked}/{len(rows)}"
        print(msg)
        self._ctrl("status", lines=[
            f"{self.kind}  C* {cstar_text(self.c0)}->{cstar_text(self.cf)}",
            msg,
        ])
        if not saved:
            self.phase = "fail"
            self.hud.setText(msg + "   X 重采   Q 退出")
            keys("X redo goal+init", "Q quit")
            return
        self._show_saved()

    def _show_saved(self):
        row = self.saved[self.saved_i]
        self.frames = row["frames"]
        self.frame_i = 0
        self.paused = False
        self.executing = False
        n = len(self.saved)
        drag = []
        for fr in self.frames:
            if fr[0] != "drag":
                continue
            s = fr[1]
            drag.append(s["pos"])
        pos = np.asarray(drag, np.float64)
        self._clear(self.static)
        self._clear(self.dyn)
        self._keep(self.anim.attach_path(self.base, pos, float(pos[0, 2]), GREEN), self.static)
        self.hud.setText(
            f"可行 C*=0  {self.saved_i + 1}/{n}  {row['text']}   "
            f"N/右键 下一条  空格暂停  回车执行  Q退出"
        )
        print(f"播放 {self.saved_i + 1}/{n}  {row['text']}")
        self.phase = "play"

    def load_plan(self, name):
        from types import SimpleNamespace
        path = Path(__file__).resolve().parent / "saved_home_plans" / f"{name}.npz"
        if not path.is_file():
            raise SystemExit(f"没有 {path}，先跑 save_preset_home_plans.py")
        z = np.load(path, allow_pickle=True)
        n = int(z["n"])
        seqs = []
        for i in range(n):
            jv, jaw = z[f"jv{i}"], z[f"jaw{i}"]
            pos, rot, tag = z[f"pos{i}"], z[f"rot{i}"], z[f"tag{i}"]
            frames = []
            for t in range(len(jv)):
                if int(tag[t]) == 0:
                    frames.append((
                        "drag",
                        {
                            "jv": jv[t], "pos": pos[t], "rot": rot[t],
                            "grasp": SimpleNamespace(ee_values=float(jaw[t])),
                        },
                        None,
                    ))
                else:
                    frames.append(("switch", jv[t], None, pos[t], rot[t]))
            seqs.append({"frames": frames, "text": str(z["texts"][i])})
        self.saved = seqs
        self.saved_i = 0
        self.final_se2 = np.asarray(z["final_se2"], np.float64)
        self.pos0 = np.asarray(z["init_xyz"], np.float64)
        self.rot0 = np.eye(3)
        init_se2 = np.asarray(z["init_se2"], float)
        goal_se2 = np.asarray(z["goal_se2"], float)
        init_xyz = np.asarray(z["init_xyz"], float)
        goal_xyz = np.asarray(z["goal_xyz"], float)
        print(
            f"{name}  可行 C*=0 {n} 条\n"
            f"init  se2=({init_se2[0]:.4f}, {init_se2[1]:.4f}, {init_se2[2]:.4f})"
            f"  xyz=({init_xyz[0]:.4f}, {init_xyz[1]:.4f}, {init_xyz[2]:.4f})\n"
            f"goal  se2=({goal_se2[0]:.4f}, {goal_se2[1]:.4f}, {goal_se2[2]:.4f})"
            f"  xyz=({goal_xyz[0]:.4f}, {goal_xyz[1]:.4f}, {goal_xyz[2]:.4f})"
        )
        if not seqs:
            raise SystemExit(f"{name} 没有存下可行轨迹")
        self._show_saved()

    def _start_execute(self):
        if self.executing or not self.frames:
            return
        self.executing = True
        self.exec_pause = False
        self.paused = True
        self._shutdown_pool()
        print("execute on robot，空格暂停，再按空格继续")
        self.hud.setText("执行中  空格暂停")
        frames = list(self.frames)
        home_jv = np.asarray(self.home_jv, dtype=np.float64).copy()
        speed = self.args.speed

        def work():
            self._ctrl("status", lines=["executing on robot"])
            execute_frames(frames, home_jv, speed=speed, pause=lambda: self.exec_pause)
            self.exec_note = "执行完成。摆回 init 后按 E 再执行，N 换一条"
            self._ctrl("status", lines=[self.exec_note])
            self.executing = False

        threading.Thread(target=work, daemon=True).start()

    def _take_msg(self):
        if self.inbox.empty():
            return None
        return self.inbox.get_nowait()

    def _quit(self, task):
        self._shutdown_pool()
        self._ctrl("done")
        self.base.taskMgr.stop()
        return task.done

    def tick(self, task):
        if getattr(self.args, "preset", "") and self.phase == "play":
            self._poll_play_keys()
        if self._hit("c"):
            save_wrs_cam(self.base)
        if self._hit("x") and not getattr(self.args, "preset", ""):
            self._restart()
            return task.cont
        if self.phase != "wait" and self._hit("r") and not getattr(self.args, "preset", ""):
            self._restart(keep_goal=self.phase == "review" and self.kind == "no-release")
            return task.cont
        if self.phase != "wait" and self._hit("q"):
            return self._quit(task)
        if self.phase == "wait":
            self._hit("r")
            if self._hit("q"):
                return self._quit(task)
            live = None
            while True:
                msg = self._take_msg()
                if msg is None:
                    break
                if msg["event"] == "quit":
                    return self._quit(task)
                pose = np.asarray(msg["pose"], dtype=np.float64)
                if msg["event"] == "live":
                    live = pose
                else:
                    self._capture(msg["event"], pose)
            if live is not None and self.phase == "wait":
                self._move_live(live)
                self.hud.setText("tracking GOAL" if self.goal_base is None else "tracking INIT")
            return task.cont
        if self.phase == "review":
            if self._hit("a"):
                if self.kind == "repair":
                    if not self._ebm_block():
                        self.phase = "opt_arm"
                else:
                    self.queue = [dict(
                        cid="tau0", se2=self.se2_line, c_star=0.0, j_pr=0.0,
                        mi=self.mi, hres=self.hres, inputs=self.inputs,
                    )]
                    self.queue_i = 0
                    self.phase = "plan_arm"
            return task.cont
        if self.phase == "hgdp_arm":
            self.phase = "hgdp"
            return task.cont
        if self.phase == "hgdp":
            self._do_hgdp()
            return task.cont
        if self.phase == "opt_arm":
            self.hud.setText(f"{self.kind}  ESDP-CMA ...")
            self.phase = "opt"
            return task.cont
        if self.phase == "opt":
            self._do_opt()
            return task.cont
        if self.phase == "c0_arm":
            self.hud.setText("列举 C*=0，并检查 home_conf 来回 ...")
            self.phase = "c0"
            return task.cont
        if self.phase == "c0":
            self._collect_c0()
            return task.cont
        if self.phase == "gens":
            if self._hit("q"):
                self.abort = True
                return self._quit(task)
            if task.time - self._t < 0.45:
                return task.cont
            self._t = task.time
            self._step_gen()
            return task.cont
        if self.phase == "plan_arm":
            self.hud.setText("planning ...")
            self.phase = "plan"
            return task.cont
        if self.phase == "plan":
            if self._hit("q"):
                self.abort = True
                self.hud.setText("planning aborted   Q quit")
                self.phase = "fail"
                return task.cont
            self._plan_one()
            return task.cont
        if self.phase == "fail":
            return task.cont
        if self.phase == "seq":
            if self._hit("m"):
                return self._next_traj(task)
            r = self._poll(self.cur_item)
            if r is False:
                self.cur_item = None
                self.phase = "play"
                self.hud.setText("no more mode sequences on this trajectory   M next trajectory")
                keys("M next trajectory", "B replay", "E execute", "R recapture", "Q quit")
            return task.cont
        if self.phase == "play":
            if self.exec_note:
                self.hud.setText(self.exec_note)
                self.exec_note = None
                self.paused = False
            if self._hit("p"):
                if self.executing:
                    self.exec_pause = not self.exec_pause
                    print("执行暂停" if self.exec_pause else "执行继续")
                    self.hud.setText("执行已暂停  空格继续" if self.exec_pause else "执行中  空格暂停")
                else:
                    self.paused = not self.paused
                    print("暂停" if self.paused else "继续")
            if self._hit("b"):
                self.frame_i = 0
                self.paused = False
            if self._hit("n") and self.saved:
                self.saved_i = (self.saved_i + 1) % len(self.saved)
                self._show_saved()
                return task.cont
            if self.executing:
                return task.cont
            if self._hit("e"):
                self._start_execute()
            if self.paused:
                return task.cont
            if task.time - self._t < 0.04:
                return task.cont
            self._t = task.time
            self._play()
        return task.cont

    def _next_traj(self, task):
        if self.cur_item is not None:
            for f in self.cur_item["futs"].values():
                f.cancel()
            self.cur_item = None
        self.paused = False
        self.asked = False
        self._clear(self.dyn)
        self.phase = "plan_arm"
        self.hud.setText("next trajectory candidate ...")
        return task.cont

    def run(self):
        if getattr(self.args, "preset", ""):
            from panda3d.core import WindowProperties
            props = WindowProperties()
            props.setTitle("点这个窗口再按键  B重播 N下一条 P暂停 E执行 Q退出")
            self.base.win.requestProperties(props)
            print("点击 WRS 窗口后再按。中文输入法已关掉。", flush=True)
            keys("N 或右键 下一条", "B 重播", "空格 暂停", "回车 执行", "Q 退出")
        else:
            keys("S record GOAL", "R remask", "X redo goal/init", "C save cam", "Q quit")
        self.base.run()


def _pose(pos, rot):
    t = np.eye(4)
    t[:3, 3] = np.asarray(pos, dtype=np.float64)
    t[:3, :3] = np.asarray(rot, dtype=np.float64)
    return t


DEMO_DATA = Path(__file__).resolve().parent / "demo_data"
WRS_NAME = {"pentagon": "big_screwer"}


def _parser():
    parser = argparse.ArgumentParser()
    names = sorted(p.name for p in DEMO_DATA.iterdir() if p.is_dir())
    parser.add_argument("--preset", default="", help="播放 saved_home_plans 里的预设，例如 c1_bt_repair")
    parser.add_argument("--object", choices=names, default="bottle")
    parser.add_argument("--mesh_file", type=str, default="", help="default: demo_data/<object>/textured_mesh_<object>.obj")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--znear", type=float, default=0.28)
    parser.add_argument("--zfar", type=float, default=2.0)
    parser.add_argument("--est_refine_iter", type=int, default=3)
    parser.add_argument("--n_hypo", type=int, default=0, help="0 = use all rotation hypotheses")
    parser.add_argument("--track_refine_iter", type=int, default=2)
    parser.add_argument("--debug", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hard_cap", type=int, default=10, help="HG-DP verifies after ESDP shortlist")
    parser.add_argument("--speed", type=int, default=15)
    parser.add_argument("--wrs-side", action="store_true")
    parser.add_argument("--ctrl-fd", type=int, default=-1)
    args = parser.parse_args()
    if args.preset:
        anim = _load_anim()
        pr = {**anim.C0_PAIRS, **anim.C1_PAIRS}.get(args.preset)
        if pr is None:
            raise SystemExit(f"未知预设 {args.preset}")
        args.object = "pentagon" if pr["object"] == "big_screwer" else pr["object"]
        args.wrs_object = pr["object"]
    if not args.mesh_file:
        args.mesh_file = str(DEMO_DATA / args.object / f"textured_mesh_{args.object}.obj")
    if not getattr(args, "wrs_object", ""):
        args.wrs_object = WRS_NAME.get(args.object, args.object)
    return args


_MW = {}


OPEN_JAW_W = 0.104      # WRSGripper3 全开宽度，与 regrasp_ik_switch_motion_visulization.OPEN_JAW 一致


def _single_thread_env():
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""


def _init_motion_worker(oid):
    import scipy.spatial
    import wrs.modeling.collision_model as mcm
    import wrs.motion.primitives.approach_depart_planner as adp
    import wrs.motion.probabilistic.rrt as rrt
    from new_experiment.ral_v2.objects import get_object
    from wrs.HuGroup_Qin.robot_sim.nova2_wrsv3gripper_drag_env_with_wall import nova2_gripper_v3

    def nearest(self, roadmap, new_conf):
        nodes = dict(roadmap.nodes(data="conf"))
        keys = list(nodes.keys())
        _, i = scipy.spatial.cKDTree(list(nodes.values())).query(new_conf, k=1, workers=1)
        return keys[i]

    rrt.RRT._get_nearest_nid = nearest
    robot = nova2_gripper_v3(enable_cc=True)
    _MW["robot"] = robot
    _MW["obj"] = mcm.CollisionModel(initor=str(get_object(oid).mesh_path))
    _MW["planner"] = adp.ADPlanner(robot)


def _warm_job():
    return os.getpid()


def _ee_extcd(robot, on):
    ids = robot.cc.dynamic_ext_list
    if on:
        robot.cc.enable_extcd_by_id_list(id_list=ids, type="from")
    else:
        robot.cc.disable_extcd_by_id_list(id_list=ids, type="from")


def _release_motion(robot, planner, start_jv, goal_jv, obj):
    """linear depart -> RRT -> linear approach. 返回 (path, timed_out)。"""
    _ee_extcd(robot, False)
    dep = planner.gen_linear_depart_from_given_conf(
        start_jnt_values=start_jv, distance=0.07, ee_values=OPEN_JAW_W, obstacle_list=[obj],
    )
    app = None if dep is None else planner.gen_linear_approach_to_given_conf(
        goal_jnt_values=goal_jv, distance=0.07, ee_values=OPEN_JAW_W, obstacle_list=[obj],
    )
    s, g = (start_jv, goal_jv) if app is None else (dep.jv_list[-1], app.jv_list[0])
    ee_bk = robot.get_ee_values()
    robot.change_ee_values(ee_values=OPEN_JAW_W)
    _ee_extcd(robot, True)
    t0 = time.time()
    transit = planner.rrtc_planner.plan(
        start_conf=s, goal_conf=g, obstacle_list=[obj], ext_dist=0.1, max_time=RRT_TIME,
    )
    dt = time.time() - t0
    _ee_extcd(robot, False)
    robot.change_ee_values(ee_values=ee_bk)
    if transit is None:
        return None, dt >= RRT_TIME * 0.9
    mid = list(transit.jv_list)
    return (mid if app is None else dep.jv_list + mid + app.jv_list), False


def _motion_job(start_jv, goal_jv, pos, rot):
    robot, planner = _MW["robot"], _MW["planner"]
    obj = _MW["obj"].copy()
    obj.pos = np.asarray(pos, dtype=np.float64).copy()
    obj.rotmat = np.asarray(rot, dtype=np.float64).copy()
    start_jv = np.asarray(start_jv, dtype=np.float64)
    goal_jv = np.asarray(goal_jv, dtype=np.float64)
    for _ in range(RRT_TRIES):
        path, timed_out = _release_motion(robot, planner, start_jv, goal_jv, obj)
        if path is not None:
            return path
        if not timed_out:
            return None
    return None


def _pdeathsig():
    import ctypes
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "prctl PR_SET_PDEATHSIG")
    if os.getppid() == 1:
        os._exit(137)


def _kill_proc(proc):
    if proc is None or proc.poll() is not None:
        return
    os.killpg(proc.pid, signal.SIGKILL)
    proc.wait()


def _send(proc, event, pose=None, **kw):
    msg = {"event": event, **kw}
    if pose is not None:
        msg["pose"] = np.asarray(pose, dtype=np.float64).tolist()
    proc.stdin.write(json.dumps(msg) + "\n")
    proc.stdin.flush()


def _spawn_wrs(args):
    if not WRS_PYTHON.is_file():
        raise RuntimeError(f"WRS python not found: {WRS_PYTHON}")
    r_fd, w_fd = os.pipe()
    os.set_inheritable(w_fd, True)
    cmd = [
        str(WRS_PYTHON), os.path.abspath(__file__), "--wrs-side",
        "--object", args.object, "--seed", str(args.seed),
        "--hard_cap", str(args.hard_cap), "--speed", str(args.speed),
        "--ctrl-fd", str(w_fd),
    ]
    print("start WRS:", " ".join(cmd))
    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, text=True, bufsize=1, pass_fds=(w_fd,),
        start_new_session=True, preexec_fn=_pdeathsig,
    )
    os.close(w_fd)
    return proc, r_fd


def _run_wrs_side(args):
    def _die(*_):
        print("WRS stop", flush=True)
        os._exit(130)

    _pdeathsig()
    signal.signal(signal.SIGINT, _die)
    signal.signal(signal.SIGTERM, _die)
    from new_experiment.common.workspace_bounds import EBM_HARD_BOUNDS
    from new_experiment.ral_v2.attach_full40_masks import _load_robot_and_object
    from new_experiment.ral_v2.grasp_manifest import load_grasp_manifest

    EBM_HARD_BOUNDS["y_min"] = 0.0
    print(
        f"demo workspace  x[{EBM_HARD_BOUNDS['x_min']},{EBM_HARD_BOUNDS['x_max']}]  "
        f"y[{EBM_HARD_BOUNDS['y_min']},{EBM_HARD_BOUNDS['y_max']}]"
    )

    ctrl_out = None if args.ctrl_fd < 0 else os.fdopen(args.ctrl_fd, "w", buffering=1)
    robot, obj, grasp_by_id, _, fs_poses, _ = _load_robot_and_object(args.wrs_object)
    subset = list(load_grasp_manifest(args.wrs_object)["G20_indices"])
    print(f"stable placements: {len(fs_poses)}")
    demo = Demo(args, robot, obj, grasp_by_id, subset, ctrl_out=ctrl_out, fs_poses=fs_poses)

    def _read():
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            msg = json.loads(line)
            if msg["event"] == "key":
                demo.key_down[msg["key"]] = True
            else:
                demo.inbox.put(msg)

    threading.Thread(target=_read, daemon=True).start()
    print("WRS ready. Waiting for goal, then init.")
    demo.run()


def _run_camera(args, proc, ctrl_fd):
    global MESH_OFFSET, TO_ORIGIN, MESH_POSE_OVERRIDE, YAWFIX_DISABLED

    _on_die = []

    def _die(*_):
        print("Ctrl+C", flush=True)
        for fn in _on_die:
            fn()
        _kill_proc(proc)
        os._exit(130)

    signal.signal(signal.SIGINT, _die)
    signal.signal(signal.SIGTERM, _die)
    MESH_OFFSET = load_mesh_offset(args.object)
    MESH_POSE_OVERRIDE = load_mesh_pose_override(args.object)
    YAWFIX_DISABLED = (Path(__file__).resolve().parent / "demo_data" / args.object / "no_yawfix").exists()
    if YAWFIX_DISABLED:
        print("[yawfix] disabled by no_yawfix", flush=True)
    print("loading models...")
    import estimater
    import nvdiffrast.torch as dr
    import trimesh
    estimater.set_logging_format()
    estimater.set_seed(0)
    mesh = trimesh.load(args.mesh_file)
    to_origin, extents = trimesh.bounds.oriented_bounds(mesh)
    TO_ORIGIN = np.asarray(to_origin, dtype=np.float64)
    bbox = np.stack([-extents / 2, extents / 2], axis=0).reshape(2, 3)
    est = scorer = refiner = glctx = None
    n_hypo = 0

    def load_fp():
        nonlocal est, scorer, refiner, glctx, n_hypo
        if est is not None:
            return
        print("loading FoundationPose...", flush=True)
        t0 = time.time()
        scorer = estimater.ScorePredictor()
        refiner = estimater.PoseRefinePredictor()
        glctx = dr.RasterizeCudaContext()
        est = estimater.FoundationPose(
            model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh,
            scorer=scorer, refiner=refiner, debug=args.debug, glctx=glctx,
        )
        n_hypo = int(est.rot_grid.shape[0])
        if 0 < args.n_hypo < n_hypo:
            idx = np.linspace(0, n_hypo - 1, args.n_hypo).astype(int)
            est.rot_grid = est.rot_grid[idx]
            n_hypo = int(est.rot_grid.shape[0])
        print(f"models ready {time.time() - t0:.1f}s", flush=True)

    def release_fp():
        nonlocal est, scorer, refiner, glctx
        if est is None:
            return
        est = scorer = refiner = glctx = None
        import gc
        import torch
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info()
        print(f"FoundationPose off GPU  free {free / 1e9:.2f}/{total / 1e9:.2f} GB", flush=True)

    load_fp()
    import logging
    logging.getLogger().setLevel(logging.WARNING)

    ctx = rs.context()
    devices = list(ctx.query_devices())
    if not devices:
        raise RuntimeError("No RealSense device found")
    device = devices[0]
    print("camera:", device.get_info(rs.camera_info.name), device.get_info(rs.camera_info.serial_number))
    pipeline = rs.pipeline()
    cfg = rs.config()
    cfg.enable_device(device.get_info(rs.camera_info.serial_number))
    cfg.enable_stream(rs.stream.depth, args.width, args.height, rs.format.z16, args.fps)
    cfg.enable_stream(rs.stream.color, args.width, args.height, rs.format.rgb8, args.fps)
    profile = pipeline.start(cfg)
    depth_sensor = profile.get_device().first_depth_sensor()
    align = rs.align(rs.stream.color)
    depth_filters = make_depth_filters()
    depth_scale = depth_sensor.get_depth_scale()
    intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    K = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]])

    def get_rgbd():
        while True:
            frames = align.process(pipeline.wait_for_frames(10000))
            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()
            if color_frame and depth_frame:
                depth_frame = filter_depth(depth_frame, depth_filters)
                color = np.asanyarray(color_frame.get_data())
                depth = np.asanyarray(depth_frame.get_data()).astype(np.float32) * depth_scale
                depth[(depth < args.znear) | (depth >= args.zfar)] = 0
                return color, depth

    ctrl_q = queue.Queue()

    def _read_ctrl():
        f = os.fdopen(ctrl_fd, "r")
        for line in f:
            line = line.strip()
            if line:
                ctrl_q.put(json.loads(line))

    threading.Thread(target=_read_ctrl, daemon=True).start()

    def drain_ctrl():
        evs = []
        while not ctrl_q.empty():
            evs.append(ctrl_q.get_nowait())
        return evs

    for _ in range(30):
        get_rgbd()
    color, depth = get_rgbd()
    mask = draw_polygon_mask(color)
    valid = mask & (depth > args.znear)
    if valid.sum() < 200:
        print(f"warning: mask 内有效深度点太少 ({valid.sum()})")
    print(f"registering {n_hypo} poses, iter={args.est_refine_iter} ...", flush=True)
    t_reg = time.time()
    pose_cam = est.register(K=K, rgb=color, depth=depth, ob_mask=mask, iteration=args.est_refine_iter)
    print(f"register done {time.time() - t_reg:.1f}s", flush=True)
    if MESH_POSE_OVERRIDE is not None and not YAWFIX_DISABLED:
        pose_cam = refine_yaw_after_register(est, estimater, K, color, depth, mask, pose_cam, refine_iter=args.track_refine_iter)
    _send(proc, "live", pose_in_base(pose_cam))
    goal = None
    hold = False
    need_remask = False
    last_bgr = None
    last_lines = ["waiting WRS"]

    def remask():
        load_fp()
        color, depth = get_rgbd()
        mask = draw_polygon_mask(color)
        print(f"registering {n_hypo} poses, iter={args.est_refine_iter} ...", flush=True)
        t_reg = time.time()
        pose = est.register(K=K, rgb=color, depth=depth, ob_mask=mask, iteration=args.est_refine_iter)
        print(f"register done {time.time() - t_reg:.1f}s", flush=True)
        if MESH_POSE_OVERRIDE is not None and not YAWFIX_DISABLED:
            pose = refine_yaw_after_register(est, estimater, K, color, depth, mask, pose, refine_iter=args.track_refine_iter)
        _send(proc, "live", pose_in_base(pose))

    cv2.namedWindow("track")
    top_right("track", args.width)
    term_keys = queue.Queue()
    term_fd = sys.stdin.fileno()
    term_old = None
    if os.isatty(term_fd):
        import termios
        import tty
        term_old = termios.tcgetattr(term_fd)
        tty.setcbreak(term_fd)

        def _read_term():
            while True:
                ch = os.read(term_fd, 1)
                if not ch:
                    break
                term_keys.put(ch[0])

        threading.Thread(target=_read_term, daemon=True).start()

    def _restore_term():
        if term_old is not None:
            termios.tcsetattr(term_fd, termios.TCSADRAIN, term_old)

    _on_die.append(_restore_term)

    def next_key(wait_ms):
        key = cv2.waitKey(wait_ms)
        if key == -1 and not term_keys.empty():
            return term_keys.get_nowait()
        if key == -1:
            return -1
        return key & 0xFF

    keys("S record GOAL", "R remask", "Q quit")
    while True:
        signal.signal(signal.SIGINT, _die)
        if proc.poll() is not None:
            break
        for ev in drain_ctrl():
            if ev["event"] == "restart":
                need_remask = hold
                hold = False
                if not ev.get("keep_goal"):
                    goal = None
                print("camera restart: record init" if goal is not None else "camera restart: record goal then init")
                keys("S record INIT" if goal is not None else "S record GOAL", "R remask", "Q quit")
            elif ev["event"] == "status":
                last_lines = list(ev.get("lines") or [ev.get("text", "")])
            elif ev["event"] == "done":
                last_lines = list(ev.get("lines") or last_lines)
                hold = True
                release_fp()
        if need_remask:
            need_remask = False
            print("object may have moved: draw the mask again", flush=True)
            remask()
            continue
        if hold:
            show = last_bgr if last_bgr is not None else np.zeros((args.height, args.width, 3), np.uint8)
            cv2.imshow("track", show)
            key = next_key(30)
            signal.signal(signal.SIGINT, _die)
            if key in (ord("q"), ord("Q")):
                _send(proc, "quit")
                break
            k = chr(key).lower() if 0 < key < 128 else ""
            if k and k in "apnrecxbm":
                _send(proc, "key", key=k)
            continue
        color, depth = get_rgbd()
        pose_cam = est.track_one(rgb=color, depth=depth, K=K, iteration=args.track_refine_iter)
        obj_cam = mesh_pose_cam(pose_cam)
        _send(proc, "live", T_BASE_CAM @ obj_cam)
        center = pose_cam @ np.linalg.inv(to_origin)
        vis = estimater.draw_posed_3d_box(K, img=color, ob_in_cam=center, bbox=bbox)
        vis = estimater.draw_xyz_axis(
            vis, ob_in_cam=obj_cam, scale=0.1, K=K, thickness=3, transparency=0, is_input_rgb=True,
        )
        show = vis[..., ::-1].copy()
        cv2.imshow("track", show)
        last_bgr = show
        key = next_key(1)
        signal.signal(signal.SIGINT, _die)
        if key in (ord("q"), ord("Q")):
            _send(proc, "quit")
            break
        if key in (ord("c"), ord("C")):
            _send(proc, "key", key="c")
        if key in (ord("x"), ord("X")):
            _send(proc, "key", key="x")
        if key in (ord("r"), ord("R")):
            remask()
            keys("S record INIT" if goal is not None else "S record GOAL", "R remask", "Q quit")
        if key in (ord("s"), ord("S")):
            base_pose = T_BASE_CAM @ obj_cam
            if goal is None:
                goal = base_pose
                _send(proc, "goal", base_pose)
                print("goal sent", base_pose[:3, 3])
                keys("S record INIT", "R remask", "Q quit")
            else:
                _send(proc, "init", base_pose)
                print("init sent", base_pose[:3, 3])
                last_lines = ["init sent  waiting HG-DP"]
                keys("wait WRS", "Q quit")
                hold = True
                release_fp()
    _restore_term()
    cv2.destroyAllWindows()
    pipeline.stop()
    _kill_proc(proc)


def _run_saved(args):
    from new_experiment.ral_v2.attach_full40_masks import _load_robot_and_object
    from new_experiment.ral_v2.grasp_manifest import load_grasp_manifest

    robot, obj, grasp_by_id, _, fs_poses, _ = _load_robot_and_object(args.wrs_object)
    subset = list(load_grasp_manifest(args.wrs_object)["G20_indices"])
    demo = Demo(args, robot, obj, grasp_by_id, subset, fs_poses=fs_poses)
    demo.load_plan(args.preset)
    demo.run()


def main():
    args = _parser()
    if args.preset:
        _run_saved(args)
        return
    if args.wrs_side:
        _run_wrs_side(args)
        return
    proc, ctrl_fd = _spawn_wrs(args)
    _run_camera(args, proc, ctrl_fd)


if __name__ == "__main__":
    main()
