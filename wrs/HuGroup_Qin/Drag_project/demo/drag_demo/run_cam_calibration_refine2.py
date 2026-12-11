import os
import sys
from itertools import permutations, product
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs

WRS_ROOT = Path("/home/lqin/Desktop/wrs")
DRAG = WRS_ROOT / "wrs/HuGroup_Qin/Drag_project"
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(WRS_ROOT), str(DRAG), str(DRAG / "demo/FoundationPose")]

T_INIT_PATH = HERE / "T_base_cam.npy"
OUT_PATH = HERE / "T_base_cam_refined2.npy"
CORR2_PATH = HERE / "T_cam_corr2.npy"
MESH_PATH = HERE / "demo_data/bottle/textured_mesh_bottle.obj"
OFFSET_PATH = HERE / "demo_data/bottle/offset_trans.txt"

# 原点已知。轴只吸到观测最近的世界轴，不按口头约定硬转 90°。
P_TARGET = np.array([0.0, 0.06, 0.03], dtype=np.float64)
AX_NAME = ("+x", "-x", "+y", "-y", "+z", "-z")
AX_VEC = np.array([
    [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
], dtype=np.float64)
N_FRAMES = 10
WIDTH, HEIGHT, FPS = 640, 480, 30
ZNEAR, ZFAR = 0.28, 2.0
EST_ITER, TRACK_ITER = 3, 2
OUTLIER_ROT_DEG, OUTLIER_Z_M = 8.0, 0.02


def draw_polygon_mask(color):
    pts, vis = [], color.copy()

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
        tip = "ENTER confirm (>=3 pts)" if len(pts) >= 3 else f"click pts ({len(pts)}/3)"
        show = vis[..., ::-1].copy()
        cv2.putText(show, tip, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("mask", show)

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            pts.append((x, y))
            redraw()

    cv2.namedWindow("mask")
    cv2.setMouseCallback("mask", on_mouse)
    redraw()
    while True:
        key = cv2.waitKey(10) & 0xFF
        if key == 13 and len(pts) >= 3:
            break
        if key == ord("c"):
            pts.clear()
            redraw()
    mask = np.zeros(color.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.asarray(pts, np.int32)], 1)
    cv2.destroyWindow("mask")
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


def rot_deg(Ra, Rb):
    c = np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1.0, 1.0)
    return float(np.degrees(np.arccos(c)))


def mesh_T(pose_fp, to_origin, offset):
    trans = np.eye(4)
    trans[:3, 3] = offset
    return np.asarray(pose_fp, dtype=np.float64) @ np.linalg.inv(to_origin) @ trans


def legal_R():
    out = []
    for perm in permutations(range(3)):
        for signs in product((-1.0, 1.0), repeat=3):
            M = np.zeros((3, 3))
            for j, i in enumerate(perm):
                M[i, j] = signs[j]
            if abs(np.linalg.det(M) - 1) < 1e-8:
                out.append(M)
    return out


LEGAL = legal_R()


def snap_R(R):
    return min(LEGAL, key=lambda L: rot_deg(R, L))


def axis_txt(R):
    names = []
    for j in range(3):
        names.append(AX_NAME[int(np.argmax(AX_VEC @ R[:, j]))])
    return f"obj x={names[0]}  y={names[1]}  z={names[2]}"


def obj_err(T_base_cam, T_cam_obj, R_tgt=None):
    T = T_base_cam @ T_cam_obj
    if R_tgt is None:
        R_tgt = snap_R(T[:3, :3])
    ang = rot_deg(T[:3, :3], R_tgt)
    pos = float(np.linalg.norm(T[:3, 3] - P_TARGET))
    return ang, pos


def infer_T(T_cam_obj, R_tgt):
    T_obj = np.eye(4)
    T_obj[:3, :3] = R_tgt
    T_obj[:3, 3] = P_TARGET
    return T_obj @ np.linalg.inv(T_cam_obj)


def average_R(Rs):
    U, _, Vt = np.linalg.svd(np.mean(np.stack(Rs), axis=0))
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R


def vote_R(T_init, samples):
    Rs = [snap_R(T_init[:3, :3] @ S[:3, :3]) for S in samples]
    keys = [tuple(np.round(R, 6).ravel()) for R in Rs]
    key = max(set(keys), key=keys.count)
    R = Rs[keys.index(key)]
    print(f"snap  {axis_txt(R)}  ({keys.count(key)}/{len(keys)})")
    return R


def refine(T_init, samples):
    R_tgt = vote_R(T_init, samples)
    Ts = [infer_T(S, R_tgt) for S in samples]
    R0 = average_R([T[:3, :3] for T in Ts])
    t0 = np.median([T[:3, 3] for T in Ts], axis=0)
    keep = [T for T in Ts
            if rot_deg(T[:3, :3], R0) <= OUTLIER_ROT_DEG and np.linalg.norm(T[:3, 3] - t0) <= OUTLIER_Z_M]
    if len(keep) < 3:
        keep = Ts
    T = np.eye(4)
    T[:3, :3] = average_R([x[:3, :3] for x in keep])
    T[:3, 3] = np.median([x[:3, 3] for x in keep], axis=0)
    return T, keep, R_tgt


def summarize(name, T_base_cam, samples, R_tgt):
    err = np.array([obj_err(T_base_cam, S, R_tgt) for S in samples])
    print(f"{name}  ang_err deg mean={err[:, 0].mean():.2f}  std={err[:, 0].std():.2f}")
    print(f"{name}  pos_err mm  mean={err[:, 1].mean()*1e3:.1f}  std={err[:, 1].std()*1e3:.1f}")
    return err


def put_lines(img, lines):
    y = 32
    for line in lines:
        cv2.putText(img, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        y += 24


def main():
    T_init = np.load(T_INIT_PATH).astype(np.float64)
    print("init = T_base_cam  origin", P_TARGET)
    offset = np.loadtxt(OFFSET_PATH, dtype=np.float64).reshape(3)

    import estimater
    import nvdiffrast.torch as dr
    import trimesh
    estimater.set_logging_format()
    estimater.set_seed(0)
    mesh = trimesh.load(str(MESH_PATH))
    to_origin, extents = trimesh.bounds.oriented_bounds(mesh)
    to_origin = np.asarray(to_origin, dtype=np.float64)
    bbox = np.stack([-extents / 2, extents / 2], axis=0).reshape(2, 3)
    est = estimater.FoundationPose(
        model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh,
        scorer=estimater.ScorePredictor(), refiner=estimater.PoseRefinePredictor(),
        debug=0, glctx=dr.RasterizeCudaContext(),
    )

    ctx = rs.context()
    devices = list(ctx.query_devices())
    if not devices:
        raise RuntimeError("No RealSense device found")
    serial = devices[0].get_info(rs.camera_info.serial_number)
    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_device(serial)
    cfg.enable_stream(rs.stream.depth, WIDTH, HEIGHT, rs.format.z16, FPS)
    cfg.enable_stream(rs.stream.color, WIDTH, HEIGHT, rs.format.rgb8, FPS)
    profile = pipe.start(cfg)
    align = rs.align(rs.stream.color)
    filters = make_depth_filters()
    scale = profile.get_device().first_depth_sensor().get_depth_scale()
    intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    K = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]])

    def get_rgbd():
        while True:
            frames = align.process(pipe.wait_for_frames(10000))
            color_f, depth_f = frames.get_color_frame(), frames.get_depth_frame()
            if not (color_f and depth_f):
                continue
            for f in filters:
                depth_f = f.process(depth_f)
            color = np.asanyarray(color_f.get_data())
            depth = np.asanyarray(depth_f.get_data()).astype(np.float32) * scale
            depth[(depth < ZNEAR) | (depth >= ZFAR)] = 0
            return color, depth

    def register():
        color, depth = get_rgbd()
        mask = draw_polygon_mask(color)
        print("register...", flush=True)
        pose = est.register(K=K, rgb=color, depth=depth, ob_mask=mask, iteration=EST_ITER)
        print("register done", flush=True)
        return pose

    for _ in range(30):
        get_rgbd()
    register()
    T_ref, R_tgt = None, None
    fit, val = [], []
    phase = "fit"
    print("SPACE 采 10 帧微调；再 SPACE 采 10 帧验证；R 重注册；ESC 退出")

    while True:
        color, depth = get_rgbd()
        pose = est.track_one(rgb=color, depth=depth, K=K, iteration=TRACK_ITER)
        T_cam = mesh_T(pose, to_origin, offset)
        am, pm = obj_err(T_init, T_cam, R_tgt)
        ar, pr = obj_err(T_ref, T_cam, R_tgt) if T_ref is not None else (None, None)
        vis = estimater.draw_posed_3d_box(K, img=color, ob_in_cam=pose @ np.linalg.inv(to_origin), bbox=bbox)
        vis = estimater.draw_xyz_axis(
            vis, ob_in_cam=T_cam, scale=0.1, K=K, thickness=3, transparency=0, is_input_rgb=True,
        )
        show = vis[..., ::-1].copy()
        n = len(fit) if phase == "fit" else len(val)
        lines = [
            f"{phase} {n}/{N_FRAMES}  SPACE  R remask  ESC",
            f"marker  ang {am:.1f}deg  pos {pm*1e3:.1f}mm",
        ]
        if ar is not None:
            lines.append(f"refine  ang {ar:.1f}deg  pos {pr*1e3:.1f}mm")
        put_lines(show, lines)
        cv2.imshow("refine", show)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        if key in (ord("r"), ord("R")):
            register()
            continue
        if key != 32:
            continue
        if phase == "fit":
            fit.append(T_cam)
            print(f"fit {len(fit)}/{N_FRAMES}  ang={am:.1f}deg  pos={pm*1e3:.1f}mm")
            if len(fit) < N_FRAMES:
                continue
            T_ref, keep, R_tgt = refine(T_init, fit)
            dR = rot_deg(T_init[:3, :3], T_ref[:3, :3])
            print(f"used {len(keep)}/{len(fit)}  dR={dR:.2f}deg")
            print("T_init:\n", T_init)
            print("T_ref:\n", T_ref)
            phase = "val"
            print("再采 10 帧验证")
            continue
        val.append(T_cam)
        print(f"val {len(val)}/{N_FRAMES}")
        if len(val) >= N_FRAMES:
            break

    pipe.stop()
    cv2.destroyAllWindows()
    if T_ref is None:
        raise RuntimeError(f"微调样本不足 {len(fit)}/{N_FRAMES}")
    if len(val) < N_FRAMES:
        raise RuntimeError(f"验证样本不足 {len(val)}/{N_FRAMES}")

    summarize("marker", T_init, val, R_tgt)
    summarize("refine", T_ref, val, R_tgt)
    T_corr2 = T_ref @ np.linalg.inv(T_init)
    dR = rot_deg(T_init[:3, :3], T_ref[:3, :3])
    print(f"delta rot {dR:.2f}deg")
    print("T_corr2 (T_ref = T_corr2 @ T_base_cam):\n", T_corr2)
    np.save(OUT_PATH, T_ref)
    np.save(CORR2_PATH, T_corr2)
    print("saved", OUT_PATH)
    print("saved", CORR2_PATH)


if __name__ == "__main__":
    os.chdir(HERE)
    main()
