import numpy as np
import cv2
import pyrealsense2 as rs
from pathlib import Path

# 基座原点在 marker 系: x=-0.06, y=-0.19, z 高 30mm。姿态 = marker 绕 z 转 -90°。
t_marker_base = np.array([-0.062, -0.19, -0.005]) #0.025
c, s = np.cos(-np.pi / 2), np.sin(-np.pi / 2)
R_marker_base = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
T_marker_base = np.eye(4)
T_marker_base[:3, :3] = R_marker_base
T_marker_base[:3, 3] = t_marker_base
T_BASE_MARKER = np.linalg.inv(T_marker_base)

MARKER_SIZE = 0.2
N_FRAMES = 10
WIDTH, HEIGHT, FPS = 640, 480, 30
OUT_PATH = Path(__file__).with_name("T_base_cam.npy")


def average_transforms(poses):
    T = np.mean(np.stack(poses), axis=0)
    U, _, Vt = np.linalg.svd(T[:3, :3])
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    T[:3, :3] = R
    T[3] = [0, 0, 0, 1]
    return T


def put_lines(img, lines):
    y = 40
    for line in lines:
        cv2.putText(img, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        y += 36


def main():
    pipe = rs.pipeline()
    cfg = rs.config()
    cfg.enable_stream(rs.stream.color, WIDTH, HEIGHT, rs.format.bgr8, FPS)
    profile = pipe.start(cfg)
    intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    K = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]])
    dist = np.zeros(5)

    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
    samples = []
    print("空格采集一帧，共 10 帧；ESC 退出")

    while len(samples) < N_FRAMES:
        image = np.asanyarray(pipe.wait_for_frames().get_color_frame().get_data())
        corners, ids, _ = detector.detectMarkers(image)
        vis = image.copy()
        T_cam_marker = None
        if ids is not None:
            cv2.aruco.drawDetectedMarkers(vis, corners, ids)
            rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(corners, MARKER_SIZE, K, dist)
            T_cam_marker = np.eye(4)
            T_cam_marker[:3, :3] = cv2.Rodrigues(rvecs[0])[0]
            T_cam_marker[:3, 3] = tvecs[0].ravel()
            cv2.drawFrameAxes(vis, K, dist, rvecs[0], tvecs[0], MARKER_SIZE / 2)
            T_cam_base = T_cam_marker @ T_marker_base
            r_base, _ = cv2.Rodrigues(T_cam_base[:3, :3])
            t_base = T_cam_base[:3, 3]
            cv2.drawFrameAxes(vis, K, dist, r_base, t_base, 0.1)
            uv, _ = cv2.projectPoints(t_base.reshape(1, 3), np.zeros(3), np.zeros(3), K, dist)
            u, v = uv.ravel().astype(int)
            cv2.putText(vis, "base", (int(u), int(v) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            xyz = T_cam_marker[:3, 3]
            mc = corners[0][0].mean(axis=0).astype(int)
            cv2.putText(vis, f"{xyz[0]:.3f}, {xyz[1]:.3f}, {xyz[2]:.3f} m",
                        (int(mc[0]), int(mc[1]) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            lines = [
                f"{len(samples)}/{N_FRAMES}  SPACE",
                f"id {int(ids[0][0])}",
                f"marker  x {xyz[0]:.3f}  y {xyz[1]:.3f}  z {xyz[2]:.3f}",
                f"base    x {t_base[0]:.3f}  y {t_base[1]:.3f}  z {t_base[2]:.3f}",
            ]
        else:
            lines = [f"{len(samples)}/{N_FRAMES}  SPACE", "no marker"]
        put_lines(vis, lines)
        cv2.imshow("calib", vis)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        if key == 32:
            if T_cam_marker is None:
                print("没看到 marker")
                continue
            if np.allclose(T_BASE_MARKER, np.eye(4)):
                print("请先填写 T_BASE_MARKER")
                continue
            # p_base = T_base_marker @ inv(T_cam_marker) @ p_cam
            samples.append(T_BASE_MARKER @ np.linalg.inv(T_cam_marker))
            print(f"frame {len(samples)}")

    pipe.stop()
    cv2.destroyAllWindows()
    if len(samples) < N_FRAMES:
        raise RuntimeError(f"只采到 {len(samples)} 帧")

    T_base_cam = average_transforms(samples)
    trans = np.stack([T[:3, 3] for T in samples])
    err = np.linalg.norm(trans - T_base_cam[:3, 3], axis=1)
    print("各帧相对平均位置的误差(m):", np.round(err, 4))
    print("位置标准差(m):", np.round(trans.std(axis=0), 4))
    print("T_base_cam:\n", T_base_cam)
    np.save(OUT_PATH, T_base_cam)
    print("saved", OUT_PATH)


if __name__ == "__main__":
    main()
