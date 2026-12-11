"""SE(2) 与局部 epsilon 工具（与 exp_plan 及训练 epsilon_seq 求和一致）。"""

from __future__ import annotations

import numpy as np

try:
    from scipy.spatial.transform import Rotation as R
except ImportError:
    R = None


def wrap_pi(a: np.ndarray | float) -> np.ndarray | float:
    a = np.asarray(a, dtype=np.float64)
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def pose_to_se2(pos: np.ndarray, rotmat: np.ndarray) -> np.ndarray:
    pos = np.asarray(pos, dtype=np.float64).reshape(3)
    Rm = np.asarray(rotmat, dtype=np.float64).reshape(3, 3)
    theta = float(np.arctan2(Rm[1, 0], Rm[0, 0]))
    return np.array([pos[0], pos[1], theta], dtype=np.float64)


def rotmat_z(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def apply_delta_se2(p_se2: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """p' = p ⊕ delta, delta = (dx, dy, dtheta) 在 world 累加 (与 data_collection 一致)."""
    p_se2 = np.asarray(p_se2, dtype=np.float64).reshape(3)
    d = np.asarray(delta, dtype=np.float64).reshape(3)
    x, y, th = float(p_se2[0]), float(p_se2[1]), float(p_se2[2])
    x1 = x + d[0]
    y1 = y + d[1]
    th1 = wrap_pi(th + d[2])
    return np.array([x1, y1, th1], dtype=np.float64)


def log_se2_delta(p0: np.ndarray, p1: np.ndarray, H: int) -> np.ndarray:
    """exp_plan: epsilon = (1/H) * log(p_start^{-1} p_end) 的平面近似: 差分 / H。"""
    p0 = np.asarray(p0, dtype=np.float64).reshape(3)
    p1 = np.asarray(p1, dtype=np.float64).reshape(3)
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    dth = wrap_pi(p1[2] - p0[2])
    return np.array([dx / H, dy / H, dth / H], dtype=np.float64)


def composite_epsilon_h(
    epsilon_seq: np.ndarray,
    epsilon_xy_scale: float = 0.01,
    epsilon_theta_scale: float = 0.4,
) -> np.ndarray:
    """与 DSWEnergyDataset.epsilon_h_from_seq 一致（含 epsilon_h 归一化）。"""
    import sys
    from pathlib import Path

    mtv = Path(__file__).resolve().parents[3] / "EBM" / "model_train_val"
    if str(mtv) not in sys.path:
        sys.path.insert(0, str(mtv))
    from function.model_related import epsilon_h_from_seq

    if np.asarray(epsilon_seq).size == 0:
        return np.zeros(3, dtype=np.float32)
    return epsilon_h_from_seq(epsilon_seq, epsilon_xy_scale, epsilon_theta_scale)


def se2_to_pos_rotmat(se2: np.ndarray, z0: float = 0.0) -> tuple:
    se2 = np.asarray(se2, dtype=np.float64).reshape(3)
    if R is None:
        th = se2[2]
        c, s = np.cos(th), np.sin(th)
        rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    else:
        rot = R.from_euler("z", se2[2], degrees=False).as_matrix()
    pos = np.array([se2[0], se2[1], z0], dtype=np.float64)
    return pos, rot


def real_pose_seq_from_se2(
    se2_seq: np.ndarray,
    pos0_real: np.ndarray,
    rot0_real: np.ndarray,
) -> tuple:
    """
    用真实初始位姿 (pos0_real, rot0_real) + 平面 SE(2) 序列拼出完整 3D 位姿序列。

    与 EBM 训练数据一致的拼接公式：
    - Δθ_t = wrap_pi(se2_t.θ - se2_0.θ)，Δxy_t = se2_t.xy - se2_0.xy
    - pos_t = pos0_real + (Δx_t, Δy_t, 0)
    - rot_t = Rz(Δθ_t) @ rot0_real
    其中 rot0_real = Rz(θ0) @ stable_rotmat（与 sample_p0_from_fs 一致），保留稳定面方向。
    """
    se2 = np.asarray(se2_seq, dtype=np.float64).reshape(-1, 3)
    pos0 = np.asarray(pos0_real, dtype=np.float64).reshape(3)
    rot0 = np.asarray(rot0_real, dtype=np.float64).reshape(3, 3)
    n = se2.shape[0]
    th0 = float(se2[0, 2])
    pos_seq = np.zeros((n, 3), dtype=np.float64)
    rot_seq = np.zeros((n, 3, 3), dtype=np.float64)
    pos_seq[:, 0] = pos0[0] + (se2[:, 0] - se2[0, 0])
    pos_seq[:, 1] = pos0[1] + (se2[:, 1] - se2[0, 1])
    pos_seq[:, 2] = pos0[2]
    for i in range(n):
        dth = float(wrap_pi(se2[i, 2] - th0))
        rot_seq[i] = rotmat_z(dth) @ rot0
    return pos_seq, rot_seq
