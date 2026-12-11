"""与 DSWEnergyDataset 一致的特征：obj 9d + grasp 10d + epsilon_H 3d = 22。"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from ..io.load_grasps import GraspPoseTable
from ..trajectory.se2_utils import composite_epsilon_h


def rotmat_to_6d_np(rotmat: np.ndarray) -> np.ndarray:
    """First two columns of the rotation matrix, flattened."""
    return np.asarray(rotmat, dtype=np.float32)[:, :2].flatten()


def feature_dim(use_6d_rotation: bool = True) -> int:
    pose_dim = 9 if use_6d_rotation else 7
    return pose_dim + 10 + 3


def object_pose_from_sample(
    pos: np.ndarray,
    rotmat: np.ndarray,
    use_6d_rotation: bool,
) -> np.ndarray:
    pos = np.asarray(pos, dtype=np.float32).flatten()
    rotmat = np.asarray(rotmat, dtype=np.float32)
    if use_6d_rotation:
        return np.concatenate([pos, rotmat_to_6d_np(rotmat)]).astype(np.float32)
    from scipy.spatial.transform import Rotation as R

    q = R.from_matrix(rotmat).as_quat().astype(np.float32)
    return np.concatenate([pos, q]).astype(np.float32)


def build_feature_one(
    pos: np.ndarray,
    rotmat: np.ndarray,
    grasp_feat: np.ndarray,
    epsilon_h: np.ndarray,
    use_6d_rotation: bool,
) -> np.ndarray:
    obj = object_pose_from_sample(pos, rotmat, use_6d_rotation)
    g = np.asarray(grasp_feat, dtype=np.float32).flatten()
    e = np.asarray(epsilon_h, dtype=np.float32).flatten()
    return np.concatenate([obj, g, e]).astype(np.float32)


def build_feature_from_dsw_sample(sample: dict, grasp_table: GraspPoseTable, use_6d_rotation: bool) -> np.ndarray:
    pos = np.asarray(sample["pos"], dtype=np.float32)
    rotmat = np.asarray(sample["rotmat"], dtype=np.float32)
    gid = int(sample["grasp_id"])
    eps_h = composite_epsilon_h(sample["epsilon_seq"])
    return build_feature_one(pos, rotmat, grasp_table[gid], eps_h, use_6d_rotation)


def build_feature_batch(
    samples: Sequence[dict],
    grasp_table: GraspPoseTable,
    use_6d_rotation: bool,
) -> np.ndarray:
    rows = [build_feature_from_dsw_sample(s, grasp_table, use_6d_rotation) for s in samples]
    return np.stack(rows, axis=0)


def build_features_for_windows(
    base_pos: np.ndarray,
    base_rotmat: np.ndarray,
    epsilon_h: np.ndarray,
    grasp_ids: Sequence[int],
    grasp_table: GraspPoseTable,
    use_6d_rotation: bool,
) -> np.ndarray:
    """固定物体位姿下，对多个 grasp 批量构造特征。"""
    gfeat = np.stack([grasp_table[int(g)] for g in grasp_ids], axis=0)
    n = gfeat.shape[0]
    feats = np.empty((n, feature_dim(use_6d_rotation)), dtype=np.float32)
    for i in range(n):
        feats[i] = build_feature_one(base_pos, base_rotmat, gfeat[i], epsilon_h, use_6d_rotation)
    return feats
