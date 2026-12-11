"""从 grasp pickle 加载 grasp 特征表 (K, 10): pos3 + rot6d + ee1.

rot6d 取旋转矩阵前两列展平，与 ``family_aware_ebm/data/export_from_dpath.py``
的 grasp 特征定义一致；不依赖任何训练侧脚本。
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import List, Union

import numpy as np


@dataclass
class GraspPoseTable:
    """grasp_id -> 10 维: pos3 + rot6d + ee1"""

    features: np.ndarray  # (K, 10), float32

    def __getitem__(self, grasp_id: int) -> np.ndarray:
        return self.features[int(grasp_id)]


def _one_grasp_to_feat(grasp) -> np.ndarray:
    grasp_pos = np.array(grasp.ac_pos, dtype=np.float32).flatten()
    rotmat_6d = np.asarray(grasp.ac_rotmat, dtype=np.float32)[:, :2].flatten()
    ee_value = np.array([grasp.ee_values], dtype=np.float32)
    return np.concatenate([grasp_pos, rotmat_6d, ee_value]).astype(np.float32)


def load_grasp_pose_table(grasp_pickle: Union[str, List[str], Path]) -> GraspPoseTable:
    if isinstance(grasp_pickle, (str, Path)):
        paths = [str(grasp_pickle).strip()]
    else:
        paths = [p.strip() for p in grasp_pickle if p]
    if len(paths) == 1 and "," in paths[0]:
        paths = [x.strip() for x in paths[0].split(",") if x.strip()]
    all_grasps = []
    for p in paths:
        with open(p, "rb") as f:
            blob = pickle.load(f)
        if hasattr(blob, "_grasp_list"):
            blob = blob._grasp_list
        all_grasps.extend(blob)
    feats = np.stack([_one_grasp_to_feat(g) for g in all_grasps], axis=0)
    return GraspPoseTable(features=feats)
