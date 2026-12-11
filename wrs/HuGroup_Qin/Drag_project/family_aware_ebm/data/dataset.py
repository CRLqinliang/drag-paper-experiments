"""Pose-domain dense dataset for the family-aware EBM.

Each sample is one object pose with K grasps and B IK-family slots:
    p        : (9,)  pos3 + rot6d
    grasps   : (K, G)
    labels   : (K, B)  bool
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class NormStats:
    """Mean/std for continuous inputs: p (9=pos3+rot6d), grasp (G)."""
    p_mean: np.ndarray       # (9,)
    p_std: np.ndarray        # (9,)
    grasp_mean: np.ndarray   # (G,)
    grasp_std: np.ndarray    # (G,)

    def normalize_p(self, p: torch.Tensor) -> torch.Tensor:
        mean = torch.tensor(self.p_mean, dtype=p.dtype, device=p.device)
        std = torch.tensor(self.p_std, dtype=p.dtype, device=p.device).clamp(min=1e-6)
        return (p - mean) / std

    def normalize_grasp(self, grasp: torch.Tensor) -> torch.Tensor:
        mean = torch.tensor(self.grasp_mean, dtype=grasp.dtype, device=grasp.device)
        std = torch.tensor(self.grasp_std, dtype=grasp.dtype, device=grasp.device).clamp(min=1e-6)
        return (grasp - mean) / std

    def to_dict(self) -> dict:
        return {
            "p_mean": self.p_mean,
            "p_std": self.p_std,
            "grasp_mean": self.grasp_mean,
            "grasp_std": self.grasp_std,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "NormStats":
        return cls(**{k: np.asarray(v, dtype=np.float32) for k, v in d.items()})


NORM_STAT_KEYS = ("p_mean", "p_std", "grasp_mean", "grasp_std")


def load_norm_stats(npz_path: str) -> Optional[NormStats]:
    data = np.load(npz_path, allow_pickle=False)
    if not all(key in data.files for key in NORM_STAT_KEYS):
        return None
    return NormStats.from_dict({key: data[key] for key in NORM_STAT_KEYS})


def compute_norm_stats(npz_path: str, fmt: str = "dense") -> NormStats:
    data = np.load(npz_path, allow_pickle=False)
    p = np.asarray(data["p"], dtype=np.float32)           # (N,9)
    grasps = np.asarray(data["grasps"], dtype=np.float32)  # (K,G) or (N,K,G)
    g_flat = grasps.reshape(-1, grasps.shape[-1]) if grasps.ndim == 3 else grasps
    return NormStats(
        p_mean=p.mean(0), p_std=p.std(0) + 1e-6,
        grasp_mean=g_flat.mean(0), grasp_std=g_flat.std(0) + 1e-6,
    )


class DenseWindowDataset(Dataset):
    """Each sample is one pose with K grasps and B families.

    Returns per __getitem__:
        p        : (9,)  pos3 + rot6d
        grasps   : (K, G)
        labels   : (K, B)  bool
    """

    def __init__(self, npz_path: str, norm_stats: Optional[NormStats] = None, *, return_mask: bool = False):
        data = np.load(npz_path, allow_pickle=False)
        from experiment.ik_branch import require_branch_convention
        require_branch_convention(data, npz_path)
        self.p = np.asarray(data["p"], dtype=np.float32)          # (N,9)
        raw_grasps = np.asarray(data["grasps"], dtype=np.float32)
        self.labels = np.asarray(data["labels"], dtype=bool)      # (N,K,B)
        self.label_mask = np.asarray(data['label_mask'], dtype=bool) if 'label_mask' in data else np.ones_like(self.labels)
        if self.label_mask.shape != self.labels.shape:
            raise ValueError('label_mask shape must match labels')
        self.return_mask = return_mask
        if not return_mask and not self.label_mask.all():
            raise ValueError('Masked branch supervision requires return_mask=True')
        if 'undefined_branch_pose' in data and np.any(data['undefined_branch_pose']) and 'label_mask' not in data:
            raise ValueError('Undefined branch poses require explicit label_mask')
        self.inputs_normalized = bool(data["inputs_normalized"]) if "inputs_normalized" in data else False

        if raw_grasps.ndim == 2:
            self.grasps = raw_grasps
            self._shared_grasps = True
        elif raw_grasps.ndim == 3:
            self.grasps = raw_grasps  # (N,K,G)
            self._shared_grasps = False
        else:
            raise ValueError(f"grasps must be 2-D or 3-D, got shape {raw_grasps.shape}")

        if self.p.shape[1] not in (3, 9):
            raise ValueError(f"p must have dim 3 (SE2) or 9 (SE3 pos3+rot6d), got {self.p.shape}")

        self.norm_stats = norm_stats

    def __len__(self):
        return len(self.p)

    def __getitem__(self, idx: int):
        p = torch.from_numpy(np.asarray(self.p[idx]))
        if self._shared_grasps:
            grasps = torch.from_numpy(np.asarray(self.grasps))
        else:
            grasps = torch.from_numpy(np.asarray(self.grasps[idx]))
        labels = torch.from_numpy(np.asarray(self.labels[idx]))    # (K,B)

        if self.norm_stats is not None and not self.inputs_normalized:
            p = self.norm_stats.normalize_p(p)
            grasps = self.norm_stats.normalize_grasp(grasps)

        if self.return_mask:
            return p, grasps, labels, torch.from_numpy(self.label_mask[idx])
        return p, grasps, labels


def unpack_supervised_batch(batch):
    if len(batch)==4:
        return batch
    p,grasps,labels=batch
    return p,grasps,labels,torch.ones_like(labels,dtype=torch.bool)
