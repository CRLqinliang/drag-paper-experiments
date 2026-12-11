"""Adapter that loads a FamilyAwareEBM checkpoint and exposes differentiable energy computation.

The checkpoint is produced by ``family_aware_ebm/train.py`` and contains:
    model_state_dict, model_cfg, norm_stats, epoch, metrics.

The model is pose-domain only: E_phi(p, grasp, beta) -> scalar, with no motion
descriptor input.  Lower energy means the object pose ``p`` is inside/near the
feasible tabletop-pose domain of grasp-IK-family mode (grasp, beta).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import torch

_FAMILY_AWARE_EBM_ROOT = Path(__file__).resolve().parents[3]
if str(_FAMILY_AWARE_EBM_ROOT) not in sys.path:
    sys.path.insert(0, str(_FAMILY_AWARE_EBM_ROOT))

from family_aware_ebm.utils.checkpoint import build_model_from_checkpoint, load_checkpoint
from family_aware_ebm.data.dataset import NormStats


class FamilyAwareRuntime:
    """Wraps FamilyAwareEBM or GraspOnlyEBM + NormStats for the experiment pipeline.

    Grasp-only checkpoints return ``E[N, K]`` from ``forward_dense``; this
    runtime broadcasts them to ``E[N, K, B]`` so SoftDP/HG-DP mode layouts
    ``u=(g, beta)`` keep working (every family of a grasp shares the same
    local cost — the β-ablation condition).
    """

    def __init__(
        self,
        model: torch.nn.Module,
        norm_stats: Optional[NormStats],
        device: torch.device,
    ):
        self.model = model
        self.norm_stats = norm_stats
        self.device = device
        self.h_e: float | None = None
        self.t_e: float | None = None
        # Lazily-built device buffers for NormStats (rebuilt once per runtime).
        self._p_mean: torch.Tensor | None = None
        self._p_std: torch.Tensor | None = None
        self._g_mean: torch.Tensor | None = None
        self._g_std: torch.Tensor | None = None

    def _ensure_norm_buffers(self) -> None:
        if self.norm_stats is None or self._p_mean is not None:
            return
        ns = self.norm_stats
        self._p_mean = torch.as_tensor(ns.p_mean, dtype=torch.float32, device=self.device)
        self._p_std = torch.as_tensor(ns.p_std, dtype=torch.float32, device=self.device).clamp(min=1e-6)
        self._g_mean = torch.as_tensor(ns.grasp_mean, dtype=torch.float32, device=self.device)
        self._g_std = torch.as_tensor(ns.grasp_std, dtype=torch.float32, device=self.device).clamp(min=1e-6)

    def normalize_grasps_raw(self, grasps: torch.Tensor) -> torch.Tensor:
        """Normalize grasp features with the same buffers as ``compute_energies_torch``.

        Used by callers that pre-select fixed grasp rows once per task so the
        hot path does not re-slice / re-normalize them on every forward.
        """
        grasps = grasps.to(device=self.device, dtype=torch.float32)
        if self.norm_stats is None:
            return grasps
        self._ensure_norm_buffers()
        assert self._g_mean is not None and self._g_std is not None
        return (grasps - self._g_mean) / self._g_std

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str,
        device: Optional[torch.device] = None,
    ) -> "FamilyAwareRuntime":
        from family_aware_ebm.utils.checkpoint import get_calibration

        dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = load_checkpoint(str(checkpoint_path), dev)
        model, norm_stats = build_model_from_checkpoint(ckpt, dev)
        rt = cls(model, norm_stats, dev)
        cal = get_calibration(ckpt, required=False)
        if cal is not None:
            rt.h_e = float(cal["h_e"])
            rt.t_e = float(cal["t_e"])
        return rt

    @property
    def num_families(self) -> int:
        return int(self.model.num_families)

    def compute_energies_torch(
        self,
        p: torch.Tensor,      # [N, pose_dim]  pos3 + rot6d, raw
        grasps: torch.Tensor, # [K, G] or [N, K, G]  raw OR already-normalized grasp features
        *,
        grasps_already_normalized: bool = False,
    ) -> torch.Tensor:        # [N, K, B]
        """Compute EBM energies with gradient support (no torch.no_grad).

        Normalization is applied internally using norm_stats from checkpoint.
        Gradients flow through normalization and model forward pass to p.
        When ``grasps_already_normalized=True``, ``grasps`` must already live
        on ``self.device`` as float32 and match the checkpoint's training-time
        grasp normalization (see ``normalize_grasps_raw``).
        """
        p = p.to(device=self.device, dtype=torch.float32)
        if not grasps_already_normalized:
            grasps = grasps.to(device=self.device, dtype=torch.float32)

        if self.norm_stats is not None:
            self._ensure_norm_buffers()
            assert self._p_mean is not None and self._p_std is not None
            p = (p - self._p_mean) / self._p_std
            if not grasps_already_normalized:
                assert self._g_mean is not None and self._g_std is not None
                grasps = (grasps - self._g_mean) / self._g_std

        N = p.shape[0]
        if grasps.ndim == 2:
            grasps = grasps.unsqueeze(0).expand(N, -1, -1)

        energies = self.model.forward_dense(p, grasps)
        # GraspOnlyEBM: [N, K] -> broadcast across families for SoftDP modes.
        if energies.ndim == 2:
            b = int(getattr(self.model, "num_families", 8))
            energies = energies.unsqueeze(-1).expand(-1, -1, b).contiguous()
        return energies  # [N, K, B]

    @torch.no_grad()
    def compute_energies(
        self,
        p: torch.Tensor,
        grasps: torch.Tensor,
    ) -> torch.Tensor:
        """No-gradient version for evaluation / non-optimization contexts."""
        return self.compute_energies_torch(p, grasps)
