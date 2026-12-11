"""Checkpoint save/load utilities.

Protocol v2 addition (see ``experiment/protocol_v2`` and the
paper-method-alignment plan, Sec. 2 "EBM 校准契约"): checkpoints now carry
``protocol_version``, the training ``loss_cfg``, and post-training
``calibration`` metadata (``h_e``, ``t_e``, calibration method, the
pose-region split hash used for calibration, and the validation metrics at
the calibrated operating point). Any downstream consumer of an EBM
checkpoint for a *new* experiment (SoftDP mode cost, HG-DP diagnostics,
etc.) must read ``h_e``/``t_e`` from this metadata rather than assuming a
fixed default -- see ``get_calibration``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import torch
from experiment.ik_branch import BRANCH_CONVENTION, BRANCH_POLICY, require_branch_convention

from ..models.ebm import FamilyAwareEBM, GraspOnlyEBM, build_ebm_from_cfg
from ..data.dataset import NormStats

try:
    from experiment.protocol_v2 import PROTOCOL_VERSION
except ImportError:  # pragma: no cover - protocol_v2 always importable in-repo
    PROTOCOL_VERSION = "j_shgdp_v1"


def save_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: dict,
    norm_stats: Optional[NormStats],
    model_cfg: dict,
    *,
    loss_cfg: Optional[dict] = None,
    calibration: Optional[dict] = None,
    protocol_version: str = PROTOCOL_VERSION,
):
    """Save a training/calibration checkpoint.

    Args:
        loss_cfg: the ``loss`` block of the training config (h_E anchor,
            temperature, margin, lambda_rank, lambda_reg, ...).
        calibration: post-training calibration metadata, normally written
            by ``family_aware_ebm/calibrate.py``:
            ``{"h_e": float, "t_e": float, "method": str,
               "split_hash": str, "metrics": dict}``. ``None`` for a
            checkpoint that has not yet been calibrated -- callers that
            require calibration (any new-protocol experiment) must check
            for this explicitly via ``get_calibration``.
    """
    from experiment.branch_supervision import SUPERVISION_POLICY
    payload = {
        "supervision_policy": SUPERVISION_POLICY,
        "branch_convention": BRANCH_CONVENTION,
        "branch_policy": BRANCH_POLICY,
        "protocol_version": protocol_version,
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "metrics": metrics,
        "model_cfg": model_cfg,
        "loss_cfg": loss_cfg,
        "calibration": calibration,
        "norm_stats": norm_stats.to_dict() if norm_stats is not None else None,
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_checkpoint(
    path: str,
    device: torch.device,
) -> dict:
    return torch.load(path, map_location=device, weights_only=False)


def build_model_from_checkpoint(
    ckpt: dict, device: torch.device,
) -> tuple[torch.nn.Module, Optional[NormStats]]:
    cfg = dict(ckpt["model_cfg"])
    # An old embedding predicts sign bins, which are not a permutation of roots.
    if "beta_embed.weight" in ckpt.get("model_state_dict", {}):
        require_branch_convention(ckpt, "branch-aware checkpoint")
    # Legacy family-aware checkpoints omit ``variant``.
    if "variant" not in cfg and "beta_embed.weight" in ckpt.get("model_state_dict", {}):
        cfg["variant"] = "family_aware"
    elif "variant" not in cfg:
        # Grasp-only nets have no beta embedding in state_dict.
        cfg["variant"] = "grasp_only" if "beta_embed.weight" not in ckpt.get("model_state_dict", {}) else "family_aware"
    model = build_ebm_from_cfg(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    norm_stats = NormStats.from_dict(ckpt["norm_stats"]) if ckpt.get("norm_stats") else None
    return model, norm_stats


def get_calibration(ckpt: dict, *, required: bool = True) -> dict[str, Any]:
    """Return ``ckpt["calibration"]``, raising if missing and ``required``.

    Every new-protocol (``j_shgdp_v1``) consumer of the EBM (SoftDP mode
    cost, diagnostics) MUST call this instead of hardcoding ``h_e=0.0`` /
    ``t_e=1.0`` defaults -- see plan "对齐原则": "下游统一
    ``c=softplus((E-h_e)/t_e)``；删除 raw ``E/T_E`` 路径".
    """
    calibration = ckpt.get("calibration")
    if calibration is None:
        if required:
            raise ValueError(
                "Checkpoint has no calibration metadata (h_e/t_e). Run "
                "family_aware_ebm/calibrate.py on this checkpoint before "
                "using it in any j_shgdp_v1 experiment."
            )
        return {}
    return calibration


def attach_calibration(path: str, calibration: dict, *, protocol_version: str = PROTOCOL_VERSION) -> None:
    """Load a raw checkpoint payload, attach/overwrite ``calibration`` (and
    ``protocol_version``), and re-save in place -- without needing to
    reconstruct the model/optimizer objects. Used by
    ``family_aware_ebm/calibrate.py`` after computing ``h_e``/``t_e`` on a
    pose-region-split validation set.
    """
    payload = torch.load(path, map_location="cpu", weights_only=False)
    payload["calibration"] = calibration
    payload["protocol_version"] = protocol_version
    torch.save(payload, path)


def assert_protocol_version(ckpt: dict, expected: str = PROTOCOL_VERSION) -> None:
    """Fail fast on a protocol_version mismatch (plan: "版本不匹配立即失败，
    不做隐式兼容")."""
    got = ckpt.get("protocol_version")
    if got != expected:
        raise ValueError(
            f"Checkpoint protocol_version mismatch: expected {expected!r}, got {got!r}. "
            "This checkpoint was produced under a different (possibly legacy) "
            "protocol and must not be silently reused."
        )
