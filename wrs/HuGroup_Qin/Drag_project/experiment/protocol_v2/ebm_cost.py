"""Calibrated nonnegative mode cost (paper/main.tex Eq. mode_cost):

    c_phi(p, u) = softplus((E_phi(p, u) - h_e) / t_e)

This is the ONLY place raw EBM energy should ever be converted into a cost
used by SoftDP/HG-DP. Every caller must obtain ``h_e``/``t_e`` from a
checkpoint's calibration metadata (``family_aware_ebm.utils.checkpoint.get_calibration``)
rather than hardcoding defaults -- see plan "对齐原则": "下游统一
c=softplus((E-h_e)/t_e)；删除 raw E/T_E 路径".
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def mode_cost(energy: torch.Tensor, h_e: float, t_e: float) -> torch.Tensor:
    """``c = softplus((E - h_e) / t_e)``. Always finite and >= 0."""
    if t_e <= 0.0:
        raise ValueError("t_e must be positive")
    cost = F.softplus((energy - float(h_e)) / float(t_e))
    return cost


def mode_probability(energy: torch.Tensor, h_e: float, t_e: float) -> torch.Tensor:
    """``P_phi(p, u) = sigma((h_e - E_phi(p, u)) / t_e)``, the calibrated
    feasibility probability underlying ``mode_cost`` (``c = -log(P)``).
    """
    if t_e <= 0.0:
        raise ValueError("t_e must be positive")
    return torch.sigmoid((float(h_e) - energy) / float(t_e))
