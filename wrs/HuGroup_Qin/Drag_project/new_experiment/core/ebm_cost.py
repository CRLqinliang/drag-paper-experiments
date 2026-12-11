"""Calibrated nonnegative mode cost (RAL v2 / paper):

    c_l(k,m) = softplus(gamma_e * (E_phi - h_e) / t_e)

Proposed method freezes gamma_e=32. gamma_e=1 recovers the legacy cost.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def mode_cost(
    energy: torch.Tensor,
    h_e: float,
    t_e: float,
    *,
    gamma_e: float = 1.0,
) -> torch.Tensor:
    """``c = softplus(gamma_e * (E - h_e) / t_e)``. Always finite and >= 0."""
    if t_e <= 0.0:
        raise ValueError("t_e must be positive")
    if gamma_e <= 0.0:
        raise ValueError("gamma_e must be positive")
    cost = F.softplus(float(gamma_e) * (energy - float(h_e)) / float(t_e))
    return cost


def mode_probability(energy: torch.Tensor, h_e: float, t_e: float) -> torch.Tensor:
    """``P_phi(p, u) = sigma((h_e - E_phi(p, u)) / t_e)``."""
    if t_e <= 0.0:
        raise ValueError("t_e must be positive")
    return torch.sigmoid((float(h_e) - energy) / float(t_e))
