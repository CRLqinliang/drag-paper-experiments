"""Calibrated energy loss for the pose-domain family-aware EBM.

The learned energy is used as a differentiable cost field composed by
EBM-SoftDP, so it is trained to be both discriminative and calibrated around
a feasible-infeasible energy boundary h_E:

    L_EBM = L_cal + lambda_rank * L_rank + lambda_reg * L_reg

    L_cal  = mean_pos softplus((E_pos - h_E)/t)
           + mean_neg softplus((h_E - E_neg)/t)
    L_rank = mean over (pos, neg) pairs softplus((E_pos - E_neg + margin)/t)
    L_reg  = mean(((E - h_E)/t)^2)

Positive mode : the (grasp, family) mode is feasible at this pose (label=1).
Negative mode : the mode is infeasible (label=0).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _split_pos_neg(energies, labels, known=None):
    """Return (E_pos, E_neg, E_all) flat tensors."""
    E = energies.float().reshape(-1)
    lbl = labels.reshape(-1).bool()
    mask = torch.ones_like(lbl) if known is None else known.reshape(-1).bool()
    return E[lbl & mask], E[(~lbl) & mask], E[mask]


def calibration_loss(E_pos, E_neg, h_E: float, temperature: float) -> torch.Tensor:
    """Push positives below h_E and negatives above h_E."""
    t = float(temperature)
    loss = E_pos.sum() * 0.0 + E_neg.sum() * 0.0
    if E_pos.numel() > 0:
        loss = loss + F.softplus((E_pos - h_E) / t).mean()
    if E_neg.numel() > 0:
        loss = loss + F.softplus((h_E - E_neg) / t).mean()
    return loss


def pairwise_rank_loss(
    energies: torch.Tensor,          # (batch, K, B)
    labels: torch.Tensor,            # (batch, K, B)
    margin: float,
    temperature: float,
    num_pairs_per_pose: int,
    known: torch.Tensor | None = None,
) -> torch.Tensor:
    """Within each pose, softplus((E_pos - E_neg + margin)/t) over sampled pairs."""
    B, K, Bfam = energies.shape
    E_flat = energies.float().view(B, -1)
    lbl_flat = labels.view(B, -1).bool()

    mask = torch.ones_like(lbl_flat) if known is None else known.view(B, -1).bool()
    pos_mask = lbl_flat & mask
    neg_mask = ~lbl_flat & mask
    has_both = pos_mask.any(dim=1) & neg_mask.any(dim=1)
    if not has_both.any():
        return energies.sum() * 0.0

    E_pos_list, E_neg_list = [], []
    n = num_pairs_per_pose
    for i in range(B):
        if not has_both[i]:
            continue
        pos_idx = pos_mask[i].nonzero(as_tuple=False).squeeze(1)
        neg_idx = neg_mask[i].nonzero(as_tuple=False).squeeze(1)
        pi = pos_idx[torch.randint(len(pos_idx), (n,), device=energies.device)]
        ni = neg_idx[torch.randint(len(neg_idx), (n,), device=energies.device)]
        E_pos_list.append(E_flat[i][pi])
        E_neg_list.append(E_flat[i][ni])

    E_pos = torch.cat(E_pos_list)
    E_neg = torch.cat(E_neg_list)
    return F.softplus((E_pos - E_neg + margin) / temperature).mean()


def energy_regularization(E_all, h_E: float, temperature: float) -> torch.Tensor:
    """L_reg = mean(((E - h_E)/t)^2) over all modes."""
    if E_all.numel() == 0:
        return E_all.sum() * 0.0
    return (((E_all - h_E) / float(temperature)) ** 2).mean()


class FamilyAwareEnergyLoss(torch.nn.Module):
    """Calibrated energy loss with a pairwise ranking term."""

    def __init__(
        self,
        h_E: float = 0.0,
        temperature: float = 0.5,
        margin: float = 1.0,
        lambda_rank: float = 0.1,
        lambda_reg: float = 1e-4,
        num_pairs_per_pose: int = 16,
    ):
        super().__init__()
        self.h_E = h_E
        self.temperature = temperature
        self.margin = margin
        self.lambda_rank = lambda_rank
        self.lambda_reg = lambda_reg
        self.num_pairs_per_pose = num_pairs_per_pose
        self.last_terms: dict = {}

    def forward(
        self,
        energies: torch.Tensor,
        labels: torch.Tensor,
        known: torch.Tensor | None = None,
    ) -> torch.Tensor:
        E_pos, E_neg, E_all = _split_pos_neg(energies, labels, known)

        l_cal = calibration_loss(E_pos, E_neg, self.h_E, self.temperature)
        l_rank = pairwise_rank_loss(
            energies, labels,
            self.margin, self.temperature, self.num_pairs_per_pose, known,
        )
        l_reg = energy_regularization(E_all, self.h_E, self.temperature)
        loss = l_cal + self.lambda_rank * l_rank + self.lambda_reg * l_reg

        with torch.no_grad():
            e_pos_mean = float(E_pos.mean()) if E_pos.numel() > 0 else 0.0
            e_neg_mean = float(E_neg.mean()) if E_neg.numel() > 0 else 0.0
            self.last_terms = {
                "l_cal": float(l_cal.detach()),
                "l_rank": float(l_rank.detach()),
                "l_reg": float(l_reg.detach()),
                "E_pos_mean": e_pos_mean,
                "E_neg_mean": e_neg_mean,
                "energy_gap": e_neg_mean - e_pos_mean,
            }
        return loss
