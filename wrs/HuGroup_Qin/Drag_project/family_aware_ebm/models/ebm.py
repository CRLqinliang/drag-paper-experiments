"""Family-aware Energy-Based Model.

E_phi(p, g_k, beta) -> scalar energy.

Lower energy = the object pose p lies inside/near the feasible tabletop-pose
domain of the grasp-IK-family mode (g_k, beta), i.e. this pose can be realized
by an IK solution of grasp g_k whose IK-family equals beta.
"""
from __future__ import annotations

import torch
import torch.nn as nn


_ACTIVATIONS = {
    "silu": nn.SiLU,
    "selu": nn.SELU,
    "relu": nn.ReLU,
    "gelu": nn.GELU,
}


class FamilyAwareEBM(nn.Module):
    """Energy network E(p, grasp, beta) -> scalar.

    Plain MLP: concat(enc(p), grasp, embed(beta)) -> hidden x num_layers -> 1.
    With ``fourier_bands=L > 0``, enc(p) = [p, sin(pi 2^l p), cos(pi 2^l p)]
    for l < L, so the MLP can represent sharp pose-domain boundaries.
    """

    def __init__(
        self,
        grasp_dim: int = 10,
        pose_dim: int = 9,
        num_families: int = 8,
        beta_embed_dim: int = 8,
        hidden_dim: int = 512,
        num_layers: int = 3,
        activation: str = "selu",
        dropout: float = 0.2,
        fourier_bands: int = 0,
        **kwargs,
    ):
        super().__init__()
        if activation not in _ACTIVATIONS:
            raise ValueError(f"activation must be one of {list(_ACTIVATIONS)}, got {activation!r}")

        self.pose_dim = pose_dim
        self.num_families = num_families
        self.beta_embed = nn.Embedding(num_families, beta_embed_dim)
        self.register_buffer("freqs", torch.pi * 2.0 ** torch.arange(int(fourier_bands), dtype=torch.float32), persistent=False)
        act_cls = _ACTIVATIONS[activation]
        drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        in_dim = pose_dim * (1 + 2 * int(fourier_bands)) + grasp_dim + beta_embed_dim
        layers: list[nn.Module] = [nn.Linear(in_dim, hidden_dim), act_cls(), drop]
        for _ in range(num_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), act_cls(), drop]
        layers.append(nn.Linear(hidden_dim, 1))
        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="linear")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
        head = self.net[-1]
        nn.init.uniform_(head.weight, -0.01, 0.01)
        nn.init.constant_(head.bias, 0.0)

    def forward(
        self,
        p: torch.Tensor,      # (..., pose_dim)
        grasp: torch.Tensor,  # (..., G)
        beta: torch.Tensor,   # (...) int
    ) -> torch.Tensor:
        """Return scalar energy of shape (...)."""
        beta_emb = self.beta_embed(beta)
        if self.freqs.numel() > 0:
            a = (p[..., None] * self.freqs).flatten(-2)
            p = torch.cat([p, torch.sin(a), torch.cos(a)], dim=-1)
        x = torch.cat([p, grasp, beta_emb], dim=-1)
        return self.net(x).squeeze(-1)

    def forward_dense(
        self,
        p: torch.Tensor,       # (batch, pose_dim)
        grasps: torch.Tensor,  # (batch, K, G)
        num_families: int | None = None,
    ) -> torch.Tensor:
        """Compute energies for all (k, beta) pairs.

        Returns:
            energies: (batch, K, B)
        """
        B_size, K, G = grasps.shape
        num_families = num_families or self.num_families
        beta_ids = torch.arange(num_families, device=p.device)

        p_exp = p[:, None, None, :].expand(B_size, K, num_families, -1)
        g_exp = grasps[:, :, None, :].expand(B_size, K, num_families, -1)
        beta_exp = beta_ids[None, None, :].expand(B_size, K, -1)

        pd = self.pose_dim
        energies = self.forward(
            p_exp.reshape(-1, pd),
            g_exp.reshape(-1, G),
            beta_exp.reshape(-1),
        )
        return energies.view(B_size, K, num_families)


class GraspOnlyEBM(nn.Module):
    """Energy network E(p, grasp) -> scalar (no IK-family input).

    Ablation counterpart of ``FamilyAwareEBM``: trained with grasp-level
    labels ``y(p,g)=1`` iff any family of ``g`` is feasible at ``p``.
    For SoftDP/HG-DP mode layouts that still index ``u=(g, beta)``, use
    ``forward_dense_broadcast`` to tile the grasp energy across families.
    """

    def __init__(
        self,
        grasp_dim: int = 10,
        pose_dim: int = 9,
        hidden_dim: int = 512,
        num_layers: int = 3,
        activation: str = "selu",
        dropout: float = 0.2,
        num_families: int = 8,
        **kwargs,
    ):
        super().__init__()
        if activation not in _ACTIVATIONS:
            raise ValueError(f"activation must be one of {list(_ACTIVATIONS)}, got {activation!r}")

        self.pose_dim = pose_dim
        self.num_families = int(num_families)
        act_cls = _ACTIVATIONS[activation]
        drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        in_dim = pose_dim + grasp_dim
        layers: list[nn.Module] = [nn.Linear(in_dim, hidden_dim), act_cls(), drop]
        for _ in range(num_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), act_cls(), drop]
        layers.append(nn.Linear(hidden_dim, 1))
        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="linear")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
        head = self.net[-1]
        nn.init.uniform_(head.weight, -0.01, 0.01)
        nn.init.constant_(head.bias, 0.0)

    def forward(
        self,
        p: torch.Tensor,      # (..., pose_dim)
        grasp: torch.Tensor,  # (..., G)
    ) -> torch.Tensor:
        """Return scalar energy of shape (...)."""
        x = torch.cat([p, grasp], dim=-1)
        return self.net(x).squeeze(-1)

    def forward_dense(
        self,
        p: torch.Tensor,       # (batch, pose_dim)
        grasps: torch.Tensor,  # (batch, K, G)
        num_families: int | None = None,
    ) -> torch.Tensor:
        """Compute energies for every grasp (no family axis).

        Returns:
            energies: (batch, K)
        """
        del num_families  # unused; kept for API parity with FamilyAwareEBM
        B_size, K, G = grasps.shape
        pd = self.pose_dim
        p_exp = p[:, None, :].expand(B_size, K, -1)
        energies = self.forward(
            p_exp.reshape(-1, pd),
            grasps.reshape(-1, G),
        )
        return energies.view(B_size, K)

    def forward_dense_broadcast(
        self,
        p: torch.Tensor,
        grasps: torch.Tensor,
        num_families: int | None = None,
    ) -> torch.Tensor:
        """Grasp energies tiled to ``(batch, K, B)`` for mode-layout SoftDP."""
        B = int(num_families or self.num_families)
        e = self.forward_dense(p, grasps)  # (batch, K)
        return e.unsqueeze(-1).expand(-1, -1, B).contiguous()


def build_ebm_from_cfg(model_cfg: dict) -> nn.Module:
    """Construct ``FamilyAwareEBM`` or ``GraspOnlyEBM`` from a config dict."""
    cfg = dict(model_cfg)
    variant = str(cfg.pop("variant", "family_aware")).lower()
    if variant in ("grasp_only", "no_beta", "grasp"):
        return GraspOnlyEBM(**cfg)
    if variant in ("family_aware", "family", "default"):
        return FamilyAwareEBM(**cfg)
    raise ValueError(f"Unknown EBM variant {variant!r}")


def compute_family_aware_energies(
    model: FamilyAwareEBM,
    p_seq: torch.Tensor,
    grasps: torch.Tensor,
    num_families: int | None = None,
) -> torch.Tensor:
    """Compute EBM energies for every waypoint, grasp, family combination."""
    model.eval()
    N = p_seq.shape[0]
    if grasps.ndim == 2:
        grasps = grasps.unsqueeze(0).expand(N, -1, -1)

    with torch.no_grad():
        energies = model.forward_dense(p_seq, grasps, num_families)

    return energies
