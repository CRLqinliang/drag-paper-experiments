"""Mode indexing and same-layer action semantics (paper/main.tex Sec. IV-C, IV-D).

A mode is ``u = (g_k, beta_m)`` with ``k`` in ``[0, K)`` and ``m`` in
``[0, B)`` (``B = 8`` IK-family tokens by default, matching
``experiment/hard_check/branch_dp.py::N_FAMILY``). We use a dense flat
layout ``U = K * B`` so tensors of shape ``[..., U]`` cover every mode.

Same-layer release-action semantics (non-negotiable, see plan Sec. "仍成立、
可保留的语义"):

    stay        : same grasp, same family  -> cost 0
    IK switch   : same grasp, diff family  -> cost mu_sw
    regrasp     : diff grasp, any family   -> cost mu_rg (never mu_rg+mu_sw)

A drag edge always preserves the complete mode (grasp AND family); an
IK-family change can never happen on a drag edge.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

N_FAMILY_DEFAULT = 8


@dataclass(frozen=True)
class ModeIndex:
    """Flat (grasp, family) mode layout of size ``U = K * B``."""

    num_grasps: int
    num_families: int = N_FAMILY_DEFAULT

    @property
    def num_modes(self) -> int:
        return int(self.num_grasps) * int(self.num_families)

    def grasp_of(self, u: int) -> int:
        return int(u) // int(self.num_families)

    def family_of(self, u: int) -> int:
        return int(u) % int(self.num_families)

    def mode_of(self, k: int, m: int) -> int:
        return int(k) * int(self.num_families) + int(m)

    def grasp_ids(self) -> np.ndarray:
        """[U] grasp index of every flat mode, in flat order."""
        return np.repeat(np.arange(self.num_grasps), self.num_families)

    def family_ids(self) -> np.ndarray:
        """[U] family index of every flat mode, in flat order."""
        return np.tile(np.arange(self.num_families), self.num_grasps)


def action_matrix(
    mode_index: ModeIndex,
    mu_rg: float | torch.Tensor,
    mu_sw: float | torch.Tensor,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Return ``A[u, v]``: same-layer release-action cost, ``u`` (source)
    to ``v`` (target). ``A[u, u]`` is unused by the recursion (the "stay"
    branch is handled explicitly) and is set to 0 for safety.

    Invariant under test (see ``test_protocol_v2.py::test_action_matrix``):
        - same grasp, same family -> 0 (never read; stay is explicit)
        - same grasp, diff family -> mu_sw
        - diff grasp (any target family) -> mu_rg, never mu_rg + mu_sw

    ``mu_rg``/``mu_sw`` may be plain Python floats OR 0-dim ``torch.Tensor``s
    that require grad (e.g. when computing the soft expected action counts
    in ``hgdp.soft_expected_counts`` via autograd). We deliberately use
    ``torch.as_tensor`` + ``expand`` rather than ``float(mu_rg)`` /
    ``torch.full_like(A, float(mu_rg))`` -- calling ``float()`` on a tensor
    detaches it from the autograd graph, which would silently make
    ``d(log Z_h)/d(mu_rg)`` zero everywhere instead of raising an error.
    """
    k = torch.as_tensor(mode_index.grasp_ids(), device=device, dtype=torch.int64)
    m = torch.as_tensor(mode_index.family_ids(), device=device, dtype=torch.int64)
    same_grasp = k[:, None] == k[None, :]
    same_family = m[:, None] == m[None, :]

    U = mode_index.num_modes
    mu_rg_t = torch.as_tensor(mu_rg, dtype=dtype, device=device)
    mu_sw_t = torch.as_tensor(mu_sw, dtype=dtype, device=device)
    zero = torch.zeros((), dtype=dtype, device=device)
    A = zero.expand(U, U)
    ik_switch = same_grasp & (~same_family)
    regrasp = ~same_grasp
    A = torch.where(ik_switch, mu_sw_t.expand(U, U), A)
    A = torch.where(regrasp, mu_rg_t.expand(U, U), A)
    return A


def action_type(mode_index: ModeIndex, u: int, v: int) -> str:
    """Return "stay" | "ik_switch" | "regrasp" for a source/target mode pair."""
    if u == v:
        return "stay"
    ku, kv = mode_index.grasp_of(u), mode_index.grasp_of(v)
    mu, mv = mode_index.family_of(u), mode_index.family_of(v)
    if ku == kv:
        assert mu != mv, "same grasp + same family with u != v is impossible in a flat layout"
        return "ik_switch"
    return "regrasp"
