"""Enumerate distinct C*=1 release skeletons from hard graph masks.

A C*=1 skeleton (mu_rg=mu_sw=1) is exactly one non-stay release at an
interior waypoint ``l``, with a zero-release prefix into the source mode
and a zero-release suffix out of the target mode.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch

from new_experiment.core.mode_index import ModeIndex, action_type


@dataclass(frozen=True)
class CStar1Skeleton:
    layer: int
    u_src: int
    u_dst: int
    kind: str  # "regrasp" | "ik_switch"
    g_src: int
    g_dst: int
    fam_src: int
    fam_dst: int

    @property
    def signature(self) -> tuple:
        return (self.layer, self.kind, self.g_src, self.g_dst, self.fam_src, self.fam_dst)

    def to_dict(self) -> dict:
        return asdict(self)


def _as_bool_np(x) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy().astype(bool)
    return np.asarray(x, dtype=bool)


def zero_release_reachability(
    valid: np.ndarray,
    drag_valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """reach0[l,u] / reachT[l,u] under stay-only drag transitions."""
    n_pos, U = valid.shape
    L = n_pos - 1
    reach0 = np.zeros((n_pos, U), dtype=bool)
    reach0[0] = valid[0]
    for l in range(L):
        for u in range(U):
            if reach0[l, u] and valid[l + 1, u] and drag_valid[l, u]:
                reach0[l + 1, u] = True

    reachT = np.zeros((n_pos, U), dtype=bool)
    reachT[-1] = valid[-1]
    for l in range(L - 1, -1, -1):
        for u in range(U):
            if valid[l, u] and valid[l + 1, u] and drag_valid[l, u] and reachT[l + 1, u]:
                reachT[l, u] = True
    return reach0, reachT


def enumerate_cstar1_skeletons(
    valid,
    drag_valid,
    mode_index: ModeIndex,
    *,
    kinds: tuple[str, ...] = ("regrasp", "ik_switch"),
) -> list[CStar1Skeleton]:
    """Distinct C*=1 release events as (layer, u_src, u_dst, kind)."""
    valid_np = _as_bool_np(valid)
    drag_np = _as_bool_np(drag_valid)
    n_pos, U = valid_np.shape
    if n_pos < 3:
        return []
    if U != mode_index.num_modes:
        raise ValueError(f"U={U} != mode_index.num_modes={mode_index.num_modes}")

    reach0, reachT = zero_release_reachability(valid_np, drag_np)
    kind_set = set(kinds)
    out: list[CStar1Skeleton] = []
    seen: set[tuple] = set()

    for l in range(1, n_pos - 1):
        for u in range(U):
            if not reach0[l, u]:
                continue
            for v in range(U):
                if u == v or not valid_np[l, v]:
                    continue
                kind = action_type(mode_index, u, v)
                if kind not in kind_set:
                    continue
                if not (valid_np[l + 1, v] and drag_np[l, v] and reachT[l + 1, v]):
                    continue
                sk = CStar1Skeleton(
                    layer=int(l),
                    u_src=int(u),
                    u_dst=int(v),
                    kind=kind,
                    g_src=mode_index.grasp_of(u),
                    g_dst=mode_index.grasp_of(v),
                    fam_src=mode_index.family_of(u),
                    fam_dst=mode_index.family_of(v),
                )
                if sk.signature in seen:
                    continue
                seen.add(sk.signature)
                out.append(sk)

    out.sort(key=lambda s: (s.kind, s.layer, s.u_src, s.u_dst))
    return out


def reconstruct_mode_path(skeleton: CStar1Skeleton, n_pos: int) -> list[int]:
    """Canonical mode path: stay on u_src until layer l, then stay on u_dst."""
    path = [skeleton.u_src] * skeleton.layer + [skeleton.u_dst] * (n_pos - skeleton.layer)
    return path
