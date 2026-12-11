"""Enumerate distinct C*=2 release skeletons (exactly two non-stay releases)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from new_experiment.core.cstar1_skeletons import CStar1Skeleton, _as_bool_np, zero_release_reachability
from new_experiment.core.mode_index import ModeIndex, action_type


@dataclass(frozen=True)
class CStar2Skeleton:
    hop1: CStar1Skeleton
    hop2: CStar1Skeleton

    @property
    def kind(self) -> str:
        if self.hop1.kind == self.hop2.kind:
            return self.hop1.kind
        return "mixed"

    @property
    def signature(self) -> tuple:
        return self.hop1.signature + self.hop2.signature

    def to_dict(self) -> dict:
        return {"hop1": self.hop1.to_dict(), "hop2": self.hop2.to_dict(), "kind": self.kind}


def _stay_layers(valid: np.ndarray, drag: np.ndarray, l0: int, u: int, l_max: int) -> list[int]:
    """Layers l0.. reachable by staying on mode u, up to l_max inclusive."""
    n_pos = valid.shape[0]
    if l0 >= n_pos or not valid[l0, u]:
        return []
    out = [l0]
    for l in range(l0, min(l_max, n_pos - 1)):
        if valid[l + 1, u] and drag[l, u]:
            out.append(l + 1)
        else:
            break
    return out


def enumerate_cstar2_skeletons(
    valid,
    drag_valid,
    mode_index: ModeIndex,
    *,
    kinds: tuple[str, ...] = ("regrasp",),
    max_skeletons: int = 300,
) -> list[CStar2Skeleton]:
    """Two sequential releases with stay-only prefix / middle / suffix."""
    valid_np = _as_bool_np(valid)
    drag_np = _as_bool_np(drag_valid)
    n_pos, U = valid_np.shape
    if n_pos < 4:
        return []
    if U != mode_index.num_modes:
        raise ValueError(f"U={U} != mode_index.num_modes={mode_index.num_modes}")

    reach0, reachT = zero_release_reachability(valid_np, drag_np)
    kind_set = set(kinds)
    out: list[CStar2Skeleton] = []
    seen: set[tuple] = set()

    def _hop(l, u, v) -> CStar1Skeleton | None:
        if u == v or not valid_np[l, v]:
            return None
        kind = action_type(mode_index, u, v)
        if kind not in kind_set:
            return None
        if l + 1 >= n_pos or not (valid_np[l + 1, v] and drag_np[l, v]):
            return None
        return CStar1Skeleton(
            layer=int(l),
            u_src=int(u),
            u_dst=int(v),
            kind=kind,
            g_src=mode_index.grasp_of(u),
            g_dst=mode_index.grasp_of(v),
            fam_src=mode_index.family_of(u),
            fam_dst=mode_index.family_of(v),
        )

    for l1 in range(1, n_pos - 2):
        us = np.flatnonzero(reach0[l1])
        vs = np.flatnonzero(valid_np[l1])
        for u in us:
            for v in vs:
                h1 = _hop(l1, int(u), int(v))
                if h1 is None:
                    continue
                mid = _stay_layers(valid_np, drag_np, l1 + 1, int(v), n_pos - 2)
                for l2 in mid:
                    if l2 <= l1:
                        continue
                    ws = np.flatnonzero(valid_np[l2])
                    for w in ws:
                        h2 = _hop(int(l2), int(v), int(w))
                        if h2 is None:
                            continue
                        if not (l2 + 1 < n_pos and reachT[l2 + 1, int(w)]):
                            continue
                        sk = CStar2Skeleton(hop1=h1, hop2=h2)
                        if sk.signature in seen:
                            continue
                        seen.add(sk.signature)
                        out.append(sk)
                        if len(out) >= int(max_skeletons):
                            out.sort(key=lambda s: (s.kind, s.hop1.layer, s.hop2.layer))
                            return out

    out.sort(key=lambda s: (s.kind, s.hop1.layer, s.hop2.layer, s.hop1.u_src, s.hop2.u_dst))
    return out
