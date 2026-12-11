"""Two-dimensional hard-valid path counts ``W_{r,s}`` and analytic re-scoring.

Caches once per trajectory (independent of Λ), then

    S_{h,r,s} = (1/U) * p_st^{M-r-s} * (p_rel/(U-1))^{r+s} * W_{r,s}

for any prior without re-running IK/HG-DP.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from new_experiment.core.mode_index import ModeIndex
from new_experiment.core.transition_prior import ReleaseLayerPrior, log_init_prior

_NEG_INF = float("-inf")


def _log_sub_exp(log_a: float, log_b: float) -> float:
    if not math.isfinite(log_a):
        return _NEG_INF
    if not math.isfinite(log_b):
        return float(log_a)
    if log_b > log_a:
        return _NEG_INF
    diff = log_b - log_a
    if diff > -1e-15:
        return _NEG_INF
    return float(log_a + math.log1p(-math.exp(diff)))


def log_w_by_rs(
    valid: torch.Tensor,
    drag_valid: torch.Tensor,
    mode_index: ModeIndex,
    *,
    max_r: int | None = None,
    max_s: int | None = None,
) -> np.ndarray:
    """``log W[r, s]`` = log(# hard-valid paths with exactly ``r`` regrasps and ``s`` IK switches).

    Shape ``[max_r+1, max_s+1]``. Complexity ``O(L * U * R * S)``.
    """
    valid_np = valid.detach().cpu().numpy().astype(bool)
    drag_np = drag_valid.detach().cpu().numpy().astype(bool)
    L_plus_1, U = valid_np.shape
    if L_plus_1 < 2:
        raise ValueError("log_w_by_rs requires at least 2 waypoints")
    if U != int(mode_index.num_modes):
        raise ValueError("mode_index.num_modes must match valid.shape[1]")
    L = L_plus_1 - 1
    m_layers = max(L - 1, 0)
    r_max = int(m_layers if max_r is None else max_r)
    s_max = int(m_layers if max_s is None else max_s)
    r_max = max(r_max, 0)
    s_max = max(s_max, 0)

    grasps = np.asarray(mode_index.grasp_ids(), dtype=np.int64)
    unique_grasps = sorted(set(int(g) for g in grasps.tolist()))

    # log_f[u, r, s]
    log_f = np.full((U, r_max + 1, s_max + 1), _NEG_INF, dtype=np.float64)
    for u in range(U):
        if valid_np[0, u]:
            log_f[u, 0, 0] = 0.0

    log_f_next = np.full_like(log_f, _NEG_INF)
    for u in range(U):
        if valid_np[1, u] and drag_np[0, u]:
            log_f_next[u] = log_f[u]
    log_f = log_f_next

    for l in range(1, L_plus_1 - 1):
        log_all = np.full((r_max + 1, s_max + 1), _NEG_INF, dtype=np.float64)
        log_by_g = {
            g: np.full((r_max + 1, s_max + 1), _NEG_INF, dtype=np.float64)
            for g in unique_grasps
        }
        for u in range(U):
            g = int(grasps[u])
            for r in range(r_max + 1):
                for s in range(s_max + 1):
                    src = float(log_f[u, r, s])
                    if not math.isfinite(src):
                        continue
                    cur_all = float(log_all[r, s])
                    log_all[r, s] = (
                        float(np.logaddexp(cur_all, src)) if math.isfinite(cur_all) else src
                    )
                    cur_g = float(log_by_g[g][r, s])
                    log_by_g[g][r, s] = (
                        float(np.logaddexp(cur_g, src)) if math.isfinite(cur_g) else src
                    )

        log_r = np.full_like(log_f, _NEG_INF)
        for v in range(U):
            if not valid_np[l, v]:
                continue
            g_v = int(grasps[v])
            for r in range(r_max + 1):
                for s in range(s_max + 1):
                    src_v = float(log_f[v, r, s])
                    # Stay: same (r, s)
                    if math.isfinite(src_v):
                        cur = float(log_r[v, r, s])
                        log_r[v, r, s] = (
                            float(np.logaddexp(cur, src_v)) if math.isfinite(cur) else src_v
                        )
                    # IK switch: same grasp, other family → (r, s+1)
                    if s < s_max:
                        log_same_g = float(log_by_g[g_v][r, s])
                        log_others_sw = _log_sub_exp(log_same_g, src_v)
                        if math.isfinite(log_others_sw):
                            cur = float(log_r[v, r, s + 1])
                            log_r[v, r, s + 1] = (
                                float(np.logaddexp(cur, log_others_sw))
                                if math.isfinite(cur) else log_others_sw
                            )
                    # Regrasp: other grasps → (r+1, s)
                    if r < r_max:
                        log_others_rg = _log_sub_exp(
                            float(log_all[r, s]), float(log_by_g[g_v][r, s]),
                        )
                        if math.isfinite(log_others_rg):
                            cur = float(log_r[v, r + 1, s])
                            log_r[v, r + 1, s] = (
                                float(np.logaddexp(cur, log_others_rg))
                                if math.isfinite(cur) else log_others_rg
                            )

        log_f_next = np.full_like(log_f, _NEG_INF)
        for w in range(U):
            if valid_np[l + 1, w] and drag_np[l, w]:
                log_f_next[w] = log_r[w]
        log_f = log_f_next

    out = np.full((r_max + 1, s_max + 1), _NEG_INF, dtype=np.float64)
    for r in range(r_max + 1):
        for s in range(s_max + 1):
            vals = log_f[:, r, s]
            finite = vals[np.isfinite(vals)]
            if finite.size:
                out[r, s] = float(np.logaddexp.reduce(finite))
    return out


@dataclass(frozen=True)
class SpectrumScore:
    log_s_h: float
    s_h_rs: np.ndarray          # [R+1, S+1]
    pi_rs: np.ndarray           # [R+1, S+1]
    q_rs: np.ndarray            # [R+1, S+1]
    truncated_mass: float       # prior mass outside the (r,s) grid


def prior_mass_by_rs(prior: ReleaseLayerPrior, max_r: int, max_s: int) -> np.ndarray:
    """Template prior mass ``π_M(r,s)`` on a truncated grid."""
    m_val = int(prior.num_release_layers)
    out = np.zeros((max_r + 1, max_s + 1), dtype=np.float64)
    if m_val <= 0:
        out[0, 0] = 1.0
        return out
    p_st = float(prior.p_stay)
    p_rg = float(getattr(prior, "p_rg", 0.0))
    p_sw = float(getattr(prior, "p_sw", 0.0))
    for r in range(max_r + 1):
        for s in range(max_s + 1):
            k = r + s
            if k > m_val:
                continue
            # Multinomial: M! / (r! s! stay!) * p_rg^r p_sw^s p_st^stay
            stay = m_val - k
            coef = math.factorial(m_val) / (
                math.factorial(r) * math.factorial(s) * math.factorial(stay)
            )
            out[r, s] = coef * (p_rg ** r) * (p_sw ** s) * (p_st ** stay)
    return out


def s_h_from_log_w(
    log_w: np.ndarray,
    prior: ReleaseLayerPrior,
    num_modes: int,
) -> SpectrumScore:
    """Analytic ``S_h`` / ``S_{h,r,s}`` / ``Q_{r,s}`` from cached ``log W``."""
    r_max, s_max = int(log_w.shape[0]) - 1, int(log_w.shape[1]) - 1
    pi = prior_mass_by_rs(prior, r_max, s_max)
    truncated = max(0.0, 1.0 - float(pi.sum()))
    log_init = log_init_prior(num_modes)
    # Per-path prior weight for a path with (r,s):
    #   P_0 = (1/U) * p_st^{M-r-s} * (p_rg/n_rg)^r * (p_sw/n_sw)^s
    m_val = int(prior.num_release_layers)
    s_h_rs = np.zeros_like(log_w, dtype=np.float64)
    for r in range(r_max + 1):
        for s in range(s_max + 1):
            lw = float(log_w[r, s])
            if not math.isfinite(lw):
                continue
            stay = m_val - r - s
            if stay < 0:
                continue
            log_p_path = log_init
            if stay > 0:
                if prior.p_stay <= 0.0:
                    continue
                log_p_path += stay * math.log(prior.p_stay)
            k = r + s
            if k > 0:
                log_rel = math.log(prior.p_rel / prior.n_rel) if prior.p_rel > 0.0 and prior.n_rel > 0 else _NEG_INF
                if not math.isfinite(log_rel):
                    continue
                log_p_path += k * log_rel
            s_h_rs[r, s] = math.exp(log_p_path + lw)

    s_h = float(s_h_rs.sum())
    log_s_h = math.log(s_h) if s_h > 0.0 else _NEG_INF
    q_rs = np.zeros_like(s_h_rs)
    for r in range(r_max + 1):
        for s in range(s_max + 1):
            if pi[r, s] > 0.0:
                q_rs[r, s] = min(1.0, s_h_rs[r, s] / pi[r, s])
    return SpectrumScore(
        log_s_h=log_s_h,
        s_h_rs=s_h_rs,
        pi_rs=pi,
        q_rs=q_rs,
        truncated_mass=truncated,
    )


def collapse_k(log_w: np.ndarray) -> np.ndarray:
    """Collapse ``log W[r,s]`` to ``log W_k`` where ``k = r + s``."""
    r_max, s_max = log_w.shape[0] - 1, log_w.shape[1] - 1
    k_max = r_max + s_max
    out = np.full(k_max + 1, _NEG_INF, dtype=np.float64)
    for r in range(r_max + 1):
        for s in range(s_max + 1):
            lw = float(log_w[r, s])
            if not math.isfinite(lw):
                continue
            k = r + s
            cur = float(out[k])
            out[k] = float(np.logaddexp(cur, lw)) if math.isfinite(cur) else lw
    return out
