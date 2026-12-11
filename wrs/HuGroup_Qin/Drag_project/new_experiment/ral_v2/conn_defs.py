"""Connectivity scores for the J_shgdp definition comparison."""
from __future__ import annotations

import math

import numpy as np
import torch

from new_experiment.core.hgdp import viterbi_best_path
from new_experiment.core.hgdp_spectrum import collapse_k, log_w_by_rs, s_h_from_log_w
from new_experiment.core.mode_index import ModeIndex, action_matrix
from new_experiment.core.transition_prior import layer_prior

MAX_RS = 4
LAM = 0.25


def flat_layer_prior(mi: ModeIndex, m: int, lam: float):
    return layer_prior(float(lam), mi, int(m))


def _logfact(n: int) -> float:
    if n <= 1:
        return 0.0
    return float(math.lgamma(n + 1.0))


def scores_from_masks(valid: np.ndarray, drag: np.ndarray, k_grasps: int, lam: float = LAM) -> dict:
    mi = ModeIndex(num_grasps=int(k_grasps), num_families=8)
    v = torch.as_tensor(valid, dtype=torch.bool)
    d = torch.as_tensor(drag, dtype=torch.bool)
    m = max(int(v.shape[0]) - 2, 0)
    log_w = log_w_by_rs(v, d, mi, max_r=min(MAX_RS, m), max_s=min(MAX_RS, m))
    log_wk = collapse_k(log_w)
    ks = [k for k, lw in enumerate(log_wk) if math.isfinite(float(lw))]
    c_star = min(ks) if ks else float("inf")
    parts = [float(x) for x in log_w.ravel() if math.isfinite(float(x))]
    q_all = float(np.logaddexp.reduce(np.asarray(parts))) if parts else float("-inf")
    q_min = float("-inf")
    if math.isfinite(c_star):
        mins = []
        for r in range(log_w.shape[0]):
            for s in range(log_w.shape[1]):
                if r + s == int(c_star) and math.isfinite(float(log_w[r, s])):
                    mins.append(float(log_w[r, s]))
        if mins:
            q_min = float(np.logaddexp.reduce(np.asarray(mins)))
    q_avg = q_all / float(m) if m > 0 and math.isfinite(q_all) else float("-inf")
    loc = []
    for r in range(log_w.shape[0]):
        for s in range(log_w.shape[1]):
            lw = float(log_w[r, s])
            stay = m - r - s
            if stay < 0 or not math.isfinite(lw):
                continue
            loc.append(lw - (_logfact(m) - _logfact(r) - _logfact(s) - _logfact(stay)))
    q_loc = float(np.logaddexp.reduce(np.asarray(loc))) if loc else float("-inf")
    prior = layer_prior(float(lam), mi, m)
    sc = s_h_from_log_w(log_w, prior, num_modes=int(mi.num_modes))
    q_prior = float(sc.log_s_h) if math.isfinite(sc.log_s_h) else float("-inf")
    j = -q_prior if math.isfinite(q_prior) else float("inf")
    q_flat = q_prior
    A = action_matrix(mi, 1.0, 1.0, dtype=torch.float64)
    path, cost, n_rg, n_sw = viterbi_best_path(v, d, A, mi)
    return {
        "c_star": c_star if math.isfinite(c_star) else None,
        "n_waypoints": int(v.shape[0]),
        "M": m,
        "K": int(k_grasps),
        "U": int(mi.num_modes),
        "hard_pass": path is not None,
        "viterbi_c": None if path is None else float(cost),
        "n_rg_star": None if path is None else int(n_rg),
        "n_sw_star": None if path is None else int(n_sw),
        "Q_all": q_all,
        "Q_min": q_min,
        "Q_avg": q_avg,
        "Q_loc": q_loc,
        "Q_prior": q_prior,
        "Q_flat": q_flat,
        "j_shgdp": j,
    }


def cstar_only(valid: np.ndarray, drag: np.ndarray, k_grasps: int) -> float:
    mi = ModeIndex(num_grasps=int(k_grasps), num_families=8)
    v = torch.as_tensor(valid, dtype=torch.bool)
    d = torch.as_tensor(drag, dtype=torch.bool)
    A = action_matrix(mi, 1.0, 1.0, dtype=torch.float64)
    path, cost, _, _ = viterbi_best_path(v, d, A, mi)
    return float("inf") if path is None else float(cost)


def n_disjoint(valid: np.ndarray, drag: np.ndarray, k_grasps: int, cap: int = 16) -> int:
    mi = ModeIndex(num_grasps=int(k_grasps), num_families=8)
    v = torch.as_tensor(valid, dtype=torch.bool).clone()
    d = torch.as_tensor(drag, dtype=torch.bool)
    A = action_matrix(mi, 1.0, 1.0, dtype=torch.float64)
    n = 0
    for _ in range(cap):
        path, _, _, _ = viterbi_best_path(v, d, A, mi)
        if path is None:
            break
        n += 1
        for l, u in enumerate(path):
            v[l, int(u)] = False
    return n


def drop_nodes(valid: np.ndarray, frac: float, rng: np.random.Generator) -> np.ndarray:
    out = np.array(valid, dtype=bool, copy=True)
    idx = np.argwhere(out)
    if idx.shape[0] == 0 or frac <= 0:
        return out
    n = max(1, int(round(frac * idx.shape[0])))
    pick = rng.choice(idx.shape[0], size=min(n, idx.shape[0]), replace=False)
    for i in pick:
        out[tuple(idx[i])] = False
    return out


def drop_edges(drag: np.ndarray, frac: float, rng: np.random.Generator) -> np.ndarray:
    out = np.array(drag, dtype=bool, copy=True)
    idx = np.argwhere(out)
    if idx.shape[0] == 0 or frac <= 0:
        return out
    n = max(1, int(round(frac * idx.shape[0])))
    pick = rng.choice(idx.shape[0], size=min(n, idx.shape[0]), replace=False)
    for i in pick:
        out[tuple(idx[i])] = False
    return out


def resample_se2(se2: np.ndarray, n: int) -> np.ndarray:
    se2 = np.asarray(se2, dtype=np.float64)
    n = max(int(n), 2)
    if se2.shape[0] == n:
        return se2.copy()
    xy = se2[:, :2]
    th = np.unwrap(se2[:, 2])
    step = np.linalg.norm(np.diff(xy, axis=0), axis=1) + 0.1 * np.abs(np.diff(th))
    s = np.concatenate([[0.0], np.cumsum(step)])
    if s[-1] <= 0:
        s = np.linspace(0.0, 1.0, se2.shape[0])
    else:
        s = s / s[-1]
    t = np.linspace(0.0, 1.0, n)
    out = np.stack([np.interp(t, s, se2[:, 0]), np.interp(t, s, se2[:, 1]), np.interp(t, s, th)], 1)
    out[:, 2] = np.mod(out[:, 2], 2.0 * np.pi)
    return out


def perturb_se2(se2: np.ndarray, sig_xy: float, sig_th: float, rng: np.random.Generator) -> np.ndarray:
    out = np.asarray(se2, dtype=np.float64).copy()
    noise = rng.normal(0.0, 1.0, out.shape)
    noise[:, 0] *= sig_xy
    noise[:, 1] *= sig_xy
    noise[:, 2] *= sig_th
    noise[0] = 0.0
    noise[-1] = 0.0
    out += noise
    out[:, 2] = np.mod(out[:, 2], 2.0 * np.pi)
    return out


def dup_catalog(valid: np.ndarray, drag: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.concatenate([valid, valid], 1), np.concatenate([drag, drag], 1)
