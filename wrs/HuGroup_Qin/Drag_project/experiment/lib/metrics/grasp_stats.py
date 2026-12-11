"""Grasp 级轨迹统计量：N_out, rho, E_mean, E_max, E_bn, margin（exp_plan 3.3）。"""

from __future__ import annotations

import numpy as np


def n_out(energies: np.ndarray, gamma_feas: float) -> int:
    e = np.asarray(energies, dtype=np.float64).flatten()
    return int(np.sum(e > float(gamma_feas)))


def rho_coverage(energies: np.ndarray, gamma_feas: float) -> float:
    e = np.asarray(energies, dtype=np.float64).flatten()
    if e.size == 0:
        return 0.0
    return float(np.mean((e <= float(gamma_feas)).astype(np.float64)))


def e_mean(energies: np.ndarray) -> float:
    return float(np.mean(energies))


def e_max(energies: np.ndarray) -> float:
    return float(np.max(energies)) if energies.size else 0.0


def logsumexp_beta(energies: np.ndarray, beta: float) -> float:
    e = np.asarray(energies, dtype=np.float64).flatten()
    if e.size == 0:
        return 0.0
    b = float(beta)
    m = float(np.max(e))
    return m + (1.0 / b) * (np.log(np.sum(np.exp(b * (e - m))) + 1e-20))


def soft_bottleneck_energy(energies: np.ndarray, beta: float) -> float:
    return logsumexp_beta(energies, beta)


def violation_sum(energies: np.ndarray, gamma_feas: float) -> float:
    e = np.asarray(energies, dtype=np.float64).flatten()
    g = float(gamma_feas)
    return float(np.sum(np.maximum(0.0, e - g)))


def cone_margin(energies: np.ndarray, gamma_feas: float) -> float:
    return float(gamma_feas) - e_max(energies)
