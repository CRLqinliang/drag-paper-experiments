"""exp_plan 3.5 / 4.5：轨迹级标量（单 grasp、多窗能量向量 E[w]）。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

from .grasp_stats import e_max, e_mean, n_out, rho_coverage, soft_bottleneck_energy, violation_sum


@dataclass
class MixtureWeights:
    a_avg: float = 1.0
    a_max: float = 1.0
    a_bn: float = 1.0


def scores_for_one_grasp(
    e_windows: np.ndarray,
    gamma_feas: float,
    beta: float,
    mix: MixtureWeights,
) -> Dict[str, float]:
    """返回各「越大越像可行 / 分越低」的 S_*（与 EBM 能量符号一致时用于 ROC: 取 -E 或本文档的 S 定义）。"""

    e = np.asarray(e_windows, dtype=np.float64).flatten()
    if e.size == 0:
        return {
            "E_mean": float("nan"),
            "E_max": float("nan"),
            "E_bn": float("nan"),
            "N_out": 0,
            "rho": 0.0,
            "violation": 0.0,
            "S_mean": float("nan"),
            "S_max": float("nan"),
            "S_bn": float("nan"),
            "S_viol": 0.0,
            "S_out": 0.0,
            "S_mix": float("nan"),
            "margin": float("nan"),
        }
    em = e_mean(e)
    ex = e_max(e)
    ebn = soft_bottleneck_energy(e, beta)
    no = n_out(e, gamma_feas)
    rh = rho_coverage(e, gamma_feas)
    viol = violation_sum(e, gamma_feas)
    mrg = float(gamma_feas) - ex
    s_mean = -em
    s_max = -ex
    s_bn = -ebn
    s_viol = -viol
    s_out = -float(no)
    s_mix = -(mix.a_avg * em + mix.a_max * ex + mix.a_bn * ebn)
    return {
        "E_mean": em,
        "E_max": ex,
        "E_bn": ebn,
        "N_out": no,
        "rho": rh,
        "violation": viol,
        "S_mean": s_mean,
        "S_max": s_max,
        "S_bn": s_bn,
        "S_viol": s_viol,
        "S_out": s_out,
        "S_mix": s_mix,
        "margin": mrg,
    }
