"""Exp1 exact prior-mass spectrum: ``S_hk``, ``Q_k``, ``F_K``.

Pure-numeric module (no WRS). Operates on hard-pass proposals that already
carry ``log_s_h_by_k`` / ``j_shgdp`` / ``C* = n_rg_star + n_sw_star``.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from experiment.protocol_v2 import transition_prior
from experiment.protocol_v2.mode_index import ModeIndex
from experiment.protocol_v2.prior_v7_protocol import PRIOR_MASS_COVERAGE
from experiment.protocol_v2.stats import bootstrap_ci


@dataclass(frozen=True)
class SpectrumEntry:
    task_id: str
    proposal_id: str
    j_shgdp: float
    c_star: int
    log_s_h_by_k: tuple[float, ...]
    log_s_h: float
    log_n_paths_by_k: tuple[float, ...] | None = None


def _exp_safe(log_v: float) -> float:
    return float(math.exp(log_v)) if math.isfinite(log_v) else 0.0


def pi_m(
    lambda_rg: float,
    lambda_sw: float,
    num_release_layers: int,
    *,
    num_grasps: int = 57,
    num_families: int = 8,
    max_k: int | None = None,
) -> tuple[float, ...]:
    mi = ModeIndex(num_grasps=num_grasps, num_families=num_families)
    prior = transition_prior.layer_probabilities(
        lambda_rg, lambda_sw, mi, int(num_release_layers),
    )
    return transition_prior.prior_mass_by_release_count(prior, max_k=max_k)


def k_max_from_pi(pi: Sequence[float], mass_threshold: float = PRIOR_MASS_COVERAGE) -> int:
    cum = 0.0
    for k, mass in enumerate(pi):
        cum += float(mass)
        if cum + 1e-15 >= float(mass_threshold):
            return int(k)
    return max(0, len(pi) - 1)


def s_h_by_k(log_s_h_by_k: Sequence[float], k_max: int) -> np.ndarray:
    out = np.zeros(k_max + 1, dtype=np.float64)
    for k in range(k_max + 1):
        if k < len(log_s_h_by_k):
            out[k] = _exp_safe(float(log_s_h_by_k[k]))
    return out


def q_k(s_hk: np.ndarray, pi: Sequence[float]) -> np.ndarray:
    out = np.zeros_like(s_hk)
    for k in range(len(s_hk)):
        denom = float(pi[k]) if k < len(pi) else 0.0
        out[k] = float(s_hk[k] / denom) if denom > 1e-30 else float("nan")
    return out


def f_k(s_hk: np.ndarray, s_h_total: float | None = None) -> np.ndarray:
    """Cumulative contribution; prefer exact ``S_h`` when spectrum is k-capped."""
    total = float(s_h_total) if (s_h_total is not None and s_h_total > 0.0) else float(s_hk.sum())
    if total <= 0.0:
        return np.full_like(s_hk, np.nan)
    return np.cumsum(s_hk) / total


def raw_width_at(log_n_paths_by_k: Sequence[float] | None, k: int) -> float:
    if log_n_paths_by_k is None or k >= len(log_n_paths_by_k):
        return 0.0
    return _exp_safe(float(log_n_paths_by_k[k]))


def _tertile_labels(values: Sequence[float]) -> list[str]:
    """Assign low/mid/high by ascending value (low = best / smallest J)."""
    n = len(values)
    order = np.argsort(np.asarray(values, dtype=np.float64), kind="stable")
    labels = ["mid"] * n
    if n < 3:
        # Degenerate: put everything in mid so the stratum is dropped later.
        return labels
    edges = np.linspace(0, n, 4, dtype=int)
    for rank, idx in enumerate(order):
        if rank < edges[1]:
            labels[idx] = "low"
        elif rank < edges[2]:
            labels[idx] = "mid"
        else:
            labels[idx] = "high"
    return labels


def stratify_and_group(
    entries: Sequence[SpectrumEntry],
    *,
    min_stratum_n: int = 5,
) -> dict[str, list[SpectrumEntry]]:
    """Group by (task_id, C*) then J tertile; keep strata with n >= min."""
    by_stratum: dict[tuple[str, int], list[SpectrumEntry]] = defaultdict(list)
    for e in entries:
        if not math.isfinite(e.j_shgdp):
            continue
        by_stratum[(e.task_id, int(e.c_star))].append(e)

    groups: dict[str, list[SpectrumEntry]] = {"low": [], "mid": [], "high": []}
    for _key, rows in by_stratum.items():
        if len(rows) < int(min_stratum_n):
            continue
        labels = _tertile_labels([r.j_shgdp for r in rows])
        for lab, row in zip(labels, rows):
            groups[lab].append(row)
    return groups


def summarize_groups(
    groups: dict[str, list[SpectrumEntry]],
    *,
    lambda_rg: float,
    lambda_sw: float,
    num_release_layers: int | None = None,
    mass_threshold: float = PRIOR_MASS_COVERAGE,
    n_bootstrap: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    # Stored spectra may be k-capped (see hgdp_verify); use a large
    # representative M so π_M≈Poisson(Λ) matches the paper's waypoint regime.
    if num_release_layers is None:
        num_release_layers = 80
    pi_ref = pi_m(lambda_rg, lambda_sw, int(num_release_layers))
    k_max = k_max_from_pi(pi_ref, mass_threshold)
    pi_ref = tuple(pi_ref[k] for k in range(k_max + 1))

    # Task-level bootstrap: resample tasks, then average within groups.
    task_ids = sorted({
        e.task_id for g in groups.values() for e in g
    })
    rng = np.random.default_rng(seed)

    def _group_curves(entries: list[SpectrumEntry]) -> tuple[np.ndarray, np.ndarray]:
        if not entries:
            nan = np.full(k_max + 1, np.nan)
            return nan, nan
        q_mat = []
        f_mat = []
        for e in entries:
            s = s_h_by_k(e.log_s_h_by_k, k_max)
            q_mat.append(q_k(s, pi_ref))
            s_h_tot = _exp_safe(float(e.log_s_h)) if math.isfinite(e.log_s_h) else None
            f_mat.append(f_k(s, s_h_tot))
        return np.nanmean(np.asarray(q_mat), axis=0), np.nanmean(np.asarray(f_mat), axis=0)

    out: dict[str, Any] = {
        "k_max": int(k_max),
        "pi_m": list(pi_ref),
        "num_release_layers": int(num_release_layers),
        "lambda_rg": float(lambda_rg),
        "lambda_sw": float(lambda_sw),
        "groups": {},
        "aux_raw_width": {},
    }
    for name, entries in groups.items():
        q_mean, f_mean = _group_curves(entries)
        # Bootstrap over tasks represented in this group.
        by_task: dict[str, list[SpectrumEntry]] = defaultdict(list)
        for e in entries:
            by_task[e.task_id].append(e)
        tids = list(by_task.keys())
        q_boot = []
        f_boot = []
        if tids:
            for _ in range(int(n_bootstrap)):
                sample_ids = rng.choice(tids, size=len(tids), replace=True)
                sample = [e for tid in sample_ids for e in by_task[tid]]
                q_b, f_b = _group_curves(sample)
                q_boot.append(q_b)
                f_boot.append(f_b)
        q_boot_a = np.asarray(q_boot) if q_boot else np.empty((0, k_max + 1))
        f_boot_a = np.asarray(f_boot) if f_boot else np.empty((0, k_max + 1))

        def _ci(arr: np.ndarray, mean: np.ndarray) -> list[list[float]]:
            if arr.size == 0:
                return [[float("nan"), float("nan")] for _ in range(k_max + 1)]
            lo = np.nanquantile(arr, 0.025, axis=0)
            hi = np.nanquantile(arr, 0.975, axis=0)
            return [[float(lo[k]), float(hi[k])] for k in range(k_max + 1)]

        # Auxiliary raw counts at C* and C*+1 (not the main metric).
        w_c, w_c1 = [], []
        for e in entries:
            w_c.append(raw_width_at(e.log_n_paths_by_k, e.c_star))
            w_c1.append(raw_width_at(e.log_n_paths_by_k, e.c_star + 1))
        w_c_point, w_c_ci = bootstrap_ci(w_c) if w_c else (float("nan"), (float("nan"), float("nan")))
        w_c1_point, w_c1_ci = bootstrap_ci(w_c1) if w_c1 else (float("nan"), (float("nan"), float("nan")))

        out["groups"][name] = {
            "n_proposals": len(entries),
            "n_tasks": len(tids),
            "Q_k_mean": [float(x) for x in q_mean],
            "Q_k_ci95": _ci(q_boot_a, q_mean),
            "F_K_mean": [float(x) for x in f_mean],
            "F_K_ci95": _ci(f_boot_a, f_mean),
        }
        out["aux_raw_width"][name] = {
            "W_Cstar_mean": w_c_point,
            "W_Cstar_ci95": list(w_c_ci),
            "W_Cstar_plus1_mean": w_c1_point,
            "W_Cstar_plus1_ci95": list(w_c1_ci),
        }
    out["n_tasks_in_analysis"] = len(task_ids)
    return out


def offline_lambda_sensitivity(
    entries: Sequence[SpectrumEntry],
    *,
    lambdas: Sequence[float] = (0.5, 1.0, 2.0),
    num_release_layers: int = 40,
    mass_threshold: float = PRIOR_MASS_COVERAGE,
) -> dict[str, Any]:
    """Recompute ``Q_k`` grouping under alternate total ``Lambda`` values.

    Uses the stored hard-pass ``log_s_h_by_k`` only as a validity support
    skeleton is NOT available offline for reweighting individual paths;
    therefore this sensitivity reuses the already-computed level masses
    only when they were produced under the frozen prior. For true
    reweighting, callers must rescore with a new ``lambda_*`` online.
    Here we report the frozen-prior spectrum under each Lambda's own
    ``π_M`` / ``K_max`` (denominator sensitivity), which is the offline
    check allowed by the plan when masks are not stored.
    """
    groups = stratify_and_group(entries)
    out: dict[str, Any] = {}
    for lam in lambdas:
        half = 0.5 * float(lam)
        out[f"Lambda={lam:g}"] = summarize_groups(
            groups,
            lambda_rg=half,
            lambda_sw=half,
            num_release_layers=num_release_layers,
            mass_threshold=mass_threshold,
            n_bootstrap=500,
        )
    return out
