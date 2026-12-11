"""Preregistered IC diagnostic for J_dev / J_cmp adoption."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from experiment.protocol_v2.bo_objectives import FixedScales, TaskOutcome

LAMBDA_CMP_GRID = (0.025, 0.05, 0.1, 0.2)
N_DIAGNOSTIC_TASKS = 8
J_CMP_IMPROVE_FRAC = 0.10
AXIS_WORSEN_FRAC = 0.05


@dataclass(frozen=True)
class DiagnosticTaskPick:
    task_ids: list[str]
    plot_task_id: str
    difficulties: dict[str, float]
    quantiles: list[float]


def baseline_difficulty(outcomes: Sequence[TaskOutcome] | Sequence[dict[str, Any]]) -> dict[str, float]:
    """Higher = harder. Prefer SoftDP connectivity when available, else J_shgdp."""
    out: dict[str, float] = {}
    for o in outcomes:
        if isinstance(o, TaskOutcome):
            tid = o.task_id
            # Non-recovered / infinite => very hard.
            val = float(o.j_shgdp) if np.isfinite(o.j_shgdp) else 1e9
        else:
            tid = str(o["task_id"])
            if "connectivity" in o and np.isfinite(float(o["connectivity"])):
                val = float(o["connectivity"])
            elif "j_shgdp" in o and np.isfinite(float(o["j_shgdp"])):
                val = float(o["j_shgdp"])
            else:
                val = 1e9
        out[tid] = val
    return out


def select_diagnostic_tasks(
    calibration_task_ids: Sequence[str],
    difficulties: dict[str, float],
    *,
    n: int = N_DIAGNOSTIC_TASKS,
) -> DiagnosticTaskPick:
    """Pick ``n`` tasks at predefined difficulty quantiles; plot = median."""
    ids = [str(t) for t in calibration_task_ids]
    if len(ids) < n:
        raise ValueError(f"need at least {n} calibration tasks, got {len(ids)}")
    missing = [t for t in ids if t not in difficulties]
    if missing:
        raise KeyError(f"missing difficulties for tasks: {missing[:5]}")
    ordered = sorted(ids, key=lambda t: (float(difficulties[t]), t))
    # Evenly spaced quantile indices in [0, 1].
    qs = [i / float(n - 1) for i in range(n)] if n > 1 else [0.5]
    picks: list[str] = []
    for q in qs:
        idx = int(round(q * (len(ordered) - 1)))
        tid = ordered[idx]
        # Avoid duplicates by scanning outward.
        if tid in picks:
            for delta in range(1, len(ordered)):
                for cand in (idx - delta, idx + delta):
                    if 0 <= cand < len(ordered) and ordered[cand] not in picks:
                        tid = ordered[cand]
                        break
                if tid not in picks:
                    break
        picks.append(tid)
    plot_idx = n // 2
    return DiagnosticTaskPick(
        task_ids=picks,
        plot_task_id=picks[plot_idx],
        difficulties={t: float(difficulties[t]) for t in picks},
        quantiles=qs,
    )


def _recovered(outcomes: Sequence[TaskOutcome]) -> list[TaskOutcome]:
    return [o for o in outcomes if o.recovered_or_selected and np.isfinite(o.j_shgdp)]


def _mean_norm(values: Sequence[float], scale: float) -> float:
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size == 0:
        return float("inf")
    return float(np.mean(arr / max(float(scale), 1e-12)))


def evaluate_adoption_rule(
    plus_dev_outcomes: Sequence[TaskOutcome],
    cmp_outcomes_by_lambda: dict[float, Sequence[TaskOutcome]],
    scales: FixedScales,
    *,
    j_cmp_improve_frac: float = J_CMP_IMPROVE_FRAC,
    axis_worsen_frac: float = AXIS_WORSEN_FRAC,
) -> dict[str, Any]:
    """Relative to +Dev, adopt the smallest λ_cmp satisfying all thresholds."""
    base_rec = _recovered(plus_dev_outcomes)
    n_base = len(base_rec)
    base_ids = {o.task_id for o in base_rec}
    base_cmp = np.asarray([o.j_cmp for o in base_rec], dtype=np.float64)
    base_median_cmp = float(np.median(base_cmp)) if base_rec else float("inf")
    base_j_n = _mean_norm([o.j_shgdp for o in base_rec], scales.j_scale)
    base_d_n = _mean_norm([o.dev for o in base_rec], scales.dev_scale)

    candidates: list[dict[str, Any]] = []
    for lam in sorted(cmp_outcomes_by_lambda.keys()):
        outs = list(cmp_outcomes_by_lambda[lam])
        rec = _recovered(outs)
        n_rec = len(rec)
        paired_ids = sorted(base_ids & {o.task_id for o in rec})
        rec_map = {o.task_id: o for o in rec}
        base_map = {o.task_id: o for o in base_rec}
        if paired_ids:
            paired_cmp = np.asarray([rec_map[t].j_cmp for t in paired_ids], dtype=np.float64)
            paired_base_cmp = np.asarray([base_map[t].j_cmp for t in paired_ids], dtype=np.float64)
            median_cmp = float(np.median(paired_cmp))
            median_base = float(np.median(paired_base_cmp))
            j_n = _mean_norm([rec_map[t].j_shgdp for t in paired_ids], scales.j_scale)
            d_n = _mean_norm([rec_map[t].dev for t in paired_ids], scales.dev_scale)
            base_j_paired = _mean_norm([base_map[t].j_shgdp for t in paired_ids], scales.j_scale)
            base_d_paired = _mean_norm([base_map[t].dev for t in paired_ids], scales.dev_scale)
        else:
            median_cmp = float("inf")
            median_base = base_median_cmp
            j_n = d_n = float("inf")
            base_j_paired = base_j_n
            base_d_paired = base_d_n

        recovery_ok = bool(n_rec >= n_base)
        if not np.isfinite(median_base) or median_base <= 1e-12:
            cmp_ok = bool(np.isfinite(median_cmp) and median_cmp <= median_base)
        else:
            cmp_ok = bool(median_cmp <= (1.0 - float(j_cmp_improve_frac)) * median_base)
        j_ok = bool(j_n <= (1.0 + float(axis_worsen_frac)) * base_j_paired + 1e-12)
        d_ok = bool(d_n <= (1.0 + float(axis_worsen_frac)) * base_d_paired + 1e-12)
        adopted = bool(recovery_ok and cmp_ok and j_ok and d_ok)
        candidates.append({
            "lambda_cmp": float(lam),
            "n_recovered": int(n_rec),
            "n_plus_dev_recovered": int(n_base),
            "n_paired": int(len(paired_ids)),
            "median_j_cmp_paired": float(median_cmp),
            "median_j_cmp_plus_dev_paired": float(median_base),
            "mean_j_n_paired": float(j_n),
            "mean_d_n_paired": float(d_n),
            "mean_j_n_plus_dev_paired": float(base_j_paired),
            "mean_d_n_plus_dev_paired": float(base_d_paired),
            "recovery_ok": recovery_ok,
            "j_cmp_ok": cmp_ok,
            "j_axis_ok": j_ok,
            "d_axis_ok": d_ok,
            "adopted": adopted,
        })

    chosen = next((c for c in candidates if c["adopted"]), None)
    return {
        "adopt": bool(chosen is not None),
        "lambda_cmp": 0.0 if chosen is None else float(chosen["lambda_cmp"]),
        "rule": {
            "j_cmp_improve_frac": float(j_cmp_improve_frac),
            "axis_worsen_frac": float(axis_worsen_frac),
            "grid": list(LAMBDA_CMP_GRID),
        },
        "plus_dev": {
            "n_recovered": n_base,
            "median_j_cmp": base_median_cmp,
            "mean_j_n": base_j_n,
            "mean_d_n": base_d_n,
        },
        "candidates": candidates,
        "note": (
            "Small-sample engineering criterion; not a claim of statistical significance."
        ),
    }


def condition_weights(
    knee_params: dict[str, Any],
    *,
    condition: str,
    lambda_cmp: float = 0.0,
) -> dict[str, float]:
    """Build proposal/selection weight params for Base / +Dev / +Cmp."""
    params = {
        "lambda_sdp": float(knee_params["lambda_sdp"]),
        "lambda_pos": float(knee_params["lambda_pos"]),
        "lambda_dev": float(knee_params.get("lambda_dev", 0.0)),
        "lambda_cmp": 0.0,
        "noise_std": float(knee_params["noise_std"]),
        "lr": float(knee_params.get("lr", 0.02)),
    }
    if condition == "base":
        params["lambda_dev"] = 0.0
        params["lambda_cmp"] = 0.0
    elif condition == "plus_dev":
        params["lambda_cmp"] = 0.0
    elif condition == "plus_cmp":
        params["lambda_cmp"] = float(lambda_cmp)
        if float(params["lambda_cmp"]) > 0.0:
            params["lambda_len"] = 1.0
            params["lambda_cur"] = 1.0
    elif condition == "dev0_cmp":
        params["lambda_dev"] = 0.0
        params["lambda_cmp"] = float(lambda_cmp)
        if float(params["lambda_cmp"]) > 0.0:
            params["lambda_len"] = 1.0
            params["lambda_cur"] = 1.0
    else:
        raise ValueError(f"unknown condition: {condition!r}")
    return params
