"""Helpers for E04 Pareto Langevin / lambda_pos calibration (no table edits)."""
from __future__ import annotations

import hashlib
from typing import Any, Sequence

import numpy as np

from new_experiment.core.pareto_utils import ObjectivePoint, select_nsga2


LAMBDA_POS_GRID = (0.0, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0)
POOL_SCALES = (0.1, 0.3, 0.5, 0.7, 1.0)
POOL_PER_SCALE = 4  # 5*4=20 candidates / task (+ tau0)


def ctrl_fingerprint(ctrl: np.ndarray, *, ndigits: int = 6) -> str:
    arr = np.asarray(ctrl, dtype=np.float64).round(ndigits)
    blob = arr.tobytes()
    return hashlib.sha1(blob).hexdigest()[:16]


def j_pr_from_z(j_esdp_z: float, j_pos_z: float, lambda_pos: float) -> float:
    return float(j_esdp_z) + float(lambda_pos) * float(j_pos_z)


def soft_points_from_pool(
    cands: Sequence[dict[str, Any]],
    lambda_pos: float,
) -> list[ObjectivePoint]:
    pts = []
    for c in cands:
        jpr = j_pr_from_z(float(c["j_esdp_z"]), float(c["j_pos_z"]), lambda_pos)
        pts.append(ObjectivePoint(
            config_id=str(c["candidate_id"]),
            f1=float(jpr),
            f2=float(c["j_dev"]),
            meta={
                "fingerprint": str(c["fingerprint"]),
                "c_star": c.get("c_star"),
                "j_shgdp": c.get("j_shgdp"),
                "hard_pass": bool(c.get("hard_pass")),
            },
        ))
    return pts


def oracle_hard_points(cands: Sequence[dict[str, Any]]) -> list[ObjectivePoint]:
    """Hard ``J_shgdp`` as f1 and ``J_dev`` as f2."""
    pts = []
    for c in cands:
        if not bool(c.get("hard_pass")):
            continue
        cs = float(c["c_star"])
        js = float(c["j_shgdp"])
        if not (np.isfinite(cs) and np.isfinite(js) and np.isfinite(float(c["j_dev"]))):
            continue
        f1 = float(js)
        pts.append(ObjectivePoint(
            config_id=str(c["candidate_id"]),
            f1=f1,
            f2=float(c["j_dev"]),
            meta={
                "fingerprint": str(c["fingerprint"]),
                "c_star": cs,
                "j_shgdp": js,
                "hard_pass": True,
            },
        ))
    return pts


def score_key(c: dict[str, Any]) -> tuple:
    return (float(c["c_star"]), float(c["j_shgdp"]), str(c["candidate_id"]))


def select_under_budget(cands: Sequence[dict[str, Any]], b_dev: float) -> dict[str, Any] | None:
    ok = [
        c for c in cands
        if bool(c.get("hard_pass"))
        and np.isfinite(float(c["j_dev"]))
        and float(c["j_dev"]) <= float(b_dev) + 1e-12
        and np.isfinite(float(c["c_star"]))
        and np.isfinite(float(c["j_shgdp"]))
    ]
    if not ok:
        return None
    return min(ok, key=score_key)


def oracle_breakpoints(cands: Sequence[dict[str, Any]]) -> list[float]:
    """J_dev values where the best hard score under budget can change."""
    hard = [
        c for c in cands
        if bool(c.get("hard_pass")) and np.isfinite(float(c["j_dev"]))
    ]
    if not hard:
        return [0.0]
    devs = sorted({0.0} | {float(c["j_dev"]) for c in hard})
    return devs


def shortlist_recovers(
    pool: Sequence[dict[str, Any]],
    short_ids: set[str],
    b_dev: float,
) -> bool:
    oracle = select_under_budget(pool, b_dev)
    short_pool = [c for c in pool if str(c["candidate_id"]) in short_ids]
    # always include tau0 if present
    for c in pool:
        if str(c["candidate_id"]) == "tau0":
            short_pool.append(c)
    got = select_under_budget(short_pool, b_dev)
    if oracle is None and got is None:
        return True
    if oracle is None or got is None:
        return False
    return score_key(oracle) == score_key(got)


def oracle_front_coverage(
    pool: Sequence[dict[str, Any]],
    lambda_pos: float,
    *,
    k: int = 20,
) -> dict[str, Any]:
    pts = soft_points_from_pool(pool, lambda_pos)
    short = select_nsga2(pts, k, dedupe=True)
    short_ids = {p.config_id for p in short}
    # ensure tau0 always available for budget-0
    short_ids.add("tau0")
    bps = oracle_breakpoints(pool)
    hits = sum(1 for b in bps if shortlist_recovers(pool, short_ids, b))
    coverage = float(hits) / float(len(bps)) if bps else 0.0
    # zero-release capture among shortlist
    zr = 0
    for c in pool:
        if str(c["candidate_id"]) in short_ids and bool(c.get("hard_pass")) and float(c["c_star"]) == 0.0:
            zr = 1
            break
    # Mean hard-score regret at breakpoints.
    regrets = []
    for b in bps:
        oracle = select_under_budget(pool, b)
        short_pool = [c for c in pool if str(c["candidate_id"]) in short_ids]
        got = select_under_budget(short_pool, b)
        if oracle is None:
            continue
        if got is None:
            regrets.append(1e9)
            continue
        o = score_key(oracle)
        g = score_key(got)
        regrets.append(0.0 if g == o else g[0] - o[0])
    unique_rate = float(len(short)) / float(max(len(pts), 1))
    return {
        "lambda_pos": float(lambda_pos),
        "coverage": coverage,
        "n_breakpoints": len(bps),
        "n_hits": int(hits),
        "zero_release_capture": int(zr),
        "mean_score_regret": float(np.mean(regrets)) if regrets else float("inf"),
        "unique_shortlist": len(short),
        "unique_rate": unique_rate,
        "shortlist_ids": sorted(short_ids),
    }


def rank_lambda_metrics(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate per-task coverage rows -> ranked positive lambda_pos."""
    by_lam: dict[float, list[dict[str, Any]]] = {}
    for r in rows:
        by_lam.setdefault(float(r["lambda_pos"]), []).append(r)
    ranked = []
    for lam, rs in by_lam.items():
        if lam <= 0.0:
            continue  # diagnostic only
        ranked.append({
            "lambda_pos": lam,
            "mean_coverage": float(np.mean([r["coverage"] for r in rs])),
            "mean_zero_release_capture": float(np.mean([r["zero_release_capture"] for r in rs])),
            "mean_score_regret": float(np.mean([r["mean_score_regret"] for r in rs])),
            "mean_unique_rate": float(np.mean([r["unique_rate"] for r in rs])),
            "n_tasks": len(rs),
        })
    ranked.sort(key=lambda m: (
        -m["mean_coverage"],
        -m["mean_zero_release_capture"],
        m["mean_score_regret"],
        -m["mean_unique_rate"],
        abs(m["lambda_pos"] - 1.0),
        m["lambda_pos"],
    ))
    return ranked


def soft_hypervolume_2d(points: Sequence[ObjectivePoint]) -> float:
    """Simple 2D hypervolume vs reference (max+eps, max+eps) after min-max norm."""
    finite = [p for p in points if np.isfinite(p.f1) and np.isfinite(p.f2)]
    if not finite:
        return 0.0
    f1 = np.asarray([p.f1 for p in finite], dtype=np.float64)
    f2 = np.asarray([p.f2 for p in finite], dtype=np.float64)
    lo1, hi1 = float(f1.min()), float(f1.max())
    lo2, hi2 = float(f2.min()), float(f2.max())
    s1 = hi1 - lo1 if hi1 > lo1 else 1.0
    s2 = hi2 - lo2 if hi2 > lo2 else 1.0
    norm = [((p.f1 - lo1) / s1, (p.f2 - lo2) / s2, p.config_id) for p in finite]
    # nondominated in normalized space
    nd = []
    for i, a in enumerate(norm):
        if any(b[0] <= a[0] and b[1] <= a[1] and (b[0] < a[0] or b[1] < a[1]) for j, b in enumerate(norm) if j != i):
            continue
        nd.append(a)
    nd.sort(key=lambda t: (t[0], t[1], t[2]))
    # ref = (1+eps, 1+eps)
    ref1, ref2 = 1.0 + 1e-3, 1.0 + 1e-3
    hv = 0.0
    prev_f2 = ref2
    for x, y, _ in sorted(nd, key=lambda t: t[0]):
        width = max(0.0, ref1 - x)
        height = max(0.0, prev_f2 - y)
        hv += width * height
        prev_f2 = min(prev_f2, y)
    return float(hv)
