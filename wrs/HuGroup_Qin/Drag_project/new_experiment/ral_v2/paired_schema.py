"""Schema and gates for the shared paired endpoint pool."""
from __future__ import annotations

import math

from new_experiment.ral_v2 import (
    GRASP_SUBSETS,
    PAIRED_PROTOCOL,
    PAIRED_REFINE_N,
    PAIRED_REPAIR_N,
    STRATUM_QUOTA,
    WITNESS_STRATA,
)

PROTOCOL = PAIRED_PROTOCOL
AUDIT_DIRNAME = "paired_audit_v1"
STRAIGHT_BANK_DIRNAME = "paired_straight_bank_v1"
FORBIDDEN_OPTIMIZER_KEYS = ("witness_se2", "witness_ctrl")
INPUT_KINDS = ("refinement", "repair")


def quotas(n_refine: int = PAIRED_REFINE_N, n_repair: int = PAIRED_REPAIR_N):
    n = len(WITNESS_STRATA)
    if n_refine % n or n_repair % n:
        raise ValueError("quota must divide evenly across strata")
    q = STRATUM_QUOTA
    return {
        "refinement": {s: q for s in WITNESS_STRATA} if n_refine == PAIRED_REFINE_N else {s: n_refine // n for s in WITNESS_STRATA},
        "repair": {s: q for s in WITNESS_STRATA} if n_repair == PAIRED_REPAIR_N else {s: n_repair // n for s in WITNESS_STRATA},
    }


def release_stratum(c_star) -> str | None:
    if c_star == 0.0:
        return "c0"
    if math.isfinite(c_star):
        return "cge1"
    return None


def input_kind(c_star) -> str | None:
    if c_star == 0.0:
        return None
    if math.isfinite(c_star):
        return "refinement" if 0 < c_star <= 4 else None
    return "repair"


def c_ge(hi, lo) -> bool:
    if not math.isfinite(hi):
        return True
    if not math.isfinite(lo):
        return False
    return float(hi) + 1e-12 >= float(lo)


def score_payload(h) -> dict:
    return {
        "c_star": float(h.c_star),
        "j_shgdp": float(h.j_shgdp),
        "hard_pass": bool(h.hard_pass),
        "n_rg_star": None if h.n_rg_star is None else int(h.n_rg_star),
        "n_sw_star": None if h.n_sw_star is None else int(h.n_sw_star),
        "best_path": h.best_path,
    }


def assert_nested(scores: dict) -> None:
    for a, b in (("G10", "G20"), ("G20", "G40")):
        if not c_ge(scores[a]["c_star"], scores[b]["c_star"]):
            raise ValueError(f"C* {a}={scores[a]['c_star']} < {b}={scores[b]['c_star']}")


def strip_witness(task: dict) -> dict:
    drop = {
        "witness_source", "witness_c_star_upper", "witness_stratum",
        "g20_witness_stratum",
        "witness_n_rg_star", "witness_n_sw_star", "witness_best_path",
        "witness_stretch", "witness_length", "witness_waypoints",
        "witness_scores", "witness_search_budget", "shared_endpoint_modes",
        "shared_endpoint_modes_by_subset", "pair_optimal_c_certified",
        "pair_optimal_c_certified_by_subset",
    }
    return {k: v for k, v in task.items() if k not in drop}


def assert_no_witness_npz(keys) -> None:
    bad = set(FORBIDDEN_OPTIMIZER_KEYS) & set(keys)
    if bad:
        raise ValueError(f"optimizer bank leaked {sorted(bad)}")
