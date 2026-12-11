"""Path-deformation vs mode-transition labels. Does not change E01–E04."""
from __future__ import annotations

import math

POLICIES = ("fixed_mode", "path_only", "hybrid")
CELLS = ("Rf-P0", "Rf-P1", "Rp-P0", "Rp-P1")
CELL_N = 10
SUBSET = "G20"
MANIFEST_NAME = "full_plan_policy_manifest.json"


def p_label(row: dict, subset: str = SUBSET) -> str:
    cw = (row.get("witness_scores") or {}).get(subset, {}).get("c_star")
    shared = (row.get("shared_endpoint_modes_by_subset") or {}).get(subset)
    if cw == 0.0:
        return "P0"
    if shared == 0:
        return "P1_exact"
    return "P>=1_observed"


def cell_of(row: dict, subset: str = SUBSET) -> str | None:
    kind = row.get("g20_input_kind")
    lab = p_label(row, subset)
    if kind == "refinement" and lab == "P0":
        return "Rf-P0"
    if kind == "refinement" and lab == "P1_exact":
        return "Rf-P1"
    if kind == "repair" and lab == "P0":
        return "Rp-P0"
    if kind == "repair" and lab == "P1_exact":
        return "Rp-P1"
    return None


def endpoint_overlap(row: dict, subset: str = SUBSET) -> int | None:
    v = (row.get("shared_endpoint_modes_by_subset") or {}).get(subset)
    return None if v is None else int(v)


def witness_release_cost(row: dict, subset: str = SUBSET) -> float | None:
    v = (row.get("witness_scores") or {}).get(subset, {}).get("c_star")
    if v is None or not math.isfinite(float(v)):
        return None
    return float(v)
