"""Shared helpers for the hard-oracle CMA pilot."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from new_experiment.common.results_io import load_json, write_json
from new_experiment.common.workspace_bounds import EBM_HARD_BOUNDS, project_control_xy
from new_experiment.core.bspline import build_dbs_reference, d_bs
from new_experiment.experiments.cal_joint.e04_pareto_lib import (
    oracle_breakpoints,
    select_under_budget,
)
from new_experiment.experiments.hard_oracle_pilot import PROTOCOL_VERSION
from new_experiment.paths import NEW_EXPERIMENT_ROOT

DEFAULT_SPLIT = (
    NEW_EXPERIMENT_ROOT / "experiments" / "cal_joint" / "results_e04_pareto_cal" / "cal_task_split.json"
)
DEFAULT_LAMBDA_POOL = (
    NEW_EXPERIMENT_ROOT / "experiments" / "cal_joint" / "results_e04_pareto_cal" / "lambda_pool"
)
E04_PILOT_METHODS = ("j_esdp", "cma_es_surrogate", "cma_es_hard_oracle")
E05_PILOT_METHODS = (
    "j_esdp_union_mask",
    "cma_es_surrogate_union_mask",
    "cma_es_hard_repair_oracle",
)
SOFT_HARD_PREFIXES = (5, 10, 15)
HARD_ANYTIME_PREFIXES = tuple(range(10, 111, 10))


def load_nested_validate_ids(manifest: Path, experiment: str) -> list[str]:
    man = load_json(manifest)
    block = man.get(experiment)
    if not isinstance(block, dict) or "validate_task_ids" not in block:
        raise RuntimeError(f"{manifest}: missing {experiment}.validate_task_ids")
    ids = [str(x) for x in block["validate_task_ids"]]
    if "test_task_ids" in block:
        raise RuntimeError(f"{manifest}: test_task_ids forbidden in pilot")
    return ids


def freeze_bmax_from_lambda_pool(
    pool_dir: Path,
    *,
    quantile: float = 0.95,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Freeze B_max = q95 of raw J_dev from method-independent lambda_pool."""
    files = sorted(p for p in pool_dir.glob("*.json") if p.name != "_summary.json")
    if not files:
        raise RuntimeError(f"empty lambda_pool: {pool_dir}")
    vals: list[float] = []
    for p in files:
        blob = load_json(p)
        for c in blob.get("candidates") or []:
            if c.get("candidate_id") == "tau0":
                continue
            vals.append(float(c["j_dev"]))
    if not vals:
        raise RuntimeError(f"no J_dev values in {pool_dir}")
    arr = np.asarray(vals, dtype=np.float64)
    b_max = float(np.quantile(arr, float(quantile)))
    h = hashlib.sha256()
    for p in files:
        h.update(p.name.encode())
        h.update(p.read_bytes())
    payload = {
        "protocol_version": PROTOCOL_VERSION,
        "pool_dir": str(pool_dir),
        "pool_hash": h.hexdigest()[:16],
        "n_files": len(files),
        "n_j_dev": len(vals),
        "quantile": float(quantile),
        "b_max": b_max,
        "j_dev_min": float(arr.min()),
        "j_dev_max": float(arr.max()),
        "j_dev_mean": float(arr.mean()),
    }
    if out_path is not None:
        write_json(out_path, payload)
    return payload


def exact_j_dev(ctrl: np.ndarray, ctrl0: np.ndarray, *, degree: int, r_theta: float, dbs_ref) -> float:
    c = torch.as_tensor(ctrl, dtype=torch.float64)
    c0 = torch.as_tensor(ctrl0, dtype=torch.float64)
    return float(d_bs(c, c0, degree=degree, r_theta=r_theta, ref=dbs_ref).item())


def project_ctrl_to_bmax(
    ctrl: np.ndarray,
    ctrl0: np.ndarray,
    *,
    interior_mask: np.ndarray,
    b_max: float,
    degree: int,
    r_theta: float,
    dbs_ref,
) -> tuple[np.ndarray, float, bool]:
    """Scale free control offsets so exact D_BS <= B_max; then workspace-project."""
    mask = np.asarray(interior_mask, dtype=bool)
    c0 = np.asarray(ctrl0, dtype=np.float64)
    out = project_control_xy(
        np.asarray(ctrl, dtype=np.float64), free_mask=mask, bounds=EBM_HARD_BOUNDS,
    )
    dev = exact_j_dev(out, c0, degree=degree, r_theta=r_theta, dbs_ref=dbs_ref)
    if dev <= float(b_max) + 1e-12 or dev < 1e-12:
        return out, dev, False
    scale = math.sqrt(float(b_max) / dev)
    out = c0.copy()
    out[mask] = c0[mask] + scale * (np.asarray(ctrl, dtype=np.float64)[mask] - c0[mask])
    out = project_control_xy(out, free_mask=mask, bounds=EBM_HARD_BOUNDS)
    # one more scale if workspace projection re-inflated D_BS
    for _ in range(3):
        dev = exact_j_dev(out, c0, degree=degree, r_theta=r_theta, dbs_ref=dbs_ref)
        if dev <= float(b_max) + 1e-12:
            return out, dev, True
        scale = math.sqrt(float(b_max) / max(dev, 1e-12))
        out = c0.copy()
        out[mask] = c0[mask] + scale * (out[mask] - c0[mask])
        out = project_control_xy(out, free_mask=mask, bounds=EBM_HARD_BOUNDS)
    dev = exact_j_dev(out, c0, degree=degree, r_theta=r_theta, dbs_ref=dbs_ref)
    return out, dev, True


def make_dbs_ref(ctrl0: np.ndarray, *, degree: int, r_theta: float):
    return build_dbs_reference(
        torch.as_tensor(ctrl0, dtype=torch.float64), degree=degree, r_theta=r_theta,
    )


def build_front_curve(verified: list[dict], *, b_max: float, c_star0: float, j0: float) -> dict:
    """R0(B) for B in breakpoints capped by B_max."""
    bps = [b for b in oracle_breakpoints(verified) if float(b) <= float(b_max) + 1e-12]
    if 0.0 not in bps:
        bps = [0.0, *bps]
    if float(b_max) not in bps:
        bps = sorted(set(bps + [float(b_max)]))
    r0, dj = [], []
    for b in bps:
        s = select_under_budget(verified, float(b))
        if s is None:
            r0.append(0.0)
            dj.append(float("nan"))
            continue
        r0.append(1.0 if float(s["c_star"]) == 0.0 else 0.0)
        if float(s["c_star"]) == float(c_star0) and float(c_star0) > 0.0:
            dj.append(float(j0) - float(s["j_shgdp"]))
        else:
            dj.append(float("nan"))
    sel = select_under_budget(verified, float(b_max))
    return {"B": bps, "R0": r0, "neg_delta_j_tie": dj, "selected_at_bmax": sel}


def verified_from_hard_prefix(
    cands: Sequence[Any],
    *,
    h0,
    tau0_j_shgdp: float,
    c_star0: float,
    n_hard: int,
) -> list[dict]:
    """Build verified rows from the first n_hard hard-oracle candidates + tau0."""
    rows = []
    for c in list(cands)[: int(n_hard)]:
        rows.append({
            "candidate_id": c.candidate_id,
            "j_dev": float(c.j_dev),
            "c_star": float(c.hres.c_star),
            "j_shgdp": float(c.hres.j_shgdp),
            "hard_pass": bool(c.hres.hard_pass),
        })
    rows.append({
        "candidate_id": "tau0",
        "j_dev": 0.0,
        "c_star": float(c_star0),
        "j_shgdp": float(tau0_j_shgdp),
        "hard_pass": bool(h0.hard_pass),
    })
    return rows


def anytime_fronts(
    cands: Sequence[Any],
    *,
    h0,
    tau0_j_shgdp: float,
    c_star0: float,
    b_max: float,
    prefixes: Sequence[int] = HARD_ANYTIME_PREFIXES,
) -> dict[str, Any]:
    out = {}
    for n in prefixes:
        verified = verified_from_hard_prefix(
            cands, h0=h0, tau0_j_shgdp=tau0_j_shgdp, c_star0=c_star0, n_hard=n,
        )
        curve = build_front_curve(verified, b_max=b_max, c_star0=c_star0, j0=tau0_j_shgdp)
        out[str(n)] = {
            "n_hard": int(n),
            "curve": curve,
            "mean_R0_over_B": float(np.mean(curve["R0"])) if curve["R0"] else 0.0,
            "selected": curve["selected_at_bmax"],
        }
    return out


def recovery_checkpoints(
    *,
    first_pass_call: int | None,
    budgets: Sequence[int] = SOFT_HARD_PREFIXES,
    final: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Monotone carry-forward recovery status at proposal-hard budgets."""
    base = {"recovered": False, "first_pass_call": None}
    if final:
        base = {**base, **{k: final.get(k) for k in final}}
        base["recovered"] = False
        base["first_pass_call"] = None
    out = {}
    last = dict(base)
    for b in budgets:
        if first_pass_call is not None and int(first_pass_call) <= int(b):
            last = dict(base)
            last["recovered"] = True
            last["first_pass_call"] = int(first_pass_call)
            if final:
                for k, v in final.items():
                    last[k] = v
        out[str(int(b))] = dict(last)
    return out


def first_pass_from_iterations(iterations: Sequence[Any]) -> int | None:
    cum = 0
    for it in iterations:
        cum += int(it.n_verified)
        if int(it.n_hard_pass) > 0 or str(getattr(it, "rebase_reason", "")) == "hard_pass":
            # first pass occurs within this round's verifies; use cumulative end
            return int(cum)
    return None


def first_pass_from_hard_cands(cands: Sequence[Any]) -> int | None:
    for i, c in enumerate(cands, start=1):
        if bool(c.finite) and bool(c.hres.hard_pass):
            return int(i)
    return None
