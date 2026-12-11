"""Exp.1 IK-family counterfactual ranking ablation.

Compares path-conditioned costs of a hard-valid switching HG-DP representative
path against constant-family counterfactuals under family-aware (+β) and
grasp-only (−β) EBMs.
"""
from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from experiment.protocol_v2.mode_index import ModeIndex, action_type
from experiment.protocol_v2.stats import bootstrap_ci

# Predeclared sufficiency thresholds (plan).
MIN_RETAINED_TRAJECTORIES = 50
MIN_RETAINED_TASKS = 10

# Identity-check tolerances for deterministic replay.
J_SDP_REL_TOL = 0.05
N_STAR_EXACT_MATCH = True


@dataclass(frozen=True)
class SwitchLayer:
    """One IK switch at interior waypoint layer l."""

    layer: int
    incoming_mode: int
    post_action_mode: int


@dataclass(frozen=True)
class PathDecode:
    """Decoded representative path with phase semantics."""

    modes: list[int]
    grasp_id: int
    switch_layers: tuple[SwitchLayer, ...]
    n_rg: int
    n_sw: int


@dataclass(frozen=True)
class FamilySets:
    """Per-waypoint locally valid family tokens for fixed grasp g*."""

    grasp_id: int
    sets_by_layer: tuple[frozenset[int], ...]
    global_intersection: frozenset[int]


@dataclass
class CounterfactualRow:
    task_id: str
    proposal_id: str
    stratum: str
    seed: int
    L: int
    traj_length: float
    grasp_id: int
    n_rg_star: int
    n_sw_star: int
    family_intersection_size: int
    switch_layers: list[int]
    incoming_families: list[int]
    post_action_families: list[int]
    best_const_family_plus: int
    best_const_family_no: int
    const_broadcast_tie_no: bool
    c_valid_plus: float
    c_valid_no: float
    c_const_plus: float
    c_const_no: float
    m_plus: float
    m_no: float
    delta_m: float
    j_shgdp: float
    reconstruction_ok: bool


@dataclass
class LocalFamilyPairRow:
    """One valid vs invalid family contrast at a waypoint."""

    task_id: str
    proposal_id: str
    stratum: str
    waypoint_layer: int
    grasp_id: int
    beta_valid: int
    beta_invalid: int
    cost_valid_plus: float
    cost_invalid_plus: float
    d_beta_plus: float
    cost_valid_no: float
    cost_invalid_no: float
    d_beta_no: float
    correct_plus: float
    correct_no: float
    state_key: str  # f"{proposal_id}:l{layer}:g{grasp_id}"


def contrast_score(d: float) -> float:
    """Half credit for ties in family contrast D_beta."""
    if d > 0.0:
        return 1.0
    if abs(d) < 1e-12:
        return 0.5
    return 0.0


def build_local_family_pair_rows(
    *,
    c_plus: np.ndarray,
    c_no: np.ndarray,
    fsets: FamilySets,
    mode_index: ModeIndex,
    task_id: str,
    proposal_id: str,
    stratum: str,
) -> list[LocalFamilyPairRow]:
    """Enumerate valid/invalid family pairs at each waypoint."""
    rows: list[LocalFamilyPairRow] = []
    B = mode_index.num_families
    g = fsets.grasp_id
    all_fams = set(range(B))

    for l, valid_set in enumerate(fsets.sets_by_layer):
        invalid_set = all_fams - set(valid_set)
        if not valid_set or not invalid_set:
            continue
        for beta_plus in sorted(valid_set):
            for beta_minus in sorted(invalid_set):
                u_plus = mode_index.mode_of(g, beta_plus)
                u_minus = mode_index.mode_of(g, beta_minus)
                cv_p = float(c_plus[l, u_plus])
                ci_p = float(c_plus[l, u_minus])
                d_p = ci_p - cv_p
                cv_n = float(c_no[l, u_plus])
                ci_n = float(c_no[l, u_minus])
                d_n = ci_n - cv_n
                rows.append(LocalFamilyPairRow(
                    task_id=task_id,
                    proposal_id=proposal_id,
                    stratum=stratum,
                    waypoint_layer=l,
                    grasp_id=g,
                    beta_valid=beta_plus,
                    beta_invalid=beta_minus,
                    cost_valid_plus=cv_p,
                    cost_invalid_plus=ci_p,
                    d_beta_plus=d_p,
                    cost_valid_no=cv_n,
                    cost_invalid_no=ci_n,
                    d_beta_no=d_n,
                    correct_plus=contrast_score(d_p),
                    correct_no=contrast_score(d_n),
                    state_key=f"{proposal_id}:l{l}:g{g}",
                ))
    return rows


def _hierarchical_mean(values: Sequence[float]) -> float:
    return float(np.mean(values)) if values else float("nan")


def aggregate_local_family_ranking(
    pair_rows: Sequence[LocalFamilyPairRow],
    *,
    label: str = "all",
) -> dict[str, Any]:
    """Hierarchical: pairs -> (tau,l,g*) state -> trajectory -> task."""
    if not pair_rows:
        return {"label": label, "n_pairs": 0, "n_tasks": 0}

    # state -> pair scores
    by_state: dict[str, list[LocalFamilyPairRow]] = {}
    for r in pair_rows:
        by_state.setdefault(r.state_key, []).append(r)

    state_plus: dict[str, float] = {}
    state_no: dict[str, float] = {}
    state_d_plus: dict[str, float] = {}
    for key, ents in by_state.items():
        state_plus[key] = _hierarchical_mean([e.correct_plus for e in ents])
        state_no[key] = _hierarchical_mean([e.correct_no for e in ents])
        state_d_plus[key] = _hierarchical_mean([e.d_beta_plus for e in ents])

    # trajectory -> state means
    by_traj: dict[str, list[str]] = {}
    for key in by_state:
        pid = key.split(":l")[0]
        by_traj.setdefault(pid, []).append(key)

    traj_plus: dict[str, float] = {}
    traj_no: dict[str, float] = {}
    traj_d_plus: dict[str, float] = {}
    for pid, keys in by_traj.items():
        traj_plus[pid] = _hierarchical_mean([state_plus[k] for k in keys])
        traj_no[pid] = _hierarchical_mean([state_no[k] for k in keys])
        traj_d_plus[pid] = _hierarchical_mean([state_d_plus[k] for k in keys])

    # task -> trajectory means
    by_task: dict[str, list[str]] = {}
    for pid in by_traj:
        tid = next(r.task_id for r in pair_rows if r.proposal_id == pid)
        by_task.setdefault(tid, []).append(pid)

    task_acc_plus = [_hierarchical_mean([traj_plus[p] for p in pids]) for pids in by_task.values()]
    task_acc_no = [_hierarchical_mean([traj_no[p] for p in pids]) for pids in by_task.values()]
    task_d_plus = [_hierarchical_mean([traj_d_plus[p] for p in pids]) for pids in by_task.values()]

    def _pack(xs: list[float]) -> dict:
        finite = [x for x in xs if np.isfinite(x)]
        if not finite:
            return {"mean": None, "ci95": None, "n_tasks": 0}
        mean, ci = bootstrap_ci(finite)
        return {"mean": float(mean), "ci95": list(ci) if ci else None, "n_tasks": len(finite)}

    d_vals = [r.d_beta_plus for r in pair_rows]
    pos_state_frac = float(np.mean([v > 0 for v in state_d_plus.values()])) if state_d_plus else float("nan")

    return {
        "label": label,
        "n_pairs": len(pair_rows),
        "n_states": len(by_state),
        "n_trajectories": len(by_traj),
        "n_tasks": len(by_task),
        "A_beta_pg_plus": _pack(task_acc_plus),
        "A_beta_pg_no": _pack(task_acc_no),
        "D_beta_plus": {
            "mean": float(np.mean(d_vals)),
            "median": float(np.median(d_vals)),
            "iqr": [float(np.percentile(d_vals, 25)), float(np.percentile(d_vals, 75))],
        },
        "frac_states_positive_mean_D": pos_state_frac,
        "per_task": {
            tid: {
                "A_beta_pg_plus": float(np.mean([traj_plus[p] for p in pids])),
                "A_beta_pg_no": float(np.mean([traj_no[p] for p in pids])),
                "mean_D_beta": float(np.mean([traj_d_plus[p] for p in pids])),
                "n_trajectories": len(pids),
            }
            for tid, pids in by_task.items()
        },
        "per_trajectory_mean_D_beta": traj_d_plus,
    }


@dataclass
class ExclusionRow:
    task_id: str
    proposal_id: str
    stratum: str
    reason: str
    n_rg_star: int | None = None
    n_sw_star: int | None = None
    grasp_id: int | None = None
    family_intersection_size: int | None = None
    extra: dict = field(default_factory=dict)


def decode_representative_path(
    modes: Sequence[int],
    mode_index: ModeIndex,
) -> PathDecode | None:
    """Decode flat ``best_path`` into grasp, switches, and action counts."""
    if not modes:
        return None
    L_plus_1 = len(modes)
    grasps = {mode_index.grasp_of(int(m)) for m in modes}
    if len(grasps) != 1:
        return None
    grasp_id = next(iter(grasps))

    switches: list[SwitchLayer] = []
    n_rg, n_sw = 0, 0
    for l in range(1, L_plus_1 - 1):
        u_prev, u_cur = int(modes[l - 1]), int(modes[l])
        if u_prev == u_cur:
            continue
        kind = action_type(mode_index, u_prev, u_cur)
        if kind == "regrasp":
            n_rg += 1
            return None  # not fixed grasp
        if kind == "ik_switch":
            n_sw += 1
            switches.append(SwitchLayer(layer=l, incoming_mode=u_prev, post_action_mode=u_cur))

    return PathDecode(
        modes=[int(m) for m in modes],
        grasp_id=int(grasp_id),
        switch_layers=tuple(switches),
        n_rg=n_rg,
        n_sw=n_sw,
    )


def family_sets_for_grasp(
    valid: torch.Tensor,
    mode_index: ModeIndex,
    grasp_id: int,
) -> FamilySets:
    """Build ``B_l(g*)`` from HG-DP validity mask."""
    L_plus_1 = int(valid.shape[0])
    sets: list[frozenset[int]] = []
    for l in range(L_plus_1):
        fams = {
            m
            for m in range(mode_index.num_families)
            if bool(valid[l, mode_index.mode_of(grasp_id, m)].item())
        }
        sets.append(frozenset(fams))
    inter = sets[0]
    for s in sets[1:]:
        inter = inter & s
    return FamilySets(grasp_id=grasp_id, sets_by_layer=tuple(sets), global_intersection=inter)


def is_family_critical(fsets: FamilySets) -> tuple[bool, str]:
    """True iff every layer has a valid family and global intersection is empty."""
    for l, s in enumerate(fsets.sets_by_layer):
        if not s:
            return False, f"empty_B_l_at_layer_{l}"
    if fsets.global_intersection:
        return False, "nonempty_global_family_intersection"
    return True, "ok"


def constant_family_modes(grasp_id: int, family_id: int, L_plus_1: int, mode_index: ModeIndex) -> list[int]:
    u = mode_index.mode_of(grasp_id, family_id)
    return [u] * L_plus_1


def path_conditioned_cost_hard(
    c: np.ndarray,
    modes: Sequence[int],
    switch_layers: Sequence[SwitchLayer],
    mu_rg: float,
    mu_sw: float,
    mode_index: ModeIndex,
) -> float:
    """Hard-limit path-conditioned cost for a fixed mode sequence.

    ``c`` is raw calibrated local cost ``[L+1, U]`` (not length-normalized).
    """
    L_plus_1 = len(modes)
    if L_plus_1 < 1 or c.shape[0] != L_plus_1:
        raise ValueError("c and modes length mismatch")

    norm = 1.0 / float(L_plus_1)
    switch_by_layer = {s.layer: s for s in switch_layers}
    total = 0.0
    for l in range(L_plus_1):
        u_in = int(modes[l])
        total += norm * float(c[l, u_in])
        if l in switch_by_layer:
            u_post = int(switch_by_layer[l].post_action_mode)
            total += norm * float(c[l, u_post])

    n_rg, n_sw = 0, 0
    for l in range(1, L_plus_1 - 1):
        u_prev, u_cur = int(modes[l - 1]), int(modes[l])
        if u_prev == u_cur:
            continue
        kind = action_type(mode_index, u_prev, u_cur)
        if kind == "regrasp":
            n_rg += 1
        elif kind == "ik_switch":
            n_sw += 1

    return total + float(mu_rg) * n_rg + float(mu_sw) * n_sw


def best_constant_family_cost(
    c: np.ndarray,
    grasp_id: int,
    L_plus_1: int,
    mode_index: ModeIndex,
    broadcast_tie: bool = False,
) -> tuple[float, int, bool]:
    """Lowest-cost constant-family counterfactual over all family tokens."""
    costs: list[tuple[float, int]] = []
    for m in range(mode_index.num_families):
        modes = constant_family_modes(grasp_id, m, L_plus_1, mode_index)
        val = path_conditioned_cost_hard(c, modes, (), 0.0, 0.0, mode_index)
        costs.append((val, m))
    costs.sort(key=lambda x: x[0])
    best_cost, best_m = costs[0]
    tie = broadcast_tie and len(costs) > 1 and abs(costs[1][0] - best_cost) < 1e-12
    return float(best_cost), int(best_m), bool(tie)


def margin_from_costs(c_valid: float, c_const: float) -> float:
    return float(c_const - c_valid)


def margin_score(m: float) -> float:
    """Half credit for ties."""
    if m > 0.0:
        return 1.0
    if abs(m) < 1e-12:
        return 0.5
    return 0.0


def aggregate_counterfactual(
    rows: Sequence[CounterfactualRow],
    *,
    label: str = "all",
) -> dict[str, Any]:
    """Task-level bootstrap summary for one stratum."""
    if not rows:
        return {"label": label, "n": 0, "n_tasks": 0}

    by_task: dict[str, list[CounterfactualRow]] = {}
    for r in rows:
        by_task.setdefault(r.task_id, []).append(r)

    def _task_mean(attr: str) -> list[float]:
        out = []
        for ents in by_task.values():
            vals = [getattr(e, attr) for e in ents]
            out.append(float(np.mean(vals)))
        return out

    a_plus = _task_mean("m_plus")
    a_no = _task_mean("m_no")
    d_m = _task_mean("delta_m")

    def _acc_task(attr: str) -> list[float]:
        return [float(np.mean([margin_score(getattr(e, attr)) for e in ents])) for ents in by_task.values()]

    acc_plus = _acc_task("m_plus")
    acc_no = _acc_task("m_no")
    delta_acc = [p - n for p, n in zip(acc_plus, acc_no)]

    def _pack(xs: list[float]) -> dict:
        finite = [x for x in xs if np.isfinite(x)]
        if not finite:
            return {"mean": None, "ci95": None, "n_tasks": 0}
        mean, ci = bootstrap_ci(finite)
        return {"mean": float(mean), "ci95": list(ci) if ci else None, "n_tasks": len(finite)}

    m_plus_vals = [r.m_plus for r in rows]
    m_no_vals = [r.m_no for r in rows]
    delta_m_vals = [r.delta_m for r in rows]

    return {
        "label": label,
        "n": len(rows),
        "n_tasks": len(by_task),
        "A_cf_plus": _pack(acc_plus),
        "A_cf_no": _pack(acc_no),
        "delta_A_cf": _pack(delta_acc),
        "margin_plus": {
            "mean": float(np.mean(m_plus_vals)),
            "median": float(np.median(m_plus_vals)),
            "iqr": [float(np.percentile(m_plus_vals, 25)), float(np.percentile(m_plus_vals, 75))],
            "frac_gt0": float(np.mean([m > 0 for m in m_plus_vals])),
            "frac_eq0": float(np.mean([abs(m) < 1e-12 for m in m_plus_vals])),
            "frac_lt0": float(np.mean([m < 0 for m in m_plus_vals])),
        },
        "margin_no": {
            "mean": float(np.mean(m_no_vals)),
            "median": float(np.median(m_no_vals)),
            "iqr": [float(np.percentile(m_no_vals, 25)), float(np.percentile(m_no_vals, 75))],
            "frac_gt0": float(np.mean([m > 0 for m in m_no_vals])),
            "frac_eq0": float(np.mean([abs(m) < 1e-12 for m in m_no_vals])),
            "frac_lt0": float(np.mean([m < 0 for m in m_no_vals])),
        },
        "delta_M": _pack(d_m),
        "delta_M_median": float(np.median(delta_m_vals)) if delta_m_vals else None,
        "P_delta_M_gt0": {
            "trajectory_frac": float(np.mean([d > 0 for d in delta_m_vals])) if delta_m_vals else None,
            "task_bootstrap": _pack([float(np.mean([e.delta_m > 0 for e in ents])) for ents in by_task.values()]),
        },
        "per_task": {
            tid: {
                "n": len(ents),
                "median_m_plus": float(np.median([e.m_plus for e in ents])),
                "median_m_no": float(np.median([e.m_no for e in ents])),
                "median_delta_m": float(np.median([e.delta_m for e in ents])),
                "A_cf_plus": float(np.mean([margin_score(e.m_plus) for e in ents])),
                "A_cf_no": float(np.mean([margin_score(e.m_no) for e in ents])),
                "frac_delta_m_gt0": float(np.mean([e.delta_m > 0 for e in ents])),
            }
            for tid, ents in by_task.items()
        },
    }


def sufficiency_audit(rows: Sequence[CounterfactualRow]) -> dict[str, Any]:
    n = len(rows)
    n_tasks = len({r.task_id for r in rows})
    ok = n >= MIN_RETAINED_TRAJECTORIES and n_tasks >= MIN_RETAINED_TASKS
    return {
        "n_retained": n,
        "n_tasks": n_tasks,
        "min_trajectories": MIN_RETAINED_TRAJECTORIES,
        "min_tasks": MIN_RETAINED_TASKS,
        "sufficient": bool(ok),
        "needs_extension": not ok,
    }


def coarse_prefilter_indices(pool: list[dict]) -> list[int]:
    """Tier-1: hard_pass, N_rg*=0, N_sw*>0."""
    out = []
    for i, e in enumerate(pool):
        if not e.get("hard_pass"):
            continue
        if e.get("n_rg_star") != 0:
            continue
        nsw = e.get("n_sw_star")
        if nsw is None or int(nsw) <= 0:
            continue
        out.append(i)
    return out


def check_reconstruction_match(
    saved: dict,
    regen_j_sdp_plus: float,
    regen_n_rg_star: int | None,
    regen_n_sw_star: int | None,
    regen_hard_pass: bool,
) -> tuple[bool, dict]:
    """Validate regenerated proposal against saved Exp.1 metadata."""
    issues: dict[str, Any] = {}
    stored_j = saved.get("scores", {}).get("ebm_softdp")
    if stored_j is not None:
        denom = max(abs(float(stored_j)), 1e-6)
        rel = abs(float(regen_j_sdp_plus) - float(stored_j)) / denom
        issues["j_sdp_rel_err"] = rel
        if rel > J_SDP_REL_TOL:
            issues["j_sdp_mismatch"] = True
    if bool(saved.get("hard_pass")) != bool(regen_hard_pass):
        issues["hard_pass_mismatch"] = True
    if N_STAR_EXACT_MATCH:
        if saved.get("n_rg_star") != regen_n_rg_star:
            issues["n_rg_star_mismatch"] = True
        if saved.get("n_sw_star") != regen_n_sw_star:
            issues["n_sw_star_mismatch"] = True
    ok = not any(k.endswith("_mismatch") for k in issues)
    return ok, issues


def write_raw_csv(path: Path, rows: Sequence[CounterfactualRow]) -> None:
    if not rows:
        path.write_text("")
        return
    fieldnames = list(asdict(rows[0]).keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(asdict(r))


def write_exclusions_csv(path: Path, rows: Sequence[ExclusionRow]) -> None:
    if not rows:
        path.write_text("task_id,proposal_id,stratum,reason\n")
        return
    fieldnames = ["task_id", "proposal_id", "stratum", "reason", "n_rg_star", "n_sw_star", "grasp_id", "family_intersection_size", "extra"]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            row = {
                "task_id": r.task_id,
                "proposal_id": r.proposal_id,
                "stratum": r.stratum,
                "reason": r.reason,
                "n_rg_star": r.n_rg_star,
                "n_sw_star": r.n_sw_star,
                "grasp_id": r.grasp_id,
                "family_intersection_size": r.family_intersection_size,
                "extra": json.dumps(r.extra) if r.extra else "",
            }
            w.writerow(row)


def write_local_ranking_csv(path: Path, rows: Sequence[LocalFamilyPairRow]) -> None:
    if not rows:
        path.write_text("")
        return
    fieldnames = list(asdict(rows[0]).keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(asdict(r))


def write_counterfactual_tex(summary: dict, path: Path) -> None:
    agg = summary.get("primary_aggregate", {})
    local = summary.get("local_ranking_primary", {})
    mp = agg.get("margin_plus", {})
    mn = agg.get("margin_no", {})
    ap = agg.get("A_cf_plus", {})
    an = agg.get("A_cf_no", {})
    dacf = agg.get("delta_A_cf", {})
    d_m = agg.get("delta_M", {})
    p_dm = agg.get("P_delta_M_gt0", {})
    a_pg_plus = local.get("A_beta_pg_plus", {})
    a_pg_no = local.get("A_beta_pg_no", {})

    def _acc_cell(block: dict | None, fmt: str = ".3f") -> str:
        if not block:
            return "--"
        m = block.get("mean")
        if m is None or not np.isfinite(m):
            return "--"
        ci = block.get("ci95")
        if ci:
            return f"\\shortstack{{{m:{fmt}}\\\\[-1pt]{{\\tiny[{ci[0]:{fmt}},\\,{ci[1]:{fmt}}]}}}}"
        return f"{m:{fmt}}"

    def _val(block: dict | None, key: str, fmt: str = ".3f") -> str:
        if not block:
            return "--"
        val = block.get(key)
        if val is None:
            return "--"
        return f"{val:{fmt}}"

    traj_pdm = p_dm.get("trajectory_frac")
    traj_pdm_s = f"{traj_pdm:.2f}" if traj_pdm is not None else "--"
    med_dm = agg.get("delta_M_median")
    med_dm_s = f"{med_dm:.3f}" if med_dm is not None else "--"

    delta_a_pg = None
    if a_pg_plus.get("mean") is not None and a_pg_no.get("mean") is not None:
        delta_a_pg = float(a_pg_plus["mean"]) - float(a_pg_no["mean"])
    delta_a_pg_s = f"{delta_a_pg:.3f}" if delta_a_pg is not None else "--"

    tex = f"""\\begin{{table}}[t]
\\centering
\\caption{{Exp.~1 $\\beta$ counterfactual evidence hierarchy (family-critical trajectories). Local $A_{{\\beta|pg}}$: valid vs invalid family pairs; path $M$: valid switching vs best constant-family counterfactual; $\\Delta M=M^{{+\\beta}}-M^{{-\\beta}}$. Task-bootstrap 95\\% CIs where noted.}}
\\label{{tab:beta_counterfactual}}
\\scriptsize
\\setlength{{\\tabcolsep}}{{3pt}}
\\begin{{tabular}}{{lccccc}}
\\toprule
\\textbf{{EBM input}}
& $\\boldsymbol{{A_{{\\beta|pg}}}}\\uparrow$
& \\textbf{{Median $M$}} $\\uparrow$
& $\\boldsymbol{{A_{{\\rm cf}}}}\\uparrow$
& \\textbf{{Median $\\Delta M$}} $\\uparrow$
& $\\boldsymbol{{P(\\Delta M>0)}}\\uparrow$ \\\\
\\midrule
$E(p,g)$ & {_acc_cell(a_pg_no)} & {_val(mn, "median")} & {_acc_cell(an)} & -- & -- \\\\
$E(p,g,\\beta)$ & {_acc_cell(a_pg_plus)} & {_val(mp, "median")} & {_acc_cell(ap)} & {med_dm_s} & {traj_pdm_s} \\\\
$+\\beta-( -\\beta)$ & {delta_a_pg_s} & -- & {_acc_cell(dacf)} & {_acc_cell(d_m)} & {_acc_cell(p_dm.get("task_bootstrap"), ".2f")} \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""
    path.write_text(tex, encoding="utf-8")


def plot_effectiveness(
    pair_rows: Sequence[LocalFamilyPairRow],
    cf_rows: Sequence[CounterfactualRow],
    path: Path,
    *,
    local_summary: dict | None = None,
) -> None:
    """Two-panel figure: local D_beta (A) and paired path margins (B)."""
    import matplotlib.pyplot as plt

    if not pair_rows and not cf_rows:
        return

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.0))

    if pair_rows:
        ax = axes[0]
        d_vals = [r.d_beta_plus for r in pair_rows]
        if len(d_vals) > 20_000:
            rng = np.random.default_rng(0)
            d_vals = list(rng.choice(d_vals, size=20_000, replace=False))
        ax.hist(d_vals, bins=min(30, max(8, len(d_vals) // 5)), color="0.55", edgecolor="0.3")
        ax.axvline(0.0, color="k", linewidth=0.8, linestyle="--")
        if local_summary:
            a_pg = local_summary.get("A_beta_pg_plus", {})
            mean_a = a_pg.get("mean")
            ci = a_pg.get("ci95")
            if mean_a is not None:
                label = rf"$A_{{\beta|pg}}^{{+\beta}}$={mean_a:.2f}"
                if ci:
                    label += rf" [{ci[0]:.2f},{ci[1]:.2f}]"
                ax.text(0.98, 0.95, label, transform=ax.transAxes, ha="right", va="top", fontsize=8)
            a_no = local_summary.get("A_beta_pg_no", {})
            if a_no.get("mean") is not None:
                ax.axhline(
                    float(a_no["mean"]), color="C1", linewidth=0.8, linestyle=":",
                    label=rf"grasp-only $A_{{\beta|pg}}$={a_no['mean']:.2f}",
                )
        ax.set_xlabel(r"Local contrast $D_\beta = c(\beta^-) - c(\beta^+)$ under $+\beta$")
        ax.set_ylabel("Pair count")
        ax.set_title("Panel A: local family ranking")
        if local_summary and local_summary.get("A_beta_pg_no", {}).get("mean") is not None:
            ax.legend(loc="upper left", fontsize=7)
    else:
        axes[0].set_visible(False)

    if cf_rows:
        ax = axes[1]
        m_no = [r.m_no for r in cf_rows]
        m_plus = [r.m_plus for r in cf_rows]
        for a, b in zip(m_no, m_plus):
            ax.plot([0, 1], [a, b], color="0.75", linewidth=0.8, zorder=1)
        ax.scatter(np.zeros(len(m_no)), m_no, s=18, label=r"$M^{-\beta}$", zorder=2)
        ax.scatter(np.ones(len(m_plus)), m_plus, s=18, label=r"$M^{+\beta}$", zorder=2)
        ax.axhline(0.0, color="k", linewidth=0.8, linestyle="--")
        ax.set_xticks([0, 1])
        ax.set_xticklabels([r"$E(p,g)$", r"$E(p,g,\beta)$"])
        ax.set_ylabel(r"Counterfactual margin $M$")
        n_tasks = len({r.task_id for r in cf_rows})
        ax.set_title(f"Panel B: paired path margins ($N$={len(cf_rows)}, tasks={n_tasks})")
        ax.legend(loc="best", fontsize=8)
    else:
        axes[1].set_visible(False)

    fig.tight_layout()
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=150)
    plt.close(fig)


def plot_margin_paired(rows: Sequence[CounterfactualRow], path: Path) -> None:
    import matplotlib.pyplot as plt

    if not rows:
        return
    m_no = [r.m_no for r in rows]
    m_plus = [r.m_plus for r in rows]
    fig, ax = plt.subplots(figsize=(5.5, 4.0))
    for i, (a, b) in enumerate(zip(m_no, m_plus)):
        ax.plot([0, 1], [a, b], color="0.75", linewidth=0.8, zorder=1)
    ax.scatter(np.zeros(len(m_no)), m_no, s=18, label=r"$M^{-\beta}$", zorder=2)
    ax.scatter(np.ones(len(m_plus)), m_plus, s=18, label=r"$M^{+\beta}$", zorder=2)
    ax.axhline(0.0, color="k", linewidth=0.8, linestyle="--")
    ax.set_xticks([0, 1])
    ax.set_xticklabels([r"$E(p,g)$", r"$E(p,g,\beta)$"])
    ax.set_ylabel(r"Counterfactual margin $M$")
    n_tasks = len({r.task_id for r in rows})
    ax.set_title(f"Paired margins ($N$={len(rows)}, tasks={n_tasks})")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=150)
    plt.close(fig)


def plot_margin_by_task(rows: Sequence[CounterfactualRow], path: Path) -> None:
    import matplotlib.pyplot as plt

    if not rows:
        return
    agg = aggregate_counterfactual(rows)
    per_task = agg.get("per_task", {})
    tasks = sorted(per_task.keys())
    med_no = [per_task[t]["median_m_no"] for t in tasks]
    med_plus = [per_task[t]["median_m_plus"] for t in tasks]
    x = np.arange(len(tasks))
    w = 0.35
    fig, ax = plt.subplots(figsize=(max(6, len(tasks) * 0.35), 3.5))
    ax.bar(x - w / 2, med_no, width=w, label=r"$M^{-\beta}$")
    ax.bar(x + w / 2, med_plus, width=w, label=r"$M^{+\beta}$")
    ax.axhline(0.0, color="k", linewidth=0.8, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels([t.split("_")[1] if "_" in t else t for t in tasks], rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Task median margin")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=150)
    plt.close(fig)
