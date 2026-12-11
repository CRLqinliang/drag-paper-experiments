"""Shared helpers for the IC Recovery >85% campaign.

Panels, gates, TaskContext refinement (curve-preserving knot insertion),
candidate-level packing, and RMS-matched noise scaling.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any, Sequence

import numpy as np
import torch

from new_experiment.common.workspace_bounds import assert_se2_in_ebm_domain
from new_experiment.core.bspline import (
    build_dbs_reference,
    max_se2_curve_error,
    path_self_intersects_xy,
    refine_control_points_by_knot_insertion,
    resample_once,
    waypoint_rms_scale_factor,
    xy_length_turn_numpy,
)
from new_experiment.core.cut_window import free_mask_for_cut
from new_experiment.core.hgdp_diagnostics import hgdp_failure_anatomy
from new_experiment.core.mode_index import ModeIndex, action_matrix
from new_experiment.core.proposal import ProposalResult, ProposalWeights
from new_experiment.core.repair_v2 import (
    RepairConfig,
    TaskContext,
    VerificationMode,
    make_local_cost_fn,
    repair_trajectory_v2,
    verify_se2_with_inputs,
    _verify_se2,
)
from new_experiment.core.selection import Candidate, select


# ---------------------------------------------------------------------------
# Frozen panels (from adaptive_repair_minimal closure / difficulty_groups)
# ---------------------------------------------------------------------------

NEVER_RECOVERED: tuple[str, ...] = (
    "simple_00063_a000302_s0.0100",
    "simple_00159_a000797_s0.0100",
    "simple_00183_a001287_s0.0100",
    "simple_00191_a001385_s0.0100",
)

SEED_SENSITIVE: tuple[str, ...] = (
    "simple_00002_a000023_s0.0100",
    "simple_00021_a000108_s0.0100",
    "simple_00068_a000320_s0.0100",
    "simple_00078_a000353_s0.0100",
    "simple_00112_a000552_s0.0100",
    "simple_00134_a000695_s0.0100",
    "simple_00178_a001194_s0.0100",
    "simple_00181_a001231_s0.0100",
    "simple_00193_a001387_s0.0100",
)

PRIMARY_PANEL: tuple[str, ...] = NEVER_RECOVERED + SEED_SENSITIVE

POSITIVE_CONTROLS: tuple[str, ...] = (
    "simple_00013_a000097_s0.0100",
    "simple_00019_a000105_s0.0100",
    "simple_00194_a001388_s0.0100",
)

DEV_SEED_BASES: tuple[int, ...] = (0, 1000, 2000)
CONFIRM_SEED_BASES: tuple[int, ...] = (3000, 4000, 5000)

ROUND3_SCALES: tuple[tuple[float, int], ...] = ((0.7, 3), (1.5, 3), (2.0, 4))
K_VERIFY = 5
OPT_STEPS = 5


def panel_ids(name: str) -> tuple[str, ...]:
    key = str(name).lower()
    if key in ("primary", "primary_panel"):
        return PRIMARY_PANEL
    if key in ("never", "never_recovered"):
        return NEVER_RECOVERED
    if key in ("sensitive", "seed_sensitive"):
        return SEED_SENSITIVE
    if key in ("controls", "positive_controls"):
        return POSITIVE_CONTROLS
    if key in ("primary_plus_controls",):
        return PRIMARY_PANEL + POSITIVE_CONTROLS
    raise KeyError(f"unknown panel {name!r}")


# ---------------------------------------------------------------------------
# TaskContext refinement
# ---------------------------------------------------------------------------

def build_refined_task_context(
    task,
    cfg: RepairConfig,
    *,
    robot, obj_cmodel, fa_rt, gf_cpu, h_e, t_e,
    refinement_mode: str = "knot_insertion",
    source_n_ctrl: int = 8,
) -> tuple[TaskContext, dict[str, Any]]:
    """Build TaskContext at ``cfg.n_ctrl`` with optional curve-preserving refine.

    ``refinement_mode``:
      - ``uniform_refit``: fit directly at ``cfg.n_ctrl`` (legacy confound)
      - ``knot_insertion``: fit at ``source_n_ctrl`` then insert knots
    """
    from new_experiment.core.bspline import fit_initial_spline

    mode = str(refinement_mode)
    n_ctrl = int(cfg.n_ctrl)
    deg = int(cfg.degree)
    K = len(task.grasp_ids)
    mode_index = ModeIndex(num_grasps=K, num_families=8)
    A = action_matrix(mode_index, cfg.mu_rg, cfg.mu_sw, dtype=torch.float64)

    diag: dict[str, Any] = {
        "refinement_mode": mode,
        "source_n_ctrl": int(source_n_ctrl),
        "n_ctrl": n_ctrl,
    }
    if mode == "uniform_refit" or n_ctrl == int(source_n_ctrl):
        c0 = fit_initial_spline(task.initial_se2, n_ctrl, degree=deg)
        diag["curve_error"] = {
            "max_xy": 0.0, "max_theta": 0.0, "max_se2": 0.0,
        }
    elif mode == "knot_insertion":
        c_low = fit_initial_spline(task.initial_se2, int(source_n_ctrl), degree=deg)
        c0 = refine_control_points_by_knot_insertion(
            c_low, target_n_ctrl=n_ctrl, degree=deg,
        )
        diag["curve_error"] = max_se2_curve_error(c_low, c0, degree=deg, r_theta=cfg.r_theta)
        if float(diag["curve_error"]["max_se2"]) >= 1e-10:
            raise RuntimeError(
                f"knot insertion curve error too large: {diag['curve_error']}"
            )
    else:
        raise ValueError(f"unknown refinement_mode={mode!r}")

    ctrl0 = torch.as_tensor(c0, dtype=torch.float64)
    resampled0 = resample_once(c0, **cfg.resample_kwargs, degree=deg)
    initial_result = _verify_se2(
        robot, obj_cmodel, task.grasp_by_id, task.grasp_ids,
        resampled0.se2, task.pos0, task.rot0, mode_index, cfg,
    )
    local_cost_fn = make_local_cost_fn(
        fa_rt, gf_cpu, task.grasp_ids, task.pos0, task.rot0, h_e, t_e,
    )
    interior_mask = np.zeros(n_ctrl, dtype=bool)
    interior_mask[1:-1] = True
    dbs_ref = build_dbs_reference(ctrl0, degree=deg, r_theta=cfg.r_theta)
    ctx = TaskContext(
        task_id=str(task.task_id),
        mode_index=mode_index,
        action_matrix=A,
        ctrl0=ctrl0,
        resampled0=resampled0,
        initial_result=initial_result,
        initial_hard_pass=bool(initial_result.hard_pass),
        local_cost_fn=local_cost_fn,
        interior_mask=interior_mask,
        dbs_ref=dbs_ref,
    )
    return ctx, diag


def override_task_context(task, ctx: TaskContext):
    """Return a shallow task copy with replaced context (CalibrationTask-like)."""
    return replace(task, context=ctx) if hasattr(task, "__dataclass_fields__") else _TaskShim(task, ctx)


@dataclass
class _TaskShim:
    _base: Any
    context: TaskContext

    @property
    def task_id(self):
        return self._base.task_id

    @property
    def grasp_by_id(self):
        return self._base.grasp_by_id

    @property
    def grasp_ids(self):
        return self._base.grasp_ids

    @property
    def initial_se2(self):
        return self._base.initial_se2

    @property
    def pos0(self):
        return self._base.pos0

    @property
    def rot0(self):
        return self._base.rot0


# ---------------------------------------------------------------------------
# Candidate packing / anatomy helpers
# ---------------------------------------------------------------------------

def anatomy_dict_from_inputs(task, inputs) -> dict[str, Any]:
    """Build complete failure/union anatomy from already-computed HG-DP inputs."""
    from new_experiment.core.hgdp_diagnostics import hgdp_broken_regions

    anat = hgdp_failure_anatomy(inputs.valid, inputs.drag_valid)
    d = anat.to_dict()
    n_wp = max(1, int(anat.n_waypoints) - 1)
    d["normalized_forward_progress"] = float(max(anat.l_max_fwd, -1) + 1) / float(
        anat.n_waypoints
    )
    d["normalized_reach_gap"] = float(anat.reach_gap) / float(n_wp)
    # Full-trajectory broken regions (union-regions protocol; first_cut kept as legacy).
    s_values = None
    try:
        s_values = np.asarray(task.context.resampled0.s_values, dtype=np.float64)
    except Exception:
        s_values = None
    regions = hgdp_broken_regions(
        inputs.valid, inputs.drag_valid, s_values=s_values,
    )
    d.update({
        "broken_waypoints": list(regions.broken_waypoints),
        "broken_segments": list(regions.broken_segments),
        "regions": [r.to_dict() for r in regions.regions],
        "n_regions": int(len(regions.regions)),
        "total_valid_support": int(regions.total_valid_support),
        "total_drag_support": int(regions.total_drag_support),
        "n_drag_support_by_layer": list(regions.n_drag_support_by_layer),
        "region_signature": regions.to_dict()["region_signature"],
        "regions_hard_pass": bool(regions.hard_pass),
    })
    return d


def anatomy_dict_for_se2(task, se2, cfg: RepairConfig, robot, obj_cmodel) -> dict[str, Any]:
    """Run the full diagnostic check and return all broken regions."""
    _hres, inputs = verify_se2_with_inputs(
        robot, obj_cmodel, task.grasp_by_id, task.grasp_ids,
        se2, task.pos0, task.rot0, task.context.mode_index, cfg,
    )
    return anatomy_dict_from_inputs(task, inputs)


def pack_candidate(
    *,
    proposal: ProposalResult,
    verified,
    surrogate_rank: int,
    init_perturb_std: float,
    anatomy: dict[str, Any] | None,
    rms_scale: float,
) -> dict[str, Any]:
    se2 = np.asarray(proposal.se2, dtype=np.float64)
    length, turn = xy_length_turn_numpy(se2)
    hard = bool(getattr(verified, "hard_pass", False))
    terms = proposal.terms
    return {
        "surrogate_rank": int(surrogate_rank),
        "j_pr": float(proposal.j_pr),
        "j_sdp": float(terms.j_sdp),
        "j_pos": float(terms.j_pos),
        "j_btl": float(terms.j_btl),
        "j_dev": float(terms.j_dev),
        "j_cmp": float(terms.j_cmp),
        "init_perturb_std": float(init_perturb_std),
        "rms_scale": float(rms_scale),
        "hard_pass": hard,
        "j_shgdp": None if not hard else float(verified.j_shgdp),
        "failure_reason": None if hard else getattr(verified, "failure_reason", None),
        "first_cut_layer": None if anatomy is None else anatomy.get("first_cut_layer"),
        "l_max_fwd": None if anatomy is None else anatomy.get("l_max_fwd"),
        "reach_gap": None if anatomy is None else anatomy.get("reach_gap"),
        "normalized_forward_progress": (
            None if anatomy is None else anatomy.get("normalized_forward_progress")
        ),
        "broken_waypoints": None if anatomy is None else anatomy.get("broken_waypoints"),
        "broken_segments": None if anatomy is None else anatomy.get("broken_segments"),
        "n_regions": None if anatomy is None else anatomy.get("n_regions"),
        "region_signature": None if anatomy is None else anatomy.get("region_signature"),
        "total_valid_support": (
            None if anatomy is None else anatomy.get("total_valid_support")
        ),
        "total_drag_support": (
            None if anatomy is None else anatomy.get("total_drag_support")
        ),
        "path_length_xy": float(length),
        "path_turn": float(turn),
        "self_intersects": bool(path_self_intersects_xy(se2)),
        "n_waypoints": int(se2.shape[0]),
    }


def select_ic_union(
    *,
    proposals: list[ProposalResult],
    verified,
    meta: list[dict[str, Any]],
    initial_hard_pass: bool,
    initial_j_shgdp: float,
    cfg: RepairConfig,
) -> dict[str, Any]:
    order = sorted(range(len(proposals)), key=lambda i: float(proposals[i].j_pr))
    ranked_p = [proposals[i] for i in order]
    ranked_v = [verified[i] for i in order]
    ranked_m = [meta[i] for i in order]
    hard_passed = [
        Candidate(
            f"p{i}",
            j_shgdp=float(res.j_shgdp),
            dev=float(p.terms.j_dev),
            hard_pass=bool(res.hard_pass),
            j_cmp=float(p.terms.j_cmp),
            c_star=float(res.c_star),
        )
        for i, (p, res) in enumerate(zip(ranked_p, ranked_v))
    ]
    initial = Candidate(
        "tau0", j_shgdp=float(initial_j_shgdp), dev=0.0,
        hard_pass=bool(initial_hard_pass), is_initial=True, j_cmp=0.0,
        c_star=float("inf"),
    )
    # Prefer paper hard-output policy when any candidate has finite C*.
    from new_experiment.core.selection import select_hard_output
    sel = select_hard_output([c for c in hard_passed if c.hard_pass], None)
    selected = sel.selected
    recovered = bool(sel.ok and selected is not None and not selected.is_initial)
    selected_init = None
    selected_se2 = None
    selected_delta = None
    selected_ctrl = None
    selected_n_rg = None
    selected_n_sw = None
    selected_c_star = None
    if recovered and selected is not None and selected.candidate_id.startswith("p"):
        idx = int(selected.candidate_id[1:])
        selected_init = ranked_m[idx].get("init_perturb_std")
        selected_se2 = np.asarray(ranked_p[idx].se2, dtype=np.float64)
        selected_delta = ranked_p[idx].delta.detach().cpu().numpy()
        hv = ranked_v[idx]
        selected_n_rg = hv.n_rg_star
        selected_n_sw = hv.n_sw_star
        selected_c_star = float(hv.c_star)
    selected_j_cmp = None if selected is None else float(selected.j_cmp)
    return {
        "recovered": recovered,
        "selection_failure_reason": sel.failure_reason,
        "selected_j_shgdp": None if selected is None else float(selected.j_shgdp),
        "selected_j_dev": None if selected is None else float(selected.dev),
        "selected_j_cmp": selected_j_cmp,
        "selected_c_star": selected_c_star,
        "selected_n_rg": selected_n_rg,
        "selected_n_sw": selected_n_sw,
        "selected_init_perturb_std": selected_init,
        "n_hard_pass_verified": int(sum(1 for c in hard_passed if c.hard_pass)),
        "selected_se2": selected_se2,
        "selected_delta": selected_delta,
        "selected_ctrl": selected_ctrl,
        "ranked_proposals": ranked_p,
        "ranked_verified": ranked_v,
        "ranked_meta": ranked_m,
    }


# ---------------------------------------------------------------------------
# Multiscale proposal generation with RMS matching
# ---------------------------------------------------------------------------

def generate_proposals_multiscale(
    *,
    task,
    cfg_base: RepairConfig,
    scales_plan: Sequence[tuple[float, int]],
    opt_steps: int,
    noise_std: float,
    lr: float,
    seed_base: int,
    weights: ProposalWeights,
    free_ctrl_mask: np.ndarray | None,
    robot, obj_cmodel, fa_rt, gf_cpu, h_e, t_e,
    rms_match: bool = True,
    reference_n_ctrl: int = 8,
    btl_layer_mask: np.ndarray | None = None,
    btl_s_window: tuple[float, float] | None = None,
) -> tuple[list[ProposalResult], list[dict[str, Any]], float]:
    """Generate multiscale proposals; optionally RMS-match noise to reference n_ctrl."""
    proposals: list[ProposalResult] = []
    meta: list[dict[str, Any]] = []
    seed_offset = int(seed_base)
    s_values = np.asarray(task.context.resampled0.s_values, dtype=np.float64)
    mask = (
        None if free_ctrl_mask is None
        else np.asarray(free_ctrl_mask, dtype=bool)
    )
    btl_mask = (
        None if btl_layer_mask is None
        else np.asarray(btl_layer_mask, dtype=bool)
    )
    btl_window = None if btl_s_window is None else (float(btl_s_window[0]), float(btl_s_window[1]))
    rms_scale = 1.0
    if rms_match:
        rms_scale = waypoint_rms_scale_factor(
            n_ctrl=int(cfg_base.n_ctrl),
            degree=int(cfg_base.degree),
            free_ctrl_mask=mask,
            s_values=s_values,
            opt_scale_xy=float(cfg_base.opt_scale_xy),
            opt_scale_theta=float(cfg_base.opt_scale_theta),
            r_theta=float(cfg_base.r_theta),
            reference_n_ctrl=int(reference_n_ctrl),
        )
    for init_std, n_chains in scales_plan:
        scaled_init = float(init_std) * float(rms_scale)
        scaled_noise = float(noise_std) * float(rms_scale)
        cfg = replace(
            cfg_base,
            S=int(n_chains),
            K=int(n_chains),
            opt_steps=int(opt_steps),
            init_perturb_std=scaled_init,
            noise_std=scaled_noise,
            lr=float(lr),
            seed_offset=int(seed_offset),
            weights=weights,
            verify_topk=False,
            free_ctrl_mask=mask,
            btl_layer_mask=btl_mask,
            btl_s_window=btl_window,
        )
        out = repair_trajectory_v2(
            robot, obj_cmodel, task.grasp_by_id, task.grasp_ids,
            task.initial_se2, task.pos0, task.rot0, fa_rt, gf_cpu,
            h_e, t_e, "connectivity", cfg, precomputed=task.context,
        )
        for p in out.proposal_results:
            proposals.append(p)
            meta.append({
                "init_perturb_std": float(init_std),
                "init_perturb_std_scaled": float(scaled_init),
                "noise_std_scaled": float(scaled_noise),
                "rms_scale": float(rms_scale),
            })
        seed_offset += int(n_chains)
    return proposals, meta, float(rms_scale)


def verify_proposals(
    task, proposals: list[ProposalResult], meta: list[dict[str, Any]],
    *, k: int | None, cfg: RepairConfig, robot, obj_cmodel,
    record_anatomy: bool = True,
    check_mode: VerificationMode | None = None,
    shortlist_mode: str = "j_pr",
    shortlist_seed: int | None = None,
) -> tuple[list[ProposalResult], list, list[dict[str, Any]], list[dict[str, Any]]]:
    """Rank by j_pr (or random sample) and verify top-k with an explicit check contract.

    ``fast_binary`` exits on the first empty waypoint/unreachable segment and
    cannot provide complete union-region anatomy.  ``full_diagnostic`` builds
    all masks once and reuses them for anatomy, avoiding the former duplicate
    live verification of every failed proposal.

    ``shortlist_mode``:
      - ``j_pr``: deterministic TopK by proposal score
      - ``random``: without-replacement sample of K indices with ``shortlist_seed``
    """
    if check_mode is None:
        check_mode = "full_diagnostic" if record_anatomy else "fast_binary"
    if check_mode == "fast_binary" and record_anatomy:
        raise ValueError("fast_binary check cannot record full anatomy")
    if check_mode not in ("fast_binary", "full_diagnostic"):
        raise ValueError(f"unknown check_mode: {check_mode!r}")
    n_verify = len(proposals) if k is None else min(int(k), len(proposals))
    if shortlist_mode == "random":
        if shortlist_seed is None:
            raise ValueError("shortlist_mode='random' requires shortlist_seed")
        rng = np.random.default_rng(int(shortlist_seed))
        order = rng.choice(len(proposals), size=n_verify, replace=False).tolist()
    elif shortlist_mode == "j_pr":
        order = sorted(range(len(proposals)), key=lambda i: float(proposals[i].j_pr))[:n_verify]
    else:
        raise ValueError(f"unknown shortlist_mode: {shortlist_mode!r}")
    ranked_p = [proposals[i] for i in order]
    ranked_m = []
    for i in order:
        m = dict(meta[i])
        m["shortlist_source_index"] = int(i)
        m["shortlist_mode"] = str(shortlist_mode)
        if shortlist_seed is not None:
            m["shortlist_seed"] = int(shortlist_seed)
        ranked_m.append(m)
    topk_p = ranked_p
    topk_m = ranked_m
    verified = []
    rows: list[dict[str, Any]] = []
    se2_cache: dict[bytes, tuple[Any, Any | None]] = {}
    mode_index = task.context.mode_index
    for rank, (p, m) in enumerate(zip(topk_p, topk_m)):
        assert_se2_in_ebm_domain(np.asarray(p.se2, dtype=np.float64), name=f"shortlist_{rank}")
        key = np.ascontiguousarray(np.asarray(p.se2, dtype=np.float64)).tobytes()
        if key in se2_cache:
            res, inputs = se2_cache[key]
        elif check_mode == "full_diagnostic":
            res, inputs = verify_se2_with_inputs(
                robot, obj_cmodel, task.grasp_by_id, task.grasp_ids,
                p.se2, task.pos0, task.rot0, mode_index, cfg,
            )
            se2_cache[key] = (res, inputs)
        else:
            res = _verify_se2(
                robot, obj_cmodel, task.grasp_by_id, task.grasp_ids,
                p.se2, task.pos0, task.rot0, mode_index, cfg,
                check_mode="fast_binary",
            )
            inputs = None
            se2_cache[key] = (res, inputs)
        verified.append(res)
        anat = None
        if record_anatomy and not bool(res.hard_pass):
            if inputs is None:
                raise RuntimeError("full diagnostic inputs missing for anatomy")
            anat = anatomy_dict_from_inputs(task, inputs)
        rows.append(pack_candidate(
            proposal=p, verified=res, surrogate_rank=rank,
            init_perturb_std=float(m.get("init_perturb_std", 0.0)),
            anatomy=anat,
            rms_scale=float(m.get("rms_scale", 1.0)),
        ))
    return topk_p, verified, topk_m, rows


# ---------------------------------------------------------------------------
# Gates
# ---------------------------------------------------------------------------

@dataclass
class RecoveryGateResult:
    name: str
    passed: bool
    details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "passed": bool(self.passed), "details": self.details}


def gate_control_resolution(
    per_seed_delta: dict[int, int],
    repeated_new_tasks: Sequence[str],
    *,
    median_j_dev_ratio: float | None,
    any_self_intersect: bool,
) -> RecoveryGateResult:
    """§1: ≥2/3 seeds each gain ≥2 recoveries; ≥1 repeated new task; quality OK."""
    n_ok = sum(1 for d in per_seed_delta.values() if int(d) >= 2)
    passed = (
        n_ok >= 2
        and len(repeated_new_tasks) >= 1
        and (median_j_dev_ratio is None or float(median_j_dev_ratio) <= 2.0)
        and not bool(any_self_intersect)
    )
    return RecoveryGateResult(
        name="control_resolution",
        passed=passed,
        details={
            "n_seeds_delta_ge2": int(n_ok),
            "per_seed_delta": {str(k): int(v) for k, v in per_seed_delta.items()},
            "repeated_new_tasks": list(repeated_new_tasks),
            "median_j_dev_ratio": median_j_dev_ratio,
            "any_self_intersect": bool(any_self_intersect),
        },
    )


def gate_progressive(
    per_seed_delta: dict[int, int],
    repeated_new_tasks: Sequence[str],
    *,
    lost_stable: Sequence[str],
) -> RecoveryGateResult:
    n_ok = sum(1 for d in per_seed_delta.values() if int(d) >= 2)
    passed = n_ok >= 2 and len(repeated_new_tasks) >= 1 and len(lost_stable) == 0
    return RecoveryGateResult(
        name="progressive_patch",
        passed=passed,
        details={
            "n_seeds_delta_ge2": int(n_ok),
            "per_seed_delta": {str(k): int(v) for k, v in per_seed_delta.items()},
            "repeated_new_tasks": list(repeated_new_tasks),
            "lost_stable": list(lost_stable),
        },
    )


def gate_26_of_30(r3_per_seed: dict[int, float], *, n_expected: int = 3) -> RecoveryGateResult:
    ok = (
        len(r3_per_seed) == int(n_expected)
        and all(float(v) >= 26 / 30 for v in r3_per_seed.values())
    )
    return RecoveryGateResult(
        name="pass_26_of_30",
        passed=ok,
        details={"R3_per_seed": {str(k): float(v) for k, v in r3_per_seed.items()}},
    )


def resume_compatible(
    blob: dict[str, Any],
    *,
    protocol_version: str,
    runtime: dict[str, Any],
    task_ids: list[str],
) -> bool:
    return (
        blob.get("protocol_version") == protocol_version
        and blob.get("runtime") == runtime
        and list(blob.get("task_ids") or []) == list(task_ids)
    )
