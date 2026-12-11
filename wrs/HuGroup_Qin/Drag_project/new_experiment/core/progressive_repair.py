"""Verifier-guided progressive / union-regions patch for IC recovery.

Starts from τ⁰ (or a provided SE2), then runs up to ``max_patches`` Langevin
rounds.  Legacy ``progressive`` / ``independent`` modes rebase on normalized
forward reach around the first cut.  ``union_regions`` rescans all broken
regions each round, optimizes under the union B-spline mask, and rebases only
when broken segments or waypoints strictly decrease. ``J_dev`` is retained
only as a diagnostic relative to the original τ⁰.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Literal, Sequence

import numpy as np
import torch

from new_experiment.core.bspline import path_self_intersects_xy, resample_once
from new_experiment.core.cut_window import (
    FixedEndpointUnrepairable,
    free_mask_for_broken_regions,
    free_mask_for_cut,
)
from new_experiment.core.hgdp_diagnostics import (
    HgdpFailureAnatomy,
    region_signature,
)
from new_experiment.core.recovery85 import (
    ROUND3_SCALES,
    anatomy_dict_for_se2,
    generate_proposals_multiscale,
    override_task_context,
    select_ic_union,
    verify_proposals,
)
from new_experiment.core.repair_v2 import RepairConfig, TaskContext


PatchMode = Literal["progressive", "independent", "union_regions"]

# Frozen preregistered weight for cut-conditioned J_cut (failure-directed branch).
CUT_BTL_LAMBDA = 1.0


@dataclass
class PatchIteration:
    iter_idx: int
    n_proposals: int
    n_verified: int
    n_hard_pass: int
    rebased: bool
    anatomy: dict[str, Any] | None
    best_normalized_progress: float
    best_j_pr: float | None
    candidates: list[dict[str, Any]] = field(default_factory=list)
    elapsed_sec: float = 0.0
    n_regions: int | None = None
    free_mask_n_free: int | None = None
    rebase_reason: str | None = None
    region_signature: dict[str, Any] | None = None
    failure_type: str | None = None


@dataclass
class ProgressiveRepairResult:
    task_id: str
    mode: str
    recovered: bool
    n_patches_run: int
    selected_j_shgdp: float | None
    selected_j_dev: float | None
    selected_init_perturb_std: float | None
    initial_anatomy: dict[str, Any]
    iterations: list[PatchIteration]
    n_chains_total: int
    n_verifies_total: int
    elapsed_sec: float
    self_intersects: bool
    empty_omega: bool
    final_failure_type: str | None = None
    selected_j_cmp: float | None = None
    selected_se2: np.ndarray | None = None
    initial_se2: np.ndarray | None = None
    selected_c_star: float | None = None
    selected_n_rg: int | None = None
    selected_n_sw: int | None = None

    @property
    def clean_success(self) -> bool:
        """Hard-pass and no XY self-intersection (compact IC protocol)."""
        return bool(self.recovered) and (not bool(self.self_intersects))


def _ctrl_from_delta(
    ctrl0: torch.Tensor,
    delta: torch.Tensor | np.ndarray,
    free_mask: np.ndarray,
) -> torch.Tensor:
    ctrl = ctrl0.detach().clone()
    mask = np.asarray(free_mask, dtype=bool)
    d = torch.as_tensor(delta, dtype=ctrl.dtype, device=ctrl.device).reshape(-1, 3)
    idx = torch.as_tensor(np.flatnonzero(mask), dtype=torch.long, device=ctrl.device)
    if idx.numel() != d.shape[0]:
        raise ValueError(
            f"delta rows {d.shape[0]} != free controls {int(idx.numel())}"
        )
    ctrl[idx] = ctrl0.detach()[idx] + d
    return ctrl


def _progress_key(anat: dict[str, Any], j_pr: float, j_dev: float) -> tuple:
    n_valid = 0
    cut = anat.get("first_cut_layer")
    n_valid_by = anat.get("n_valid_modes_by_layer") or ()
    if cut is not None and 0 <= int(cut) < len(n_valid_by):
        n_valid = int(n_valid_by[int(cut)])
    return (
        float(anat.get("normalized_forward_progress") or 0.0),
        float(n_valid),
        -float(j_pr),
        -float(j_dev),
    )


def _context_with_ctrl(base_ctx: TaskContext, ctrl: torch.Tensor, cfg: RepairConfig) -> TaskContext:
    """Patched ctrl0 with frozen original ``dbs_ref`` (J_dev vs τ⁰)."""
    c_np = ctrl.detach().cpu().numpy()
    resampled = resample_once(c_np, **cfg.resample_kwargs, degree=cfg.degree)
    interior = np.zeros(int(cfg.n_ctrl), dtype=bool)
    interior[1:-1] = True
    return TaskContext(
        task_id=base_ctx.task_id,
        mode_index=base_ctx.mode_index,
        action_matrix=base_ctx.action_matrix,
        ctrl0=ctrl.detach().cpu().to(dtype=torch.float64),
        resampled0=resampled,
        initial_result=base_ctx.initial_result,
        initial_hard_pass=base_ctx.initial_hard_pass,
        local_cost_fn=base_ctx.local_cost_fn,
        interior_mask=interior,
        dbs_ref=base_ctx.dbs_ref,
    )


def anatomy_to_hgdp(anat: dict[str, Any], n_waypoints: int) -> HgdpFailureAnatomy:
    return HgdpFailureAnatomy(
        hard_pass=bool(anat.get("hard_pass")),
        l_max_fwd=int(anat.get("l_max_fwd", -1)),
        first_cut_layer=anat.get("first_cut_layer"),
        reach_gap=int(anat.get("reach_gap", 0)),
        cut_kind=str(anat.get("cut_kind", "empty_valid_at_layer")),
        n_waypoints=int(anat.get("n_waypoints", n_waypoints)),
        n_modes=int(anat.get("n_modes", 1)),
        n_valid_modes_by_layer=tuple(anat.get("n_valid_modes_by_layer") or ()),
        n_reachable_modes_by_layer=tuple(anat.get("n_reachable_modes_by_layer") or ()),
        n_drag_valid_by_layer=tuple(anat.get("n_drag_valid_by_layer") or ()),
        n_drag_fail_despite_valid_endpoints_by_layer=tuple(
            anat.get("n_drag_fail_despite_valid_endpoints_by_layer") or ()
        ),
        m_reach=int(anat.get("m_reach", 0)),
        pose_infeasible_layers=tuple(anat.get("pose_infeasible_layers") or ()),
    )


def cut_btl_layer_mask(
    anat: dict[str, Any],
    n_waypoints: int,
    *,
    window: int = 1,
) -> np.ndarray:
    """Bool mask over waypoint layers for cut-conditioned ``J_cut``."""
    mask = np.zeros(int(n_waypoints), dtype=bool)
    cut = anat.get("first_cut_layer")
    if cut is None:
        # Fall back to all layers except exact endpoints if available.
        if n_waypoints >= 3:
            mask[1:-1] = True
        else:
            mask[:] = True
        return mask
    c = int(cut)
    lo = max(0, c - int(window))
    hi = min(int(n_waypoints) - 1, c + int(window))
    mask[lo: hi + 1] = True
    if not mask.any():
        mask[c] = True
    return mask


def _union_btl_layer_mask(
    anat: dict[str, Any],
    n_waypoints: int,
    *,
    window: int = 1,
) -> np.ndarray:
    """Union waypoint mask covering every broken region (+window)."""
    mask = np.zeros(int(n_waypoints), dtype=bool)
    regions = anat.get("regions") or ()
    if not regions:
        return cut_btl_layer_mask(anat, n_waypoints, window=window)
    for region in regions:
        lo = max(0, int(region.get("waypoint_lo", 0)) - int(window))
        hi = min(int(n_waypoints) - 1, int(region.get("waypoint_hi", 0)) + int(window))
        mask[lo: hi + 1] = True
    if not mask.any():
        return cut_btl_layer_mask(anat, n_waypoints, window=window)
    return mask


def progressive_repair_ic(
    task,
    cfg_base: RepairConfig,
    *,
    robot, obj_cmodel, fa_rt, gf_cpu, h_e, t_e,
    mode: PatchMode = "progressive",
    max_patches: int = 3,
    seed_base: int = 0,
    cut_window: int = 1,
    noise_std: float | None = None,
    lr: float | None = None,
    k_verify: int = 5,
    opt_steps: int = 5,
    scales_plan: Sequence[tuple[float, int]] = ROUND3_SCALES,
    rms_match: bool = True,
    reference_n_ctrl: int = 8,
    use_cut_btl: bool = False,
    cut_btl_lambda: float = CUT_BTL_LAMBDA,
    shortlist_mode: str | None = None,
    proposal_generator: Callable[..., tuple[list[ProposalResult], list[dict[str, Any]]]] | None = None,
) -> ProgressiveRepairResult:
    """Run progressive, independent-restart, or union-regions patching."""
    t0 = time.perf_counter()
    noise = float(cfg_base.noise_std if noise_std is None else noise_std)
    step_lr = float(cfg_base.lr if lr is None else lr)
    base_weights = cfg_base.weights
    patch_weights = (
        replace(base_weights, lambda_btl=float(cut_btl_lambda))
        if use_cut_btl else base_weights
    )
    cfg_verify = replace(cfg_base, verify_topk=True, noise_std=noise, lr=step_lr)
    w = cfg_base.weights
    if shortlist_mode is None:
        all_zero = (
            float(w.lambda_sdp) == 0.0 and float(w.lambda_pos) == 0.0
            and float(w.lambda_best) == 0.0 and float(w.lambda_btl) == 0.0
            and float(w.lambda_dev) == 0.0 and float(w.lambda_cmp) == 0.0
        )
        shortlist_mode = "random" if all_zero else "j_pr"
    union_mode = mode == "union_regions"

    original_ctx = task.context
    original_ctrl = original_ctx.ctrl0.detach().clone()
    probe_se2 = np.asarray(original_ctx.resampled0.se2, dtype=np.float64)
    init_anat = anatomy_dict_for_se2(task, probe_se2, cfg_base, robot, obj_cmodel)
    original_cut_anat = dict(init_anat)
    current_ctrl = original_ctrl.clone()
    current_progress = float(init_anat.get("normalized_forward_progress") or 0.0)
    current_sig = dict(init_anat.get("region_signature") or region_signature(init_anat))

    iterations: list[PatchIteration] = []
    n_chains = 0
    n_verifies = 0
    recovered = False
    final_failure_type: str | None = None
    selected_info: dict[str, Any] = {
        "selected_j_shgdp": None,
        "selected_j_dev": None,
        "selected_init_perturb_std": None,
        "selected_se2": None,
    }
    self_intersects = False

    for it in range(int(max_patches)):
        t_it = time.perf_counter()
        if mode == "independent":
            current_ctrl = original_ctrl.clone()
            anat = original_cut_anat
        else:
            # Probe anatomy on current patched curve.
            work_ctx_probe = _context_with_ctrl(original_ctx, current_ctrl, cfg_base)
            work_task_probe = override_task_context(task, work_ctx_probe)
            probe_se2 = np.asarray(work_ctx_probe.resampled0.se2, dtype=np.float64)
            anat = anatomy_dict_for_se2(
                work_task_probe, probe_se2, cfg_base, robot, obj_cmodel,
            )

        work_ctx = _context_with_ctrl(original_ctx, current_ctrl, cfg_base)
        work_task = override_task_context(task, work_ctx)
        s_values = np.asarray(work_ctx.resampled0.s_values, dtype=np.float64)

        failure_type = None
        rebase_reason = None
        free_mask: np.ndarray
        n_regions = int(anat.get("n_regions") or 0)
        if union_mode:
            from new_experiment.core.hgdp_diagnostics import BrokenRegion, BrokenRegionReport

            regions_tuple = tuple(
                BrokenRegion(
                    region_idx=int(r.get("region_idx", i)),
                    waypoint_lo=int(r["waypoint_lo"]),
                    waypoint_hi=int(r["waypoint_hi"]),
                    kinds=tuple(r.get("kinds") or ()),
                    broken_waypoints=tuple(r.get("broken_waypoints") or ()),
                    broken_segments=tuple(r.get("broken_segments") or ()),
                    n_valid_modes_in_region=tuple(r.get("n_valid_modes_in_region") or ()),
                    n_drag_support_in_region=tuple(r.get("n_drag_support_in_region") or ()),
                    s_lo=r.get("s_lo"),
                    s_hi=r.get("s_hi"),
                )
                for i, r in enumerate(anat.get("regions") or ())
            )
            region_report = BrokenRegionReport(
                hard_pass=bool(anat.get("regions_hard_pass", anat.get("hard_pass"))),
                n_waypoints=int(anat.get("n_waypoints", s_values.shape[0])),
                n_modes=int(anat.get("n_modes", 1)),
                broken_waypoints=tuple(anat.get("broken_waypoints") or ()),
                broken_segments=tuple(anat.get("broken_segments") or ()),
                regions=regions_tuple,
                n_valid_modes_by_layer=tuple(anat.get("n_valid_modes_by_layer") or ()),
                n_drag_support_by_layer=tuple(anat.get("n_drag_support_by_layer") or ()),
                total_valid_support=int(anat.get("total_valid_support") or 0),
                total_drag_support=int(anat.get("total_drag_support") or 0),
            )
            if region_report.hard_pass:
                recovered = True
                selected_info = {
                    "selected_j_shgdp": float(original_ctx.initial_result.j_shgdp)
                    if original_ctx.initial_hard_pass else None,
                    "selected_j_dev": 0.0,
                    "selected_init_perturb_std": 0.0,
                    "selected_se2": probe_se2,
                }
                iterations.append(PatchIteration(
                    iter_idx=it + 1,
                    n_proposals=0,
                    n_verified=0,
                    n_hard_pass=1,
                    rebased=False,
                    anatomy=anat,
                    best_normalized_progress=1.0,
                    best_j_pr=0.0,
                    candidates=[],
                    elapsed_sec=float(time.perf_counter() - t_it),
                    n_regions=0,
                    free_mask_n_free=0,
                    rebase_reason="already_hard_pass",
                    region_signature=dict(anat.get("region_signature") or {}),
                    failure_type=None,
                ))
                break
            try:
                free_mask, region_report, mask_meta = free_mask_for_broken_regions(
                    s_values=s_values,
                    n_ctrl=int(cfg_base.n_ctrl),
                    degree=int(cfg_base.degree),
                    window=int(cut_window),
                    report=region_report,
                    raise_on_fixed_endpoint=True,
                )
                n_regions = int(len(region_report.regions))
                failure_type = mask_meta.get("failure_type")
            except FixedEndpointUnrepairable:
                final_failure_type = "fixed_endpoint_unrepairable"
                iterations.append(PatchIteration(
                    iter_idx=it + 1,
                    n_proposals=0,
                    n_verified=0,
                    n_hard_pass=0,
                    rebased=False,
                    anatomy=anat,
                    best_normalized_progress=current_progress,
                    best_j_pr=None,
                    candidates=[],
                    elapsed_sec=float(time.perf_counter() - t_it),
                    n_regions=n_regions,
                    free_mask_n_free=0,
                    rebase_reason=None,
                    region_signature=dict(anat.get("region_signature") or {}),
                    failure_type="fixed_endpoint_unrepairable",
                ))
                break
            if not bool(free_mask.any()):
                final_failure_type = failure_type or "empty_union_mask"
                iterations.append(PatchIteration(
                    iter_idx=it + 1,
                    n_proposals=0,
                    n_verified=0,
                    n_hard_pass=0,
                    rebased=False,
                    anatomy=anat,
                    best_normalized_progress=current_progress,
                    best_j_pr=None,
                    candidates=[],
                    elapsed_sec=float(time.perf_counter() - t_it),
                    n_regions=n_regions,
                    free_mask_n_free=0,
                    region_signature=dict(anat.get("region_signature") or {}),
                    failure_type=final_failure_type,
                ))
                break
        else:
            anat_obj = anatomy_to_hgdp(anat, n_waypoints=int(s_values.shape[0]))
            free_mask = free_mask_for_cut(
                anat_obj, s_values,
                n_ctrl=int(cfg_base.n_ctrl), degree=int(cfg_base.degree),
                window=int(cut_window),
            )
            if not bool(free_mask.any()):
                free_mask = work_ctx.interior_mask.copy()

        btl_mask = None
        btl_s_window = None
        if use_cut_btl:
            if union_mode:
                btl_mask = _union_btl_layer_mask(
                    anat, n_waypoints=int(s_values.shape[0]), window=int(cut_window),
                )
            else:
                btl_mask = cut_btl_layer_mask(
                    anat, n_waypoints=int(s_values.shape[0]), window=int(cut_window),
                )
            sel_s = np.asarray(s_values, dtype=np.float64)[btl_mask]
            btl_s_window = (float(sel_s.min()), float(sel_s.max()))

        round_seed = int(seed_base) + 10_000 * (it + 1)
        if proposal_generator is None:
            props, meta, _rms = generate_proposals_multiscale(
                task=work_task, cfg_base=cfg_base, scales_plan=list(scales_plan),
                opt_steps=int(opt_steps), noise_std=noise, lr=step_lr,
                seed_base=round_seed, weights=patch_weights, free_ctrl_mask=free_mask,
                robot=robot, obj_cmodel=obj_cmodel, fa_rt=fa_rt, gf_cpu=gf_cpu,
                h_e=h_e, t_e=t_e, rms_match=rms_match,
                reference_n_ctrl=reference_n_ctrl,
                btl_layer_mask=btl_mask,
                btl_s_window=btl_s_window,
            )
        else:
            props, meta = proposal_generator(
                task=work_task, cfg_base=cfg_base, scales_plan=list(scales_plan),
                seed_base=round_seed, weights=patch_weights, free_ctrl_mask=free_mask,
                rms_match=rms_match, reference_n_ctrl=reference_n_ctrl,
                btl_layer_mask=btl_mask, btl_s_window=btl_s_window,
            )
        topk_p, topk_v, topk_m, rows = verify_proposals(
            work_task, props, meta, k=int(k_verify), cfg=cfg_verify,
            robot=robot, obj_cmodel=obj_cmodel, record_anatomy=True,
            check_mode="full_diagnostic",
            shortlist_mode=str(shortlist_mode),
            shortlist_seed=int(round_seed) + 17,
        )
        n_chains += len(props)
        n_verifies += len(topk_v)

        info = select_ic_union(
            proposals=topk_p, verified=topk_v, meta=topk_m,
            initial_hard_pass=bool(original_ctx.initial_hard_pass),
            initial_j_shgdp=float(original_ctx.initial_result.j_shgdp),
            cfg=replace(cfg_base, weights=base_weights, noise_std=noise, lr=step_lr),
        )
        n_hard = int(info["n_hard_pass_verified"])
        rebased = False
        best_prog = current_progress
        best_j_pr = None if not topk_p else float(min(p.j_pr for p in topk_p))
        iter_sig = dict(anat.get("region_signature") or current_sig)

        if info["recovered"]:
            recovered = True
            selected_info = info
            if info.get("selected_se2") is not None:
                self_intersects = bool(
                    path_self_intersects_xy(np.asarray(info["selected_se2"]))
                )
            iterations.append(PatchIteration(
                iter_idx=it + 1,
                n_proposals=len(props),
                n_verified=len(topk_v),
                n_hard_pass=n_hard,
                rebased=False,
                anatomy=anat,
                best_normalized_progress=best_prog,
                best_j_pr=best_j_pr,
                candidates=rows,
                elapsed_sec=float(time.perf_counter() - t_it),
                n_regions=n_regions,
                free_mask_n_free=int(np.asarray(free_mask).sum()),
                rebase_reason="hard_pass",
                region_signature=iter_sig,
                failure_type=None,
            ))
            break

        if mode in ("progressive", "union_regions") and topk_p:
            best_idx = None
            best_key = None
            best_row_anat: dict[str, Any] | None = None
            for i, (p, row) in enumerate(zip(topk_p, rows)):
                if bool(row.get("hard_pass")):
                    continue
                if union_mode:
                    a = {
                        "region_signature": row.get("region_signature"),
                        "broken_waypoints": row.get("broken_waypoints"),
                        "broken_segments": row.get("broken_segments"),
                        "total_valid_support": row.get("total_valid_support"),
                        "total_drag_support": row.get("total_drag_support"),
                        "n_regions": row.get("n_regions"),
                    }
                    if a["region_signature"] is None:
                        a = anatomy_dict_for_se2(
                            work_task, p.se2, cfg_base, robot, obj_cmodel,
                        )
                    sig = dict(a.get("region_signature") or region_signature(a))
                    key = (
                        -int(sig.get("n_broken_segments") or 0),
                        -int(sig.get("n_broken_waypoints") or 0),
                        -float(p.j_pr),
                    )
                else:
                    a = {
                        "normalized_forward_progress": row.get("normalized_forward_progress") or 0.0,
                        "first_cut_layer": row.get("first_cut_layer"),
                        "n_valid_modes_by_layer": anat.get("n_valid_modes_by_layer") or (),
                    }
                    if row.get("normalized_forward_progress") is None:
                        a = anatomy_dict_for_se2(
                            work_task, p.se2, cfg_base, robot, obj_cmodel,
                        )
                    key = _progress_key(a, float(p.j_pr), float(p.terms.j_dev))
                    sig = dict(a.get("region_signature") or {})
                if best_key is None or key > best_key:
                    best_key = key
                    best_idx = i
                    best_row_anat = a if union_mode else a
                    if union_mode:
                        iter_sig = sig

            if best_idx is not None and best_key is not None:
                if union_mode:
                    new_sig = dict(
                        (best_row_anat or {}).get("region_signature")
                        or iter_sig
                    )
                    new_n_seg = int(new_sig.get("n_broken_segments") or 0)
                    old_n_seg = int(current_sig.get("n_broken_segments") or 0)
                    new_n_wp = int(new_sig.get("n_broken_waypoints") or 0)
                    old_n_wp = int(current_sig.get("n_broken_waypoints") or 0)
                    if new_n_seg < old_n_seg or (
                        new_n_seg == old_n_seg and new_n_wp < old_n_wp
                    ):
                        d = topk_p[best_idx].delta
                        current_ctrl = _ctrl_from_delta(
                            work_task.context.ctrl0, d, free_mask,
                        )
                        if new_n_seg < old_n_seg:
                            rebase_reason = "fewer_broken_segments"
                        else:
                            rebase_reason = "fewer_broken_waypoints"
                        current_sig = new_sig
                        iter_sig = new_sig
                        rebased = True
                else:
                    new_prog = float(best_key[0])
                    if new_prog > current_progress + 1e-12:
                        d = topk_p[best_idx].delta
                        current_ctrl = _ctrl_from_delta(
                            work_task.context.ctrl0, d, free_mask,
                        )
                        current_progress = new_prog
                        best_prog = new_prog
                        rebase_reason = "normalized_forward_progress"
                        rebased = True

        if not recovered and it + 1 >= int(max_patches):
            final_failure_type = "max_patches_exhausted"

        iterations.append(PatchIteration(
            iter_idx=it + 1,
            n_proposals=len(props),
            n_verified=len(topk_v),
            n_hard_pass=n_hard,
            rebased=rebased,
            anatomy=anat,
            best_normalized_progress=best_prog,
            best_j_pr=best_j_pr,
            candidates=rows,
            elapsed_sec=float(time.perf_counter() - t_it),
            n_regions=n_regions,
            free_mask_n_free=int(np.asarray(free_mask).sum()),
            rebase_reason=rebase_reason,
            region_signature=iter_sig,
            failure_type=failure_type,
        ))

    init_se2 = np.asarray(original_ctx.resampled0.se2, dtype=np.float64)
    sel_se2 = selected_info.get("selected_se2")
    if sel_se2 is not None:
        sel_se2 = np.asarray(sel_se2, dtype=np.float64)
    return ProgressiveRepairResult(
        task_id=str(task.task_id),
        mode=str(mode),
        recovered=bool(recovered),
        n_patches_run=len(iterations),
        selected_j_shgdp=selected_info.get("selected_j_shgdp"),
        selected_j_dev=selected_info.get("selected_j_dev"),
        selected_init_perturb_std=selected_info.get("selected_init_perturb_std"),
        initial_anatomy=init_anat,
        iterations=iterations,
        n_chains_total=int(n_chains),
        n_verifies_total=int(n_verifies),
        elapsed_sec=float(time.perf_counter() - t0),
        self_intersects=bool(self_intersects),
        empty_omega=not bool(recovered),
        final_failure_type=None if recovered else final_failure_type,
        selected_j_cmp=selected_info.get("selected_j_cmp"),
        selected_se2=sel_se2,
        initial_se2=init_se2,
        selected_c_star=selected_info.get("selected_c_star"),
        selected_n_rg=selected_info.get("selected_n_rg"),
        selected_n_sw=selected_info.get("selected_n_sw"),
    )
