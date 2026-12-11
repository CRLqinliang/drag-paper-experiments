"""Fixed three-round adaptive IC repair with cut-guided local restart.

Round budgets (per task, maximum):
  1. multi-scale ``{0.1,0.3,0.5,1.0}``, ``S=10``, ``K=5``, ``opt_steps=5``
  2. empty-Omega only: ``J_btl`` + wide ``{0.3,0.7,1.5,2.0}``, same S/K/steps
  3. still-failing only: cut-guided local free mask + wide scales

Each round generates ``S`` proposals, ranks by soft ``J_pr``, live-verifies
only the top ``K``, then accumulates verified candidates.  Final selection
uses the standard weight-consistent IC selector on the union.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from typing import Any, Sequence

import numpy as np

from experiment.protocol_v2.cut_window import (
    FixedEndpointUnrepairable,
    free_mask_for_broken_regions,
    free_mask_for_cut,
)
from experiment.protocol_v2.hgdp_diagnostics import (
    HgdpFailureAnatomy,
    hgdp_broken_regions,
    hgdp_failure_anatomy,
)
from experiment.protocol_v2.proposal import ProposalResult, ProposalWeights
from experiment.protocol_v2.repair_v2 import (
    RepairConfig,
    _verify_se2,
    repair_trajectory_v2,
    verify_se2_with_inputs,
)
from experiment.protocol_v2.selection import Candidate, select


ROUND1_SCALES = ((0.1, 3), (0.3, 3), (0.5, 2), (1.0, 2))
ROUND2_SCALES = ((0.3, 3), (0.7, 3), (1.5, 2), (2.0, 2))
ROUND3_SCALES = ((0.7, 3), (1.5, 3), (2.0, 4))
K_VERIFY = 5
OPT_STEPS = 5


@dataclass
class RoundRecord:
    round_idx: int
    scales: list[list[float | int]]
    n_proposals: int
    n_verified: int
    n_hard_pass: int
    recovered_this_round: bool
    anatomy: dict[str, Any] | None = None
    selected_init_perturb_std: float | None = None
    selected_j_dev: float | None = None
    selected_j_shgdp: float | None = None
    elapsed_sec: float = 0.0


@dataclass
class AdaptiveRepairResult:
    task_id: str
    recovered: bool
    success_round: int | None
    selected_j_shgdp: float | None
    selected_j_dev: float | None
    selected_init_perturb_std: float | None
    initial_anatomy: dict[str, Any]
    rounds: list[RoundRecord] = field(default_factory=list)
    n_chains_total: int = 0
    n_verifies_total: int = 0
    elapsed_sec: float = 0.0
    empty_omega: bool = True
    selected_se2: np.ndarray | None = None


def _scales_to_plan(scales: Sequence[tuple[float, int]]) -> list[tuple[float, int]]:
    return [(float(s), int(n)) for s, n in scales]


def _select_union(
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
        )
        for i, (p, res) in enumerate(zip(ranked_p, ranked_v))
    ]
    initial = Candidate(
        "tau0", j_shgdp=float(initial_j_shgdp), dev=0.0,
        hard_pass=bool(initial_hard_pass), is_initial=True, j_cmp=0.0,
    )
    case = f"{'feasible' if initial_hard_pass else 'infeasible'}_connectivity"
    sel = select(
        case, hard_passed, initial,
        initial_hard_pass=initial_hard_pass, b_pre=cfg.b_pre,
        gamma_cmp=cfg.gamma_cmp,
        lambda_dev=float(cfg.weights.lambda_dev),
        lambda_cmp=float(cfg.weights.lambda_cmp),
        selection_scales=cfg.selection_scales,
    )
    selected = sel.selected
    recovered = bool(sel.ok and selected is not None and not selected.is_initial)
    selected_init = None
    selected_se2 = None
    if recovered and selected is not None and selected.candidate_id.startswith("p"):
        idx = int(selected.candidate_id[1:])
        selected_init = ranked_m[idx].get("init_perturb_std")
        selected_se2 = np.asarray(ranked_p[idx].se2, dtype=np.float64)
    return {
        "recovered": recovered,
        "selection_failure_reason": sel.failure_reason,
        "selected_j_shgdp": None if selected is None else float(selected.j_shgdp),
        "selected_j_dev": None if selected is None else float(selected.dev),
        "selected_init_perturb_std": selected_init,
        "n_hard_pass_verified": int(sum(1 for c in hard_passed if c.hard_pass)),
        "selected_se2": selected_se2,
    }


def _generate_proposals_multiscale(
    *,
    task,
    cfg_base: RepairConfig,
    scales_plan: list[tuple[float, int]],
    opt_steps: int,
    noise_std: float,
    lr: float,
    seed_base: int,
    weights: ProposalWeights,
    free_ctrl_mask: np.ndarray | None,
    robot, obj_cmodel, fa_rt, gf_cpu, h_e, t_e,
) -> tuple[list[ProposalResult], list[dict[str, Any]], bool, float]:
    proposals: list[ProposalResult] = []
    meta: list[dict[str, Any]] = []
    seed_offset = int(seed_base)
    initial_hard_pass = None
    initial_j = None
    for init_std, n_chains in scales_plan:
        cfg = replace(
            cfg_base,
            S=int(n_chains),
            K=int(n_chains),
            opt_steps=int(opt_steps),
            init_perturb_std=float(init_std),
            noise_std=float(noise_std),
            lr=float(lr),
            seed_offset=int(seed_offset),
            weights=weights,
            verify_topk=False,
            free_ctrl_mask=(
                None if free_ctrl_mask is None
                else np.asarray(free_ctrl_mask, dtype=bool)
            ),
        )
        out = repair_trajectory_v2(
            robot, obj_cmodel, task.grasp_by_id, task.grasp_ids,
            task.initial_se2, task.pos0, task.rot0, fa_rt, gf_cpu,
            h_e, t_e, "connectivity", cfg, precomputed=task.context,
        )
        if initial_hard_pass is None:
            initial_hard_pass = bool(out.initial_hard_pass)
            initial_j = float(out.initial_result.j_shgdp)
        for p in out.proposal_results:
            proposals.append(p)
            meta.append({"init_perturb_std": float(init_std)})
        seed_offset += int(n_chains)
    return (
        proposals, meta,
        bool(initial_hard_pass),
        float(initial_j if initial_j is not None else float("inf")),
    )


def _verify_topk(
    task, proposals: list[ProposalResult], meta: list[dict[str, Any]],
    *, k: int, cfg: RepairConfig, robot, obj_cmodel,
) -> tuple[list[ProposalResult], list, list[dict[str, Any]]]:
    order = sorted(range(len(proposals)), key=lambda i: float(proposals[i].j_pr))
    ranked_p = [proposals[i] for i in order]
    ranked_m = [meta[i] for i in order]
    topk_p = ranked_p[:k]
    topk_m = ranked_m[:k]
    verified = []
    se2_cache: dict[bytes, Any] = {}
    mode_index = task.context.mode_index
    for p in topk_p:
        key = np.ascontiguousarray(np.asarray(p.se2, dtype=np.float64)).tobytes()
        cached = se2_cache.get(key)
        if cached is not None:
            verified.append(cached)
            continue
        res = _verify_se2(
            robot, obj_cmodel, task.grasp_by_id, task.grasp_ids,
            p.se2, task.pos0, task.rot0, mode_index, cfg,
            check_mode="fast_binary",
        )
        se2_cache[key] = res
        verified.append(res)
    return topk_p, verified, topk_m


def _anatomy_for_se2(task, se2, cfg: RepairConfig, robot, obj_cmodel) -> HgdpFailureAnatomy:
    _hres, inputs = verify_se2_with_inputs(
        robot, obj_cmodel, task.grasp_by_id, task.grasp_ids,
        se2, task.pos0, task.rot0, task.context.mode_index, cfg,
    )
    return hgdp_failure_anatomy(inputs.valid, inputs.drag_valid)


def adaptive_repair_ic(
    task,
    cfg_base: RepairConfig,
    *,
    robot, obj_cmodel, fa_rt, gf_cpu, h_e, t_e,
    lambda_btl: float = 0.5,
    seed_base: int = 0,
    cut_window: int = 1,
    noise_std: float | None = None,
    lr: float | None = None,
    k_verify: int = K_VERIFY,
    opt_steps: int = OPT_STEPS,
    region_mode: str = "union_regions",
) -> AdaptiveRepairResult:
    """Run the fixed three-round adaptive protocol on one IC task.

    ``region_mode``:
      - ``union_regions`` (default): R3 uses the union broken-region mask
      - ``first_cut``: legacy first-cut local mask
    """
    t0 = time.perf_counter()
    noise = float(cfg_base.noise_std if noise_std is None else noise_std)
    step_lr = float(cfg_base.lr if lr is None else lr)
    base_weights = cfg_base.weights
    btl_weights = replace(base_weights, lambda_btl=float(lambda_btl))

    init_anatomy = _anatomy_for_se2(
        task, task.context.resampled0.se2, cfg_base, robot, obj_cmodel,
    )

    all_props: list[ProposalResult] = []
    all_ver = []
    all_meta: list[dict[str, Any]] = []
    rounds: list[RoundRecord] = []
    n_chains = 0
    n_verifies = 0
    success_round = None
    selected_info: dict[str, Any] = {
        "recovered": False,
        "selected_j_shgdp": None,
        "selected_j_dev": None,
        "selected_init_perturb_std": None,
        "selected_se2": None,
        "n_hard_pass_verified": 0,
    }

    round_specs = [
        (1, ROUND1_SCALES, base_weights, None, False),
        (2, ROUND2_SCALES, btl_weights, None, True),
        (3, ROUND3_SCALES, btl_weights, "regions", True),
    ]

    initial_hard_pass = bool(task.context.initial_hard_pass)
    initial_j = float(task.context.initial_result.j_shgdp)
    s_values = np.asarray(task.context.resampled0.s_values, dtype=np.float64)
    cfg_verify = replace(cfg_base, verify_topk=True, noise_std=noise, lr=step_lr)

    for round_idx, scales, weights, mask_mode, skip_if_recovered in round_specs:
        if skip_if_recovered and selected_info["recovered"]:
            break
        t_r = time.perf_counter()
        free_mask = None
        anatomy_dict = None
        if mask_mode == "regions":
            probe_se2 = task.context.resampled0.se2
            if all_props:
                failed = [
                    (p, m) for p, res, m in zip(all_props, all_ver, all_meta)
                    if not res.hard_pass
                ]
                if failed:
                    failed.sort(key=lambda x: float(x[0].j_pr))
                    probe_se2 = failed[0][0].se2
            _hres, inputs = verify_se2_with_inputs(
                robot, obj_cmodel, task.grasp_by_id, task.grasp_ids,
                probe_se2, task.pos0, task.rot0, task.context.mode_index, cfg_base,
            )
            anat = hgdp_failure_anatomy(inputs.valid, inputs.drag_valid)
            anatomy_dict = anat.to_dict()
            if region_mode == "first_cut":
                free_mask = free_mask_for_cut(
                    anat, s_values, n_ctrl=int(cfg_base.n_ctrl),
                    degree=int(cfg_base.degree), window=int(cut_window),
                )
            else:
                region_report = hgdp_broken_regions(
                    inputs.valid, inputs.drag_valid, s_values=s_values,
                )
                anatomy_dict.update(region_report.to_dict())
                try:
                    free_mask, _rep, meta = free_mask_for_broken_regions(
                        s_values=s_values,
                        n_ctrl=int(cfg_base.n_ctrl),
                        degree=int(cfg_base.degree),
                        window=int(cut_window),
                        report=region_report,
                        raise_on_fixed_endpoint=True,
                    )
                    anatomy_dict["mask_failure_type"] = meta.get("failure_type")
                except FixedEndpointUnrepairable:
                    # Skip R3 generation; keep prior candidates.
                    rounds.append(RoundRecord(
                        round_idx=int(round_idx),
                        scales=[list(x) for x in _scales_to_plan(scales)],
                        n_proposals=0,
                        n_verified=0,
                        n_hard_pass=0,
                        recovered_this_round=False,
                        anatomy=anatomy_dict,
                        selected_init_perturb_std=selected_info.get("selected_init_perturb_std"),
                        selected_j_dev=selected_info.get("selected_j_dev"),
                        selected_j_shgdp=selected_info.get("selected_j_shgdp"),
                        elapsed_sec=float(time.perf_counter() - t_r),
                    ))
                    break
                if free_mask is not None and not bool(np.asarray(free_mask).any()):
                    rounds.append(RoundRecord(
                        round_idx=int(round_idx),
                        scales=[list(x) for x in _scales_to_plan(scales)],
                        n_proposals=0,
                        n_verified=0,
                        n_hard_pass=0,
                        recovered_this_round=False,
                        anatomy=anatomy_dict,
                        selected_init_perturb_std=selected_info.get("selected_init_perturb_std"),
                        selected_j_dev=selected_info.get("selected_j_dev"),
                        selected_j_shgdp=selected_info.get("selected_j_shgdp"),
                        elapsed_sec=float(time.perf_counter() - t_r),
                    ))
                    break

        plan = _scales_to_plan(scales)
        round_seed = int(seed_base) + 10_000 * int(round_idx)
        props, meta, ihp, ij = _generate_proposals_multiscale(
            task=task, cfg_base=cfg_base, scales_plan=plan,
            opt_steps=int(opt_steps), noise_std=noise, lr=step_lr,
            seed_base=round_seed, weights=weights, free_ctrl_mask=free_mask,
            robot=robot, obj_cmodel=obj_cmodel, fa_rt=fa_rt, gf_cpu=gf_cpu,
            h_e=h_e, t_e=t_e,
        )
        initial_hard_pass = ihp
        initial_j = ij
        topk_p, topk_v, topk_m = _verify_topk(
            task, props, meta, k=int(k_verify), cfg=cfg_verify,
            robot=robot, obj_cmodel=obj_cmodel,
        )
        for m in topk_m:
            m["round_idx"] = int(round_idx)
        all_props.extend(topk_p)
        all_ver.extend(topk_v)
        all_meta.extend(topk_m)
        n_chains += len(props)
        n_verifies += len(topk_v)

        # Selection stays knee/weight-consistent (Connectivity λ_dev=0);
        # λ_btl only affects proposal generation, not the IC selector.
        info = _select_union(
            proposals=all_props, verified=all_ver, meta=all_meta,
            initial_hard_pass=initial_hard_pass, initial_j_shgdp=initial_j,
            cfg=replace(cfg_base, weights=base_weights, noise_std=noise, lr=step_lr),
        )
        recovered_now = bool(info["recovered"]) and success_round is None
        if info["recovered"]:
            if success_round is None:
                success_round = int(round_idx)
            selected_info = info

        rounds.append(RoundRecord(
            round_idx=int(round_idx),
            scales=[list(x) for x in plan],
            n_proposals=len(props),
            n_verified=len(topk_v),
            n_hard_pass=int(sum(1 for r in topk_v if r.hard_pass)),
            recovered_this_round=bool(recovered_now),
            anatomy=anatomy_dict,
            selected_init_perturb_std=info.get("selected_init_perturb_std"),
            selected_j_dev=info.get("selected_j_dev"),
            selected_j_shgdp=info.get("selected_j_shgdp"),
            elapsed_sec=float(time.perf_counter() - t_r),
        ))

    return AdaptiveRepairResult(
        task_id=str(task.task_id),
        recovered=bool(selected_info["recovered"]),
        success_round=success_round,
        selected_j_shgdp=selected_info.get("selected_j_shgdp"),
        selected_j_dev=selected_info.get("selected_j_dev"),
        selected_init_perturb_std=selected_info.get("selected_init_perturb_std"),
        initial_anatomy=init_anatomy.to_dict(),
        rounds=rounds,
        n_chains_total=int(n_chains),
        n_verifies_total=int(n_verifies),
        elapsed_sec=float(time.perf_counter() - t0),
        empty_omega=not bool(selected_info["recovered"]),
        selected_se2=selected_info.get("selected_se2"),
    )
