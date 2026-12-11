"""E5: Initially-infeasible repair under union-region shell."""
from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

from new_experiment.common.bootstrap import parent_cluster_bootstrap
from new_experiment.common.cal_hash import cal_knobs_hash
from new_experiment.common.cal_knobs import (
    e02_scale_hash,
    load_calibrated_scales,
    load_cal_knobs,
    load_e05_knobs,
    load_shared_cal,
    make_calibrated_repair_config,
    weights_for_method,
)
from new_experiment.common.config import config_hash_from_dict, load_config
from new_experiment.common.pool_utils import task_ctrl
from new_experiment.common.resume import JsonlResume, load_jsonl_rows
from new_experiment.common.workspace_bounds import bounds_hash as workspace_bounds_hash
from new_experiment.common.results_io import annotate_row, load_json, write_csv, write_json, write_parquet
from new_experiment.common.wrs_env import load_wrs_env, task_payload
from new_experiment.core.bspline import (
    build_dbs_reference,
    d_bs,
    evaluate_bspline_torch,
    path_self_intersects_xy,
    resample_once,
    waypoint_rms_scale_factor,
)
from new_experiment.core.cmaes_baseline import run_cmaes, run_cmaes_surrogate
from new_experiment.core.cut_window import FixedEndpointUnrepairable, free_mask_for_broken_regions
from new_experiment.core.ebm_bridge import make_local_cost_fn
from new_experiment.core.hgdp_diagnostics import BrokenRegion, BrokenRegionReport
from new_experiment.core.progressive_repair import progressive_repair_ic
from new_experiment.core.proposal import ProposalResult, compute_j_pr
from new_experiment.core.recovery85 import anatomy_dict_from_inputs
from new_experiment.core.repair_v2 import _verify_se2, precompute_task_context, verify_se2_with_inputs
from new_experiment.paths import NEW_EXPERIMENT_ROOT, ensure_pythonpath


DEFAULT_METHODS = [
    "random_union_mask", "j_pos_union_mask", "j_esdp_only_union_mask",
    "j_esdp_without_beta_union_mask", "j_best_union_mask",
    "j_esdp_union_mask",
]
OPTIONAL_METHODS = ["cma_es_union_mask", "cma_es_surrogate_union_mask"]
ALL_METHODS = [*DEFAULT_METHODS, *OPTIONAL_METHODS]


def indexed_task_slice(task_list, task_start=0, task_end=None):
    """Enumerate full list first, then shard — keep global_ti for seed protocol."""
    return list(enumerate(task_list))[task_start:task_end]


def protocol_seed(seed0: int, seed: int, global_ti: int) -> int:
    return int(seed0) + int(seed) + int(global_ti) * 17


@dataclass
class RepairTask:
    task_id: str
    grasp_by_id: dict
    grasp_ids: list
    initial_se2: np.ndarray
    pos0: torch.Tensor
    rot0: torch.Tensor
    context: object


def _parse():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(NEW_EXPERIMENT_ROOT / "configs" / "experiment_opt.yaml"))
    p.add_argument("--tasks", default=None)
    p.add_argument("--split", choices=("calibration", "test", "all"), default="test")
    p.add_argument("--output", default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--task-start", type=int, default=0)
    p.add_argument("--task-end", type=int, default=None)
    p.add_argument("--methods", nargs="+", default=None, help="subset of methods; default=all")
    p.add_argument("--n-seeds", type=int, default=None, help="use first N proposal seeds")
    p.add_argument("--task-manifest", default=None, help="JSON with task_ids or cal_task_split stage")
    p.add_argument("--manifest-stage", choices=("screen", "validate"), default=None)
    p.add_argument("--cma-evals", type=int, default=None)
    p.add_argument("--cma-sigma0", type=float, default=None)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--worker-only", action="store_true", help="append rows/trajectories only; skip summary")
    p.add_argument("--finalize-only", action="store_true", help="write summary from existing jsonl; no WRS")
    p.add_argument(
        "--reuse-task-context", action="store_true",
        help="reuse precompute_task_context/local_cost_fn across seeds within one task/method",
    )
    return p.parse_args()


def _save_trajectory_pair(
    out_dir: Path,
    split: str,
    task_id: str,
    method: str,
    seed: int,
    initial_se2,
    final_se2,
) -> str:
    rel = Path("trajectories") / split / task_id / f"{method}_seed{seed}.npz"
    path = out_dir / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        initial_se2=np.asarray(initial_se2, dtype=np.float64),
        final_se2=np.asarray(final_se2, dtype=np.float64),
    )
    return rel.as_posix()


def _broken_report(anat: dict, n_waypoints: int) -> BrokenRegionReport:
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
    return BrokenRegionReport(
        hard_pass=bool(anat.get("regions_hard_pass", anat.get("hard_pass"))),
        n_waypoints=int(anat.get("n_waypoints", n_waypoints)),
        n_modes=int(anat.get("n_modes", 1)),
        broken_waypoints=tuple(anat.get("broken_waypoints") or ()),
        broken_segments=tuple(anat.get("broken_segments") or ()),
        regions=regions_tuple,
        n_valid_modes_by_layer=tuple(anat.get("n_valid_modes_by_layer") or ()),
        n_drag_support_by_layer=tuple(anat.get("n_drag_support_by_layer") or ()),
        total_valid_support=int(anat.get("total_valid_support") or 0),
        total_drag_support=int(anat.get("total_drag_support") or 0),
    )


def _union_free_mask(task: RepairTask, rcfg, robot, obj_cmodel):
    """Shared union-region free mask from one diagnostic HG-DP call."""
    se2 = np.asarray(task.context.resampled0.se2, dtype=np.float64)
    s_values = np.asarray(task.context.resampled0.s_values, dtype=np.float64)
    h0, inputs = verify_se2_with_inputs(
        robot, obj_cmodel, task.grasp_by_id, task.grasp_ids,
        se2, task.pos0, task.rot0, task.context.mode_index, rcfg,
    )
    anat = anatomy_dict_from_inputs(task, inputs)
    report = _broken_report(anat, n_waypoints=int(s_values.shape[0]))
    if report.hard_pass:
        return None, h0, anat, "already_hard_pass"
    try:
        free_mask, report, meta = free_mask_for_broken_regions(
            s_values=s_values,
            n_ctrl=int(rcfg.n_ctrl),
            degree=int(rcfg.degree),
            window=1,
            report=report,
            raise_on_fixed_endpoint=True,
        )
    except FixedEndpointUnrepairable:
        return None, h0, anat, "fixed_endpoint_unrepairable"
    if not bool(free_mask.any()):
        return None, h0, anat, meta.get("failure_type") or "empty_union_mask"
    return free_mask, h0, anat, None


def _run_cmaes_union(env, cfg, task: RepairTask, rcfg, seed0):
    initial_se2 = np.asarray(task.context.resampled0.se2, dtype=np.float64)
    free_mask, h0, anat, fail = _union_free_mask(
        task, rcfg, env.robot, env.obj_cmodel,
    )
    n0_seg = int(len(anat.get("broken_segments") or ()))
    if fail is not None or free_mask is None:
        return {
            "recovered": False,
            "hres": h0,
            "c_star": None,
            "j_dev": 0.0,
            "n_hgdp": 1,
            "n_rounds": 0,
            "self_intersects": False,
            "n_broken_segments_0": n0_seg,
            "n_broken_segments_1": n0_seg,
            "initial_se2": initial_se2,
            "final_se2": initial_se2,
            "failure_reason": fail or "empty_union_mask",
        }

    ctrl0 = task.context.ctrl0
    budget = int(getattr(cfg.proposal, "cma_budget", cfg.proposal.shortlist_k)) * 3

    def _verify(se2):
        return _verify_se2(
            env.robot, env.obj_cmodel, task.grasp_by_id, task.grasp_ids,
            se2, task.pos0, task.rot0, task.context.mode_index, rcfg,
        )

    cres = run_cmaes(
        ctrl0.numpy() if torch.is_tensor(ctrl0) else ctrl0,
        interior_mask=free_mask,
        verify_fn=_verify,
        resample_kwargs=rcfg.resample_kwargs,
        degree=rcfg.degree,
        budget=budget,
        seed=seed0,
        opt_scale_xy=rcfg.opt_scale_xy,
        opt_scale_theta=rcfg.opt_scale_theta,
        tau0_hres=h0 if h0.hard_pass else None,
        tau0_dev=0.0,
        use_dev=False,
    )
    h = cres.best_hres
    recovered = bool(h is not None and h.hard_pass)
    d_dev = 0.0
    self_x = False
    if cres.best_ctrl is not None:
        ctrl_t = torch.as_tensor(cres.best_ctrl, dtype=torch.float64)
        ctrl0_t = torch.as_tensor(ctrl0, dtype=torch.float64)
        dbs = build_dbs_reference(ctrl0_t, degree=rcfg.degree)
        d_dev = float(d_bs(ctrl_t, ctrl0_t, degree=rcfg.degree, ref=dbs).item())
    if cres.best_se2 is not None:
        self_x = bool(path_self_intersects_xy(np.asarray(cres.best_se2)))
    n1_seg = 0 if recovered else n0_seg
    return {
        "recovered": recovered,
        "hres": h,
        "c_star": float(h.c_star) if recovered else None,
        "j_dev": d_dev,
        "n_hgdp": 1 + int(cres.n_hgdp),
        "n_rounds": 1,
        "self_intersects": self_x,
        "n_broken_segments_0": n0_seg,
        "n_broken_segments_1": n1_seg,
        "initial_se2": initial_se2,
        "final_se2": (
            np.asarray(cres.best_se2, dtype=np.float64)
            if recovered and cres.best_se2 is not None else initial_se2
        ),
        "failure_reason": None if recovered else "no_hard_pass_in_shortlist",
    }


def _cma_eval_plan(total_evals: int, scales_plan) -> list[int]:
    counts = [int(n) for _, n in scales_plan]
    total_count = sum(counts)
    if total_count <= 0:
        raise ValueError("CMA scales plan must contain positive counts")
    plan = [int(total_evals) * n // total_count for n in counts]
    for i in range(int(total_evals) - sum(plan)):
        plan[-1 - (i % len(plan))] += 1
    if any(n < 4 for n in plan):
        raise ValueError(f"each CMA restart needs at least 4 evaluations, got {plan}")
    return plan


def _generate_cma_surrogate_multiscale(
    *,
    task,
    cfg_base,
    scales_plan,
    seed_base,
    weights,
    free_ctrl_mask,
    rms_match,
    reference_n_ctrl,
    btl_layer_mask,
    btl_s_window,
    cma_evals,
    cma_sigma0,
):
    ctrl0 = task.context.ctrl0.detach().to(dtype=torch.float64)
    mask = np.asarray(free_ctrl_mask, dtype=bool)
    s_values0 = np.asarray(task.context.resampled0.s_values, dtype=np.float64)
    rms_scale = 1.0
    if rms_match:
        rms_scale = waypoint_rms_scale_factor(
            n_ctrl=int(cfg_base.n_ctrl), degree=int(cfg_base.degree),
            free_ctrl_mask=mask, s_values=s_values0,
            opt_scale_xy=float(cfg_base.opt_scale_xy),
            opt_scale_theta=float(cfg_base.opt_scale_theta),
            r_theta=float(cfg_base.r_theta),
            reference_n_ctrl=int(reference_n_ctrl),
        )
    proposals = []
    meta = []
    eval_plan = _cma_eval_plan(int(cma_evals), scales_plan)
    for restart_idx, ((init_scale, _), budget) in enumerate(zip(scales_plan, eval_plan)):
        generated = []

        def _score(ctrl_np):
            ctrl = torch.as_tensor(ctrl_np, dtype=ctrl0.dtype)
            resampled = resample_once(
                ctrl_np, **cfg_base.resample_kwargs, degree=cfg_base.degree,
            )
            p_bar = evaluate_bspline_torch(ctrl, resampled.s_values)
            delta = ctrl[mask] - ctrl0[mask]
            _, terms = compute_j_pr(
                p_bar, resampled.s_values, task.context.local_cost_fn,
                task.context.action_matrix, ctrl0, delta, weights,
                scales=cfg_base.scales, r_theta=cfg_base.r_theta,
                interior_free_mask=mask, dbs_ref=task.context.dbs_ref,
                mode_index=task.context.mode_index,
                mu_rg=cfg_base.mu_rg, mu_sw=cfg_base.mu_sw,
                lambda_rg=cfg_base.lambda_rg, lambda_sw=cfg_base.lambda_sw,
                btl_layer_mask=btl_layer_mask, btl_s_window=btl_s_window,
            )
            generated.append(ProposalResult(
                delta=delta, j_pr=terms.j_pr, terms=terms,
                num_gradient_evaluations=0, se2=resampled.se2,
                s_values=resampled.s_values,
            ))
            return terms.j_pr, resampled.se2

        sigma = float(cma_sigma0) * float(init_scale) * float(rms_scale)
        with torch.no_grad():
            run_cmaes_surrogate(
                ctrl0.numpy(), interior_mask=mask, score_fn=_score,
                budget=int(budget), seed=int(seed_base) + restart_idx,
                sigma0=sigma, opt_scale_xy=cfg_base.opt_scale_xy,
                opt_scale_theta=cfg_base.opt_scale_theta,
            )
        proposals.extend(generated)
        meta.extend({
            "init_perturb_std": float(init_scale),
            "init_perturb_std_scaled": sigma,
            "rms_scale": float(rms_scale),
            "cma_evals": int(budget),
            "cma_sigma0": float(cma_sigma0),
        } for _ in generated)
    return proposals, meta


def _method_summary(sub: list[dict]) -> dict:
    n = len(sub)
    tids = sorted(set(r["task_id"] for r in sub))
    r_trial = float(np.mean([r["final_hard_pass"] for r in sub])) if n else 0.0
    task_hp, task_r0, task_pids, task_runtime = [], [], [], []
    for tid in tids:
        ts = [r for r in sub if r["task_id"] == tid]
        task_hp.append(1.0 if any(r.get("final_hard_pass") for r in ts) else 0.0)
        task_r0.append(1.0 if any(r.get("zero_release") for r in ts) else 0.0)
        task_pids.append(str(ts[0].get("parent_id") or tid))
        task_runtime.append(sum(float(r.get("runtime_proposal") or 0.0) for r in ts))
    r_task = float(np.mean(task_hp)) if task_hp else 0.0
    r0_task = float(np.mean(task_r0)) if task_r0 else 0.0
    recovered = [r for r in sub if r.get("final_hard_pass")]
    nsw = [float(r["final_n_switch"]) for r in recovered if r.get("final_n_switch") is not None]
    boot_trial = parent_cluster_bootstrap(
        [str(r.get("parent_id") or r["task_id"]) for r in sub],
        [1.0 if r.get("final_hard_pass") else 0.0 for r in sub],
        seed=0,
    ) if sub else None
    boot_task = parent_cluster_bootstrap(task_pids, task_hp, seed=1) if task_hp else None
    boot_r0 = parent_cluster_bootstrap(task_pids, task_r0, seed=2) if task_r0 else None
    return {
        "R_trial": r_trial, "R_task": r_task, "R_0_task": r0_task,
        "mean_N_sw_star": float(np.mean(nsw)) if nsw else None,
        "mean_runtime_per_task": float(np.mean(task_runtime)) if task_runtime else None,
        "n": n, "n_task": len(tids),
        "n_parents": boot_task["n_parents"] if boot_task else 0,
        "R_trial_parent_boot": boot_trial,
        "R_task_parent_boot": boot_task,
        "R_0_task_parent_boot": boot_r0,
    }


def _prepare_method_context(env, cfg, tid, payload_tid, method, ref_se2, ctrl_exact, scale_file):
    """Once per task/method: payload, rcfg, context, local_cost_fn."""
    t_ctx0 = time.perf_counter()
    grasp_by_id, grasp_ids, _, pos0, rot0 = task_payload(env, payload_tid)
    knobs = load_cal_knobs(cfg, experiment="e05")
    objective_method = (
        "j_esdp_union_mask"
        if method == "cma_es_surrogate_union_mask"
        else method
    )
    weights = weights_for_method(objective_method, cfg, knobs)
    rcfg = make_calibrated_repair_config(cfg, knobs, weights)
    if method == "random_union_mask":
        rcfg = replace(
            rcfg,
            weights=replace(weights, lambda_sdp=0.0, lambda_pos=0.0, lambda_best=0.0),
        )
    elif objective_method != "cma_es_union_mask":
        rcfg = replace(rcfg, scales=load_calibrated_scales(objective_method, scale_file))
    if objective_method == "j_esdp_without_beta_union_mask":
        if env.go_rt is None:
            raise RuntimeError("grasp_only EBM runtime is None")
        proposal_rt, h_e, t_e = env.go_rt, env.go_h_e, env.go_t_e
    else:
        proposal_rt, h_e, t_e = env.fa_rt, env.h_e, env.t_e
    ctx = precompute_task_context(
        env.robot, env.obj_cmodel, grasp_by_id, grasp_ids, ref_se2, pos0, rot0,
        proposal_rt, env.grasp_feat_cpu, h_e, t_e, rcfg, task_id=tid,
        ctrl_override=ctrl_exact,
    )
    ctx.local_cost_fn = make_local_cost_fn(
        proposal_rt, env.grasp_feat_cpu, grasp_ids, pos0, rot0, h_e, t_e,
    )
    if ctrl_exact is not None:
        assert not ctx.initial_hard_pass, f"{tid}: tau^0 already hard-passes"
    task = RepairTask(
        task_id=tid, grasp_by_id=grasp_by_id, grasp_ids=grasp_ids,
        initial_se2=ref_se2, pos0=pos0, rot0=rot0, context=ctx,
    )
    return {
        "task": task,
        "rcfg": rcfg,
        "proposal_rt": proposal_rt,
        "h_e": h_e,
        "t_e": t_e,
        "ctx_dt": time.perf_counter() - t_ctx0,
    }


def _write_summary(out_dir, rows, methods, cfg, cohort_hash, ckh, scale_h, bh, e05_kn, split):
    by_cohort = {}
    for cohort_name in sorted({r.get("cohort", r.get("split", split)) for r in rows}):
        by_cohort[cohort_name] = {
            m: _method_summary([
                r for r in rows
                if r["method"] == m and r.get("cohort", r.get("split")) == cohort_name
            ])
            for m in methods
        }
    primary = "test" if "test" in by_cohort else (split if split != "all" else "calibration")
    by_m = by_cohort.get(primary, {})
    write_parquet(out_dir / "e05_rows.parquet", rows)
    write_csv(out_dir / "e05_rows.csv", rows)
    write_json(out_dir / "e05_summary.json", {
        "by_method": by_m,
        "by_cohort": by_cohort,
        "primary_cohort": primary,
        "config_hash": cfg.config_hash,
        "cohort_hash": cohort_hash,
        "cal_knobs_hash": ckh,
        "e02_scale_hash": scale_h,
        "bounds_hash": bh,
        "scales_plan": [list(x) for x in e05_kn.scales_plan],
        "bootstrap": "parent_cluster",
    })
    print(f"[e05] rows={len(rows)} primary={primary} summary={by_m}")


def main():
    ensure_pythonpath()
    args = _parse()
    cfg = load_config(args.config)
    cma_evals = int(
        cfg.proposal.num_chains * cfg.proposal.num_gradient_steps
        if args.cma_evals is None else args.cma_evals
    )
    cma_sigma0 = float(0.3 if args.cma_sigma0 is None else args.cma_sigma0)
    if cma_evals < 1 or cma_sigma0 <= 0.0:
        raise ValueError("CMA evaluations and sigma0 must be positive")
    if args.cma_evals is not None or args.cma_sigma0 is not None:
        cfg = replace(cfg, config_hash=config_hash_from_dict({
            "base_config_hash": cfg.config_hash,
            "cma_evals_per_round": cma_evals,
            "cma_sigma0": cma_sigma0,
        }))
    seed0 = int(cfg.seed if args.seed is None else args.seed)
    tasks_path = Path(args.tasks) if args.tasks else NEW_EXPERIMENT_ROOT / "datasets" / "cache" / "infeasible_repair.json"
    out_dir = Path(args.output) if args.output else NEW_EXPERIMENT_ROOT / "experiments" / "e05_infeasible_repair" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    blob = load_json(tasks_path)
    cohort_hash = blob.get("cohort_hash")
    shared = load_shared_cal(cfg)
    e05_kn = load_e05_knobs(cfg)
    knobs0 = load_cal_knobs(cfg, experiment="e05")
    ckh = cal_knobs_hash(knobs0)
    scale_h = shared.scale_hash or e02_scale_hash(shared.scale_file)
    bh = workspace_bounds_hash("ebm")
    if blob.get("bounds_hash") != bh:
        raise RuntimeError(f"cohort bounds_hash={blob.get('bounds_hash')} != {bh}")
    cal_ids = {t["task_id"] for t in blob.get("calibration", [])}
    test_ids = {t["task_id"] for t in blob.get("test", [])}
    if args.split == "all":
        full_list = list(blob["calibration"]) + list(blob["test"])
    else:
        full_list = list(blob[args.split])
    if args.task_manifest:
        man = load_json(Path(args.task_manifest))
        if man.get("cohort_hash") is not None and man.get("cohort_hash") != cohort_hash:
            raise RuntimeError(
                f"task-manifest cohort_hash={man.get('cohort_hash')} != dataset {cohort_hash}"
            )
        if args.manifest_stage:
            want = man["e05"][f"{args.manifest_stage}_task_ids"]
        elif "task_ids" in man:
            want = man["task_ids"]
        else:
            raise RuntimeError("task-manifest needs e05.stage ids or task_ids")
        by_id = {t["task_id"]: t for t in full_list}
        full_list = [by_id[i] for i in want]
    # Global indices before shard slice (protocol seed uses global_ti).
    indexed = indexed_task_slice(full_list, args.task_start, args.task_end)
    for _, t in indexed:
        assert task_ctrl(t) is not None, f"{t['task_id']}: missing exact ctrl0/delta"
        assert t.get("known_ctrl0") is not None, f"{t['task_id']}: missing witness ctrl"
        assert "known_ctrl0" in t and "known_delta" in t

    methods = list(args.methods) if args.methods else list(DEFAULT_METHODS)
    for m in methods:
        if m not in ALL_METHODS:
            raise ValueError(f"unknown e05 method {m!r}; choose from {ALL_METHODS}")
    seeds = list(cfg.proposal.seeds)
    if args.n_seeds is not None:
        seeds = seeds[: max(1, int(args.n_seeds))]

    if args.finalize_only:
        rows = load_jsonl_rows(
            out_dir / "e05_rows.jsonl",
            config_hash=cfg.config_hash,
            cohort_hash=cohort_hash,
            cal_knobs_hash=ckh,
            e02_scale_hash=scale_h,
            bounds_hash=bh,
        )
        _write_summary(out_dir, rows, methods, cfg, cohort_hash, ckh, scale_h, bh, e05_kn, args.split)
        return

    env = load_wrs_env(cfg, need_grasp_only=True)
    ckpt = JsonlResume(
        out_dir / "e05_rows.jsonl",
        ("task_id", "method", "seed", "split"),
        config_hash=cfg.config_hash,
        resume=bool(args.resume),
        cohort_hash=cohort_hash,
        cal_knobs_hash=ckh,
        e02_scale_hash=scale_h,
        bounds_hash=bh,
    )
    for global_ti, spec in indexed:
        tid = spec["task_id"]
        payload_tid = spec.get("pool_task_id") or tid
        if tid in test_ids:
            cohort = "test"
        elif tid in cal_ids:
            cohort = "calibration"
        else:
            cohort = args.split
        ref_se2 = np.asarray(spec["reference_se2"], dtype=np.float64)
        ctrl_exact = task_ctrl(spec)
        for method in methods:
            prepared = None
            pending = [s for s in seeds if not ckpt.has(tid, method, s, args.split)]
            if args.reuse_task_context and pending:
                prepared = _prepare_method_context(
                    env, cfg, tid, payload_tid, method, ref_se2, ctrl_exact, shared.scale_file,
                )
            # Context wall time counted once; prefer seed 0 (plan), else first pending.
            ctx_seed = 0 if 0 in pending else (pending[0] if pending else None)
            for seed in seeds:
                if ckpt.has(tid, method, seed, args.split):
                    continue
                print(f"[e05] {tid} {method} seed={seed} ti={global_ti}", flush=True)
                if prepared is None:
                    prepared = _prepare_method_context(
                        env, cfg, tid, payload_tid, method, ref_se2, ctrl_exact, shared.scale_file,
                    )
                    ctx_seed = seed
                task = prepared["task"]
                rcfg = prepared["rcfg"]
                proposal_rt = prepared["proposal_rt"]
                h_e, t_e = prepared["h_e"], prepared["t_e"]
                ctx = task.context
                add_ctx = float(prepared["ctx_dt"]) if seed == ctx_seed else 0.0
                t0 = time.perf_counter()

                if method == "cma_es_union_mask":
                    out = _run_cmaes_union(
                        env, cfg, task, rcfg, protocol_seed(seed0, seed, global_ti),
                    )
                    dt = time.perf_counter() - t0 + add_ctx
                    h = out["hres"]
                    recovered = bool(out["recovered"])
                    c_star = out["c_star"]
                    trajectory_file = _save_trajectory_pair(
                        out_dir, args.split, tid, method, int(seed),
                        out["initial_se2"], out["final_se2"],
                    )
                    ckpt.commit(annotate_row({
                        "experiment_id": "e05",
                        "object_id": "bottle",
                        "task_id": tid,
                        "split": args.split,
                        "cohort": cohort,
                        "seed": seed,
                        "method": method,
                        "lambda_eval": cfg.graph.lambda_eval,
                        "initial_hard_pass": False,
                        "final_hard_pass": recovered,
                        "final_c_star": c_star,
                        "final_n_regrasp": None if h is None else h.n_rg_star,
                        "final_n_switch": None if h is None else h.n_sw_star,
                        "final_j_shgdp": None if h is None else float(h.j_shgdp),
                        "j_dev": float(out["j_dev"]),
                        "runtime_proposal": dt,
                        "num_hgdp_calls": int(out["n_hgdp"]),
                        "num_proposals": int(cfg.proposal.cma_budget) * 3,
                        "trajectory_file": trajectory_file,
                        "failure_reason": out["failure_reason"],
                    }, config_hash=cfg.config_hash) | {
                        "n_rounds": int(out["n_rounds"]),
                        "self_intersects": bool(out["self_intersects"]),
                        "n_broken_segments_0": int(out["n_broken_segments_0"]),
                        "n_broken_segments_1": int(out["n_broken_segments_1"]),
                        "delta_broken_segments": int(out["n_broken_segments_0"]) - int(out["n_broken_segments_1"]),
                        "zero_release": bool(recovered and c_star == 0.0),
                        "parent_id": spec.get("parent_id"),
                        "pool_task_id": payload_tid,
                        "cohort_hash": cohort_hash,
                        "cal_knobs_hash": ckh,
                        "e02_scale_hash": scale_h,
                        "bounds_hash": bh,
                        "scales_plan": [list(x) for x in e05_kn.scales_plan],
                    })
                    if not args.reuse_task_context:
                        prepared = None
                    continue

                proposal_generator = None
                if method == "cma_es_surrogate_union_mask":
                    def proposal_generator(**kwargs):
                        return _generate_cma_surrogate_multiscale(
                            **kwargs, cma_evals=cma_evals, cma_sigma0=cma_sigma0,
                        )

                result = progressive_repair_ic(
                    task, rcfg,
                    robot=env.robot, obj_cmodel=env.obj_cmodel,
                    fa_rt=proposal_rt, gf_cpu=env.grasp_feat_cpu, h_e=h_e, t_e=t_e,
                    mode="union_regions", max_patches=3,
                    seed_base=protocol_seed(seed0, seed, global_ti),
                    k_verify=rcfg.K, opt_steps=rcfg.opt_steps,
                    scales_plan=e05_kn.scales_plan,
                    reference_n_ctrl=rcfg.n_ctrl,
                    proposal_generator=proposal_generator,
                )
                dt = time.perf_counter() - t0 + add_ctx
                c_star = result.selected_c_star
                n0_seg = int(len((result.initial_anatomy or {}).get("broken_segments") or ()))
                if result.recovered:
                    n1_seg = 0
                elif result.iterations:
                    last = result.iterations[-1].anatomy or {}
                    n1_seg = int(len(last.get("broken_segments") or ()))
                else:
                    n1_seg = n0_seg
                initial_se2 = (
                    result.initial_se2
                    if result.initial_se2 is not None else ctx.resampled0.se2
                )
                final_se2 = (
                    result.selected_se2
                    if result.recovered and result.selected_se2 is not None else initial_se2
                )
                trajectory_file = _save_trajectory_pair(
                    out_dir, args.split, tid, method, int(seed),
                    initial_se2, final_se2,
                )
                shortlist_meta = []
                for it in result.iterations:
                    idxs = []
                    for c in (it.candidates or []):
                        if isinstance(c, dict) and "shortlist_source_index" in c:
                            idxs.append(int(c["shortlist_source_index"]))
                    shortlist_meta.append({
                        "iter_idx": int(it.iter_idx),
                        "shortlist_indices": idxs,
                        "n_proposals": int(it.n_proposals),
                        "n_verified": int(it.n_verified),
                    })
                ckpt.commit(annotate_row({
                    "experiment_id": "e05",
                    "object_id": "bottle",
                    "task_id": tid,
                    "split": args.split,
                    "cohort": cohort,
                    "seed": seed,
                    "method": method,
                    "lambda_eval": cfg.graph.lambda_eval,
                    "initial_hard_pass": False,
                    "final_hard_pass": bool(result.recovered),
                    "final_c_star": c_star,
                    "final_n_regrasp": result.selected_n_rg,
                    "final_n_switch": result.selected_n_sw,
                    "final_j_shgdp": result.selected_j_shgdp,
                    "j_dev": result.selected_j_dev,
                    "runtime_proposal": dt,
                    # +1 for the initial diagnostic / τ0 verify (matched with e04).
                    "num_hgdp_calls": 1 + int(result.n_verifies_total),
                    "num_proposals": int(result.n_chains_total),
                    "cma_evals_per_round": (
                        cma_evals if method == "cma_es_surrogate_union_mask" else None
                    ),
                    "cma_sigma0": (
                        cma_sigma0 if method == "cma_es_surrogate_union_mask" else None
                    ),
                    "trajectory_file": trajectory_file,
                    "failure_reason": None if result.recovered else "no_hard_pass_in_shortlist",
                }, config_hash=cfg.config_hash) | {
                    "n_rounds": int(result.n_patches_run),
                    "self_intersects": bool(result.self_intersects),
                    "n_broken_segments_0": n0_seg,
                    "n_broken_segments_1": n1_seg,
                    "delta_broken_segments": n0_seg - n1_seg,
                    "zero_release": bool(
                        result.recovered and c_star is not None and float(c_star) == 0.0
                    ),
                    "parent_id": spec.get("parent_id"),
                    "pool_task_id": payload_tid,
                    "cohort_hash": cohort_hash,
                    "cal_knobs_hash": ckh,
                    "e02_scale_hash": scale_h,
                    "bounds_hash": bh,
                    "scales_plan": [list(x) for x in e05_kn.scales_plan],
                    "shortlist_meta": shortlist_meta,
                })
                if not args.reuse_task_context:
                    prepared = None

    if not args.worker_only:
        _write_summary(out_dir, ckpt.rows, methods, cfg, cohort_hash, ckh, scale_h, bh, e05_kn, args.split)


if __name__ == "__main__":
    main()
