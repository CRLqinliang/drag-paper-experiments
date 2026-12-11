"""E4: hard-verified connectivity–deviation fronts (Pareto / EAC protocol)."""
from __future__ import annotations

import argparse
import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from new_experiment.common.cal_hash import cal_knobs_hash
from new_experiment.common.cal_knobs import (
    E04_SHORTLIST_K,
    E04_SOFT_EVALS,
    e02_scale_hash,
    load_calibrated_scales,
    load_cal_knobs,
    load_shared_cal,
    make_calibrated_repair_config,
    weights_for_method,
)
from new_experiment.common.config import config_hash_from_dict, load_config
from new_experiment.common.pool_utils import make_local_costs, task_ctrl
from new_experiment.common.resume import JsonlResume, load_jsonl_rows
from new_experiment.common.workspace_bounds import (
    EBM_HARD_BOUNDS,
    assert_se2_in_ebm_domain,
    bounds_hash as workspace_bounds_hash,
    project_control_xy,
)
from new_experiment.common.bootstrap import parent_cluster_bootstrap
from new_experiment.common.results_io import annotate_row, load_json, write_csv, write_json, write_parquet
from new_experiment.common.wrs_env import load_wrs_env, task_payload
from new_experiment.core.bspline import evaluate_bspline_torch, fit_initial_spline, resample_once
from new_experiment.core.cmaes_baseline import run_cmaes, run_cmaes_surrogate_fixed110
from new_experiment.core.mode_index import ModeIndex, action_matrix
from new_experiment.core.pareto_utils import ObjectivePoint, select_nsga2
from new_experiment.core.proposal import compute_j_pr, compute_j_pr_batch, langevin_search
from new_experiment.core.repair_v2 import _verify_se2
from new_experiment.experiments.cal_joint.e04_pareto_lib import (
    ctrl_fingerprint,
    oracle_breakpoints,
    select_under_budget,
)
from new_experiment.paths import NEW_EXPERIMENT_ROOT, ensure_pythonpath


DEFAULT_METHODS = [
    "random_bspline", "j_pos", "j_esdp_only",
    "j_esdp_without_beta", "j_best", "j_esdp", "cma_es_surrogate",
]
OPTIONAL_METHODS = ["initial", "cma_es"]
ALL_METHODS = [*DEFAULT_METHODS, *OPTIONAL_METHODS]
PROTOCOL_VERSION = "e04_pareto_formal_v1"


def indexed_task_slice(task_list, task_start=0, task_end=None):
    """Enumerate full list first, then shard — keep global_ti for seed protocol."""
    return list(enumerate(task_list))[task_start:task_end]


def protocol_seed(seed0: int, seed: int, global_ti: int) -> int:
    return int(seed0) + int(seed) + int(global_ti)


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
    p.add_argument("--task-manifest", default=None, help="JSON with task_ids list or cal_task_split stage")
    p.add_argument("--manifest-stage", choices=("screen", "validate"), default=None)
    p.add_argument("--cma-budget", type=int, default=None)
    p.add_argument("--cma-evals", type=int, default=None)
    p.add_argument("--cma-sigma0", type=float, default=None)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--worker-only", action="store_true", help="append rows/trajectories only; skip summary")
    p.add_argument("--finalize-only", action="store_true", help="write summary from existing jsonl; no WRS")
    p.add_argument(
        "--reuse-task-context", action="store_true",
        help="reuse tau0/h0/payload across seeds within one task/method",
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


def _prepare_e04(env, cfg, task_id, se2_ref, method, ctrl_exact=None, scale_file=None):
    """Fixed task/method objects reused across proposal seeds."""
    grasp_by_id, grasp_ids, _, pos0, rot0 = task_payload(env, task_id)
    mode_index = ModeIndex(num_grasps=len(grasp_ids), num_families=8)
    knobs = load_cal_knobs(cfg, experiment="e04")
    # Random / CMA-surrogate soft-score under the frozen full objective.
    objective_method = "j_esdp" if method in ("cma_es_surrogate", "random_bspline") else method
    weights = weights_for_method(objective_method, cfg, knobs)
    rcfg = make_calibrated_repair_config(cfg, knobs, weights)
    if objective_method not in ("initial", "cma_es"):
        rcfg = replace(rcfg, scales=load_calibrated_scales(objective_method, scale_file))
    if method == "initial":
        rcfg = replace(rcfg, noise_std=0.0)
    fa_fn, go_fn = make_local_costs(env, grasp_ids, pos0, rot0, cfg)
    cost_fn = go_fn if objective_method == "j_esdp_without_beta" and go_fn is not None else fa_fn
    if ctrl_exact is not None:
        c0 = np.asarray(ctrl_exact, dtype=np.float64)
    else:
        c0 = fit_initial_spline(np.asarray(se2_ref), rcfg.n_ctrl, degree=rcfg.degree)
    ctrl0 = torch.as_tensor(c0, dtype=torch.float64)
    interior_mask = np.zeros(rcfg.n_ctrl, dtype=bool)
    interior_mask[1:-1] = True
    tau0 = resample_once(c0, **rcfg.resample_kwargs, degree=rcfg.degree)
    assert_se2_in_ebm_domain(tau0.se2, name=f"e04_tau0:{task_id}")
    h0 = _verify_se2(env.robot, env.obj_cmodel, grasp_by_id, grasp_ids, tau0.se2, pos0, rot0, mode_index, rcfg)
    c_star0 = float(h0.c_star)
    return {
        "grasp_by_id": grasp_by_id, "grasp_ids": grasp_ids, "pos0": pos0, "rot0": rot0,
        "mode_index": mode_index, "rcfg": rcfg, "cost_fn": cost_fn, "weights": weights,
        "ctrl0": ctrl0, "interior_mask": interior_mask, "tau0": tau0,
        "h0": h0, "c_star0": c_star0, "knobs": knobs,
    }


def _score_ctrl(ctrl_np, ctrl0, cost_fn, A, weights, rcfg, interior_mask, mode_index):
    ctrl = torch.as_tensor(ctrl_np, dtype=ctrl0.dtype)
    resampled = resample_once(ctrl_np, **rcfg.resample_kwargs, degree=rcfg.degree)
    p_bar = evaluate_bspline_torch(ctrl, resampled.s_values)
    delta = ctrl[interior_mask] - ctrl0[interior_mask]
    _, terms = compute_j_pr(
        p_bar, resampled.s_values, cost_fn, A, ctrl0, delta, weights,
        scales=rcfg.scales, r_theta=rcfg.r_theta,
        interior_free_mask=interior_mask, materialize_terms=True,
        mode_index=mode_index, mu_rg=rcfg.mu_rg, mu_sw=rcfg.mu_sw,
        lambda_rg=rcfg.lambda_rg, lambda_sw=rcfg.lambda_sw,
    )
    return terms, resampled


def _score_ctrl_batch(ctrls, ctrl0, cost_fn, A, weights, rcfg, interior_mask, mode_index):
    p_bars, s_list, deltas, resampled_list = [], [], [], []
    for ctrl_np in ctrls:
        ctrl = torch.as_tensor(ctrl_np, dtype=ctrl0.dtype)
        resampled = resample_once(ctrl_np, **rcfg.resample_kwargs, degree=rcfg.degree)
        p_bars.append(evaluate_bspline_torch(ctrl, resampled.s_values))
        deltas.append(ctrl[interior_mask] - ctrl0[interior_mask])
        s_list.append(resampled.s_values)
        resampled_list.append(resampled)
    scored = compute_j_pr_batch(
        p_bars, s_list, cost_fn, A, ctrl0, deltas, weights,
        scales=rcfg.scales, r_theta=rcfg.r_theta,
        interior_free_mask=interior_mask, materialize_terms=True,
        mode_index=mode_index, mu_rg=rcfg.mu_rg, mu_sw=rcfg.mu_sw,
        lambda_rg=rcfg.lambda_rg, lambda_sw=rcfg.lambda_sw,
    )
    return [(terms, r) for (_, terms), r in zip(scored, resampled_list)]


def _soft_shortlist_and_verify(env, prepared, soft, shortlist_k):
    """NSGA-II on (J_pr, J_dev) then HG-DP on at most K unique candidates."""
    grasp_by_id = prepared["grasp_by_id"]
    grasp_ids = prepared["grasp_ids"]
    pos0, rot0 = prepared["pos0"], prepared["rot0"]
    mode_index = prepared["mode_index"]
    rcfg = prepared["rcfg"]
    h0 = prepared["h0"]
    c_star0 = prepared["c_star0"]
    tau0 = prepared["tau0"]

    pts = [
        ObjectivePoint(
            config_id=s["candidate_id"], f1=float(s["j_pr"]), f2=float(s["j_dev"]),
            meta={"fingerprint": s["fingerprint"]},
        )
        for s in soft
    ]
    short = select_nsga2(pts, int(shortlist_k), dedupe=True)
    by_id = {s["candidate_id"]: s for s in soft}
    verified = []
    se2_by_id = {}
    h_by_id = {"tau0": h0}
    for p in short:
        s = by_id[p.config_id]
        assert_se2_in_ebm_domain(s["se2"], name=f"short:{p.config_id}")
        h = _verify_se2(
            env.robot, env.obj_cmodel, grasp_by_id, grasp_ids, s["se2"], pos0, rot0, mode_index, rcfg,
        )
        verified.append({
            "candidate_id": p.config_id,
            "fingerprint": s["fingerprint"],
            "j_pr": float(s["j_pr"]),
            "j_dev": float(s["j_dev"]),
            "c_star": float(h.c_star),
            "j_shgdp": float(h.j_shgdp),
            "hard_pass": bool(h.hard_pass),
        })
        se2_by_id[p.config_id] = np.asarray(s["se2"], dtype=np.float64)
        h_by_id[p.config_id] = h
    verified.append({
        "candidate_id": "tau0",
        "fingerprint": ctrl_fingerprint(prepared["ctrl0"].numpy()),
        "j_pr": float("nan"),
        "j_dev": 0.0,
        "c_star": float(c_star0),
        "j_shgdp": float(h0.j_shgdp),
        "hard_pass": bool(h0.hard_pass),
    })
    se2_by_id["tau0"] = np.asarray(tau0.se2, dtype=np.float64)
    sel = select_under_budget(verified, float("inf"))
    if sel is None:
        se2, hres, c_star = tau0.se2, h0, c_star0
        selected_j_dev = 0.0
    else:
        se2 = se2_by_id[sel["candidate_id"]]
        hres = h_by_id[sel["candidate_id"]]
        c_star = float(sel["c_star"])
        selected_j_dev = float(sel["j_dev"])
    bps = oracle_breakpoints(verified)
    r0, dj = [], []
    for b in bps:
        s = select_under_budget(verified, b)
        if s is None:
            r0.append(0.0)
            dj.append(float("nan"))
            continue
        r0.append(1.0 if float(s["c_star"]) == 0.0 else 0.0)
        if float(s["c_star"]) == float(c_star0) and float(c_star0) > 0.0:
            dj.append(float(h0.j_shgdp) - float(s["j_shgdp"]))
        else:
            dj.append(float("nan"))
    return {
        "se2": se2,
        "hres": hres,
        "c_star": float(c_star),
        "selected_j_dev": float(selected_j_dev),
        "n_hard": len(short),
        "verified": verified,
        "soft": [
            {"candidate_id": s["candidate_id"], "j_pr": float(s["j_pr"]), "j_dev": float(s["j_dev"]),
             "fingerprint": s["fingerprint"]}
            for s in soft
        ],
        "curve": {"B": bps, "R0": r0, "neg_delta_j_tie": dj},
    }


def _run_one(
    env, cfg, task_id, se2_ref, method, seed,
    ctrl_exact=None, scale_file=None, prepared=None,
    cma_sigma0=None, cma_evals=None,
):
    if prepared is None:
        prepared = _prepare_e04(env, cfg, task_id, se2_ref, method, ctrl_exact, scale_file)
    grasp_by_id = prepared["grasp_by_id"]
    grasp_ids = prepared["grasp_ids"]
    pos0, rot0 = prepared["pos0"], prepared["rot0"]
    mode_index = prepared["mode_index"]
    rcfg = prepared["rcfg"]
    cost_fn = prepared["cost_fn"]
    weights = prepared["weights"]
    ctrl0 = prepared["ctrl0"]
    interior_mask = prepared["interior_mask"]
    tau0 = prepared["tau0"]
    h0 = prepared["h0"]
    c_star0 = prepared["c_star0"]
    knobs = prepared["knobs"]
    shortlist_k = int(knobs.shortlist_k)
    soft_evals = int(knobs.num_chains) * (int(knobs.num_gradient_steps) + 1)
    sigma0 = float(knobs.init_scale if cma_sigma0 is None else cma_sigma0)

    if method == "initial":
        return {
            "initial_se2": tau0.se2, "se2": tau0.se2, "hres": h0, "c_star": c_star0,
            "runtime": 0.0, "n_hgdp": 1, "h0": h0, "c_star0": c_star0,
            "n_soft": 0, "n_hard": 0, "selected_j_dev": 0.0,
            "verified": [], "soft": [], "curve": {"B": [0.0], "R0": [1.0 if c_star0 == 0 else 0.0],
                                                   "neg_delta_j_tie": [float("nan")]},
            "protocol_version": PROTOCOL_VERSION,
        }

    # Legacy hard-CMA path (not in formal DEFAULT_METHODS).
    if method == "cma_es":
        t0 = time.perf_counter()
        budget = int(cfg.proposal.cma_budget)

        def _verify(se2):
            return _verify_se2(
                env.robot, env.obj_cmodel, grasp_by_id, grasp_ids, se2, pos0, rot0, mode_index, rcfg,
            )

        cres = run_cmaes(
            ctrl0.numpy(), interior_mask=interior_mask, verify_fn=_verify,
            resample_kwargs=rcfg.resample_kwargs, degree=rcfg.degree,
            budget=budget, seed=seed, sigma0=sigma0,
            opt_scale_xy=rcfg.opt_scale_xy, opt_scale_theta=rcfg.opt_scale_theta,
            tau0_hres=h0, tau0_dev=0.0, use_dev=False,
        )
        dt = time.perf_counter() - t0
        h1 = cres.best_hres if cres.best_hres is not None else h0
        return {
            "initial_se2": tau0.se2,
            "se2": cres.best_se2 if cres.best_se2 is not None else tau0.se2,
            "hres": h1, "c_star": float(h1.c_star),
            "runtime": dt, "n_hgdp": 1 + int(cres.n_hgdp), "h0": h0, "c_star0": c_star0,
            "n_soft": 0, "n_hard": int(cres.n_hgdp), "selected_j_dev": None,
            "verified": [], "soft": [], "curve": None,
            "protocol_version": PROTOCOL_VERSION,
        }

    t0 = time.perf_counter()
    A = action_matrix(mode_index, rcfg.mu_rg, rcfg.mu_sw, dtype=torch.float64)
    soft = []

    if method == "cma_es_surrogate":
        def _score_batch(ctrls):
            rows = _score_ctrl_batch(
                ctrls, ctrl0, cost_fn, A, weights, rcfg, interior_mask, mode_index,
            )
            return [
                (
                    float(terms.j_pr), float(terms.j_dev),
                    np.asarray(resampled.se2, dtype=np.float64),
                )
                for terms, resampled in rows
            ]

        with torch.no_grad():
            cres = run_cmaes_surrogate_fixed110(
                ctrl0.numpy(), interior_mask=interior_mask,
                score_batch_fn=_score_batch,
                seed=seed, sigma0=sigma0,
                opt_scale_xy=rcfg.opt_scale_xy, opt_scale_theta=rcfg.opt_scale_theta,
                popsize=10, n_updates=10,
            )
        for c in cres.candidates:
            soft.append({
                "candidate_id": c.candidate_id,
                "fingerprint": ctrl_fingerprint(c.ctrl),
                "j_pr": float(c.score),
                "j_dev": float(c.j_dev),
                "se2": np.asarray(c.se2, dtype=np.float64),
            })

    elif method == "random_bspline":
        rng = np.random.default_rng(seed)
        n_int = int(interior_mask.sum())
        scale = np.array(
            [rcfg.opt_scale_xy, rcfg.opt_scale_xy, rcfg.opt_scale_theta], dtype=np.float64,
        )
        for i in range(soft_evals):
            u = rng.normal(0.0, float(rcfg.init_perturb_std), size=(n_int, 3))
            ctrl = ctrl0.numpy().copy()
            ctrl[interior_mask] = ctrl0.numpy()[interior_mask] + u * scale
            ctrl = project_control_xy(ctrl, free_mask=interior_mask, bounds=EBM_HARD_BOUNDS)
            terms, resampled = _score_ctrl(
                ctrl, ctrl0, cost_fn, A, weights, rcfg, interior_mask, mode_index,
            )
            assert_se2_in_ebm_domain(resampled.se2, name=f"random_se2_{i}")
            soft.append({
                "candidate_id": f"r{i}",
                "fingerprint": ctrl_fingerprint(ctrl),
                "j_pr": float(terms.j_pr),
                "j_dev": float(terms.j_dev),
                "se2": np.asarray(resampled.se2, dtype=np.float64),
            })

    else:
        for i in range(int(knobs.num_chains)):
            pr = langevin_search(
                ctrl0, interior_mask, cost_fn, A, weights,
                num_steps=int(knobs.num_gradient_steps), lr=float(knobs.step_size),
                noise_std=float(knobs.noise_std),
                resample_kwargs=rcfg.resample_kwargs, degree=rcfg.degree,
                seed=seed + i, mode_index=mode_index,
                lambda_rg=rcfg.lambda_rg, lambda_sw=rcfg.lambda_sw,
                scales=rcfg.scales,
                opt_scale_xy=rcfg.opt_scale_xy, opt_scale_theta=rcfg.opt_scale_theta,
                init_perturb_std=float(knobs.init_scale),
                anneal_final_frac=float(knobs.noise_anneal_final_frac),
                grad_clip_norm=knobs.grad_clip_norm,
                return_all_states=True, chain_id=i,
            )
            assert len(pr.states) == int(knobs.num_gradient_steps) + 1
            for st in pr.states:
                ctrl = ctrl0.numpy().copy()
                dlt = st.delta.detach().cpu().numpy()
                ctrl[interior_mask] = ctrl0.numpy()[interior_mask] + dlt
                soft.append({
                    "candidate_id": st.candidate_id,
                    "fingerprint": ctrl_fingerprint(ctrl),
                    "j_pr": float(st.j_pr),
                    "j_dev": float(st.j_dev),
                    "se2": np.asarray(st.se2, dtype=np.float64),
                })

    if len(soft) != soft_evals:
        raise RuntimeError(f"{method}: soft evals {len(soft)} != {soft_evals}")
    if soft_evals != E04_SOFT_EVALS:
        raise RuntimeError(f"E04 soft budget {soft_evals} != protocol {E04_SOFT_EVALS}")
    if shortlist_k != E04_SHORTLIST_K:
        raise RuntimeError(f"E04 shortlist_k {shortlist_k} != protocol {E04_SHORTLIST_K}")

    pack = _soft_shortlist_and_verify(env, prepared, soft, shortlist_k)
    dt = time.perf_counter() - t0
    return {
        "initial_se2": tau0.se2,
        "se2": pack["se2"],
        "hres": pack["hres"],
        "c_star": pack["c_star"],
        "runtime": dt,
        "n_hgdp": 1 + int(pack["n_hard"]),
        "h0": h0,
        "c_star0": c_star0,
        "n_soft": len(soft),
        "n_hard": int(pack["n_hard"]),
        "selected_j_dev": pack["selected_j_dev"],
        "verified": pack["verified"],
        "soft": pack["soft"],
        "curve": pack["curve"],
        "protocol_version": PROTOCOL_VERSION,
    }


def _write_summary(out_dir, rows, methods, cfg, cohort_hash, ckh, scale_h, bh):
    by_m = {}
    for m in methods:
        sub = [r for r in rows if r["method"] == m]
        r0 = float(np.mean([bool(r.get("zero_release")) for r in sub])) if sub else 0.0
        hp_ret = float(np.mean([bool(r.get("final_hard_pass")) for r in sub])) if sub else 0.0
        delta_c = [
            float(r["final_c_star"]) - float(r["initial_c_star"])
            for r in sub
            if r.get("final_c_star") is not None and r.get("initial_c_star") is not None
        ]
        delta_j_pos = [
            float(r["final_j_shgdp"]) - float(r["initial_j_shgdp"])
            for r in sub
            if (
                r.get("final_c_star") is not None
                and float(r["final_c_star"]) > 0.0
                and r.get("final_j_shgdp") is not None
                and r.get("initial_j_shgdp") is not None
            )
        ]
        tids = sorted(set(r["task_id"] for r in sub))
        task_runtime = [
            sum(float(r["runtime_proposal"]) for r in sub if r["task_id"] == tid)
            for tid in tids
        ]
        boot = parent_cluster_bootstrap(
            [str(r.get("parent_id") or r["task_id"]) for r in sub],
            [1.0 if r.get("zero_release") else 0.0 for r in sub],
            seed=0,
        ) if sub else None
        by_m[m] = {
            "R_0": r0,
            "mean_delta_c_star": float(np.mean(delta_c)) if delta_c else None,
            "mean_delta_j_shgdp_positive": float(np.mean(delta_j_pos)) if delta_j_pos else None,
            "HP_retain": hp_ret,
            "mean_runtime_per_task": float(np.mean(task_runtime)) if task_runtime else None,
            "n_task": len(tids),
            "n_rows": len(sub),
            "n_positive_final": len(delta_j_pos),
            "n_parents": boot["n_parents"] if boot else 0,
            "R_0_parent_boot": boot,
        }
    write_parquet(out_dir / "e04_rows.parquet", rows)
    write_csv(out_dir / "e04_rows.csv", rows)
    write_json(out_dir / "e04_summary.json", {
        "by_method": by_m,
        "config_hash": cfg.config_hash,
        "cohort_hash": cohort_hash,
        "cal_knobs_hash": ckh,
        "e02_scale_hash": scale_h,
        "bounds_hash": bh,
        "bootstrap": "parent_cluster",
    })
    print(f"[e04] rows={len(rows)} -> {out_dir}")


def main():
    ensure_pythonpath()
    args = _parse()
    cfg = load_config(args.config)
    knobs_probe = load_cal_knobs(cfg, experiment="e04")
    cma_budget = int(cfg.proposal.cma_budget if args.cma_budget is None else args.cma_budget)
    cma_evals = int(E04_SOFT_EVALS if args.cma_evals is None else args.cma_evals)
    cma_sigma0 = float(knobs_probe.init_scale if args.cma_sigma0 is None else args.cma_sigma0)
    if cma_budget < 1 or cma_evals < 1 or cma_sigma0 <= 0.0:
        raise ValueError("CMA budgets and sigma0 must be positive")
    if args.cma_budget is not None or args.cma_evals is not None or args.cma_sigma0 is not None:
        cfg = replace(cfg, proposal=replace(cfg.proposal, cma_budget=cma_budget), config_hash=config_hash_from_dict({
            "base_config_hash": cfg.config_hash,
            "cma_budget": cma_budget,
            "cma_evals": cma_evals,
            "cma_sigma0": cma_sigma0,
        }))
    seed0 = int(cfg.seed if args.seed is None else args.seed)
    tasks_path = Path(args.tasks) if args.tasks else NEW_EXPERIMENT_ROOT / "datasets" / "cache" / "feasible_costly.json"
    out_dir = Path(args.output) if args.output else NEW_EXPERIMENT_ROOT / "experiments" / "e04_feasible_refinement" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    blob = load_json(tasks_path)
    cohort_hash = blob.get("cohort_hash")
    shared = load_shared_cal(cfg)
    knobs0 = load_cal_knobs(cfg, experiment="e04")
    ckh = cal_knobs_hash(knobs0)
    scale_h = shared.scale_hash or e02_scale_hash(shared.scale_file)
    bh = workspace_bounds_hash("ebm")
    if blob.get("bounds_hash") != bh:
        raise RuntimeError(f"cohort bounds_hash={blob.get('bounds_hash')} != {bh}")
    if args.split == "all":
        full_list = blob["calibration"] + blob["test"]
    else:
        full_list = blob[args.split]
    if args.task_manifest:
        man = load_json(Path(args.task_manifest))
        if man.get("cohort_hash") is not None and man.get("cohort_hash") != cohort_hash:
            raise RuntimeError(
                f"task-manifest cohort_hash={man.get('cohort_hash')} != dataset {cohort_hash}"
            )
        if args.manifest_stage:
            want = man["e04"][f"{args.manifest_stage}_task_ids"]
        elif "task_ids" in man:
            want = man["task_ids"]
        else:
            raise RuntimeError("task-manifest needs e04.stage ids or task_ids")
        by_id = {t["task_id"]: t for t in full_list}
        full_list = [by_id[i] for i in want]
    # Global indices before shard slice (protocol seed uses global_ti).
    indexed = indexed_task_slice(full_list, args.task_start, args.task_end)
    for _, t in indexed:
        assert task_ctrl(t) is not None, f"{t['task_id']}: missing exact ctrl0/delta"

    methods = list(args.methods) if args.methods else list(DEFAULT_METHODS)
    for m in methods:
        if m not in ALL_METHODS:
            raise ValueError(f"unknown e04 method {m!r}; choose from {ALL_METHODS}")
    seeds = list(cfg.proposal.seeds)
    if args.n_seeds is not None:
        seeds = seeds[: max(1, int(args.n_seeds))]

    if args.finalize_only:
        rows = load_jsonl_rows(
            out_dir / "e04_rows.jsonl",
            config_hash=cfg.config_hash,
            cohort_hash=cohort_hash,
            cal_knobs_hash=ckh,
            e02_scale_hash=scale_h,
            bounds_hash=bh,
        )
        if any(r.get("method") == "initial" for r in rows) and "initial" not in methods:
            raise RuntimeError(f"{out_dir}: refuse finalize with leftover 'initial' rows")
        _write_summary(out_dir, rows, methods, cfg, cohort_hash, ckh, scale_h, bh)
        return

    env = load_wrs_env(cfg, need_grasp_only=True)
    ckpt = JsonlResume(
        out_dir / "e04_rows.jsonl",
        ("task_id", "method", "seed", "split"),
        config_hash=cfg.config_hash,
        resume=bool(args.resume),
        cohort_hash=cohort_hash,
        cal_knobs_hash=ckh,
        e02_scale_hash=scale_h,
        bounds_hash=bh,
    )
    for global_ti, task in indexed:
        tid = task["task_id"]
        payload_tid = task.get("pool_task_id") or tid
        se2_ref = task["se2"]
        ctrl_exact = task_ctrl(task)
        for method in methods:
            prepared = None
            if args.reuse_task_context and any(
                not ckpt.has(tid, method, seed, args.split) for seed in seeds
            ):
                prepared = _prepare_e04(
                    env, cfg, payload_tid, se2_ref, method, ctrl_exact, shared.scale_file,
                )
            for seed in seeds:
                if ckpt.has(tid, method, seed, args.split):
                    continue
                print(f"[e04] {tid} {method} seed={seed} ti={global_ti}", flush=True)
                out = _run_one(
                    env, cfg, payload_tid, se2_ref, method,
                    protocol_seed(seed0, seed, global_ti),
                    ctrl_exact, scale_file=shared.scale_file, prepared=prepared,
                    cma_sigma0=cma_sigma0, cma_evals=cma_evals,
                )
                h0, h1 = out["h0"], out["hres"]
                assert out["c_star0"] == float(task["c_star"]), (
                    f"{tid}: runtime C*(tau^0)={out['c_star0']} != dataset {task['c_star']}"
                )
                trajectory_file = _save_trajectory_pair(
                    out_dir, args.split, tid, method, int(seed),
                    out["initial_se2"], out["se2"],
                )
                cand_rel = Path("candidates") / args.split / tid / f"{method}_seed{seed}.json"
                write_json(out_dir / cand_rel, {
                    "protocol_version": out.get("protocol_version"),
                    "n_soft": out.get("n_soft"),
                    "n_hard": out.get("n_hard"),
                    "soft": out.get("soft") or [],
                    "verified": out.get("verified") or [],
                    "curve": out.get("curve"),
                })
                knobs = load_cal_knobs(cfg, experiment="e04")
                ckpt.commit(annotate_row({
                    "experiment_id": "e04",
                    "object_id": "bottle",
                    "task_id": tid,
                    "split": args.split,
                    "seed": seed,
                    "method": method,
                    "protocol_version": out.get("protocol_version"),
                    "lambda_gen": knobs.lambda_gen,
                    "lambda_eval": cfg.graph.lambda_eval,
                    "initial_hard_pass": bool(h0.hard_pass),
                    "final_hard_pass": bool(h1.hard_pass),
                    "initial_c_star": out["c_star0"] if math.isfinite(out["c_star0"]) else None,
                    "final_c_star": out["c_star"] if math.isfinite(out["c_star"]) else None,
                    "initial_n_regrasp": getattr(h0, "n_rg_star", None),
                    "final_n_regrasp": getattr(h1, "n_rg_star", None),
                    "initial_n_switch": getattr(h0, "n_sw_star", None),
                    "final_n_switch": getattr(h1, "n_sw_star", None),
                    "initial_j_shgdp": float(h0.j_shgdp) if math.isfinite(h0.j_shgdp) else None,
                    "final_j_shgdp": float(h1.j_shgdp) if math.isfinite(h1.j_shgdp) else None,
                    "selected_j_dev": out.get("selected_j_dev"),
                    "runtime_proposal": out["runtime"],
                    "num_hgdp_calls": out["n_hgdp"],
                    "num_soft_evals": out.get("n_soft"),
                    "num_hard_shortlist": out.get("n_hard"),
                    "num_proposals": None if method in ("initial",) else int(out.get("n_soft") or 0),
                    "cma_budget": cma_budget if method == "cma_es" else None,
                    "cma_evals": cma_evals if method == "cma_es_surrogate" else None,
                    "cma_sigma0": cma_sigma0 if method.startswith("cma_es") else None,
                    "trajectory_file": trajectory_file,
                    "candidate_file": cand_rel.as_posix(),
                    "curve": out.get("curve"),
                    "failure_reason": getattr(h1, "failure_reason", None),
                }, config_hash=cfg.config_hash) | {
                    "zero_release": bool(h1.hard_pass and float(h1.c_star) == 0.0),
                    "parent_id": task.get("parent_id"),
                    "pool_task_id": payload_tid,
                    "cohort_hash": cohort_hash,
                    "cal_knobs_hash": ckh,
                    "e02_scale_hash": scale_h,
                    "bounds_hash": bh,
                })

    if not args.worker_only:
        _write_summary(out_dir, ckpt.rows, methods, cfg, cohort_hash, ckh, scale_h, bh)


if __name__ == "__main__":
    main()
