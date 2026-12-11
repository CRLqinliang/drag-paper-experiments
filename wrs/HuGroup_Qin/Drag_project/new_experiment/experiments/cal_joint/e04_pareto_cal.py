"""E04 Pareto calibration: lambda_pos then Langevin knobs (screen/validate/freeze)."""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import yaml

from new_experiment.common.cal_hash import e04_knobs_hash
from new_experiment.common.cal_knobs import (
    DEFAULT_SCALE_FILE,
    E04_NUM_CHAINS,
    E04_NUM_GRAD_STEPS,
    E04_SHORTLIST_K,
    E04_SOFT_EVALS,
    E04CalKnobs,
    SharedCalConfig,
    e04_to_yaml,
    load_calibrated_scales,
    make_calibrated_repair_config,
    shared_to_yaml,
    verify_e02_scales,
    weights_for_method,
    CalKnobs,
)
from new_experiment.common.config import load_config
from new_experiment.common.pool_utils import make_local_costs, task_ctrl
from new_experiment.common.results_io import load_json, write_json
from new_experiment.common.workspace_bounds import (
    EBM_HARD_BOUNDS,
    assert_se2_in_ebm_domain,
    bounds_hash as workspace_bounds_hash,
    project_control_xy,
)
from new_experiment.core.bspline import resample_once
from new_experiment.core.mode_index import ModeIndex, action_matrix
from new_experiment.core.pareto_utils import ObjectivePoint, select_nsga2
from new_experiment.core.proposal import compute_j_pr, langevin_search
from new_experiment.core.repair_v2 import _verify_se2
from new_experiment.experiments.cal_joint.e04_pareto_lib import (
    LAMBDA_POS_GRID,
    POOL_PER_SCALE,
    POOL_SCALES,
    ctrl_fingerprint,
    oracle_front_coverage,
    rank_lambda_metrics,
    soft_hypervolume_2d,
)
from new_experiment.experiments.cal_joint.run import split_tasks
from new_experiment.paths import NEW_EXPERIMENT_ROOT, ensure_pythonpath

PROTOCOL_VERSION = "e04_pareto_cal_v2"


def knobs_from_dict(d: dict) -> E04CalKnobs:
    return E04CalKnobs(
        step_size=float(d["step_size"]),
        init_scale=float(d["init_scale"]),
        noise_std=float(d["noise_std"]),
        lambda_pos=float(d.get("lambda_pos", 1.0)),
        noise_anneal_final_frac=float(d.get("noise_anneal_final_frac", 1.0)),
        grad_clip_norm=None if d.get("grad_clip_norm") is None else float(d["grad_clip_norm"]),
        num_chains=int(d.get("num_chains", E04_NUM_CHAINS)),
        num_gradient_steps=int(d.get("num_gradient_steps", E04_NUM_GRAD_STEPS)),
        shortlist_k=E04_SHORTLIST_K,
    )


def _valid_hard_validate_checkpoint(path: Path) -> bool:
    if not path.is_file():
        return False
    row = load_json(path)
    return (
        row.get("protocol_version") == PROTOCOL_VERSION
        and int(row["knobs"]["shortlist_k"]) == E04_SHORTLIST_K
        and int(row["n_hard"]) <= E04_SHORTLIST_K
    )


def _parse():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(NEW_EXPERIMENT_ROOT / "configs" / "experiment_calibrated.yaml"))
    p.add_argument("--output", default=str(
        NEW_EXPERIMENT_ROOT / "experiments" / "cal_joint" / "results_e04_pareto_cal"
    ))
    p.add_argument(
        "--stage",
        required=True,
        choices=(
            "split_reuse",
            "build_lambda_pool",
            "calibrate_lambda_pos",
            "langevin_pilot",
            "langevin_screen_lr_init",
            "langevin_screen_noise",
            "langevin_screen_clip",
            "hard_validate",
            "freeze",
        ),
    )
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--out-config", default=None)
    p.add_argument("--task-limit", type=int, default=None, help="debug: limit screen/validate tasks")
    p.add_argument("--only-task-id", default=None, help="run a single task id (pool/langevin shards)")
    p.add_argument("--hv-config-idx", type=int, default=None, help="hard_validate shard: config index")
    p.add_argument("--hv-seed", type=int, default=None, help="hard_validate shard: proposal seed value")
    p.add_argument("--hv-aggregate-only", action="store_true", help="only write hard_validate summaries")
    return p.parse_args()


def _flat(shared: SharedCalConfig, kn: E04CalKnobs) -> CalKnobs:
    return CalKnobs(
        lambda_gen=shared.lambda_gen,
        step_size=kn.step_size,
        init_scale=kn.init_scale,
        noise_std=kn.noise_std,
        experiment="e04",
        lambda_pos=kn.lambda_pos,
        noise_anneal_final_frac=kn.noise_anneal_final_frac,
        grad_clip_norm=kn.grad_clip_norm,
        num_chains=kn.num_chains,
        num_gradient_steps=kn.num_gradient_steps,
        shortlist_k=kn.shortlist_k,
    )


def _load_split(out_dir: Path) -> dict:
    path = out_dir / "cal_task_split.json"
    assert path.is_file(), f"missing {path}; run split_reuse"
    return load_json(path)


def _select_tasks(blob: dict, ids: list[str]) -> list[dict]:
    by_id = {t["task_id"]: t for t in blob["calibration"]}
    return [by_id[i] for i in ids]


def _score_ctrl(ctrl_np, ctrl0_t, cost_fn, A, weights, scales, rcfg, interior_mask, mode_index):
    from new_experiment.core.bspline import evaluate_bspline_torch
    ctrl = torch.as_tensor(ctrl_np, dtype=torch.float64)
    resampled = resample_once(ctrl_np, **rcfg.resample_kwargs, degree=rcfg.degree)
    p_bar = evaluate_bspline_torch(ctrl, resampled.s_values, degree=rcfg.degree)
    delta = ctrl[interior_mask] - ctrl0_t[interior_mask]
    _, terms = compute_j_pr(
        p_bar, resampled.s_values, cost_fn, A, ctrl0_t, delta, weights,
        scales=scales, r_theta=rcfg.r_theta, interior_free_mask=interior_mask,
        materialize_terms=True, mode_index=mode_index,
        mu_rg=rcfg.mu_rg, mu_sw=rcfg.mu_sw,
        lambda_rg=rcfg.lambda_rg, lambda_sw=rcfg.lambda_sw,
    )
    return terms, resampled


def _build_pool_for_task(env, cfg, shared, task, seed: int) -> dict:
    flat = _flat(shared, E04CalKnobs())
    weights = weights_for_method("j_esdp", cfg, flat)
    # force unit coeffs for raw z terms; store z separately
    weights = replace(weights, lambda_sdp=1.0, lambda_pos=1.0)
    rcfg = make_calibrated_repair_config(cfg, flat, weights)
    scales = load_calibrated_scales("j_esdp", shared.scale_file)
    rcfg = replace(rcfg, scales=scales)
    payload_tid = task.get("pool_task_id") or task["task_id"]
    grasp_by_id, grasp_ids, _, pos0, rot0 = __import__(
        "new_experiment.common.wrs_env", fromlist=["task_payload"]
    ).task_payload(env, payload_tid)
    mode_index = ModeIndex(num_grasps=len(grasp_ids), num_families=8)
    fa_fn, _ = make_local_costs(env, grasp_ids, pos0, rot0, cfg)
    c0 = np.asarray(task_ctrl(task), dtype=np.float64)
    ctrl0 = torch.as_tensor(c0, dtype=torch.float64)
    interior = np.zeros(rcfg.n_ctrl, dtype=bool)
    interior[1:-1] = True
    tau0 = resample_once(c0, **rcfg.resample_kwargs, degree=rcfg.degree)
    assert_se2_in_ebm_domain(tau0.se2, name=f"pool_tau0:{task['task_id']}")
    h0 = _verify_se2(
        env.robot, env.obj_cmodel, grasp_by_id, grasp_ids, tau0.se2, pos0, rot0, mode_index, rcfg,
    )
    A = action_matrix(mode_index, rcfg.mu_rg, rcfg.mu_sw, dtype=torch.float64)
    terms0, _ = _score_ctrl(c0, ctrl0, fa_fn, A, weights, scales, rcfg, interior, mode_index)
    cands = [{
        "candidate_id": "tau0",
        "fingerprint": ctrl_fingerprint(c0),
        "ctrl": c0.tolist(),
        "j_esdp": float(terms0.j_sdp),
        "j_pos": float(terms0.j_pos),
        "j_esdp_z": float(terms0.j_sdp_n),
        "j_pos_z": float(terms0.j_pos_n),
        "j_dev": 0.0,
        "c_star": float(h0.c_star),
        "j_shgdp": float(h0.j_shgdp),
        "hard_pass": bool(h0.hard_pass),
    }]
    rng = np.random.default_rng(int(seed))
    n_int = int(interior.sum())
    scale_vec = np.array([rcfg.opt_scale_xy, rcfg.opt_scale_xy, rcfg.opt_scale_theta], dtype=np.float64)
    seen = {cands[0]["fingerprint"]}
    cid = 0
    for sc in POOL_SCALES:
        for _ in range(POOL_PER_SCALE):
            u = rng.normal(0.0, float(sc), size=(n_int, 3))
            ctrl = c0.copy()
            ctrl[interior] = c0[interior] + u * scale_vec
            ctrl = project_control_xy(ctrl, free_mask=interior, bounds=EBM_HARD_BOUNDS)
            fp = ctrl_fingerprint(ctrl)
            if fp in seen:
                continue
            seen.add(fp)
            terms, resampled = _score_ctrl(
                ctrl, ctrl0, fa_fn, A, weights, scales, rcfg, interior, mode_index,
            )
            assert_se2_in_ebm_domain(resampled.se2, name=f"pool:{task['task_id']}:{cid}")
            h = _verify_se2(
                env.robot, env.obj_cmodel, grasp_by_id, grasp_ids,
                resampled.se2, pos0, rot0, mode_index, rcfg,
            )
            cands.append({
                "candidate_id": f"p{cid}",
                "fingerprint": fp,
                "ctrl": np.asarray(ctrl, dtype=np.float64).tolist(),
                "j_esdp": float(terms.j_sdp),
                "j_pos": float(terms.j_pos),
                "j_esdp_z": float(terms.j_sdp_n),
                "j_pos_z": float(terms.j_pos_n),
                "j_dev": float(terms.j_dev),
                "c_star": float(h.c_star),
                "j_shgdp": float(h.j_shgdp),
                "hard_pass": bool(h.hard_pass),
            })
            cid += 1
            if cid % 5 == 0:
                print(f"[pool:{task['task_id']}] cand={cid}", flush=True)
    return {
        "task_id": task["task_id"],
        "parent_id": task.get("parent_id"),
        "n_candidates": len(cands),
        "candidates": cands,
        "protocol_version": PROTOCOL_VERSION,
    }


def _run_langevin_trial(env, cfg, shared, kn: E04CalKnobs, task, seed: int, *, hard_verify: bool = True) -> dict:
    flat = _flat(shared, kn)
    weights = weights_for_method("j_esdp", cfg, flat)
    rcfg = make_calibrated_repair_config(cfg, flat, weights)
    scales = load_calibrated_scales("j_esdp", shared.scale_file)
    rcfg = replace(rcfg, scales=scales)
    payload_tid = task.get("pool_task_id") or task["task_id"]
    from new_experiment.common.wrs_env import task_payload
    grasp_by_id, grasp_ids, _, pos0, rot0 = task_payload(env, payload_tid)
    mode_index = ModeIndex(num_grasps=len(grasp_ids), num_families=8)
    fa_fn, _ = make_local_costs(env, grasp_ids, pos0, rot0, cfg)
    c0 = np.asarray(task_ctrl(task), dtype=np.float64)
    ctrl0 = torch.as_tensor(c0, dtype=torch.float64)
    interior = np.zeros(rcfg.n_ctrl, dtype=bool)
    interior[1:-1] = True
    tau0 = resample_once(c0, **rcfg.resample_kwargs, degree=rcfg.degree)
    h0 = _verify_se2(
        env.robot, env.obj_cmodel, grasp_by_id, grasp_ids, tau0.se2, pos0, rot0, mode_index, rcfg,
    )
    A = action_matrix(mode_index, rcfg.mu_rg, rcfg.mu_sw, dtype=torch.float64)
    t0 = time.perf_counter()
    soft = []
    grad_norms = []
    for i in range(int(kn.num_chains)):
        pr = langevin_search(
            ctrl0, interior, fa_fn, A, weights,
            num_steps=int(kn.num_gradient_steps), lr=float(kn.step_size),
            noise_std=float(kn.noise_std),
            resample_kwargs=rcfg.resample_kwargs, degree=rcfg.degree,
            seed=int(seed) + i, mode_index=mode_index,
            lambda_rg=rcfg.lambda_rg, lambda_sw=rcfg.lambda_sw,
            scales=scales,
            opt_scale_xy=rcfg.opt_scale_xy, opt_scale_theta=rcfg.opt_scale_theta,
            init_perturb_std=float(kn.init_scale),
            anneal_final_frac=float(kn.noise_anneal_final_frac),
            grad_clip_norm=kn.grad_clip_norm,
            return_all_states=True, chain_id=i, record_diagnostics=True,
        )
        assert len(pr.states) == int(kn.num_gradient_steps) + 1
        assert pr.num_gradient_evaluations == int(kn.num_gradient_steps)
        for st in pr.states:
            ctrl = ctrl0.numpy().copy()
            dlt = st.delta.detach().cpu().numpy()
            ctrl[interior] = ctrl0.numpy()[interior] + dlt
            soft.append({
                "candidate_id": st.candidate_id,
                "fingerprint": ctrl_fingerprint(ctrl),
                "j_pr": float(st.j_pr),
                "j_dev": float(st.j_dev),
                "se2": np.asarray(st.se2, dtype=np.float64),
                "delta": dlt,
                "ctrl": ctrl,
                "is_final_forward": bool(st.is_final_forward),
                "grad_norm": st.grad_norm,
            })
            if st.grad_norm is not None and math.isfinite(float(st.grad_norm)):
                grad_norms.append(float(st.grad_norm))
    assert len(soft) == E04_SOFT_EVALS
    # tau0 surrogate for improvement baseline
    terms0, _ = _score_ctrl(c0, ctrl0, fa_fn, A, weights, scales, rcfg, interior, mode_index)
    j0 = float(terms0.j_pr)
    pts = [
        ObjectivePoint(
            config_id=s["candidate_id"], f1=float(s["j_pr"]), f2=float(s["j_dev"]),
            meta={"fingerprint": s["fingerprint"]},
        )
        for s in soft
    ]
    short = select_nsga2(pts, int(kn.shortlist_k), dedupe=True)
    by_id = {s["candidate_id"]: s for s in soft}
    verified = []
    if hard_verify:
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
        verified.append({
            "candidate_id": "tau0",
            "fingerprint": ctrl_fingerprint(c0),
            "j_pr": j0,
            "j_dev": 0.0,
            "c_star": float(h0.c_star),
            "j_shgdp": float(h0.j_shgdp),
            "hard_pass": bool(h0.hard_pass),
        })
    hv = soft_hypervolume_2d(pts)
    improved = float(np.mean([1.0 if float(s["j_pr"]) < j0 else 0.0 for s in soft]))
    unique = len({s["fingerprint"] for s in soft})
    # drop heavy arrays before returning
    for v in verified:
        v.pop("se2", None)
    return {
        "task_id": task["task_id"],
        "parent_id": task.get("parent_id"),
        "seed": int(seed),
        "knobs": e04_to_yaml(kn),
        "n_soft": len(soft),
        "n_unique_soft": unique,
        "unique_rate": float(unique) / float(len(soft)),
        "n_hard": len(short),
        "soft_hypervolume": hv,
        "frac_improved_j_pr": improved,
        "grad_norm_p95": float(np.percentile(grad_norms, 95)) if grad_norms else None,
        "verified": verified,
        "initial_c_star": float(h0.c_star),
        "initial_j_shgdp": float(h0.j_shgdp),
        "runtime_s": time.perf_counter() - t0,
        "protocol_version": PROTOCOL_VERSION,
    }


def _curve_from_verified(verified: list[dict], initial_c: float, initial_j: float) -> dict:
    from new_experiment.experiments.cal_joint.e04_pareto_lib import oracle_breakpoints, select_under_budget
    bps = oracle_breakpoints(verified)
    r0, dj = [], []
    for b in bps:
        sel = select_under_budget(verified, b)
        if sel is None:
            r0.append(0.0)
            dj.append(0.0)
            continue
        r0.append(1.0 if float(sel["c_star"]) == 0.0 else 0.0)
        if float(sel["c_star"]) == float(initial_c) and float(initial_c) > 0.0:
            dj.append(float(initial_j) - float(sel["j_shgdp"]))
        else:
            dj.append(float("nan"))
    return {"B": bps, "R0": r0, "neg_delta_j_tie": dj}


def _release_mem():
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    ensure_pythonpath()
    args = _parse()
    cfg = load_config(args.config)
    seed0 = int(cfg.seed if args.seed is None else args.seed)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    pos_blob = load_json(NEW_EXPERIMENT_ROOT / "datasets" / "cache" / "feasible_costly.json")
    fail_blob = load_json(NEW_EXPERIMENT_ROOT / "datasets" / "cache" / "infeasible_repair.json")
    cohort_hash = pos_blob["cohort_hash"]
    assert fail_blob["cohort_hash"] == cohort_hash
    scale_stats, scale_hash = verify_e02_scales(DEFAULT_SCALE_FILE)
    shared = SharedCalConfig(lambda_gen=0.25, scale_file=str(DEFAULT_SCALE_FILE), scale_hash=scale_hash)
    bh = workspace_bounds_hash("ebm")

    if args.stage == "split_reuse":
        # prefer existing recalibration split if present
        old = NEW_EXPERIMENT_ROOT / "experiments" / "cal_joint" / "results_recalibration" / "cal_task_split.json"
        if old.is_file():
            split = load_json(old)
        else:
            split = split_tasks(list(pos_blob["calibration"]), list(fail_blob["calibration"]), cohort_hash)
        write_json(out_dir / "cal_task_split.json", split)
        write_json(out_dir / "protocol.json", {
            "protocol_version": PROTOCOL_VERSION,
            "soft_evals": E04_SOFT_EVALS,
            "num_chains": E04_NUM_CHAINS,
            "num_gradient_steps": E04_NUM_GRAD_STEPS,
            "shortlist_k": E04_SHORTLIST_K,
            "lambda_esdp": 1.0,
            "cohort_hash": cohort_hash,
            "e02_scale_hash": scale_hash,
            "bounds_hash": bh,
        })
        print(f"[e04_pareto_cal] split_reuse -> {out_dir / 'cal_task_split.json'}", flush=True)
        return

    split = _load_split(out_dir)
    screen_ids = list(split["e04"]["screen_task_ids"])
    validate_ids = list(split["e04"]["validate_task_ids"])
    if args.task_limit is not None:
        screen_ids = screen_ids[: int(args.task_limit)]
        validate_ids = validate_ids[: int(args.task_limit)]

    if args.stage == "calibrate_lambda_pos":
        pool_dir = out_dir / "lambda_pool"
        rows = []
        for p in sorted(pool_dir.glob("*.json")):
            if p.name.startswith("_"):
                continue
            blob = load_json(p)
            for lam in LAMBDA_POS_GRID:
                m = oracle_front_coverage(blob["candidates"], lam, k=E04_SHORTLIST_K)
                m["task_id"] = blob["task_id"]
                m["parent_id"] = blob.get("parent_id")
                rows.append(m)
        ranked = rank_lambda_metrics(rows)
        write_json(out_dir / "lambda_pos_screen.json", {"rows": rows, "ranked": ranked})
        top2 = [r for r in ranked if r["lambda_pos"] > 0][:2]
        write_json(out_dir / "lambda_pos_top2.json", {"top": top2})
        print(f"[e04_pareto_cal] lambda_pos top={top2}", flush=True)
        return

    if args.stage == "freeze":
        val = load_json(out_dir / "hard_validate_summary.json")["results"]
        base = next(r for r in val if r.get("is_baseline"))
        cands = [r for r in val if not r.get("is_baseline")]
        # exclude dominated by baseline on scalar mean_R0_over_B (simple pre-registered rule)
        survivors = [r for r in cands if float(r["mean_R0_over_B"]) + 1e-12 >= float(base["mean_R0_over_B"])]
        if not survivors:
            survivors = cands
        lam_rank = {float(x["lambda_pos"]): i for i, x in enumerate(load_json(out_dir / "lambda_pos_screen.json")["ranked"])}
        survivors.sort(key=lambda r: (
            lam_rank.get(float(r["knobs"]["lambda_pos"]), 999),
            -float(r["mean_R0_over_B"]),
            abs(float(r["knobs"]["lambda_pos"]) - 1.0),
            int(r["config_idx"]),
        ))
        best = survivors[0]
        kn = knobs_from_dict(best["knobs"])
        (out_dir / "e04").mkdir(parents=True, exist_ok=True)
        write_json(out_dir / "e04" / "best.json", {
            "knobs": e04_to_yaml(kn),
            "metrics": {"mean_R0_over_B": best["mean_R0_over_B"]},
            "config_idx": best["config_idx"],
            "cal_knobs_hash": e04_knobs_hash(shared, kn),
            "protocol_version": PROTOCOL_VERSION,
        })
        with Path(args.config).open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        raw = copy.deepcopy(raw)
        raw["cal"]["shared"] = shared_to_yaml(shared)
        raw["cal"]["e04"] = e04_to_yaml(kn)
        raw["proposal"]["step_size"] = kn.step_size
        raw["proposal"]["init_scale"] = kn.init_scale
        out_cfg = Path(args.out_config) if args.out_config else (
            NEW_EXPERIMENT_ROOT / "configs" / "experiment_calibrated_e04_pareto.yaml"
        )
        with out_cfg.open("w", encoding="utf-8") as f:
            yaml.safe_dump(raw, f, sort_keys=False, default_flow_style=False)
        write_json(out_dir / "calibration_manifest.json", {
            "protocol_version": PROTOCOL_VERSION,
            "cohort_hash": cohort_hash,
            "e02_scale_hash": scale_hash,
            "bounds_hash": bh,
            "e04_knobs_hash": e04_knobs_hash(shared, kn),
            "e04_best": e04_to_yaml(kn),
            "soft_evals": E04_SOFT_EVALS,
            "shortlist_k": E04_SHORTLIST_K,
            "screen_task_ids": screen_ids,
            "validate_task_ids": validate_ids,
            "out_config": str(out_cfg),
            "selection_rule": "survive_baseline_mean_R0_then_lambda_rank_then_closer_to_one",
        })
        print(f"[e04_pareto_cal] freeze -> {out_cfg} lambda_pos={kn.lambda_pos}", flush=True)
        return

    if args.stage == "hard_validate" and args.hv_aggregate_only:
        top3 = load_json(out_dir / "langevin_screen_clip_summary.json")["top3"]
        baseline = E04CalKnobs(step_size=0.02, init_scale=0.7, noise_std=0.02, lambda_pos=1.0)
        configs = [knobs_from_dict(t["knobs"]) for t in top3]
        configs.append(baseline)
        tasks = _select_tasks(pos_blob, validate_ids)
        ckpt = out_dir / "hard_validate"
        summaries = []
        for gi, kn in enumerate(configs):
            rows = []
            for task in tasks:
                for seed in cfg.proposal.seeds:
                    path = ckpt / f"{gi:03d}_{task['task_id']}_s{seed}.json"
                    assert path.is_file(), f"missing hard_validate trial {path.name}"
                    rows.append(load_json(path))
            r0_vals = []
            for r in rows:
                curve = _curve_from_verified(r["verified"], r["initial_c_star"], r["initial_j_shgdp"])
                r0_vals.append(float(np.mean(curve["R0"])) if curve["R0"] else 0.0)
            summaries.append({
                "config_idx": gi,
                "is_baseline": gi == len(configs) - 1,
                "knobs": e04_to_yaml(kn),
                "mean_R0_over_B": float(np.mean(r0_vals)) if r0_vals else 0.0,
                "n_rows": len(rows),
                "cal_knobs_hash": e04_knobs_hash(shared, kn),
            })
            write_json(ckpt / f"{gi:03d}_summary.json", summaries[-1])
            print(f"[validate] cfg={gi} mean_R0_B={summaries[-1]['mean_R0_over_B']:.3f}", flush=True)
        write_json(out_dir / "hard_validate_summary.json", {"results": summaries})
        return

    # stages needing WRS
    from new_experiment.common.wrs_env import load_wrs_env
    env = load_wrs_env(cfg)

    if args.stage == "build_lambda_pool":
        tasks = _select_tasks(pos_blob, screen_ids)
        if args.only_task_id:
            tasks = [t for t in tasks if t["task_id"] == args.only_task_id]
            assert tasks, f"task not in screen split: {args.only_task_id}"
        pool_dir = out_dir / "lambda_pool"
        pool_dir.mkdir(parents=True, exist_ok=True)
        for ti, task in enumerate(tasks):
            path = pool_dir / f"{task['task_id']}.json"
            if args.resume and path.is_file():
                print(f"[pool] skip {task['task_id']}", flush=True)
                continue
            # global index for seed stability even when sharding by only-task-id
            gti = screen_ids.index(task["task_id"])
            blob = _build_pool_for_task(env, cfg, shared, task, seed0 + gti)
            write_json(path, blob)
            print(f"[pool] {ti+1}/{len(tasks)} {task['task_id']} n={blob['n_candidates']}", flush=True)
            _release_mem()
        if args.only_task_id is None:
            write_json(pool_dir / "_summary.json", {
                "n_tasks": len(screen_ids),
                "scales": list(POOL_SCALES),
                "per_scale": POOL_PER_SCALE,
                "protocol_version": PROTOCOL_VERSION,
            })
        return

    def _load_top_lambdas() -> list[float]:
        top = load_json(out_dir / "lambda_pos_top2.json")["top"]
        return [float(t["lambda_pos"]) for t in top]

    if args.stage == "langevin_pilot":
        tasks = _select_tasks(pos_blob, screen_ids[: min(3, len(screen_ids))])
        kn = E04CalKnobs(lambda_pos=1.0)
        norms = []
        rows = []
        for ti, task in enumerate(tasks):
            for seed in (0, 1):
                row = _run_langevin_trial(
                    env, cfg, shared, kn, task, seed0 + seed + ti * 17, hard_verify=False,
                )
                rows.append(row)
                if row["grad_norm_p95"] is not None:
                    norms.append(float(row["grad_norm_p95"]))
                _release_mem()
        clip = float(np.percentile(norms, 95)) if norms else None
        write_json(out_dir / "langevin_pilot.json", {
            "rows": [{k: v for k, v in r.items() if k != "verified"} for r in rows],
            "grad_clip_norm_candidate": clip,
            "n_rows": len(rows),
        })
        print(f"[e04_pareto_cal] pilot clip_p95={clip}", flush=True)
        return

    if args.stage == "langevin_screen_lr_init":
        lams = _load_top_lambdas()
        tasks = _select_tasks(pos_blob, screen_ids)
        screen_seeds = (0,)  # screen uses 1 seed; validate uses full Q=3
        grid = []
        for lam in lams:
            for lr in (0.005, 0.01, 0.02):
                for init in (0.1, 0.3, 0.5):
                    grid.append(E04CalKnobs(step_size=lr, init_scale=init, noise_std=0.02, lambda_pos=lam))
        results = []
        ckpt = out_dir / "langevin_screen_lr_init"
        ckpt.mkdir(parents=True, exist_ok=True)
        for gi, kn in enumerate(grid):
            rows = []
            for ti, task in enumerate(tasks):
                for seed in screen_seeds:
                    path = ckpt / f"{gi:03d}_{task['task_id']}_s{seed}.json"
                    if args.resume and path.is_file():
                        rows.append(load_json(path))
                        continue
                    row = _run_langevin_trial(
                        env, cfg, shared, kn, task, seed0 + int(seed) + ti, hard_verify=False,
                    )
                    slim = {k: v for k, v in row.items() if k != "verified"}
                    write_json(path, slim)
                    rows.append(slim)
                    _release_mem()
            metrics = {
                "mean_soft_hv": float(np.mean([r["soft_hypervolume"] for r in rows])),
                "mean_unique_rate": float(np.mean([r["unique_rate"] for r in rows])),
                "mean_frac_improved": float(np.mean([r["frac_improved_j_pr"] for r in rows])),
                "n_rows": len(rows),
            }
            results.append({"config_idx": gi, "knobs": e04_to_yaml(kn), "metrics": metrics})
            write_json(ckpt / f"{gi:03d}_summary.json", results[-1])
            print(f"[lr_init] {gi+1}/{len(grid)} hv={metrics['mean_soft_hv']:.4f}", flush=True)
            _release_mem()
        # rank within each lambda
        by_lam: dict[float, list] = {}
        for r in results:
            by_lam.setdefault(float(r["knobs"]["lambda_pos"]), []).append(r)
        top = []
        for lam, rs in by_lam.items():
            rs = sorted(rs, key=lambda r: (
                -r["metrics"]["mean_soft_hv"],
                -r["metrics"]["mean_unique_rate"],
                -r["metrics"]["mean_frac_improved"],
                r["config_idx"],
            ))
            top.extend(rs[:2])
        write_json(out_dir / "langevin_screen_lr_init_summary.json", {"results": results, "top": top})
        print(f"[e04_pareto_cal] lr_init top={len(top)}", flush=True)
        return

    if args.stage == "langevin_screen_noise":
        top = load_json(out_dir / "langevin_screen_lr_init_summary.json")["top"]
        tasks = _select_tasks(pos_blob, screen_ids)
        screen_seeds = (0,)
        schedules = [(0.0, 1.0), (0.01, 1.0), (0.02, 1.0), (0.05, 1.0), (0.02, 0.25), (0.05, 0.25)]
        grid = []
        for base in top:
            b = base["knobs"]
            for ns, af in schedules:
                grid.append(E04CalKnobs(
                    step_size=float(b["step_size"]), init_scale=float(b["init_scale"]),
                    noise_std=float(ns), lambda_pos=float(b["lambda_pos"]),
                    noise_anneal_final_frac=float(af),
                ))
        ckpt = out_dir / "langevin_screen_noise"
        ckpt.mkdir(parents=True, exist_ok=True)
        results = []
        for gi, kn in enumerate(grid):
            rows = []
            for ti, task in enumerate(tasks):
                for seed in screen_seeds:
                    path = ckpt / f"{gi:03d}_{task['task_id']}_s{seed}.json"
                    if args.resume and path.is_file():
                        rows.append(load_json(path))
                        continue
                    row = _run_langevin_trial(
                        env, cfg, shared, kn, task, seed0 + int(seed) + ti, hard_verify=False,
                    )
                    slim = {k: v for k, v in row.items() if k != "verified"}
                    write_json(path, slim)
                    rows.append(slim)
                    _release_mem()
            metrics = {
                "mean_soft_hv": float(np.mean([r["soft_hypervolume"] for r in rows])),
                "mean_unique_rate": float(np.mean([r["unique_rate"] for r in rows])),
                "mean_frac_improved": float(np.mean([r["frac_improved_j_pr"] for r in rows])),
                "n_rows": len(rows),
            }
            results.append({"config_idx": gi, "knobs": e04_to_yaml(kn), "metrics": metrics})
            write_json(ckpt / f"{gi:03d}_summary.json", results[-1])
            print(f"[noise] {gi+1}/{len(grid)} hv={metrics['mean_soft_hv']:.4f}", flush=True)
            _release_mem()
        # rank within each lambda (soft HV not comparable across weights)
        by_lam: dict[float, list] = {}
        for r in results:
            by_lam.setdefault(float(r["knobs"]["lambda_pos"]), []).append(r)
        top = []
        for lam in sorted(by_lam):
            rs = sorted(by_lam[lam], key=lambda r: (
                -r["metrics"]["mean_soft_hv"],
                -r["metrics"]["mean_unique_rate"],
                -r["metrics"]["mean_frac_improved"],
                r["config_idx"],
            ))
            top.extend(rs[:2])
        write_json(out_dir / "langevin_screen_noise_summary.json", {"results": results, "top": top})
        print(f"[e04_pareto_cal] noise top={[(r['config_idx'], r['knobs']['lambda_pos']) for r in top]}", flush=True)
        return

    if args.stage == "langevin_screen_clip":
        top = load_json(out_dir / "langevin_screen_noise_summary.json")["top"]
        pilot = load_json(out_dir / "langevin_pilot.json")
        clip = pilot.get("grad_clip_norm_candidate")
        tasks = _select_tasks(pos_blob, screen_ids)
        screen_seeds = (0,)
        grid = []
        for base in top:
            b = base["knobs"]
            for gc in (None, clip):
                grid.append(E04CalKnobs(
                    step_size=float(b["step_size"]), init_scale=float(b["init_scale"]),
                    noise_std=float(b["noise_std"]), lambda_pos=float(b["lambda_pos"]),
                    noise_anneal_final_frac=float(b["noise_anneal_final_frac"]),
                    grad_clip_norm=None if gc is None else float(gc),
                ))
        ckpt = out_dir / "langevin_screen_clip"
        ckpt.mkdir(parents=True, exist_ok=True)
        results = []
        for gi, kn in enumerate(grid):
            rows = []
            for ti, task in enumerate(tasks):
                for seed in screen_seeds:
                    path = ckpt / f"{gi:03d}_{task['task_id']}_s{seed}.json"
                    if args.resume and path.is_file():
                        rows.append(load_json(path))
                        continue
                    row = _run_langevin_trial(
                        env, cfg, shared, kn, task, seed0 + int(seed) + ti, hard_verify=False,
                    )
                    slim = {k: v for k, v in row.items() if k != "verified"}
                    write_json(path, slim)
                    rows.append(slim)
                    _release_mem()
            metrics = {
                "mean_soft_hv": float(np.mean([r["soft_hypervolume"] for r in rows])),
                "mean_unique_rate": float(np.mean([r["unique_rate"] for r in rows])),
                "mean_frac_improved": float(np.mean([r["frac_improved_j_pr"] for r in rows])),
                "n_rows": len(rows),
            }
            results.append({"config_idx": gi, "knobs": e04_to_yaml(kn), "metrics": metrics})
            write_json(ckpt / f"{gi:03d}_summary.json", results[-1])
            print(f"[clip] {gi+1}/{len(grid)} hv={metrics['mean_soft_hv']:.4f}", flush=True)
            _release_mem()
        # within-lambda rank, then pick top3 by oracle lambda rank / within-lam HV / closer-to-1
        by_lam: dict[float, list] = {}
        for r in results:
            by_lam.setdefault(float(r["knobs"]["lambda_pos"]), []).append(r)
        best_per_lam = []
        for lam, rs in by_lam.items():
            rs = sorted(rs, key=lambda r: (
                -r["metrics"]["mean_soft_hv"],
                -r["metrics"]["mean_unique_rate"],
                -r["metrics"]["mean_frac_improved"],
                r["config_idx"],
            ))
            best_per_lam.append(rs[0])
        lam_rank = {
            float(x["lambda_pos"]): i
            for i, x in enumerate(load_json(out_dir / "lambda_pos_screen.json")["ranked"])
            if float(x["lambda_pos"]) > 0
        }
        ranked = sorted(best_per_lam, key=lambda r: (
            lam_rank.get(float(r["knobs"]["lambda_pos"]), 999),
            -r["metrics"]["mean_soft_hv"],
            abs(float(r["knobs"]["lambda_pos"]) - 1.0),
            r["config_idx"],
        ))
        # fill to 3 with next within-lambda runners-up if needed
        top3 = list(ranked)
        if len(top3) < 3:
            rest = []
            for lam, rs in by_lam.items():
                rs = sorted(rs, key=lambda r: (
                    -r["metrics"]["mean_soft_hv"],
                    -r["metrics"]["mean_unique_rate"],
                    -r["metrics"]["mean_frac_improved"],
                    r["config_idx"],
                ))
                rest.extend(rs[1:])
            rest = sorted(rest, key=lambda r: (
                lam_rank.get(float(r["knobs"]["lambda_pos"]), 999),
                -r["metrics"]["mean_soft_hv"],
                abs(float(r["knobs"]["lambda_pos"]) - 1.0),
                r["config_idx"],
            ))
            for r in rest:
                if len(top3) >= 3:
                    break
                top3.append(r)
        write_json(out_dir / "langevin_screen_clip_summary.json", {
            "results": results, "top3": top3[:3],
        })
        print(f"[e04_pareto_cal] clip top3 config_idx={[r['config_idx'] for r in top3[:3]]}", flush=True)
        return

    if args.stage == "hard_validate":
        top3 = load_json(out_dir / "langevin_screen_clip_summary.json")["top3"]
        baseline = E04CalKnobs(step_size=0.02, init_scale=0.7, noise_std=0.02, lambda_pos=1.0)
        configs = [knobs_from_dict(t["knobs"]) for t in top3]
        configs.append(baseline)
        tasks = _select_tasks(pos_blob, validate_ids)
        ckpt = out_dir / "hard_validate"
        ckpt.mkdir(parents=True, exist_ok=True)

        def _aggregate():
            summaries = []
            for gi, kn in enumerate(configs):
                rows = []
                for task in tasks:
                    for seed in cfg.proposal.seeds:
                        path = ckpt / f"{gi:03d}_{task['task_id']}_s{seed}.json"
                        assert _valid_hard_validate_checkpoint(path), (
                            f"missing or stale hard_validate trial {path.name}"
                        )
                        rows.append(load_json(path))
                r0_vals = []
                for r in rows:
                    curve = _curve_from_verified(r["verified"], r["initial_c_star"], r["initial_j_shgdp"])
                    r0_vals.append(float(np.mean(curve["R0"])) if curve["R0"] else 0.0)
                summaries.append({
                    "config_idx": gi,
                    "is_baseline": gi == len(configs) - 1,
                    "knobs": e04_to_yaml(kn),
                    "mean_R0_over_B": float(np.mean(r0_vals)) if r0_vals else 0.0,
                    "n_rows": len(rows),
                    "cal_knobs_hash": e04_knobs_hash(shared, kn),
                })
                write_json(ckpt / f"{gi:03d}_summary.json", summaries[-1])
                print(f"[validate] cfg={gi} mean_R0_B={summaries[-1]['mean_R0_over_B']:.3f}", flush=True)
            write_json(out_dir / "hard_validate_summary.json", {"results": summaries})

        if args.hv_aggregate_only:
            _aggregate()
            return

        # optional one-trial shard (used by sharded shell)
        if args.hv_config_idx is not None:
            assert args.only_task_id is not None and args.hv_seed is not None
            gi = int(args.hv_config_idx)
            kn = configs[gi]
            task = next(t for t in tasks if t["task_id"] == args.only_task_id)
            ti = next(i for i, t in enumerate(tasks) if t["task_id"] == args.only_task_id)
            seed = int(args.hv_seed)
            path = ckpt / f"{gi:03d}_{task['task_id']}_s{seed}.json"
            if args.resume and _valid_hard_validate_checkpoint(path):
                print(f"[validate] skip {path.name}", flush=True)
                return
            row = _run_langevin_trial(env, cfg, shared, kn, task, seed0 + seed + ti)
            write_json(path, row)
            print(f"[validate] wrote {path.name} n_soft={row['n_soft']} n_hard={row['n_hard']}", flush=True)
            return

        # in-process fallback (may leak); prefer sharded script
        for gi, kn in enumerate(configs):
            for ti, task in enumerate(tasks):
                for seed in cfg.proposal.seeds:
                    path = ckpt / f"{gi:03d}_{task['task_id']}_s{seed}.json"
                    if args.resume and _valid_hard_validate_checkpoint(path):
                        continue
                    row = _run_langevin_trial(env, cfg, shared, kn, task, seed0 + int(seed) + ti)
                    write_json(path, row)
                    del env
                    _release_mem()
                    env = load_wrs_env(cfg)
        _aggregate()
        return

    raise RuntimeError(f"unknown stage {args.stage}")


if __name__ == "__main__":
    main()
