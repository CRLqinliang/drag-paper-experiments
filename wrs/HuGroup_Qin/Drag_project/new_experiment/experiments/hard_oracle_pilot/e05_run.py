"""E05 hard-oracle pilot: frozen repair Langevin/CMA-surrogate vs hard CMA."""
from __future__ import annotations

import argparse
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from new_experiment.common.cal_hash import cal_knobs_hash
from new_experiment.common.cal_knobs import e02_scale_hash, load_cal_knobs, load_e05_knobs, load_shared_cal
from new_experiment.common.config import config_hash_from_dict, load_config
from new_experiment.common.pool_utils import task_ctrl
from new_experiment.common.resume import JsonlResume, load_jsonl_rows
from new_experiment.common.results_io import annotate_row, load_json, write_csv, write_json, write_parquet
from new_experiment.common.workspace_bounds import bounds_hash as workspace_bounds_hash
from new_experiment.common.wrs_env import load_wrs_env
from new_experiment.core.bspline import build_dbs_reference, d_bs, path_self_intersects_xy, waypoint_rms_scale_factor
from new_experiment.core.cmaes_baseline import run_cmaes_hard_oracle_rank, sigma0_e05_from_scales_plan
from new_experiment.core.progressive_repair import progressive_repair_ic
from new_experiment.core.repair_v2 import _verify_se2
from new_experiment.experiments.e05_infeasible_repair.run import (
    _generate_cma_surrogate_multiscale,
    _prepare_method_context,
    _save_trajectory_pair,
    _union_free_mask,
    indexed_task_slice,
    protocol_seed,
)
from new_experiment.experiments.hard_oracle_pilot import PROTOCOL_VERSION
from new_experiment.experiments.hard_oracle_pilot.common import (
    DEFAULT_SPLIT,
    E05_PILOT_METHODS,
    HARD_ANYTIME_PREFIXES,
    SOFT_HARD_PREFIXES,
    first_pass_from_hard_cands,
    first_pass_from_iterations,
    load_nested_validate_ids,
    recovery_checkpoints,
)
from new_experiment.paths import NEW_EXPERIMENT_ROOT, ensure_pythonpath


def _parse():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--config",
        default=str(NEW_EXPERIMENT_ROOT / "configs" / "experiment_calibrated.yaml"),
    )
    p.add_argument(
        "--tasks",
        default=str(NEW_EXPERIMENT_ROOT / "datasets" / "cache" / "infeasible_repair.json"),
    )
    p.add_argument("--task-manifest", default=str(DEFAULT_SPLIT))
    p.add_argument("--output", default=str(
        NEW_EXPERIMENT_ROOT / "experiments" / "hard_oracle_pilot" / "results_e05"
    ))
    p.add_argument("--methods", nargs="+", default=list(E05_PILOT_METHODS))
    p.add_argument("--n-seeds", type=int, default=3)
    p.add_argument("--task-start", type=int, default=0)
    p.add_argument("--task-end", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--finalize-only", action="store_true")
    return p.parse_args()


def _soft_trial(env, prepared, method, seed_base, e05_kn, cma_evals, cma_sigma0):
    task, rcfg = prepared["task"], prepared["rcfg"]
    proposal_generator = None
    if method == "cma_es_surrogate_union_mask":
        def proposal_generator(**kwargs):
            return _generate_cma_surrogate_multiscale(
                **kwargs, cma_evals=cma_evals, cma_sigma0=cma_sigma0,
            )

    t0 = time.perf_counter()
    result = progressive_repair_ic(
        task, rcfg,
        robot=env.robot, obj_cmodel=env.obj_cmodel,
        fa_rt=prepared["proposal_rt"], gf_cpu=env.grasp_feat_cpu,
        h_e=prepared["h_e"], t_e=prepared["t_e"],
        mode="union_regions", max_patches=3,
        seed_base=seed_base,
        k_verify=rcfg.K, opt_steps=rcfg.opt_steps,
        scales_plan=e05_kn.scales_plan,
        reference_n_ctrl=rcfg.n_ctrl,
        proposal_generator=proposal_generator,
    )
    dt = time.perf_counter() - t0
    first = first_pass_from_iterations(result.iterations)
    if result.n_verifies_total > 15:
        raise RuntimeError(f"E05 soft verifies {result.n_verifies_total} > 15")
    final = {
        "c_star": result.selected_c_star,
        "j_shgdp": result.selected_j_shgdp,
        "j_dev": result.selected_j_dev,
        "n_rg": result.selected_n_rg,
        "n_sw": result.selected_n_sw,
    }
    ckpts = recovery_checkpoints(first_pass_call=first, budgets=SOFT_HARD_PREFIXES, final=final)
    return {
        "recovered": bool(result.recovered),
        "first_pass_call": first,
        "runtime": dt,
        "n_proposal_hard": int(result.n_verifies_total),
        "n_hgdp": 1 + int(result.n_verifies_total),
        "n_proposals": int(result.n_chains_total),
        "n_rounds": int(result.n_patches_run),
        "c_star": result.selected_c_star,
        "j_shgdp": result.selected_j_shgdp,
        "j_dev": result.selected_j_dev,
        "n_rg": result.selected_n_rg,
        "n_sw": result.selected_n_sw,
        "selected_se2": result.selected_se2,
        "initial_se2": result.initial_se2,
        "self_intersects": bool(result.self_intersects),
        "initial_anatomy": result.initial_anatomy,
        "checkpoints": ckpts,
        "anytime": None,
        "n_all_inf_generations": None,
        "sigma0": None,
        "rms_scale": None,
        "soft_calls_note": (
            "langevin: 10 chains x 10 grad steps terminal cands/round; "
            "cma_surrogate: 100 soft evals/round"
            if method == "cma_es_surrogate_union_mask"
            else "langevin: 10 chains x 10 grad steps terminal cands/round"
        ),
    }


def _hard_oracle_trial(env, prepared, seed_base, e05_kn, base_sigma=0.3):
    task, rcfg = prepared["task"], prepared["rcfg"]
    free_mask, h0, anat, fail = _union_free_mask(task, rcfg, env.robot, env.obj_cmodel)
    n0_seg = int(len(anat.get("broken_segments") or ()))
    initial_se2 = np.asarray(task.context.resampled0.se2, dtype=np.float64)
    if fail is not None or free_mask is None:
        return {
            "recovered": False, "first_pass_call": None, "runtime": 0.0,
            "n_proposal_hard": 0, "n_hgdp": 1, "n_proposals": 0, "n_rounds": 0,
            "c_star": None, "j_shgdp": None, "j_dev": 0.0, "n_rg": None, "n_sw": None,
            "selected_se2": initial_se2, "initial_se2": initial_se2,
            "self_intersects": False, "initial_anatomy": anat,
            "checkpoints": recovery_checkpoints(first_pass_call=None),
            "anytime": {str(n): {"recovered": False, "first_pass_call": None} for n in HARD_ANYTIME_PREFIXES},
            "n_all_inf_generations": None, "sigma0": None, "rms_scale": None,
            "failure_reason": fail or "empty_union_mask",
            "n_broken_segments_0": n0_seg, "candidates_hard": [],
        }

    s_values0 = np.asarray(task.context.resampled0.s_values, dtype=np.float64)
    rms = waypoint_rms_scale_factor(
        n_ctrl=int(rcfg.n_ctrl), degree=int(rcfg.degree),
        free_ctrl_mask=free_mask, s_values=s_values0,
        opt_scale_xy=float(rcfg.opt_scale_xy),
        opt_scale_theta=float(rcfg.opt_scale_theta),
        r_theta=float(rcfg.r_theta),
        reference_n_ctrl=int(rcfg.n_ctrl),
    )
    sigma0 = sigma0_e05_from_scales_plan(e05_kn.scales_plan, rms_scale=float(rms), base_sigma=base_sigma)
    ctrl0 = task.context.ctrl0
    ctrl0_np = ctrl0.numpy() if torch.is_tensor(ctrl0) else np.asarray(ctrl0, dtype=np.float64)
    dbs = build_dbs_reference(torch.as_tensor(ctrl0_np, dtype=torch.float64), degree=rcfg.degree)

    def _verify(se2):
        h = _verify_se2(
            env.robot, env.obj_cmodel, task.grasp_by_id, task.grasp_ids,
            se2, task.pos0, task.rot0, task.context.mode_index, rcfg,
        )
        return h, None

    t0 = time.perf_counter()
    cres = run_cmaes_hard_oracle_rank(
        ctrl0_np, interior_mask=free_mask, verify_fn=_verify,
        resample_kwargs=rcfg.resample_kwargs, degree=rcfg.degree,
        seed=int(seed_base), sigma0=float(sigma0),
        opt_scale_xy=rcfg.opt_scale_xy, opt_scale_theta=rcfg.opt_scale_theta,
        j_dev_fn=lambda c: float(d_bs(
            torch.as_tensor(c, dtype=torch.float64),
            torch.as_tensor(ctrl0_np, dtype=torch.float64),
            degree=rcfg.degree, ref=dbs,
        ).item()),
        popsize=10, n_generations=11,
    )
    dt = time.perf_counter() - t0
    if cres.n_hgdp != 110:
        raise RuntimeError(f"E05 hard oracle n_hgdp={cres.n_hgdp} != 110")
    first = first_pass_from_hard_cands(cres.candidates)
    # best finite among all / at prefixes
    def _best(prefix: int):
        best = None
        for c in cres.candidates[:prefix]:
            if not c.finite:
                continue
            key = (float(c.hres.c_star), float(c.hres.j_shgdp))
            if best is None or key < best[0]:
                best = (key, c)
        return best[1] if best else None

    best110 = _best(110)
    recovered = best110 is not None
    final = None
    if recovered:
        final = {
            "c_star": float(best110.hres.c_star),
            "j_shgdp": float(best110.hres.j_shgdp),
            "j_dev": float(best110.j_dev),
            "n_rg": best110.hres.n_rg_star,
            "n_sw": best110.hres.n_sw_star,
        }
    ckpts = recovery_checkpoints(first_pass_call=first, budgets=SOFT_HARD_PREFIXES, final=final)
    anytime = {}
    for n in HARD_ANYTIME_PREFIXES:
        fp = first if (first is not None and first <= n) else None
        b = _best(n)
        anytime[str(n)] = {
            "recovered": b is not None,
            "first_pass_call": fp,
            "c_star": None if b is None else float(b.hres.c_star),
            "j_shgdp": None if b is None else float(b.hres.j_shgdp),
            "j_dev": None if b is None else float(b.j_dev),
            "zero_release": bool(b is not None and float(b.hres.c_star) == 0.0),
        }
    se2 = best110.se2 if recovered else initial_se2
    return {
        "recovered": recovered,
        "first_pass_call": first,
        "runtime": dt,
        "n_proposal_hard": 110,
        "n_hgdp": 1 + 110,
        "n_proposals": 110,
        "n_rounds": 11,
        "c_star": None if not recovered else float(best110.hres.c_star),
        "j_shgdp": None if not recovered else float(best110.hres.j_shgdp),
        "j_dev": 0.0 if not recovered else float(best110.j_dev),
        "n_rg": None if not recovered else best110.hres.n_rg_star,
        "n_sw": None if not recovered else best110.hres.n_sw_star,
        "selected_se2": se2,
        "initial_se2": initial_se2,
        "self_intersects": bool(path_self_intersects_xy(np.asarray(se2))) if recovered else False,
        "initial_anatomy": anat,
        "checkpoints": ckpts,
        "anytime": anytime,
        "n_all_inf_generations": cres.n_all_inf_generations,
        "sigma0": float(sigma0),
        "rms_scale": float(rms),
        "failure_reason": None if recovered else "no_hard_pass_in_budget",
        "n_broken_segments_0": n0_seg,
        "candidates_hard": [
            {
                "candidate_id": c.candidate_id, "generation": c.generation, "index": c.index,
                "j_dev": c.j_dev, "j_shgdp_fitness": c.j_shgdp_fitness, "finite": c.finite,
                "hard_pass": bool(c.hres.hard_pass),
                "c_star": float(c.hres.c_star), "j_shgdp": float(c.hres.j_shgdp),
                "runtime_s": c.runtime_s,
            }
            for c in cres.candidates
        ],
    }


def main():
    ensure_pythonpath()
    args = _parse()
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config(args.config)
    e05_kn = load_e05_knobs(cfg)
    shared = load_shared_cal(cfg)
    knobs0 = load_cal_knobs(cfg, experiment="e05")
    cma_evals = int(cfg.proposal.num_chains * cfg.proposal.num_gradient_steps)
    cma_sigma0 = 0.3
    cfg = replace(cfg, config_hash=config_hash_from_dict({
        "base_config_hash": cfg.config_hash,
        "protocol_version": PROTOCOL_VERSION,
        "experiment": "e05_hard_oracle_pilot",
        "methods": list(args.methods),
        "cma_evals_per_round": cma_evals,
        "cma_sigma0": cma_sigma0,
        "e05_knobs": {
            "step_size": e05_kn.step_size,
            "noise_std": e05_kn.noise_std,
            "scales_plan": [list(x) for x in e05_kn.scales_plan],
        },
    }))
    ckh = cal_knobs_hash(knobs0)
    scale_h = shared.scale_hash or e02_scale_hash(shared.scale_file)
    bh = workspace_bounds_hash("ebm")
    blob = load_json(Path(args.tasks))
    cohort_hash = blob.get("cohort_hash")
    want = load_nested_validate_ids(Path(args.task_manifest), "e05")
    by_id = {t["task_id"]: t for t in list(blob.get("calibration", [])) + list(blob.get("test", []))}
    full_list = [by_id[i] for i in want]
    indexed = indexed_task_slice(full_list, args.task_start, args.task_end)
    methods = list(args.methods)
    for m in methods:
        if m not in E05_PILOT_METHODS:
            raise ValueError(m)
    seeds = list(cfg.proposal.seeds)[: max(1, int(args.n_seeds))]
    seed0 = int(cfg.seed if args.seed is None else args.seed)
    write_json(out_dir / "pilot_manifest.json", {
        "protocol_version": PROTOCOL_VERSION,
        "experiment": "e05",
        "config": str(args.config),
        "config_hash": cfg.config_hash,
        "cal_knobs_hash": ckh,
        "e02_scale_hash": scale_h,
        "bounds_hash": bh,
        "cohort_hash": cohort_hash,
        "e05_knobs": {
            "step_size": e05_kn.step_size,
            "noise_std": e05_kn.noise_std,
            "scales_plan": [list(x) for x in e05_kn.scales_plan],
        },
        "sigma0_e05_formula": "0.3 * rms_scale * sqrt(sum n_i s_i^2 / 10)",
        "cma_evals_per_round": cma_evals,
        "validate_task_ids": want,
        "methods": methods,
        "seeds": seeds,
        "soft_hard_prefixes": list(SOFT_HARD_PREFIXES),
        "hard_anytime_prefixes": list(HARD_ANYTIME_PREFIXES),
    })
    if args.finalize_only:
        rows = load_jsonl_rows(out_dir / "e05_pilot_rows.jsonl", config_hash=cfg.config_hash)
        _write_summary(out_dir, rows, methods)
        return

    env = load_wrs_env(cfg, need_grasp_only=True)
    ckpt = JsonlResume(
        out_dir / "e05_pilot_rows.jsonl",
        ("task_id", "method", "seed"),
        config_hash=cfg.config_hash, resume=bool(args.resume),
        cohort_hash=cohort_hash, cal_knobs_hash=ckh,
        e02_scale_hash=scale_h, bounds_hash=bh,
    )
    for global_ti, spec in indexed:
        tid = spec["task_id"]
        payload_tid = spec.get("pool_task_id") or tid
        ref_se2 = np.asarray(spec["reference_se2"], dtype=np.float64)
        ctrl_exact = task_ctrl(spec)
        for method in methods:
            for seed in seeds:
                if ckpt.has(tid, method, seed):
                    continue
                print(f"[e05_pilot] {tid} {method} seed={seed}", flush=True)
                prep_method = (
                    "j_esdp_union_mask"
                    if method == "cma_es_hard_repair_oracle"
                    else method
                )
                prepared = _prepare_method_context(
                    env, cfg, tid, payload_tid, prep_method, ref_se2, ctrl_exact, shared.scale_file,
                )
                sb = protocol_seed(seed0, seed, global_ti)
                if method == "cma_es_hard_repair_oracle":
                    out = _hard_oracle_trial(env, prepared, sb, e05_kn)
                else:
                    out = _soft_trial(
                        env, prepared, method, sb, e05_kn, cma_evals, cma_sigma0,
                    )
                initial_se2 = out["initial_se2"] if out["initial_se2"] is not None else ref_se2
                final_se2 = (
                    out["selected_se2"]
                    if out["recovered"] and out["selected_se2"] is not None
                    else initial_se2
                )
                traj = _save_trajectory_pair(
                    out_dir, "calibration", tid, method, int(seed), initial_se2, final_se2,
                )
                n0 = int(len((out.get("initial_anatomy") or {}).get("broken_segments") or ()))
                side_rel = Path("candidates") / "calibration" / tid / f"{method}_seed{seed}.json"
                write_json(out_dir / side_rel, {
                    "checkpoints": out["checkpoints"],
                    "anytime": out["anytime"],
                    "candidates_hard": out.get("candidates_hard") or [],
                    "sigma0": out["sigma0"],
                    "rms_scale": out["rms_scale"],
                    "first_pass_call": out["first_pass_call"],
                })
                ckpt.commit(annotate_row({
                    "experiment_id": "e05_hard_oracle_pilot",
                    "task_id": tid, "pool_task_id": payload_tid,
                    "split": "calibration", "seed": seed, "method": method,
                    "initial_hard_pass": False,
                    "final_hard_pass": bool(out["recovered"]),
                    "final_c_star": out["c_star"],
                    "final_n_regrasp": out["n_rg"],
                    "final_n_switch": out["n_sw"],
                    "final_j_shgdp": out["j_shgdp"],
                    "j_dev": out["j_dev"],
                    "runtime_proposal": out["runtime"],
                    "num_hgdp_calls": out["n_hgdp"],
                    "num_proposal_hard": out["n_proposal_hard"],
                    "num_proposals": out["n_proposals"],
                    "n_rounds": out["n_rounds"],
                    "first_pass_call": out["first_pass_call"],
                    "zero_release": bool(
                        out["recovered"] and out["c_star"] is not None and float(out["c_star"]) == 0.0
                    ),
                    "self_intersects": bool(out["self_intersects"]),
                    "n_broken_segments_0": n0,
                    "trajectory_file": traj,
                    "candidate_file": side_rel.as_posix(),
                    "protocol_version": PROTOCOL_VERSION,
                    "sigma0": out["sigma0"],
                    "rms_scale": out["rms_scale"],
                    "n_all_inf_generations": out["n_all_inf_generations"],
                    "checkpoints": out["checkpoints"],
                    "anytime": out["anytime"],
                    "failure_reason": out.get("failure_reason"),
                    "parent_id": spec.get("parent_id"),
                    "cohort_hash": cohort_hash,
                    "cal_knobs_hash": ckh,
                    "e02_scale_hash": scale_h,
                    "bounds_hash": bh,
                    "scales_plan": [list(x) for x in e05_kn.scales_plan],
                }, config_hash=cfg.config_hash))
    rows = load_jsonl_rows(out_dir / "e05_pilot_rows.jsonl", config_hash=cfg.config_hash)
    _write_summary(out_dir, rows, methods)
    print(f"[e05_pilot] done rows={len(rows)}", flush=True)


def _write_summary(out_dir: Path, rows: list[dict], methods: list[str]):
    by_m = {}
    for m in methods:
        sub = [r for r in rows if r["method"] == m]
        by_m[m] = {
            "n": len(sub),
            "R_trial": float(np.mean([bool(r.get("final_hard_pass")) for r in sub])) if sub else 0.0,
            "R_trial_at_10": float(np.mean([
                bool((r.get("checkpoints") or {}).get("10", {}).get("recovered"))
                for r in sub
            ])) if sub else 0.0,
            "mean_first_pass": float(np.mean([
                r["first_pass_call"] for r in sub if r.get("first_pass_call") is not None
            ])) if any(r.get("first_pass_call") is not None for r in sub) else None,
            "mean_runtime": float(np.mean([r.get("runtime_proposal") or 0.0 for r in sub])) if sub else 0.0,
        }
    write_json(out_dir / "e05_pilot_summary.json", {"by_method": by_m, "protocol_version": PROTOCOL_VERSION})
    write_parquet(out_dir / "e05_pilot_rows.parquet", rows)
    write_csv(out_dir / "e05_pilot_rows.csv", rows)


if __name__ == "__main__":
    main()
