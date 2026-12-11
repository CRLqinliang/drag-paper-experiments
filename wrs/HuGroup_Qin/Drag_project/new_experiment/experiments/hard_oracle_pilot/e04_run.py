"""E04 hard-oracle pilot: Langevin / CMA-surrogate / hard CMA under B_max."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from new_experiment.common.cal_hash import cal_knobs_hash
from new_experiment.common.cal_knobs import e02_scale_hash, load_cal_knobs, load_shared_cal
from dataclasses import replace

from new_experiment.common.config import config_hash_from_dict, load_config
from new_experiment.common.pool_utils import task_ctrl
from new_experiment.common.resume import JsonlResume, load_jsonl_rows
from new_experiment.common.results_io import annotate_row, load_json, write_csv, write_json, write_parquet
from new_experiment.common.workspace_bounds import assert_se2_in_ebm_domain, bounds_hash as workspace_bounds_hash
from new_experiment.common.wrs_env import load_wrs_env
from new_experiment.core.bspline import resample_once
from new_experiment.core.cmaes_baseline import run_cmaes_hard_oracle_rank, run_cmaes_surrogate_fixed110
from new_experiment.core.mode_index import action_matrix
from new_experiment.core.pareto_utils import ObjectivePoint, select_nsga2
from new_experiment.core.proposal import langevin_search
from new_experiment.core.repair_v2 import _verify_se2
from new_experiment.experiments.cal_joint.e04_pareto_lib import ctrl_fingerprint
from new_experiment.experiments.e04_feasible_refinement.run import (
    _prepare_e04,
    _save_trajectory_pair,
    _score_ctrl,
    indexed_task_slice,
    protocol_seed,
)
from new_experiment.experiments.hard_oracle_pilot import PROTOCOL_VERSION
from new_experiment.experiments.hard_oracle_pilot.common import (
    DEFAULT_LAMBDA_POOL,
    DEFAULT_SPLIT,
    E04_PILOT_METHODS,
    HARD_ANYTIME_PREFIXES,
    anytime_fronts,
    build_front_curve,
    exact_j_dev,
    freeze_bmax_from_lambda_pool,
    load_nested_validate_ids,
    make_dbs_ref,
    project_ctrl_to_bmax,
    verified_from_hard_prefix,
)
from new_experiment.paths import NEW_EXPERIMENT_ROOT, ensure_pythonpath


def _parse():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--config",
        default=str(NEW_EXPERIMENT_ROOT / "configs" / "experiment_calibrated_e04_pareto.yaml"),
    )
    p.add_argument("--tasks", default=str(NEW_EXPERIMENT_ROOT / "datasets" / "cache" / "feasible_costly.json"))
    p.add_argument("--task-manifest", default=str(DEFAULT_SPLIT))
    p.add_argument("--lambda-pool", default=str(DEFAULT_LAMBDA_POOL))
    p.add_argument("--output", default=str(
        NEW_EXPERIMENT_ROOT / "experiments" / "hard_oracle_pilot" / "results_e04"
    ))
    p.add_argument("--methods", nargs="+", default=list(E04_PILOT_METHODS))
    p.add_argument("--n-seeds", type=int, default=3)
    p.add_argument("--task-start", type=int, default=0)
    p.add_argument("--task-end", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--finalize-only", action="store_true")
    p.add_argument("--freeze-bmax-only", action="store_true")
    return p.parse_args()


def _soft_verify_bmax(env, prepared, soft, shortlist_k, b_max):
    h0, tau0 = prepared["h0"], prepared["tau0"]
    c_star0 = prepared["c_star0"]
    rcfg = prepared["rcfg"]
    pts = [
        ObjectivePoint(
            config_id=s["candidate_id"], f1=float(s["j_pr"]), f2=float(s["j_dev"]),
            meta={"fingerprint": s["fingerprint"]},
        )
        for s in soft
    ]
    short = select_nsga2(pts, int(shortlist_k), dedupe=True)
    by_id = {s["candidate_id"]: s for s in soft}
    verified, se2_by_id, ctrl_by_id = [], {}, {}
    h_by_id = {"tau0": h0}
    for p in short:
        s = by_id[p.config_id]
        assert_se2_in_ebm_domain(s["se2"], name=f"short:{p.config_id}")
        h = _verify_se2(
            env.robot, env.obj_cmodel, prepared["grasp_by_id"], prepared["grasp_ids"],
            s["se2"], prepared["pos0"], prepared["rot0"], prepared["mode_index"], rcfg,
        )
        verified.append({
            "candidate_id": p.config_id, "fingerprint": s["fingerprint"],
            "j_pr": float(s["j_pr"]), "j_dev": float(s["j_dev"]),
            "c_star": float(h.c_star), "j_shgdp": float(h.j_shgdp),
            "hard_pass": bool(h.hard_pass),
        })
        se2_by_id[p.config_id] = np.asarray(s["se2"], dtype=np.float64)
        ctrl_by_id[p.config_id] = np.asarray(s["ctrl"], dtype=np.float64)
        h_by_id[p.config_id] = h
    verified.append({
        "candidate_id": "tau0", "fingerprint": ctrl_fingerprint(prepared["ctrl0"].numpy()),
        "j_pr": float("nan"), "j_dev": 0.0, "c_star": float(c_star0),
        "j_shgdp": float(h0.j_shgdp), "hard_pass": bool(h0.hard_pass),
    })
    se2_by_id["tau0"] = np.asarray(tau0.se2, dtype=np.float64)
    ctrl_by_id["tau0"] = np.asarray(prepared["ctrl0"].numpy(), dtype=np.float64)
    curve = build_front_curve(verified, b_max=b_max, c_star0=c_star0, j0=float(h0.j_shgdp))
    sel = curve["selected_at_bmax"]
    if sel is None:
        cid = "tau0"
    else:
        cid = sel["candidate_id"]
    return {
        "se2": se2_by_id[cid],
        "ctrl": ctrl_by_id[cid],
        "hres": h_by_id[cid],
        "c_star": float(h_by_id[cid].c_star),
        "selected_j_dev": 0.0 if cid == "tau0" else float(sel["j_dev"]),
        "n_hard": len(short),
        "verified": verified,
        "curve": curve,
        "selected_id": cid,
    }


def _run_trial(env, cfg, prepared, method, seed, b_max):
    rcfg = prepared["rcfg"]
    knobs = prepared["knobs"]
    ctrl0 = prepared["ctrl0"]
    mask = prepared["interior_mask"]
    h0, tau0 = prepared["h0"], prepared["tau0"]
    c_star0 = prepared["c_star0"]
    dbs = make_dbs_ref(ctrl0.numpy(), degree=rcfg.degree, r_theta=rcfg.r_theta)
    sigma0 = float(knobs.init_scale)
    shortlist_k = int(knobs.shortlist_k)
    soft_evals = int(knobs.num_chains) * (int(knobs.num_gradient_steps) + 1)
    A = action_matrix(prepared["mode_index"], rcfg.mu_rg, rcfg.mu_sw, dtype=torch.float64)
    t0 = time.perf_counter()

    def _proj(ctrl_np):
        out, _, _ = project_ctrl_to_bmax(
            ctrl_np, ctrl0.numpy(), interior_mask=mask, b_max=b_max,
            degree=rcfg.degree, r_theta=rcfg.r_theta, dbs_ref=dbs,
        )
        return out

    if method == "cma_es_hard_oracle":
        def _verify(se2):
            return _verify_se2(
                env.robot, env.obj_cmodel, prepared["grasp_by_id"], prepared["grasp_ids"],
                se2, prepared["pos0"], prepared["rot0"], prepared["mode_index"], rcfg,
            )

        cres = run_cmaes_hard_oracle_rank(
            ctrl0.numpy(), interior_mask=mask, verify_fn=_verify,
            resample_kwargs=rcfg.resample_kwargs, degree=rcfg.degree,
            seed=seed, sigma0=sigma0,
            opt_scale_xy=rcfg.opt_scale_xy, opt_scale_theta=rcfg.opt_scale_theta,
            j_dev_fn=lambda c: exact_j_dev(
                c, ctrl0.numpy(), degree=rcfg.degree, r_theta=rcfg.r_theta, dbs_ref=dbs,
            ),
            ctrl_project_fn=_proj,
            popsize=10, n_generations=11,
        )
        if cres.n_hgdp != 110:
            raise RuntimeError(f"hard oracle n_hgdp={cres.n_hgdp} != 110")
        anytime = anytime_fronts(
            cres.candidates, h0=h0, tau0_j_shgdp=float(h0.j_shgdp),
            c_star0=c_star0, b_max=b_max, prefixes=HARD_ANYTIME_PREFIXES,
        )
        pack10 = anytime["10"]
        sel = pack10["selected"]
        verified = verified_from_hard_prefix(
            cres.candidates, h0=h0, tau0_j_shgdp=float(h0.j_shgdp),
            c_star0=c_star0, n_hard=10,
        )
        if sel is None:
            se2, hres, jdev, cid = tau0.se2, h0, 0.0, "tau0"
        else:
            cid = sel["candidate_id"]
            if cid == "tau0":
                se2, hres, jdev = tau0.se2, h0, 0.0
            else:
                c = next(x for x in cres.candidates if x.candidate_id == cid)
                se2, hres, jdev = c.se2, c.hres, float(c.j_dev)
        dt = time.perf_counter() - t0
        return {
            "se2": se2, "hres": hres, "c_star": float(hres.c_star),
            "selected_j_dev": jdev, "selected_id": cid,
            "runtime": dt, "n_soft": 0, "n_hard": 110,
            "n_hgdp": 1 + 110, "verified": verified, "curve": pack10["curve"],
            "anytime_fronts": anytime, "soft": [],
            "n_all_inf_generations": cres.n_all_inf_generations,
            "sigma0": sigma0, "candidates_hard": [
                {
                    "candidate_id": c.candidate_id, "generation": c.generation, "index": c.index,
                    "j_dev": c.j_dev, "j_shgdp_fitness": c.j_shgdp_fitness, "finite": c.finite,
                    "hard_pass": bool(c.hres.hard_pass), "c_star": float(c.hres.c_star),
                    "j_shgdp": float(c.hres.j_shgdp), "runtime_s": c.runtime_s,
                    "ctrl": c.ctrl.tolist(), "se2": c.se2.tolist(),
                }
                for c in cres.candidates
            ],
        }

    soft = []
    if method == "cma_es_surrogate":
        def _score(ctrl_np):
            ctrl_p = _proj(ctrl_np)
            terms, resampled = _score_ctrl(
                ctrl_p, ctrl0, prepared["cost_fn"], A, prepared["weights"],
                rcfg, mask, prepared["mode_index"],
            )
            return float(terms.j_pr), float(terms.j_dev), np.asarray(resampled.se2), ctrl_p

        # fixed110 score_fn returns (score, j_dev, se2); wrap to keep projected ctrl
        scored = []

        def _score2(ctrl_np):
            j_pr, j_dev, se2, ctrl_p = _score(ctrl_np)
            scored.append(ctrl_p)
            return j_pr, j_dev, se2

        with torch.no_grad():
            cres = run_cmaes_surrogate_fixed110(
                ctrl0.numpy(), interior_mask=mask, score_fn=_score2,
                seed=seed, sigma0=sigma0,
                opt_scale_xy=rcfg.opt_scale_xy, opt_scale_theta=rcfg.opt_scale_theta,
                popsize=10, n_updates=10,
            )
        for c, ctrl_p in zip(cres.candidates, scored):
            soft.append({
                "candidate_id": c.candidate_id, "fingerprint": ctrl_fingerprint(ctrl_p),
                "j_pr": float(c.score), "j_dev": float(c.j_dev),
                "se2": np.asarray(c.se2, dtype=np.float64), "ctrl": ctrl_p,
            })
    elif method == "j_esdp":
        for i in range(int(knobs.num_chains)):
            pr = langevin_search(
                ctrl0, mask, prepared["cost_fn"], A, prepared["weights"],
                num_steps=int(knobs.num_gradient_steps), lr=float(knobs.step_size),
                noise_std=float(knobs.noise_std),
                resample_kwargs=rcfg.resample_kwargs, degree=rcfg.degree,
                seed=seed + i, mode_index=prepared["mode_index"],
                lambda_rg=rcfg.lambda_rg, lambda_sw=rcfg.lambda_sw,
                scales=rcfg.scales,
                opt_scale_xy=rcfg.opt_scale_xy, opt_scale_theta=rcfg.opt_scale_theta,
                init_perturb_std=float(knobs.init_scale),
                anneal_final_frac=float(knobs.noise_anneal_final_frac),
                grad_clip_norm=knobs.grad_clip_norm,
                return_all_states=True, chain_id=i,
                dev_budget=float(b_max), dbs_ref=dbs,
            )
            for st in pr.states:
                ctrl = ctrl0.numpy().copy()
                ctrl[mask] = ctrl0.numpy()[mask] + st.delta.detach().cpu().numpy()
                ctrl = _proj(ctrl)
                tau = resample_once(ctrl, **rcfg.resample_kwargs, degree=rcfg.degree)
                soft.append({
                    "candidate_id": st.candidate_id,
                    "fingerprint": ctrl_fingerprint(ctrl),
                    "j_pr": float(st.j_pr),
                    "j_dev": exact_j_dev(
                        ctrl, ctrl0.numpy(), degree=rcfg.degree,
                        r_theta=rcfg.r_theta, dbs_ref=dbs,
                    ),
                    "se2": np.asarray(tau.se2, dtype=np.float64), "ctrl": ctrl,
                })
    else:
        raise ValueError(method)

    if len(soft) != soft_evals:
        raise RuntimeError(f"{method}: soft {len(soft)} != {soft_evals}")
    pack = _soft_verify_bmax(env, prepared, soft, shortlist_k, b_max)
    dt = time.perf_counter() - t0
    return {
        "se2": pack["se2"], "hres": pack["hres"], "c_star": pack["c_star"],
        "selected_j_dev": pack["selected_j_dev"], "selected_id": pack["selected_id"],
        "runtime": dt, "n_soft": len(soft), "n_hard": pack["n_hard"],
        "n_hgdp": 1 + pack["n_hard"], "verified": pack["verified"],
        "curve": pack["curve"], "anytime_fronts": {"10": {
            "n_hard": pack["n_hard"], "curve": pack["curve"],
            "mean_R0_over_B": float(np.mean(pack["curve"]["R0"])) if pack["curve"]["R0"] else 0.0,
            "selected": pack["curve"]["selected_at_bmax"],
        }},
        "soft": [
            {"candidate_id": s["candidate_id"], "j_pr": s["j_pr"], "j_dev": s["j_dev"],
             "fingerprint": s["fingerprint"]}
            for s in soft
        ],
        "n_all_inf_generations": None, "sigma0": sigma0, "candidates_hard": [],
    }


def main():
    ensure_pythonpath()
    args = _parse()
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    bmax = freeze_bmax_from_lambda_pool(
        Path(args.lambda_pool), out_path=out_dir / "bmax_manifest.json",
    )
    if args.freeze_bmax_only:
        print(f"[e04_pilot] B_max={bmax['b_max']}", flush=True)
        return

    cfg_path = Path(args.config)
    if not cfg_path.is_file():
        raise RuntimeError(f"missing E04 freeze config: {cfg_path}")
    cfg = load_config(cfg_path)
    cfg = replace(cfg, config_hash=config_hash_from_dict({
        "base_config_hash": cfg.config_hash,
        "protocol_version": PROTOCOL_VERSION,
        "b_max": bmax["b_max"],
        "pool_hash": bmax["pool_hash"],
        "methods": list(args.methods),
    }))
    shared = load_shared_cal(cfg)
    knobs = load_cal_knobs(cfg, experiment="e04")
    ckh = cal_knobs_hash(knobs)
    scale_h = shared.scale_hash or e02_scale_hash(shared.scale_file)
    bh = workspace_bounds_hash("ebm")
    blob = load_json(Path(args.tasks))
    cohort_hash = blob.get("cohort_hash")
    want = load_nested_validate_ids(Path(args.task_manifest), "e04")
    by_id = {t["task_id"]: t for t in list(blob.get("calibration", [])) + list(blob.get("test", []))}
    full_list = [by_id[i] for i in want]
    indexed = indexed_task_slice(full_list, args.task_start, args.task_end)
    methods = list(args.methods)
    for m in methods:
        if m not in E04_PILOT_METHODS:
            raise ValueError(m)
    seeds = list(cfg.proposal.seeds)[: max(1, int(args.n_seeds))]
    seed0 = int(cfg.seed if args.seed is None else args.seed)
    write_json(out_dir / "pilot_manifest.json", {
        "protocol_version": PROTOCOL_VERSION,
        "experiment": "e04",
        "config": str(cfg_path),
        "config_hash": cfg.config_hash,
        "cal_knobs_hash": ckh,
        "e02_scale_hash": scale_h,
        "bounds_hash": bh,
        "cohort_hash": cohort_hash,
        "bmax": bmax,
        "e04_knobs": {
            "step_size": knobs.step_size, "init_scale": knobs.init_scale,
            "noise_std": knobs.noise_std, "lambda_pos": knobs.lambda_pos,
            "shortlist_k": knobs.shortlist_k,
        },
        "validate_task_ids": want,
        "methods": methods,
        "seeds": seeds,
    })

    if args.finalize_only:
        rows = load_jsonl_rows(out_dir / "e04_pilot_rows.jsonl", config_hash=cfg.config_hash)
        _write_summary(out_dir, rows, methods)
        return

    env = load_wrs_env(cfg, need_grasp_only=True)
    ckpt = JsonlResume(
        out_dir / "e04_pilot_rows.jsonl",
        ("task_id", "method", "seed"),
        config_hash=cfg.config_hash, resume=bool(args.resume),
        cohort_hash=cohort_hash, cal_knobs_hash=ckh,
        e02_scale_hash=scale_h, bounds_hash=bh,
    )
    for global_ti, spec in indexed:
        tid = spec["task_id"]
        payload_tid = spec.get("pool_task_id") or tid
        se2_ref = np.asarray(spec["reference_se2"], dtype=np.float64)
        ctrl_exact = task_ctrl(spec)
        for method in methods:
            for seed in seeds:
                if ckpt.has(tid, method, seed):
                    continue
                print(f"[e04_pilot] {tid} {method} seed={seed}", flush=True)
                prep_method = "j_esdp" if method == "cma_es_hard_oracle" else method
                prepared = _prepare_e04(
                    env, cfg, payload_tid, se2_ref, prep_method, ctrl_exact, shared.scale_file,
                )
                out = _run_trial(
                    env, cfg, prepared, method,
                    protocol_seed(seed0, seed, global_ti), float(bmax["b_max"]),
                )
                h = out["hres"]
                traj = _save_trajectory_pair(
                    out_dir, "calibration", tid, method, int(seed),
                    prepared["tau0"].se2, out["se2"],
                )
                side = {
                    "verified": out["verified"], "soft": out["soft"], "curve": out["curve"],
                    "anytime_fronts": out["anytime_fronts"],
                    "candidates_hard": out["candidates_hard"],
                    "b_max": float(bmax["b_max"]), "selected_id": out["selected_id"],
                }
                side_rel = Path("candidates") / "calibration" / tid / f"{method}_seed{seed}.json"
                write_json(out_dir / side_rel, side)
                ckpt.commit(annotate_row({
                    "experiment_id": "e04_hard_oracle_pilot",
                    "task_id": tid, "pool_task_id": payload_tid,
                    "split": "calibration", "seed": seed, "method": method,
                    "initial_hard_pass": bool(prepared["h0"].hard_pass),
                    "final_hard_pass": bool(h.hard_pass),
                    "initial_c_star": float(prepared["c_star0"]),
                    "final_c_star": float(out["c_star"]),
                    "final_j_shgdp": float(h.j_shgdp),
                    "j_dev": out["selected_j_dev"],
                    "runtime_proposal": out["runtime"],
                    "num_hgdp_calls": out["n_hgdp"],
                    "n_soft": out["n_soft"], "n_hard": out["n_hard"],
                    "zero_release": bool(h.hard_pass and float(out["c_star"]) == 0.0),
                    "mean_R0_over_B": float(np.mean(out["curve"]["R0"])) if out["curve"]["R0"] else 0.0,
                    "trajectory_file": traj,
                    "candidate_file": side_rel.as_posix(),
                    "protocol_version": PROTOCOL_VERSION,
                    "sigma0": out["sigma0"],
                    "n_all_inf_generations": out["n_all_inf_generations"],
                    "b_max": float(bmax["b_max"]),
                    "parent_id": spec.get("parent_id"),
                    "cohort_hash": cohort_hash,
                    "cal_knobs_hash": ckh,
                    "e02_scale_hash": scale_h,
                    "bounds_hash": bh,
                }, config_hash=cfg.config_hash))
    rows = load_jsonl_rows(out_dir / "e04_pilot_rows.jsonl", config_hash=cfg.config_hash)
    _write_summary(out_dir, rows, methods)
    print(f"[e04_pilot] done rows={len(rows)} B_max={bmax['b_max']}", flush=True)


def _write_summary(out_dir: Path, rows: list[dict], methods: list[str]):
    by_m = {}
    for m in methods:
        sub = [r for r in rows if r["method"] == m]
        by_m[m] = {
            "n": len(sub),
            "mean_R0_over_B": float(np.mean([r.get("mean_R0_over_B") or 0.0 for r in sub])) if sub else 0.0,
            "zero_release": float(np.mean([bool(r.get("zero_release")) for r in sub])) if sub else 0.0,
            "mean_runtime": float(np.mean([r.get("runtime_proposal") or 0.0 for r in sub])) if sub else 0.0,
        }
    write_json(out_dir / "e04_pilot_summary.json", {"by_method": by_m, "protocol_version": PROTOCOL_VERSION})
    write_parquet(out_dir / "e04_pilot_rows.parquet", rows)
    write_csv(out_dir / "e04_pilot_rows.csv", rows)


if __name__ == "__main__":
    main()
