"""E1: Prior / release-level anatomy + multiplicity stress test."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from new_experiment.common.config import load_config
from new_experiment.common.resume import JsonlResume
from new_experiment.common.results_io import (
    annotate_row,
    load_json,
    load_pool_tasks,
    write_csv,
    write_json,
    write_parquet,
)
from new_experiment.common.schema import RESULT_COLUMNS
from new_experiment.core.hgdp_spectrum import s_h_from_log_w
from new_experiment.core.mask_cache import load_mask_entry
from new_experiment.core.mode_index import ModeIndex
from new_experiment.core.transition_prior import (
    ReleaseLayerPrior,
    k_max_for_mass_coverage,
    layer_probabilities,
    num_release_layers,
    prior_lambdas,
)
from new_experiment.paths import NEW_EXPERIMENT_ROOT, ensure_pythonpath

E01_EXTRA_COLUMNS = (
    "candidate_id",
    "posterior_n_rg",
    "posterior_n_sw",
    "prior_expected_release",
    "k_max_999",
    "truncated_mass",
    "s_h",
    "q_rs_mean",
    "q_rs_max",
)
E01_COLUMNS = RESULT_COLUMNS + E01_EXTRA_COLUMNS


def _parse():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(NEW_EXPERIMENT_ROOT / "configs" / "experiment_e01_e03.yaml"))
    p.add_argument("--pool-dir", default=None)
    p.add_argument("--output", default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    return p.parse_args()


def _pool_prov(pool_dir: Path) -> dict:
    p = pool_dir / "pool_provenance.json"
    if not p.is_file():
        raise RuntimeError(f"missing {p}; run assert_pool_provenance --write first")
    return load_json(p)


def _override_targets(prior: ReleaseLayerPrior, *, n_rg: int, n_sw: int) -> ReleaseLayerPrior:
    n_rel = int(n_rg) + int(n_sw)
    return ReleaseLayerPrior(
        Lambda=prior.Lambda,
        lambda_rg=prior.lambda_rg,
        lambda_sw=prior.lambda_sw,
        num_release_layers=prior.num_release_layers,
        p_stay=prior.p_stay,
        p_rel=prior.p_rel,
        p_rg=prior.p_rg,
        p_sw=prior.p_sw,
        n_rg=int(n_rg),
        n_sw=int(n_sw),
        n_rel=n_rel,
    )


def _class_mass(s_h_rs: np.ndarray) -> dict[str, float]:
    """Mass attributed to stay / switch / regrasp action counts."""
    tot = float(s_h_rs.sum()) + 1e-300
    stay = float(s_h_rs[0, 0]) / tot
    sw = float(s_h_rs[0, 1:].sum()) / tot if s_h_rs.shape[1] > 1 else 0.0
    rg = float(s_h_rs[1:, :].sum()) / tot if s_h_rs.shape[0] > 1 else 0.0
    return {"stay": stay, "sw": sw, "rg": rg}


def _expected_r(weight_rs: np.ndarray) -> float:
    """Expected regrasp count under non-negative ``weight_rs``."""
    tot = float(weight_rs.sum()) + 1e-300
    er = 0.0
    for r in range(weight_rs.shape[0]):
        for s in range(weight_rs.shape[1]):
            er += r * float(weight_rs[r, s])
    return er / tot


def _naive_exp_weights(log_w: np.ndarray, mu_rg: float, mu_sw: float, t: float = 0.5) -> np.ndarray:
    """Unnormalized per-(r,s) exponential weight: exp(log W - C/t)."""
    mass = np.zeros_like(log_w, dtype=np.float64)
    for r in range(log_w.shape[0]):
        for s in range(log_w.shape[1]):
            lw = float(log_w[r, s])
            if not math.isfinite(lw):
                continue
            c = mu_rg * r + mu_sw * s
            mass[r, s] = math.exp(lw - c / t)
    return mass


def _naive_exp_mass(log_w: np.ndarray, mu_rg: float, mu_sw: float, t: float = 0.5) -> dict[str, float]:
    """Unnormalized per-path exponential weight: sum_z exp(-C(z)/t) V(z)."""
    return _class_mass(_naive_exp_weights(log_w, mu_rg, mu_sw, t))


def _uniform_weights(log_w: np.ndarray) -> np.ndarray:
    mass = np.zeros_like(log_w, dtype=np.float64)
    for r in range(log_w.shape[0]):
        for s in range(log_w.shape[1]):
            lw = float(log_w[r, s])
            if math.isfinite(lw):
                mass[r, s] = math.exp(lw)
    return mass


def _uniform_path_mass(log_w: np.ndarray) -> dict[str, float]:
    return _class_mass(_uniform_weights(log_w))


def _scale_log_w_regrasp_dup(log_w: np.ndarray, dup: int) -> np.ndarray:
    """Recompute ``log W`` after ``dup``-fold duplication of every regrasp target.

    Each original hard-valid path with ``r`` regrasps expands into ``dup**r``
    labeled paths (choose which copy at each regrasp step), so
    ``W'_{r,s} = dup**r * W_{r,s}``. Pair with ``n_rg' = dup * n_rg`` so that
    class-normalized ``(p_rg/n_rg)^r * W`` cancels exactly.
    """
    out = np.array(log_w, dtype=np.float64, copy=True)
    if int(dup) == 1:
        return out
    log_d = math.log(float(dup))
    for r in range(1, out.shape[0]):
        for s in range(out.shape[1]):
            lw = float(out[r, s])
            if math.isfinite(lw):
                out[r, s] = lw + r * log_d
    return out


def main():
    ensure_pythonpath()
    args = _parse()
    cfg = load_config(args.config)
    pool_dir = Path(args.pool_dir) if args.pool_dir else NEW_EXPERIMENT_ROOT / "datasets" / "cache" / "common_pool"
    out_dir = Path(args.output) if args.output else NEW_EXPERIMENT_ROOT / "experiments" / "e01_prior_anatomy" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = load_pool_tasks(pool_dir)
    prov = _pool_prov(pool_dir)
    pool_hash = prov["pool_provenance_hash"]
    lambdas = [float(x) for x in cfg.e1.get("lambda_sweep", [0.25])]
    mass_cut = float(cfg.e1.get("mass_cutoff", 0.999))
    dup_factors = [int(x) for x in cfg.e1.get("dup_factors", [1, 2, 4, 8])]
    ckpt = JsonlResume(
        out_dir / "e01_rows.jsonl",
        ("candidate_id", "method"),
        config_hash=cfg.config_hash,
        resume=bool(args.resume),
        cohort_hash=pool_hash,
    )
    stress_ckpt = JsonlResume(
        out_dir / "e01_multiplicity.jsonl",
        ("candidate_id", "dup_factor"),
        config_hash=cfg.config_hash,
        resume=bool(args.resume),
        cohort_hash=pool_hash,
    )

    n_hard_pass = 0
    for task in tasks:
        tid = task["task_id"]
        for cand in task["candidates"]:
            if not cand["hard_pass"]:
                continue
            n_hard_pass += 1
            cid = cand["candidate_id"]
            pending_lams = [lam for lam in lambdas if not ckpt.has(cid, f"lambda_{lam}")]
            pending_dups = [d for d in dup_factors if not stress_ckpt.has(cid, d)]
            if not pending_lams and not pending_dups:
                continue
            entry = load_mask_entry(Path(cand["mask_path"]))
            log_w = entry["log_w_rs"]
            n_wp = entry["se2"].shape[0]
            mode_index = ModeIndex(num_grasps=len(entry["grasp_ids"]), num_families=8)
            U = mode_index.num_modes
            m = num_release_layers(n_wp)
            for lam in pending_lams:
                lam_rg, lam_sw = prior_lambdas(lam)
                prior = layer_probabilities(lam_rg, lam_sw, mode_index, m)
                score = s_h_from_log_w(log_w, prior, U)
                j = float("inf") if not math.isfinite(score.log_s_h) else -score.log_s_h
                mass = score.s_h_rs
                tot = float(mass.sum()) + 1e-300
                exp_r = float(sum(r * mass[r, s] for r in range(mass.shape[0]) for s in range(mass.shape[1])) / tot)
                exp_s = float(sum(s * mass[r, s] for r in range(mass.shape[0]) for s in range(mass.shape[1])) / tot)
                kmax = k_max_for_mass_coverage(prior, mass_threshold=mass_cut)
                prior_exp = float(prior.p_rg + prior.p_sw) * m
                q_finite = score.q_rs[np.isfinite(score.q_rs)]
                ckpt.commit(annotate_row({
                    "experiment_id": "e01",
                    "object_id": "bottle",
                    "task_id": tid,
                    "split": "common_pool",
                    "seed": cfg.seed if args.seed is None else args.seed,
                    "method": f"lambda_{lam}",
                    "lambda_gen": lam,
                    "lambda_eval": lam,
                    "initial_hard_pass": True,
                    "final_hard_pass": True,
                    "initial_j_shgdp": j,
                    "final_j_shgdp": j,
                    "initial_n_regrasp": cand.get("n_rg_star"),
                    "initial_n_switch": cand.get("n_sw_star"),
                    "failure_reason": None,
                }, config_hash=cfg.config_hash, protocol_version=cfg.protocol_version) | {
                    "posterior_n_rg": exp_r,
                    "posterior_n_sw": exp_s,
                    "prior_expected_release": prior_exp,
                    "k_max_999": kmax,
                    "truncated_mass": score.truncated_mass,
                    "s_h": float(math.exp(score.log_s_h)) if math.isfinite(score.log_s_h) else 0.0,
                    "q_rs_mean": float(np.mean(q_finite)) if q_finite.size else None,
                    "q_rs_max": float(np.max(q_finite)) if q_finite.size else None,
                    "candidate_id": cid,
                    "cohort_hash": pool_hash,
                })

            if not pending_dups:
                continue
            # Multiplicity stress test at Lambda_eval (offline).
            lam_rg, lam_sw = prior_lambdas(cfg.graph.lambda_eval)
            base_prior = layer_probabilities(lam_rg, lam_sw, mode_index, m)
            base_score = s_h_from_log_w(log_w, base_prior, U)
            base_mass = _class_mass(base_score.s_h_rs)
            base_j = (
                float("inf") if not math.isfinite(base_score.log_s_h)
                else -base_score.log_s_h
            )
            naive_base_w = _naive_exp_weights(log_w, cfg.graph.mu_regrasp, cfg.graph.mu_switch)
            naive_base = _class_mass(naive_base_w)
            naive_er_base = _expected_r(naive_base_w)
            uniform_base_w = _uniform_weights(log_w)
            uniform_base = _class_mass(uniform_base_w)
            uniform_er_base = _expected_r(uniform_base_w)
            for dup in pending_dups:
                # Duplicate regrasp targets AND recompute W (W' = dup^r W),
                # then raise n_rg accordingly. Class-norm should be invariant;
                # naive/uniform path weights should drift (E[r] grows with dup).
                log_w_dup = _scale_log_w_regrasp_dup(log_w, dup)
                prior_dup = _override_targets(
                    base_prior, n_rg=max(1, base_prior.n_rg * dup), n_sw=base_prior.n_sw,
                )
                score_dup = s_h_from_log_w(log_w_dup, prior_dup, U)
                mass_dup = _class_mass(score_dup.s_h_rs)
                j_dup = (
                    float("inf") if not math.isfinite(score_dup.log_s_h)
                    else -score_dup.log_s_h
                )
                naive_w = _naive_exp_weights(log_w_dup, cfg.graph.mu_regrasp, cfg.graph.mu_switch)
                naive = _class_mass(naive_w)
                naive_er = _expected_r(naive_w)
                uniform_w = _uniform_weights(log_w_dup)
                uniform = _class_mass(uniform_w)
                uniform_er = _expected_r(uniform_w)
                stress_ckpt.commit({
                    "task_id": tid,
                    "candidate_id": cid,
                    "dup_factor": dup,
                    "config_hash": cfg.config_hash,
                    "cohort_hash": pool_hash,
                    "class_norm_rg_mass": mass_dup["rg"],
                    "class_norm_sw_mass": mass_dup["sw"],
                    "class_norm_rg_error": abs(mass_dup["rg"] - base_mass["rg"]),
                    "class_norm_j": j_dup,
                    "base_j": base_j,
                    "naive_rg_mass": naive["rg"],
                    # vs class-norm baseline (naive is typically already ~1 from path count)
                    "naive_rg_error": abs(naive["rg"] - base_mass["rg"]),
                    "naive_er": naive_er,
                    "naive_er_drift": abs(naive_er - naive_er_base),
                    "uniform_rg_mass": uniform["rg"],
                    "uniform_rg_error": abs(uniform["rg"] - base_mass["rg"]),
                    "uniform_er": uniform_er,
                    "uniform_er_drift": abs(uniform_er - uniform_er_base),
                })

    rows = ckpt.rows
    stress_rows = stress_ckpt.rows
    task_scores: dict[str, dict[float, list[float]]] = {
        tid: {lam: [] for lam in lambdas} for tid in {r["task_id"] for r in rows}
    }
    for r in rows:
        lam = float(r["lambda_eval"])
        j = r["initial_j_shgdp"]
        if lam in task_scores.get(r["task_id"], {}):
            task_scores[r["task_id"]][lam].append(float(j) if j is not None else float("inf"))

    corr_rows = []
    for tid, by_lam in task_scores.items():
        base_lam = 0.25 if 0.25 in by_lam else next(iter(by_lam), None)
        base = by_lam.get(base_lam, []) if base_lam is not None else []
        if len(base) < 3:
            continue
        for lam, scores in by_lam.items():
            if len(scores) != len(base):
                continue
            rho = spearmanr(base, scores).correlation
            corr_rows.append({
                "task_id": tid, "lambda": lam,
                "spearman_vs_base": float(rho) if rho == rho else None,
            })

    # Rank stability under duplication for class-normalized prior.
    rank_stab = []
    by_cand: dict[str, dict[int, float]] = {}
    for r in stress_rows:
        by_cand.setdefault(r["candidate_id"], {})[int(r["dup_factor"])] = float(r["class_norm_j"])
    # Group by task
    tid_of = {r["candidate_id"]: r["task_id"] for r in stress_rows}
    tasks_cands: dict[str, list[str]] = {}
    for cid, tid in tid_of.items():
        tasks_cands.setdefault(tid, []).append(cid)
    for tid, cids in tasks_cands.items():
        base_scores = [by_cand[c].get(1) for c in cids]
        if sum(1 for x in base_scores if x is not None and math.isfinite(x)) < 3:
            continue
        for dup in dup_factors:
            scores = [by_cand[c].get(dup) for c in cids]
            if any(x is None or not math.isfinite(x) for x in scores + base_scores):
                continue
            rho = spearmanr(base_scores, scores).correlation
            rank_stab.append({
                "task_id": tid, "dup_factor": dup,
                "spearman_vs_dup1": float(rho) if rho == rho else None,
            })

    write_parquet(out_dir / "e01_rows.parquet", rows, columns=E01_COLUMNS)
    write_csv(out_dir / "e01_rows.csv", rows, columns=E01_COLUMNS)
    write_json(out_dir / "e01_rank_corr.json", corr_rows)
    write_json(out_dir / "e01_multiplicity.json", {
        "rows": stress_rows,
        "rank_stability": rank_stab,
    })
    n_rank_eligible = sum(1 for tid, by_lam in task_scores.items() if len(by_lam.get(1.0) or next(iter(by_lam.values()), [])) >= 3)
    write_json(out_dir / "e01_summary.json", {
        "n_rows": len(rows),
        "n_pool_tasks": len(tasks),
        "n_hard_pass": n_hard_pass,
        "n_rank_eligible_tasks": n_rank_eligible,
        "lambdas": lambdas,
        "dup_factors": dup_factors,
        "config_hash": cfg.config_hash,
        "pool_provenance_hash": pool_hash,
        "mu_regrasp": cfg.graph.mu_regrasp,
        "mu_switch": cfg.graph.mu_switch,
    })
    print(f"[e01] rows={len(rows)} hard_pass={n_hard_pass} rank_tasks={n_rank_eligible} -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
