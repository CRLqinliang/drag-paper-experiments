"""Run SoftDP vs HG-DP gap validation (local / ranking / leakage / edge oracle).

Usage:
  cd Drag_project
  PYTHONPATH=. python -m new_experiment.experiments.e02_surrogate_gap_validation.run
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch

from experiment.pipelines.core.family_softdp import compute_family_aware_energy_matrix
from new_experiment.common.config import load_config
from new_experiment.common.pool_utils import make_repair_config
from new_experiment.common.resume import JsonlResume
from new_experiment.common.results_io import load_json, load_pool_tasks, write_json
from new_experiment.common.wrs_env import load_wrs_env, task_payload
from new_experiment.core.ebm_cost import mode_cost, mode_probability
from new_experiment.core.mask_cache import load_mask_entry
from new_experiment.core.mode_index import ModeIndex
from new_experiment.core.softdp import (
    bottleneck_term,
    local_cost_normalized,
    pointwise_term,
    pose_score,
    two_stage_softdp_fast,
    two_stage_softdp_fast_hard_masked,
)
from new_experiment.experiments.e02_surrogate_gap_validation.metrics import (
    auroc_ap,
    bootstrap_mean_ci,
    ece,
    f1_at_threshold,
    rank_corr,
    topk_hard_pass_recall,
)
from new_experiment.paths import NEW_EXPERIMENT_ROOT, ensure_pythonpath

DEFAULT_POOL = NEW_EXPERIMENT_ROOT / "datasets" / "cache" / "gap_validation_pool"
DEFAULT_OUT = NEW_EXPERIMENT_ROOT / "experiments" / "e02_surrogate_gap_validation" / "results"


def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(NEW_EXPERIMENT_ROOT / "configs" / "experiment_gap_validation.yaml"))
    p.add_argument("--pool-dir", default=str(DEFAULT_POOL))
    p.add_argument("--output", default=str(DEFAULT_OUT))
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--exact-limit-n", type=int, default=8, help="candidates for zero-cost exact-limit check")
    return p.parse_args()


def _energy_and_prob(env, grasp_ids, pos0, rot0, se2: np.ndarray):
    grasps_norm = env.fa_rt.normalize_grasps_raw(env.grasp_feat_cpu[list(grasp_ids)])
    se2_t = torch.as_tensor(se2, dtype=pos0.dtype)
    L = se2_t.shape[0]
    E = compute_family_aware_energy_matrix(
        env.fa_rt, se2_t, list(range(L)), env.grasp_feat_cpu, grasp_ids, pos0, rot0,
        grasps_precomputed=grasps_norm, grasps_already_normalized=True,
    )
    E_flat = E.reshape(L, -1)
    P = mode_probability(E_flat, env.h_e, env.t_e)
    C = mode_cost(E_flat, env.h_e, env.t_e)
    return E_flat.detach().cpu().numpy(), P.detach().cpu().numpy(), C.detach().cpu().numpy()


def _score_variants(c: np.ndarray, valid: np.ndarray, drag: np.ndarray, mode_index: ModeIndex, rcfg) -> dict:
    c_t = torch.as_tensor(c, dtype=torch.float64)
    c_bar = local_cost_normalized(c_t, c_t.shape[0])
    q = pose_score(c_t, 1.0)
    j_pos = pointwise_term(q)
    j_btl = bottleneck_term(q, 1.0)
    valid_t = torch.as_tensor(valid, dtype=torch.bool)
    drag_t = torch.as_tensor(drag, dtype=torch.bool)
    j_base, _ = two_stage_softdp_fast(
        c_bar, mode_index, rcfg.lambda_rg, rcfg.lambda_sw, 1.0,
    )
    # Node-only: keep drag edges open (ones), apply node mask.
    drag_open = torch.ones_like(drag_t)
    j_node, _ = two_stage_softdp_fast_hard_masked(
        c_bar, mode_index, rcfg.lambda_rg, rcfg.lambda_sw, 1.0,
        valid=valid_t, drag_valid=drag_open, edge_fail_only=False,
    )
    j_full, _ = two_stage_softdp_fast_hard_masked(
        c_bar, mode_index, rcfg.lambda_rg, rcfg.lambda_sw, 1.0,
        valid=valid_t, drag_valid=drag_t, edge_fail_only=False,
    )
    # Exact-limit path: zero local costs + full hard masks.
    zeros = torch.zeros_like(c_bar)
    j_zero, _ = two_stage_softdp_fast_hard_masked(
        zeros, mode_index, rcfg.lambda_rg, rcfg.lambda_sw, 1.0,
        valid=valid_t, drag_valid=drag_t, edge_fail_only=False,
    )
    return {
        "j_esdp": float(j_base.item()),
        "j_pos": float(j_pos.item()),
        "j_btl": float(j_btl.item()),
        "j_esdp_node": float(j_node.item()),
        "j_esdp_edge": float(j_full.item()),
        "j_zero_mask": float(j_zero.item()),
    }


def _frozen_sigmas(calib_rows: list[dict]) -> dict[str, float]:
    vals = {"j_esdp": [], "j_pos": [], "j_btl": []}
    for row in calib_rows:
        for k in vals:
            v = float(row.get(k, float("nan")))
            if math.isfinite(v):
                vals[k].append(v)
    return {k: float(np.std(v) + 1e-9) if v else 1.0 for k, v in vals.items()}


def _macro_rank(rows: list[dict], key: str, stratum: str) -> dict:
    rhos, kappas = [], []
    for r in rows:
        st = r["strata"].get(stratum) or {}
        m = (st.get("methods") or {}).get(key) or {}
        if math.isfinite(float(m.get("rho", float("nan")))):
            rhos.append(float(m["rho"]))
        if math.isfinite(float(m.get("kappa", float("nan")))):
            kappas.append(float(m["kappa"]))
    return {
        "rho": bootstrap_mean_ci(rhos),
        "kappa": bootstrap_mean_ci(kappas),
        "n_tasks": len(rhos),
    }


def main() -> None:
    ensure_pythonpath()
    args = _parse()
    cfg = load_config(args.config)
    pool_dir = Path(args.pool_dir)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    split = load_json(pool_dir / "split_manifest.json")
    prov_path = pool_dir / "pool_provenance.json"
    if not prov_path.is_file():
        raise RuntimeError(f"missing {prov_path}; finish build_pool first")
    prov = load_json(prov_path)
    tasks = {t["task_id"]: t for t in load_pool_tasks(pool_dir)}
    cal_ids = [a["task_id"] for a in split["calibration"]]
    test_ids = [a["task_id"] for a in split["test"]]
    missing = [tid for tid in cal_ids + test_ids if tid not in tasks]
    if missing:
        raise RuntimeError(f"incomplete pool, missing {missing[:5]} ... ({len(missing)})")

    calib = [tasks[tid] for tid in cal_ids]
    eval_tasks = [tasks[tid] for tid in test_ids]

    env = load_wrs_env(cfg, need_grasp_only=False)
    rcfg = make_repair_config(cfg)
    ckpt = JsonlResume(
        out_dir / "per_candidate.jsonl",
        ("task_id", "candidate_id"),
        config_hash=cfg.config_hash,
        resume=bool(args.resume),
        cohort_hash=prov["pool_provenance_hash"],
    )

    exact_limit_rows = []
    for task in calib + eval_tasks:
        tid = task["task_id"]
        split_name = "calibration" if tid in set(cal_ids) else "test"
        _, grasp_ids, _, pos0, rot0 = task_payload(env, tid)
        mode_index = ModeIndex(num_grasps=len(grasp_ids), num_families=8)
        for cand in task["candidates"]:
            cid = cand["candidate_id"]
            if ckpt.has(tid, cid):
                continue
            se2 = np.asarray(cand["se2"], dtype=np.float64)
            mask = load_mask_entry(Path(cand["mask_path"]))
            valid = np.asarray(mask["valid"], dtype=bool)
            drag = np.asarray(mask["drag_valid"], dtype=bool)
            _, P, C = _energy_and_prob(env, grasp_ids, pos0, rot0, se2)
            variants = _score_variants(C, valid, drag, mode_index, rcfg)
            cached = float(cand["scores"]["j_esdp"])
            row = {
                "task_id": tid,
                "candidate_id": cid,
                "split": split_name,
                "scale": str((cand.get("meta") or {}).get("scale", "none")),
                "hard_pass": bool(cand["hard_pass"]),
                "c_star": float(cand["c_star"]),
                "j_shgdp": float(cand["j_shgdp"]),
                "j_pos": variants["j_pos"],
                "j_btl": variants["j_btl"],
                "cached_j_pos": float(cand["scores"]["j_pos"]),
                "cached_j_esdp": cached,
                "j_esdp": variants["j_esdp"],
                "j_esdp_parity_abs": abs(cached - variants["j_esdp"]),
                "j_pos_parity_abs": abs(float(cand["scores"]["j_pos"]) - variants["j_pos"]),
                "j_esdp_node": variants["j_esdp_node"],
                "j_esdp_edge": variants["j_esdp_edge"],
                "j_zero_mask": variants["j_zero_mask"],
                "soft_mass": float(math.exp(-variants["j_esdp"])) if math.isfinite(variants["j_esdp"]) else 0.0,
                "n_valid_modes": int(valid.sum()),
                "n_drag": int(drag.sum()),
                "local": {
                    "auroc": None,
                    "ap": None,
                    "f1": None,
                    "ece": None,
                    "n": int(valid.size),
                },
                "config_hash": cfg.config_hash,
                "cohort_hash": prov["pool_provenance_hash"],
            }
            y = valid.ravel().astype(np.float64)
            p = P.ravel().astype(np.float64)
            if y.min() != y.max():
                from sklearn.metrics import average_precision_score, roc_auc_score
                row["local"]["auroc"] = float(roc_auc_score(y, p))
                row["local"]["ap"] = float(average_precision_score(y, p))
                row["local"]["f1"] = f1_at_threshold(p, y, thr=0.5)
                row["local"]["ece"] = ece(p, y)
            ckpt.commit(row)
            if len(exact_limit_rows) < int(args.exact_limit_n):
                exact_limit_rows.append({
                    "task_id": tid,
                    "candidate_id": cid,
                    "hard_pass": bool(cand["hard_pass"]),
                    "j_shgdp": float(cand["j_shgdp"]),
                    "j_zero_mask": variants["j_zero_mask"],
                    "abs_err": (
                        abs(float(cand["j_shgdp"]) - variants["j_zero_mask"])
                        if math.isfinite(float(cand["j_shgdp"])) and math.isfinite(variants["j_zero_mask"])
                        else float("inf")
                    ),
                })

    rows = ckpt.rows
    calib_rows = [r for r in rows if r["split"] == "calibration"]
    test_rows = [r for r in rows if r["split"] == "test"]
    sigmas = _frozen_sigmas(calib_rows)
    write_json(out_dir / "scales.json", {k: {"std": v} for k, v in sigmas.items()})
    for row in rows:
        row["j_pr_pos"] = row["j_esdp"] / sigmas["j_esdp"] + row["j_pos"] / sigmas["j_pos"]
        row["j_pr_btl"] = row["j_esdp"] / sigmas["j_esdp"] + row["j_btl"] / sigmas["j_btl"]
    write_json(out_dir / "per_candidate.json", rows)

    # ---- Gap 1: task-macro local classification ----
    local_by_task: dict[str, list[dict]] = {}
    local_by_scale: dict[str, list[dict]] = {}
    for r in test_rows:
        local_by_task.setdefault(r["task_id"], []).append(r["local"])
        local_by_scale.setdefault(r["scale"], []).append(r["local"])

    def _avg_local(items: list[dict]) -> dict:
        out = {}
        for k in ("auroc", "ap", "f1", "ece"):
            vals = [float(x[k]) for x in items if x.get(k) is not None and math.isfinite(float(x[k]))]
            out[k] = bootstrap_mean_ci(vals)
        return out

    gap1 = {
        "task_macro": _avg_local([
            {
                k: float(np.nanmean([x[k] for x in xs if x.get(k) is not None]))
                for k in ("auroc", "ap", "f1", "ece")
            }
            for xs in local_by_task.values()
        ]),
        "by_scale": {s: _avg_local(xs) for s, xs in sorted(local_by_scale.items())},
        "pooled": _avg_local([r["local"] for r in test_rows]),
    }

    # ---- Gaps 2–4 per task ----
    objective_methods = ("j_esdp", "j_pos", "j_btl", "j_pr_pos", "j_pr_btl")
    oracle_methods = ("j_esdp", "j_esdp_node", "j_esdp_edge")
    methods = tuple(dict.fromkeys(objective_methods + oracle_methods))
    per_task = []
    for tid in test_ids:
        trows = [r for r in test_rows if r["task_id"] == tid]
        j_sh = np.array([r["j_shgdp"] for r in trows], dtype=np.float64)
        hp = np.array([r["hard_pass"] for r in trows], dtype=bool)
        c_star = np.array([r["c_star"] for r in trows], dtype=np.float64)
        entry = {
            "task_id": tid,
            "n": len(trows),
            "n_hp": int(hp.sum()),
            "n_fail": int((~hp).sum()),
            "strata": {},
            "detection": {},
            "leakage": {},
        }
        # Leakage on hard-fail.
        fail = [r for r in trows if not r["hard_pass"]]
        if fail:
            masses = np.array([r["soft_mass"] for r in fail], dtype=np.float64)
            finite = np.array([math.isfinite(r["j_esdp"]) for r in fail], dtype=bool)
            entry["leakage"] = {
                "frac_finite_jesdp": float(finite.mean()),
                "soft_mass_median": float(np.median(masses)),
                "soft_mass_p10": float(np.quantile(masses, 0.1)),
                "soft_mass_p90": float(np.quantile(masses, 0.9)),
                "n_fail": len(fail),
            }
        for stratum, mask in (
            ("pos_cost_hp", hp & (c_star > 0.0) & np.isfinite(j_sh)),
            ("all_hp", hp & np.isfinite(j_sh)),
        ):
            methods_out = {}
            for m in methods:
                scores = np.array([r[m] for r in trows], dtype=np.float64)
                msk = mask & np.isfinite(scores)
                rho, kappa = rank_corr(scores[msk], j_sh[msk])
                auroc, ap = auroc_ap(scores, hp.astype(np.float64))
                s5 = topk_hard_pass_recall(scores, hp, k=5)
                methods_out[m] = {
                    "rho": rho, "kappa": kappa, "n_rank": int(msk.sum()),
                    "auroc": auroc, "ap": ap, "S_5": s5,
                }
            entry["strata"][stratum] = {"methods": methods_out, "n": int(mask.sum())}
        # Detection uses all candidates.
        det = {}
        for m in methods:
            scores = np.array([r[m] for r in trows], dtype=np.float64)
            auroc, ap = auroc_ap(scores, hp.astype(np.float64))
            det[m] = {
                "auroc": auroc,
                "ap": ap,
                "S_5": topk_hard_pass_recall(scores, hp, k=5),
            }
        entry["detection"] = det
        per_task.append(entry)

    write_json(out_dir / "per_task.json", per_task)

    def _macro_det(method: str) -> dict:
        return {
            "auroc": bootstrap_mean_ci([t["detection"][method]["auroc"] for t in per_task]),
            "ap": bootstrap_mean_ci([t["detection"][method]["ap"] for t in per_task]),
            "S_5": bootstrap_mean_ci([t["detection"][method]["S_5"] for t in per_task]),
        }

    gap2 = {
        "pos_cost_hp": {m: _macro_rank(per_task, m, "pos_cost_hp") for m in methods},
        "all_hp": {m: _macro_rank(per_task, m, "all_hp") for m in methods},
    }
    gap3 = {
        "detection": {m: _macro_det(m) for m in methods},
        "leakage": {
            "frac_finite_jesdp": bootstrap_mean_ci([
                t["leakage"]["frac_finite_jesdp"] for t in per_task if t.get("leakage")
            ]),
            "soft_mass_median": bootstrap_mean_ci([
                t["leakage"]["soft_mass_median"] for t in per_task if t.get("leakage")
            ]),
            "soft_mass_p90": bootstrap_mean_ci([
                t["leakage"]["soft_mass_p90"] for t in per_task if t.get("leakage")
            ]),
            "n_tasks_with_fail": sum(1 for t in per_task if t.get("leakage")),
        },
    }

    def _mean_delta(a: dict, b: dict) -> float | None:
        va, vb = a.get("mean"), b.get("mean")
        if va is None or vb is None:
            return None
        return float(va - vb)

    gap4 = {
        "ranking_pos_cost_hp": {
            "delta_node_minus_base_rho": _mean_delta(
                gap2["pos_cost_hp"]["j_esdp_node"]["rho"], gap2["pos_cost_hp"]["j_esdp"]["rho"]
            ),
            "delta_edge_minus_base_rho": _mean_delta(
                gap2["pos_cost_hp"]["j_esdp_edge"]["rho"], gap2["pos_cost_hp"]["j_esdp"]["rho"]
            ),
            "delta_edge_minus_node_rho": _mean_delta(
                gap2["pos_cost_hp"]["j_esdp_edge"]["rho"], gap2["pos_cost_hp"]["j_esdp_node"]["rho"]
            ),
            "delta_node_minus_base_kappa": _mean_delta(
                gap2["pos_cost_hp"]["j_esdp_node"]["kappa"], gap2["pos_cost_hp"]["j_esdp"]["kappa"]
            ),
            "delta_edge_minus_base_kappa": _mean_delta(
                gap2["pos_cost_hp"]["j_esdp_edge"]["kappa"], gap2["pos_cost_hp"]["j_esdp"]["kappa"]
            ),
        },
        "detection": {
            "delta_node_minus_base_ap": _mean_delta(
                gap3["detection"]["j_esdp_node"]["ap"], gap3["detection"]["j_esdp"]["ap"]
            ),
            "delta_edge_minus_base_ap": _mean_delta(
                gap3["detection"]["j_esdp_edge"]["ap"], gap3["detection"]["j_esdp"]["ap"]
            ),
        },
        "methods": {
            "pos_cost_hp": gap2["pos_cost_hp"],
            "detection": gap3["detection"],
        },
    }
    objective_comparison = {
        "methods": {
            "pos_cost_hp": {m: gap2["pos_cost_hp"][m] for m in objective_methods},
            "all_hp": {m: gap2["all_hp"][m] for m in objective_methods},
            "detection": {m: gap3["detection"][m] for m in objective_methods},
        },
        "new_minus_old": {
            "rho": _mean_delta(
                gap2["pos_cost_hp"]["j_pr_btl"]["rho"],
                gap2["pos_cost_hp"]["j_pr_pos"]["rho"],
            ),
            "kappa": _mean_delta(
                gap2["pos_cost_hp"]["j_pr_btl"]["kappa"],
                gap2["pos_cost_hp"]["j_pr_pos"]["kappa"],
            ),
            "ap": _mean_delta(
                gap3["detection"]["j_pr_btl"]["ap"],
                gap3["detection"]["j_pr_pos"]["ap"],
            ),
            "S_5": _mean_delta(
                gap3["detection"]["j_pr_btl"]["S_5"],
                gap3["detection"]["j_pr_pos"]["S_5"],
            ),
        },
        "definitions": {
            "j_pr_pos": "j_esdp/sigma_esdp + j_pos/sigma_pos",
            "j_pr_btl": "j_esdp/sigma_esdp + j_btl/sigma_btl",
            "lambda_pos": 1.0,
            "lambda_btl": 1.0,
            "t_b": 1.0,
        },
    }

    # Exact-limit sanity.
    if not exact_limit_rows:
        # Pull from already-committed rows if resume skipped scoring.
        for r in rows:
            if len(exact_limit_rows) >= int(args.exact_limit_n):
                break
            exact_limit_rows.append({
                "task_id": r["task_id"],
                "candidate_id": r["candidate_id"],
                "hard_pass": r["hard_pass"],
                "j_shgdp": r["j_shgdp"],
                "j_zero_mask": r["j_zero_mask"],
                "abs_err": (
                    abs(float(r["j_shgdp"]) - float(r["j_zero_mask"]))
                    if math.isfinite(float(r["j_shgdp"])) and math.isfinite(float(r["j_zero_mask"]))
                    else float("inf")
                ),
            })
    pass_err = [r["abs_err"] for r in exact_limit_rows if r["hard_pass"] and math.isfinite(r["abs_err"])]
    fail_ok = all(
        (not math.isfinite(r["j_shgdp"])) and (not math.isfinite(r["j_zero_mask"]))
        for r in exact_limit_rows if not r["hard_pass"]
    ) if any(not r["hard_pass"] for r in exact_limit_rows) else True
    exact = {
        "n": len(exact_limit_rows),
        "max_abs_err_hard_pass": float(max(pass_err)) if pass_err else None,
        "mean_abs_err_hard_pass": float(np.mean(pass_err)) if pass_err else None,
        "fail_returns_inf": fail_ok,
        "rows": exact_limit_rows,
    }

    parity_errs = [float(r["j_esdp_parity_abs"]) for r in rows if math.isfinite(r["j_esdp_parity_abs"])]
    pos_parity_errs = [float(r["j_pos_parity_abs"]) for r in rows if math.isfinite(r["j_pos_parity_abs"])]
    summary = {
        "pool_provenance_hash": prov["pool_provenance_hash"],
        "config_hash": cfg.config_hash,
        "n_cal": len(cal_ids),
        "n_test": len(test_ids),
        "n_candidates": len(test_rows),
        "n_calibration_candidates": len(calib_rows),
        "sigmas": sigmas,
        "gap1_local_classification": gap1,
        "gap2_ranking": gap2,
        "gap3_detection_leakage": gap3,
        "gap4_oracle_ablation": gap4,
        "proposal_objective_comparison": objective_comparison,
        "exact_limit": exact,
        "score_parity": {
            "j_esdp_max_abs_err": float(max(parity_errs)) if parity_errs else None,
            "j_esdp_mean_abs_err": float(np.mean(parity_errs)) if parity_errs else None,
            "j_pos_max_abs_err": float(max(pos_parity_errs)) if pos_parity_errs else None,
            "j_pos_mean_abs_err": float(np.mean(pos_parity_errs)) if pos_parity_errs else None,
        },
        "protocol": {
            "lambda_eval": cfg.graph.lambda_eval,
            "lambda_rg": rcfg.lambda_rg,
            "lambda_sw": rcfg.lambda_sw,
            "t_s": 1.0,
            "t_p": 1.0,
            "t_b": 1.0,
            "mu_rg": rcfg.mu_rg,
            "mu_sw": rcfg.mu_sw,
        },
    }
    write_json(out_dir / "summary.json", summary)
    write_json(out_dir / "exact_limit.json", exact)
    print(
        f"[gap] candidates={len(rows)} "
        f"rho_esdp={gap2['pos_cost_hp']['j_esdp']['rho']['mean']} "
        f"rho_pr_btl={gap2['pos_cost_hp']['j_pr_btl']['rho']['mean']} "
        f"ap_esdp={gap3['detection']['j_esdp']['ap']['mean']} "
        f"delta_edge_rho={gap4['ranking_pos_cost_hp']['delta_edge_minus_base_rho']} "
        f"-> {out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
