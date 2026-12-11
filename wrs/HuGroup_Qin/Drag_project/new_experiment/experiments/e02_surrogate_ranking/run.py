"""E2: Surrogate ranking vs J_shgdp on the common pool."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, spearmanr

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
from new_experiment.paths import NEW_EXPERIMENT_ROOT, ensure_pythonpath

METHODS = ("j_pos", "j_esdp_without_beta", "j_best", "j_esdp", "j_esdp_plus_j_pos", "random")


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


def _frozen_scales(calib_tasks: list[dict]) -> dict[str, tuple[float, float]]:
    """Calibration-only mean/std; scoring uses std only."""
    keys = ("j_pos", "j_esdp", "j_esdp_without_beta", "j_best")
    values = {key: [] for key in keys}
    for t in calib_tasks:
        for c in t["candidates"]:
            for key in keys:
                value = float(c["scores"].get(key, float("nan")))
                if math.isfinite(value):
                    values[key].append(value)
    return {
        key: (float(np.mean(vals)), float(np.std(vals) + 1e-9))
        for key, vals in values.items()
        if vals
    }


def _scale(val: float, mu_std: tuple[float, float]) -> float:
    return float(val) / mu_std[1]


def _auroc_ap(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Higher score = more likely hard-fail for ranking; we use -score as ranking for hard-pass."""
    # Use lower surrogate = better (more hard-pass). Score for positive class = -surrogate.
    y = labels.astype(np.int32)
    s = -scores.astype(np.float64)
    if y.min() == y.max():
        return float("nan"), float("nan")
    order = np.argsort(-s)
    y_sorted = y[order]
    tps = np.cumsum(y_sorted)
    fps = np.cumsum(1 - y_sorted)
    tpr = tps / max(tps[-1], 1)
    fpr = fps / max(fps[-1], 1)
    auroc = float(np.trapezoid(tpr, fpr))
    # AP
    prec = tps / np.maximum(tps + fps, 1)
    ap = float(np.sum(prec * y_sorted) / max(y.sum(), 1))
    return auroc, ap


def main():
    ensure_pythonpath()
    args = _parse()
    cfg = load_config(args.config)
    seed = int(cfg.seed if args.seed is None else args.seed)
    pool_dir = Path(args.pool_dir) if args.pool_dir else NEW_EXPERIMENT_ROOT / "datasets" / "cache" / "common_pool"
    out_dir = Path(args.output) if args.output else NEW_EXPERIMENT_ROOT / "experiments" / "e02_surrogate_ranking" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = load_pool_tasks(pool_dir)
    prov = _pool_prov(pool_dir)
    pool_hash = prov["pool_provenance_hash"]
    n_cal = min(int(cfg.e2.get("n_calibration_tasks", 5)), max(1, len(tasks) // 3))
    calib, eval_tasks = tasks[:n_cal], tasks[n_cal:] or tasks
    split = {
        "n_calibration_tasks": n_cal,
        "calibration_task_ids": [t["task_id"] for t in calib],
        "eval_task_ids": [t["task_id"] for t in eval_tasks],
        "pool_provenance_hash": pool_hash,
        "config_hash": cfg.config_hash,
    }
    write_json(out_dir / "e02_split_manifest.json", split)
    scales = _frozen_scales(calib)
    k_sweep = [int(k) for k in cfg.e2.get("k_sweep", [1, 3, 5, 10])]
    rng = np.random.default_rng(seed)

    per_ckpt = JsonlResume(
        out_dir / "e02_per_task.jsonl",
        ("task_id",),
        config_hash=cfg.config_hash,
        resume=bool(args.resume),
        cohort_hash=pool_hash,
    )
    for task in eval_tasks:
        tid = task["task_id"]
        if per_ckpt.has(tid):
            continue
        cands = task["candidates"]
        n = len(cands)
        j_sh = np.array([float(c["j_shgdp"]) for c in cands], dtype=np.float64)
        hp = np.array([bool(c["hard_pass"]) for c in cands], dtype=bool)
        c_star = np.array([float(c["c_star"]) for c in cands], dtype=np.float64)
        zero_rel = hp & (c_star == 0.0)
        method_scores = {
            "j_pos": np.array([float(c["scores"]["j_pos"]) for c in cands]),
            "j_esdp_without_beta": np.array([float(c["scores"].get("j_esdp_without_beta", float("nan"))) for c in cands]),
            "j_best": np.array([float(c["scores"].get("j_best", float("nan"))) for c in cands]),
            "j_esdp": np.array([float(c["scores"]["j_esdp"]) for c in cands]),
            "random": rng.random(n),
        }
        method_scores["j_esdp_plus_j_pos"] = np.array([
            _scale(float(c["scores"]["j_esdp"]), scales["j_esdp"])
            + _scale(float(c["scores"]["j_pos"]), scales["j_pos"])
            for c in cands
        ])
        entry = {
            "task_id": tid, "n": n, "n_hp": int(hp.sum()),
            "n_pos_cost_hp": int((hp & (c_star > 0.0)).sum()),
            "n_zero_rel": int(zero_rel.sum()),
            "methods": {},
            "config_hash": cfg.config_hash,
            "cohort_hash": pool_hash,
            "initial_hard_pass": bool(task.get("initial_hard_pass")),
            "j_esdp_mean": float(np.nanmean(method_scores["j_esdp"])),
            "j_pos_mean": float(np.nanmean(method_scores["j_pos"])),
        }
        for m, scores in method_scores.items():
            # Ranking vs J_shgdp on positive-cost hard-pass only (paper Exp.2).
            # Zero-release candidates are terminal, not ranking targets.
            mask = hp & (c_star > 0.0) & np.isfinite(j_sh) & np.isfinite(scores)
            rho = kappa = float("nan")
            if mask.sum() >= 3:
                rho = float(spearmanr(scores[mask], j_sh[mask]).correlation or math.nan)
                kappa = float(kendalltau(scores[mask], j_sh[mask]).correlation or math.nan)
            auroc, ap = _auroc_ap(scores, hp.astype(np.float64))
            topk = {}
            g_k = float("inf")
            for k in k_sweep:
                idx = np.argsort(scores, kind="stable")[: min(k, n)]
                s_k = bool(hp[idx].any())
                h_k = float(hp[idx].mean()) if idx.size else float("nan")
                z_k = bool(zero_rel[idx].any())
                # G_K: best J_shgdp among positive-cost hard-pass in the shortlist.
                pos_cost_hp = hp[idx] & (c_star[idx] > 0.0) & np.isfinite(j_sh[idx])
                g_k = (
                    float(np.min(j_sh[idx][pos_cost_hp]))
                    if pos_cost_hp.any()
                    else float("inf")
                )
                topk[str(k)] = {
                    "S_K": s_k,
                    "H_K": h_k,
                    "Z_K": z_k,
                    "G_K": g_k,
                    "n_success": int(s_k),
                    "n_pos_cost_hp": int(pos_cost_hp.sum()),
                }
            entry["methods"][m] = {
                "rho": rho,
                "kappa": kappa,
                "auroc": auroc,
                "ap": ap,
                "topk": topk,
                "g_k": g_k,
                "n_rank": int(mask.sum()),
            }
        per_ckpt.commit(entry)

    per_task = per_ckpt.rows
    rows = []
    for entry in per_task:
        for m, st in entry["methods"].items():
            rows.append(annotate_row({
                "experiment_id": "e02",
                "object_id": "bottle",
                "task_id": entry["task_id"],
                "split": "eval",
                "seed": seed,
                "method": m,
                "lambda_eval": cfg.graph.lambda_eval,
                "initial_hard_pass": bool(entry.get("initial_hard_pass")),
                "final_j_shgdp": st.get("g_k") if k_sweep else None,
                "j_esdp": entry.get("j_esdp_mean"),
                "j_pos": entry.get("j_pos_mean"),
            }, config_hash=cfg.config_hash) | {
                "rho": st["rho"], "kappa": st["kappa"], "auroc": st["auroc"], "ap": st["ap"],
            })

    # macro averages
    macro = {}
    for m in METHODS:
        rhos = [t["methods"][m]["rho"] for t in per_task if math.isfinite(t["methods"][m]["rho"])]
        kappas = [t["methods"][m]["kappa"] for t in per_task if math.isfinite(t["methods"][m]["kappa"])]
        aurocs = [t["methods"][m]["auroc"] for t in per_task if math.isfinite(t["methods"][m]["auroc"])]
        aps = [t["methods"][m]["ap"] for t in per_task if math.isfinite(t["methods"][m]["ap"])]
        macro[m] = {
            "rho_mean": float(np.mean(rhos)) if rhos else None,
            "kappa_mean": float(np.mean(kappas)) if kappas else None,
            "auroc_mean": float(np.mean(aurocs)) if aurocs else None,
            "ap_mean": float(np.mean(aps)) if aps else None,
            "n_rank_eligible_tasks": len(rhos),
            "n_eval_tasks": len(per_task),
            "S_K": {str(k): float(np.mean([t["methods"][m]["topk"][str(k)]["S_K"] for t in per_task])) for k in k_sweep},
            "H_K": {str(k): float(np.nanmean([t["methods"][m]["topk"][str(k)]["H_K"] for t in per_task])) for k in k_sweep},
            "Z_K": {str(k): float(np.mean([t["methods"][m]["topk"][str(k)]["Z_K"] for t in per_task])) for k in k_sweep},
            "G_K": {str(k): float(np.nanmean([
                t["methods"][m]["topk"][str(k)]["G_K"]
                for t in per_task if math.isfinite(t["methods"][m]["topk"][str(k)]["G_K"])
            ])) for k in k_sweep},
            "n_success": {str(k): int(sum(t["methods"][m]["topk"][str(k)]["n_success"] for t in per_task)) for k in k_sweep},
        }

    write_json(out_dir / "e02_per_task.json", per_task)
    write_json(out_dir / "e02_macro.json", {
        "methods": macro,
        "config_hash": cfg.config_hash,
        "pool_provenance_hash": pool_hash,
        "n_eval_tasks": len(per_task),
        "split": split,
    })
    write_json(out_dir / "e02_scales.json", {k: {"mean": v[0], "std": v[1]} for k, v in scales.items()})
    write_parquet(out_dir / "e02_rows.parquet", rows)
    write_csv(out_dir / "e02_rows.csv", rows)
    print(f"[e02] tasks={len(per_task)} macro_keys={list(macro)} -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
