"""Compare local cost transforms and mode-consistent bottleneck DP.

Transforms (all keep 1/(L+1) length normalization):
  - c:        current softplus cost
  - odds:     exp(c)-1 = (1-p)/p
  - c2:       c^2
  - alpha*c:  sharpness sweep on softplus cost

Usage:
  cd Drag_project
  PYTHONPATH=. python -m new_experiment.experiments.e02_surrogate_gap_validation.cost_transform_ablation
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from experiment.pipelines.core.family_softdp import compute_family_aware_energy_matrix
from new_experiment.common.config import load_config
from new_experiment.common.pool_utils import make_repair_config
from new_experiment.common.resume import JsonlResume
from new_experiment.common.results_io import load_json, load_pool_tasks, write_json
from new_experiment.common.wrs_env import load_wrs_env, task_payload
from new_experiment.core.ebm_cost import mode_cost
from new_experiment.core.mode_index import ModeIndex
from new_experiment.core.softdp import (
    bottleneck_term,
    local_cost_normalized,
    pointwise_term,
    pose_score,
    two_stage_softdp_fast,
)
from new_experiment.experiments.e02_surrogate_gap_validation.metrics import (
    auroc_ap,
    bootstrap_mean_ci,
    rank_corr,
    topk_hard_pass_recall,
)
from new_experiment.paths import NEW_EXPERIMENT_ROOT, ensure_pythonpath

DEFAULT_POOL = NEW_EXPERIMENT_ROOT / "datasets" / "cache" / "gap_validation_pool"
DEFAULT_OUT = (
    NEW_EXPERIMENT_ROOT
    / "experiments"
    / "e02_surrogate_gap_validation"
    / "results_cost_transform"
)

def _sharp_gate(c: torch.Tensor, alpha: float) -> torch.Tensor:
    """softplus(alpha*x), recovering x from c=softplus(x)."""
    x = c + torch.log(-torch.expm1(-c))
    return F.softplus(float(alpha) * x)


# Name -> transform of raw softplus cost c >= 0
TRANSFORMS = {
    "c": lambda c: c,
    "odds": lambda c: torch.expm1(c),          # e^c - 1
    "gate_a2": lambda c: _sharp_gate(c, 2.0),
    "gate_a4": lambda c: _sharp_gate(c, 4.0),
    "gate_a8": lambda c: _sharp_gate(c, 8.0),
    "gate_a16": lambda c: _sharp_gate(c, 16.0),
    "gate_a32": lambda c: _sharp_gate(c, 32.0),
    "gate_a64": lambda c: _sharp_gate(c, 64.0),
    "gate_a128": lambda c: _sharp_gate(c, 128.0),
    "c2": lambda c: c * c,
    "c_a0.5": lambda c: 0.5 * c,
    "c_a2": lambda c: 2.0 * c,
    "c_a4": lambda c: 4.0 * c,
}


def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(NEW_EXPERIMENT_ROOT / "configs" / "experiment_gap_validation.yaml"))
    p.add_argument("--pool-dir", default=str(DEFAULT_POOL))
    p.add_argument("--output", default=str(DEFAULT_OUT))
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    return p.parse_args()


def _raw_cost(env, grasp_ids, pos0, rot0, se2: np.ndarray) -> np.ndarray:
    grasps_norm = env.fa_rt.normalize_grasps_raw(env.grasp_feat_cpu[list(grasp_ids)])
    se2_t = torch.as_tensor(se2, dtype=pos0.dtype)
    L = se2_t.shape[0]
    E = compute_family_aware_energy_matrix(
        env.fa_rt, se2_t, list(range(L)), env.grasp_feat_cpu, grasp_ids, pos0, rot0,
        grasps_precomputed=grasps_norm, grasps_already_normalized=True,
    )
    c = mode_cost(E.reshape(L, -1), env.h_e, env.t_e)
    return c.detach().cpu().to(dtype=torch.float64).numpy()


def _mode_consistent_bottleneck(
    c: torch.Tensor,
    mode_index: ModeIndex,
    *,
    allow_regrasp: bool,
    allow_switch: bool,
) -> torch.Tensor:
    """Exact min-path/max-node cost on the two-stage mode graph."""
    if c.shape[0] < 2:
        raise ValueError("mode-consistent bottleneck requires at least 2 waypoints")
    if allow_regrasp and allow_switch:
        f = torch.maximum(c[0], c[1])
        for layer in range(1, c.shape[0] - 1):
            release = torch.maximum(f.amin(), c[layer])
            f = torch.maximum(release, c[layer + 1])
        return f.amin()

    grasp = torch.as_tensor(mode_index.grasp_ids(), device=c.device)
    family = torch.as_tensor(mode_index.family_ids(), device=c.device)
    same_grasp = grasp[:, None] == grasp[None, :]
    same_family = family[:, None] == family[None, :]
    allowed = same_grasp & same_family
    if allow_switch:
        allowed |= same_grasp & ~same_family
    if allow_regrasp:
        allowed |= ~same_grasp

    f = torch.maximum(c[0], c[1])
    inf = torch.tensor(float("inf"), dtype=c.dtype, device=c.device)
    for layer in range(1, c.shape[0] - 1):
        release = torch.maximum(f[:, None], c[layer][None, :])
        release = torch.where(allowed, release, inf).amin(dim=0)
        f = torch.maximum(release, c[layer + 1])
    return f.amin()


def _scores_for_cost(c_np: np.ndarray, mode_index: ModeIndex, rcfg) -> dict[str, float]:
    out: dict[str, float] = {}
    c0 = torch.as_tensor(c_np, dtype=torch.float64)
    out["j_mbtl"] = float(_mode_consistent_bottleneck(
        c0,
        mode_index,
        allow_regrasp=float(rcfg.lambda_rg) > 0.0,
        allow_switch=float(rcfg.lambda_sw) > 0.0,
    ).item())
    for name, fn in TRANSFORMS.items():
        c = fn(c0)
        c_bar = local_cost_normalized(c, c.shape[0])
        j_esdp, _ = two_stage_softdp_fast(
            c_bar, mode_index, rcfg.lambda_rg, rcfg.lambda_sw, 1.0,
        )
        q = pose_score(c, 1.0)
        j_pos = pointwise_term(q)
        j_btl = bottleneck_term(q, 1.0)
        out[f"{name}__j_esdp"] = float(j_esdp.item())
        out[f"{name}__j_pos"] = float(j_pos.item())
        out[f"{name}__j_btl"] = float(j_btl.item())
    return out


def _frozen_sigmas(calib_rows: list[dict], keys: list[str]) -> dict[str, float]:
    out = {}
    for k in keys:
        vals = [float(r[k]) for r in calib_rows if math.isfinite(float(r.get(k, float("nan"))))]
        out[k] = float(np.std(vals) + 1e-9) if vals else 1.0
    return out


def _macro(task_vals: list[float]) -> dict:
    return bootstrap_mean_ci(task_vals)


def main() -> None:
    ensure_pythonpath()
    args = _parse()
    cfg = load_config(args.config)
    pool_dir = Path(args.pool_dir)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    split = load_json(pool_dir / "split_manifest.json")
    prov = load_json(pool_dir / "pool_provenance.json")
    tasks = {t["task_id"]: t for t in load_pool_tasks(pool_dir)}
    cal_ids = [a["task_id"] for a in split["calibration"]]
    test_ids = [a["task_id"] for a in split["test"]]
    calib = [tasks[tid] for tid in cal_ids]
    eval_tasks = [tasks[tid] for tid in test_ids]

    env = load_wrs_env(cfg, need_grasp_only=False)
    rcfg = make_repair_config(cfg)
    run_hash = cfg.config_hash + "_cost_xform_v4"
    ckpt = JsonlResume(
        out_dir / "per_candidate.jsonl",
        ("task_id", "candidate_id"),
        config_hash=run_hash,
        resume=bool(args.resume),
        cohort_hash=prov["pool_provenance_hash"],
    )

    all_tasks = calib + eval_tasks
    n_total = sum(len(t["candidates"]) for t in all_tasks)
    n_done0 = len(ckpt.done)
    print(f"[cost-xform] candidates={n_total} resume_done={n_done0}", flush=True)
    for ti, task in enumerate(all_tasks):
        tid = task["task_id"]
        split_name = "calibration" if tid in set(cal_ids) else "test"
        _, grasp_ids, _, pos0, rot0 = task_payload(env, tid)
        mode_index = ModeIndex(num_grasps=len(grasp_ids), num_families=8)
        for cand in task["candidates"]:
            cid = cand["candidate_id"]
            if ckpt.has(tid, cid):
                continue
            se2 = np.asarray(cand["se2"], dtype=np.float64)
            c_np = _raw_cost(env, grasp_ids, pos0, rot0, se2)
            scores = _scores_for_cost(c_np, mode_index, rcfg)
            row = {
                "task_id": tid,
                "candidate_id": cid,
                "split": split_name,
                "hard_pass": bool(cand["hard_pass"]),
                "c_star": float(cand["c_star"]),
                "j_shgdp": float(cand["j_shgdp"]),
                "config_hash": run_hash,
                "cohort_hash": prov["pool_provenance_hash"],
                **scores,
            }
            ckpt.commit(row)
            n_now = len(ckpt.done)
            if n_now % 10 == 0 or n_now == n_total:
                print(f"[cost-xform] scored {n_now}/{n_total} (task {ti+1}/{len(all_tasks)} {tid})", flush=True)

    rows = ckpt.rows
    calib_rows = [r for r in rows if r["split"] == "calibration"]
    test_rows = [r for r in rows if r["split"] == "test"]

    score_keys = ["j_mbtl", *sorted(
        k for k in rows[0]
        if any(k.startswith(f"{name}__") for name in TRANSFORMS)
    )]
    sigmas = _frozen_sigmas(calib_rows, score_keys)
    write_json(out_dir / "scales.json", {k: {"std": v} for k, v in sigmas.items()})

    # Build combined proposal scores with lambda=1 after sigma scaling.
    for r in rows:
        j_mbtl = r["j_mbtl"] / sigmas["j_mbtl"]
        for name in TRANSFORMS:
            je = r[f"{name}__j_esdp"] / sigmas[f"{name}__j_esdp"]
            jp = r[f"{name}__j_pos"] / sigmas[f"{name}__j_pos"]
            jb = r[f"{name}__j_btl"] / sigmas[f"{name}__j_btl"]
            r[f"{name}__j_pr_pos"] = je + jp
            r[f"{name}__j_pr_btl"] = je + jb
            r[f"{name}__j_pr_mbtl"] = je + j_mbtl

    methods = ["j_mbtl"]
    for name in TRANSFORMS:
        methods.extend([
            f"{name}__j_esdp",
            f"{name}__j_pos",
            f"{name}__j_btl",
            f"{name}__j_pr_pos",
            f"{name}__j_pr_btl",
            f"{name}__j_pr_mbtl",
        ])

    per_task = []
    for tid in test_ids:
        trows = [r for r in test_rows if r["task_id"] == tid]
        j_sh = np.array([r["j_shgdp"] for r in trows], dtype=np.float64)
        hp = np.array([r["hard_pass"] for r in trows], dtype=bool)
        c_star = np.array([r["c_star"] for r in trows], dtype=np.float64)
        entry = {"task_id": tid, "n": len(trows), "n_hp": int(hp.sum()), "methods": {}}
        mask = hp & (c_star > 0.0) & np.isfinite(j_sh)
        for m in methods:
            scores = np.array([r[m] for r in trows], dtype=np.float64)
            msk = mask & np.isfinite(scores)
            rho, kappa = rank_corr(scores[msk], j_sh[msk])
            auroc, ap = auroc_ap(scores, hp.astype(np.float64))
            entry["methods"][m] = {
                "rho": rho,
                "kappa": kappa,
                "n_rank": int(msk.sum()),
                "auroc": auroc,
                "ap": ap,
                "S_5": topk_hard_pass_recall(scores, hp, k=5),
            }
        per_task.append(entry)

    write_json(out_dir / "per_task.json", per_task)
    write_json(out_dir / "per_candidate.json", rows)

    macro = {}
    for m in methods:
        rhos = [t["methods"][m]["rho"] for t in per_task if math.isfinite(t["methods"][m]["rho"])]
        kappas = [t["methods"][m]["kappa"] for t in per_task if math.isfinite(t["methods"][m]["kappa"])]
        aps = [t["methods"][m]["ap"] for t in per_task if math.isfinite(t["methods"][m]["ap"])]
        aurocs = [t["methods"][m]["auroc"] for t in per_task if math.isfinite(t["methods"][m]["auroc"])]
        s5 = [t["methods"][m]["S_5"] for t in per_task if math.isfinite(t["methods"][m]["S_5"])]
        macro[m] = {
            "rho": _macro(rhos),
            "kappa": _macro(kappas),
            "ap": _macro(aps),
            "auroc": _macro(aurocs),
            "S_5": _macro(s5),
        }

    # Compact comparison tables
    focus = [{
        "transform": "path",
        "score": "j_mbtl",
        "rho": macro["j_mbtl"]["rho"]["mean"],
        "kappa": macro["j_mbtl"]["kappa"]["mean"],
        "ap": macro["j_mbtl"]["ap"]["mean"],
        "auroc": macro["j_mbtl"]["auroc"]["mean"],
        "S_5": macro["j_mbtl"]["S_5"]["mean"],
        "n_rank_tasks": macro["j_mbtl"]["rho"]["n"],
    }]
    for name in (
        "c", "odds", "gate_a2", "gate_a4", "gate_a8", "gate_a16",
        "gate_a32", "gate_a64", "gate_a128", "c2", "c_a0.5", "c_a2", "c_a4",
    ):
        for suffix in ("j_esdp", "j_pr_pos", "j_pr_btl", "j_pr_mbtl", "j_btl"):
            key = f"{name}__{suffix}"
            focus.append({
                "transform": name,
                "score": suffix,
                "rho": macro[key]["rho"]["mean"],
                "kappa": macro[key]["kappa"]["mean"],
                "ap": macro[key]["ap"]["mean"],
                "auroc": macro[key]["auroc"]["mean"],
                "S_5": macro[key]["S_5"]["mean"],
                "n_rank_tasks": macro[key]["rho"]["n"],
            })

    # Deltas vs baseline c__j_esdp / c__j_pr_pos
    def _m(name: str, suffix: str, metric: str):
        return macro[f"{name}__{suffix}"][metric]["mean"]

    deltas = {
        "odds_minus_c_esdp_rho": None if _m("odds", "j_esdp", "rho") is None or _m("c", "j_esdp", "rho") is None
        else float(_m("odds", "j_esdp", "rho") - _m("c", "j_esdp", "rho")),
        "odds_minus_c_esdp_ap": None if _m("odds", "j_esdp", "ap") is None or _m("c", "j_esdp", "ap") is None
        else float(_m("odds", "j_esdp", "ap") - _m("c", "j_esdp", "ap")),
        "odds_pr_btl_minus_c_pr_pos_rho": None if _m("odds", "j_pr_btl", "rho") is None or _m("c", "j_pr_pos", "rho") is None
        else float(_m("odds", "j_pr_btl", "rho") - _m("c", "j_pr_pos", "rho")),
        "odds_pr_btl_minus_c_pr_pos_ap": None if _m("odds", "j_pr_btl", "ap") is None or _m("c", "j_pr_pos", "ap") is None
        else float(_m("odds", "j_pr_btl", "ap") - _m("c", "j_pr_pos", "ap")),
        "c2_minus_c_esdp_rho": None if _m("c2", "j_esdp", "rho") is None or _m("c", "j_esdp", "rho") is None
        else float(_m("c2", "j_esdp", "rho") - _m("c", "j_esdp", "rho")),
        "c_a4_minus_c_esdp_rho": None if _m("c_a4", "j_esdp", "rho") is None or _m("c", "j_esdp", "rho") is None
        else float(_m("c_a4", "j_esdp", "rho") - _m("c", "j_esdp", "rho")),
        "odds_pr_mbtl_minus_odds_pr_pos_rho":
        float(_m("odds", "j_pr_mbtl", "rho") - _m("odds", "j_pr_pos", "rho")),
        "odds_pr_mbtl_minus_odds_pr_pos_ap":
        float(_m("odds", "j_pr_mbtl", "ap") - _m("odds", "j_pr_pos", "ap")),
        "gate_a16_minus_c_esdp_rho":
        float(_m("gate_a16", "j_esdp", "rho") - _m("c", "j_esdp", "rho")),
        "gate_a16_minus_c_esdp_ap":
        float(_m("gate_a16", "j_esdp", "ap") - _m("c", "j_esdp", "ap")),
        "gate_a128_minus_c_esdp_rho":
        float(_m("gate_a128", "j_esdp", "rho") - _m("c", "j_esdp", "rho")),
    }

    summary = {
        "pool_provenance_hash": prov["pool_provenance_hash"],
        "n_cal": len(cal_ids),
        "n_test": len(test_ids),
        "n_candidates": len(test_rows),
        "transforms": list(TRANSFORMS),
        "focus_table": focus,
        "deltas_vs_baseline": deltas,
        "macro": macro,
        "sigmas": sigmas,
        "definitions": {
            "c": "softplus((E-h_e)/t_e)",
            "odds": "exp(c)-1 = (1-p)/p",
            "gate_aX": "softplus(X * (E-h_e)/t_e)",
            "c2": "c^2",
            "c_aX": "X * c  (soft-gate sharpness)",
            "j_pr_pos": "j_esdp/sigma + j_pos/sigma",
            "j_pr_btl": "j_esdp/sigma + j_btl/sigma",
            "j_mbtl": "min over two-stage mode paths of max visited-node c",
            "j_pr_mbtl": "j_esdp/sigma + j_mbtl/sigma",
            "length_norm": "c_bar = transform(c) / (L+1)",
        },
    }
    write_json(out_dir / "summary.json", summary)

    # Simple text table
    lines = [
        "transform  score       rho     kappa   AP      AUROC",
        "-" * 56,
    ]
    for row in focus:
        lines.append(
            f"{row['transform']:<10} {row['score']:<10} "
            f"{row['rho'] if row['rho'] is not None else float('nan'):.3f}   "
            f"{row['kappa'] if row['kappa'] is not None else float('nan'):.3f}   "
            f"{row['ap'] if row['ap'] is not None else float('nan'):.3f}   "
            f"{row['auroc'] if row['auroc'] is not None else float('nan'):.3f}"
        )
    (out_dir / "focus_table.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    print(f"[cost-xform] deltas={deltas} -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
