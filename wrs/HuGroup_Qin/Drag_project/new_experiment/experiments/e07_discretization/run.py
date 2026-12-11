"""E7: Discretization sensitivity (α × τ_j) + SoftDP resolution stability."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from new_experiment.common.config import load_config
from new_experiment.common.pool_utils import make_local_costs, make_repair_config
from new_experiment.common.resume import JsonlResume
from new_experiment.common.results_io import annotate_row, load_json, write_csv, write_json, write_parquet
from new_experiment.common.wrs_env import load_wrs_env, task_payload
from new_experiment.core.discretization_v2 import (
    collect_sensitivity_controls,
    scaled_resample_kwargs,
)
from new_experiment.core.mode_index import ModeIndex, action_matrix
from new_experiment.core.proposal import ProposalWeights, compute_j_pr
from new_experiment.core.repair_v2 import RepairConfig, _verify_se2
from new_experiment.core.bspline import resample_once
from new_experiment.paths import NEW_EXPERIMENT_ROOT, ensure_pythonpath

# Paper Exp.5: 60 trajectories, stratified at the nominal setting.
PAPER_N_TASKS = 60
PAPER_QUOTA = {"zero_release": 20, "positive_cost": 20, "hard_fail": 20}


def _parse():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(NEW_EXPERIMENT_ROOT / "configs" / "experiment_default.yaml"))
    p.add_argument("--output", default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--task-start", type=int, default=0)
    p.add_argument("--task-end", type=int, default=None)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    return p.parse_args()


def _stratum(hard_pass: bool, c_star) -> str:
    if not hard_pass:
        return "hard_fail"
    if c_star is not None and float(c_star) == 0.0:
        return "zero_release"
    return "positive_cost"


def _tau_grid(cfg) -> list[float]:
    """Use yaml grid but force the nominal τ into the grid (paper: ≈17.2°)."""
    raw = [float(t) for t in cfg.e7.get("tau_joint_deg_grid", [10, 12.5, 15, 17.5, 20])]
    nominal = float(cfg.graph.tau_joint_deg)
    out = []
    replaced = False
    for t in raw:
        # Collapse near-nominal grid points onto the exact nominal used elsewhere.
        if abs(t - nominal) < 0.5:
            if not replaced:
                out.append(nominal)
                replaced = True
        else:
            out.append(t)
    if not replaced:
        out.append(nominal)
        out.sort()
    return out


def _select_stratified(env, cfg, *, seed: int, n_target: int, quota: dict[str, int]) -> list[str]:
    """Label candidates at the nominal (α=1, τ_nom) setting; fill stratum quotas."""
    base_cfg = make_repair_config(cfg)
    nominal_tau = float(cfg.graph.tau_joint_deg)
    rkw = scaled_resample_kwargs(1.0, base_cfg.resample_kwargs)
    buckets: dict[str, list[str]] = {k: [] for k in quota}
    for i, tid in enumerate(env.trajectory_ids):
        if all(len(buckets[k]) >= quota[k] for k in quota):
            break
        grasp_by_id, grasp_ids, se2, pos0, rot0 = task_payload(env, tid)
        mode_index = ModeIndex(num_grasps=len(grasp_ids), num_families=8)
        ctrls = collect_sensitivity_controls(
            se2, n_ctrl=cfg.proposal.n_ctrl, degree=cfg.proposal.degree, seed=seed + i,
        )
        ctrl = ctrls[0]
        rcfg = RepairConfig(
            weights=ProposalWeights(
                lambda_sdp=0.0, lambda_pos=0.0, lambda_btl=0.0, lambda_dev=0.0,
                lambda_cmp=0.0, lambda_ctl=0.0,
            ),
            S=1, K=1, opt_steps=1,
            n_ctrl=cfg.proposal.n_ctrl, degree=cfg.proposal.degree,
            resample_kwargs=rkw,
            mu_rg=cfg.graph.mu_regrasp, mu_sw=cfg.graph.mu_switch,
            lambda_rg=base_cfg.lambda_rg, lambda_sw=base_cfg.lambda_sw,
            tau_joint=math.radians(nominal_tau),
        )
        se2_r = resample_once(ctrl, **rkw, degree=rcfg.degree)
        h = _verify_se2(
            env.robot, env.obj_cmodel, grasp_by_id, grasp_ids,
            se2_r.se2, pos0, rot0, mode_index, rcfg,
        )
        c_star = float(h.c_star) if h.hard_pass else None
        lab = _stratum(bool(h.hard_pass), c_star)
        if len(buckets[lab]) < quota[lab]:
            buckets[lab].append(tid)
            print(f"[e07:select] {tid} -> {lab} ({len(buckets[lab])}/{quota[lab]})", flush=True)
    selected = []
    for k in ("zero_release", "positive_cost", "hard_fail"):
        selected.extend(buckets[k])
    # If some strata underfilled, top up from remaining ids (still better than first-N).
    if len(selected) < n_target:
        have = set(selected)
        for tid in env.trajectory_ids:
            if tid in have:
                continue
            selected.append(tid)
            if len(selected) >= n_target:
                break
    return selected[:n_target]


def main():
    ensure_pythonpath()
    args = _parse()
    cfg = load_config(args.config)
    seed = int(cfg.seed if args.seed is None else args.seed)
    out_dir = Path(args.output) if args.output else NEW_EXPERIMENT_ROOT / "experiments" / "e07_discretization" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    env = load_wrs_env(cfg, need_grasp_only=False)
    n_target = max(int(cfg.data.sensitivity_tasks), PAPER_N_TASKS)
    sel_path = out_dir / "e07_selected_tasks.json"
    if args.resume and sel_path.is_file():
        tids = list(load_json(sel_path)["task_ids"])
        print(f"[e07] loaded selected tasks n={len(tids)} from {sel_path}", flush=True)
    else:
        tids = _select_stratified(
            env, cfg, seed=seed, n_target=n_target, quota=dict(PAPER_QUOTA),
        )
        write_json(sel_path, {
            "task_ids": tids,
            "n_target": n_target,
            "quota": PAPER_QUOTA,
            "nominal_tau_deg": float(cfg.graph.tau_joint_deg),
        })
        print(f"[e07] selected n={len(tids)} -> {sel_path}", flush=True)
    tids = tids[args.task_start: args.task_end]

    alpha_grid = [float(a) for a in cfg.e7.get("alpha_grid", [0.5, 0.75, 1.0, 1.25, 1.5])]
    tau_grid = _tau_grid(cfg)
    nominal_tau = float(cfg.graph.tau_joint_deg)
    settings = []
    for a in alpha_grid:
        for td in tau_grid:
            settings.append((a, math.radians(td), td))

    rows_ckpt = JsonlResume(
        out_dir / "e07_rows.jsonl",
        ("task_id", "method", "seed"),
        config_hash=cfg.config_hash,
        resume=bool(args.resume),
    )

    for ti, tid in enumerate(tids):
        grasp_by_id, grasp_ids, se2, pos0, rot0 = task_payload(env, tid)
        mode_index = ModeIndex(num_grasps=len(grasp_ids), num_families=8)
        ctrls = collect_sensitivity_controls(
            se2, n_ctrl=cfg.proposal.n_ctrl, degree=cfg.proposal.degree, seed=seed + ti,
        )
        ctrl = ctrls[0]
        fa_fn, _ = make_local_costs(env, grasp_ids, pos0, rot0, cfg)
        base_cfg = make_repair_config(cfg)
        A = action_matrix(mode_index, base_cfg.mu_rg, base_cfg.mu_sw, dtype=torch.float64)
        weights = ProposalWeights(
            lambda_sdp=1.0, lambda_pos=0.0, lambda_btl=0.0, lambda_dev=0.0, lambda_cmp=0.0,
            lambda_ctl=0.0, t_s=1.0,
            t_p=1.0, t_b=0.3,
        )
        for alpha, tau_j, tau_deg in settings:
            method = f"a{alpha}_t{tau_deg}"
            if rows_ckpt.has(tid, method, seed):
                continue
            print(f"[e07] {tid} alpha={alpha} tau={tau_deg}", flush=True)
            rkw = scaled_resample_kwargs(alpha, base_cfg.resample_kwargs)
            rcfg = RepairConfig(
                weights=weights, S=1, K=1, opt_steps=1,
                n_ctrl=cfg.proposal.n_ctrl, degree=cfg.proposal.degree,
                resample_kwargs=rkw,
                mu_rg=cfg.graph.mu_regrasp, mu_sw=cfg.graph.mu_switch,
                lambda_rg=base_cfg.lambda_rg, lambda_sw=base_cfg.lambda_sw,
                tau_joint=float(tau_j),
            )
            se2_r = resample_once(ctrl, **rkw, degree=rcfg.degree)
            h = _verify_se2(
                env.robot, env.obj_cmodel, grasp_by_id, grasp_ids,
                se2_r.se2, pos0, rot0, mode_index, rcfg,
            )
            p_bar = torch.as_tensor(se2_r.se2, dtype=torch.float64)
            n_int = rcfg.n_ctrl - 2
            delta0 = torch.zeros(n_int, 3, dtype=torch.float64)
            ctrl0 = torch.as_tensor(ctrl, dtype=torch.float64)
            _, terms = compute_j_pr(
                p_bar, se2_r.s_values, fa_fn, A, ctrl0, delta0, weights,
                mode_index=mode_index, lambda_rg=rcfg.lambda_rg, lambda_sw=rcfg.lambda_sw,
            )
            j_esdp = float(terms.j_sdp)
            c_star = float(h.c_star) if h.hard_pass else None
            label = _stratum(bool(h.hard_pass), c_star)
            rows_ckpt.commit(annotate_row({
                "experiment_id": "e07",
                "object_id": "bottle",
                "task_id": tid,
                "split": "sensitivity",
                "seed": seed,
                "method": method,
                "resolution_scale": alpha,
                "tau_joint_deg": tau_deg,
                "lambda_eval": cfg.graph.lambda_eval,
                "final_hard_pass": bool(h.hard_pass),
                "final_c_star": c_star,
                "final_n_regrasp": h.n_rg_star,
                "final_n_switch": h.n_sw_star,
                "final_j_shgdp": float(h.j_shgdp) if math.isfinite(h.j_shgdp) else None,
                "j_esdp": j_esdp,
                "failure_reason": h.failure_reason,
            }, config_hash=cfg.config_hash) | {
                "stratum": label,
            })

    rows = rows_ckpt.rows
    soft_by_task: dict[str, dict[float, float]] = {}
    nominal_label: dict[str, str] = {}
    for r in rows:
        tid = r["task_id"]
        soft_by_task.setdefault(tid, {})
        if abs(float(r["tau_joint_deg"]) - nominal_tau) < 1e-6 and r.get("j_esdp") is not None:
            soft_by_task[tid][float(r["resolution_scale"])] = float(r["j_esdp"])
        if abs(float(r["resolution_scale"]) - 1.0) < 1e-12 and abs(float(r["tau_joint_deg"]) - nominal_tau) < 1e-6:
            nominal_label[tid] = r.get("stratum", _stratum(bool(r["final_hard_pass"]), r.get("final_c_star")))

    rel_errs = []
    for tid, by_a in soft_by_task.items():
        if 1.0 not in by_a:
            continue
        j1 = by_a[1.0]
        for a, j in by_a.items():
            rel_errs.append({
                "task_id": tid, "alpha": a,
                "rel_err": abs(j - j1) / (abs(j1) + 1e-9),
                "j_esdp": j, "j_esdp_ref": j1,
            })
    alphas = sorted({e["alpha"] for e in rel_errs})
    rho_curve = {}
    ref = {e["task_id"]: e["j_esdp_ref"] for e in rel_errs if e["alpha"] == 1.0}
    for a in alphas:
        xs, ys = [], []
        for e in rel_errs:
            if e["alpha"] != a:
                continue
            if e["task_id"] in ref:
                xs.append(ref[e["task_id"]])
                ys.append(e["j_esdp"])
        if len(xs) >= 3:
            rho_curve[str(a)] = float(spearmanr(xs, ys).correlation or math.nan)

    strata = ("zero_release", "positive_cost", "hard_fail")
    # Aggregate off-nominal transitions (main-text overview).
    transition = {s: {t: 0 for t in strata} for s in strata}
    zero_keep = []
    # Per-α transitions at nominal τ (appendix-friendly).
    transition_by_alpha = {
        str(a): {s: {t: 0 for t in strata} for s in strata} for a in alpha_grid if abs(a - 1.0) > 1e-12
    }
    for r in rows:
        tid = r["task_id"]
        src = nominal_label.get(tid)
        if src is None:
            continue
        dst = r["stratum"]
        a = float(r["resolution_scale"])
        td = float(r["tau_joint_deg"])
        if abs(a - 1.0) < 1e-12 and abs(td - nominal_tau) < 1e-6:
            continue
        transition[src][dst] += 1
        if src == "zero_release":
            zero_keep.append(dst == "zero_release")
        if abs(td - nominal_tau) < 1e-6 and str(a) in transition_by_alpha:
            transition_by_alpha[str(a)][src][dst] += 1

    n_trans = {s: sum(transition[s].values()) for s in strata}
    transition_rate = {
        s: {t: (transition[s][t] / n_trans[s] if n_trans[s] else None) for t in strata}
        for s in strata
    }
    zero_retention = float(np.mean(zero_keep)) if zero_keep else None

    heat = {}
    for r in rows:
        key = (float(r["resolution_scale"]), float(r["tau_joint_deg"]))
        heat.setdefault(key, []).append(bool(r["final_hard_pass"]))
    heat_mean = {f"{a}_{t}": float(np.mean(v)) for (a, t), v in heat.items()}

    # Conditional quality aggregates at nominal.
    nom_rows = [
        r for r in rows
        if abs(float(r["resolution_scale"]) - 1.0) < 1e-12
        and abs(float(r["tau_joint_deg"]) - nominal_tau) < 1e-6
    ]
    quality = {}
    for lab in strata:
        sub = [r for r in nom_rows if r.get("stratum") == lab]
        cs = [float(r["final_c_star"]) for r in sub if r.get("final_c_star") is not None]
        js = [float(r["final_j_shgdp"]) for r in sub if r.get("final_j_shgdp") is not None]
        quality[lab] = {
            "n": len(sub),
            "mean_c_star": float(np.mean(cs)) if cs else None,
            "mean_j_shgdp": float(np.mean(js)) if js else None,
        }

    write_parquet(out_dir / "e07_rows.parquet", rows)
    write_csv(out_dir / "e07_rows.csv", rows)
    rank_by_alpha = {}
    nom_tau_rows = [
        r for r in rows
        if abs(float(r["tau_joint_deg"]) - nominal_tau) < 1e-6
        and r.get("j_esdp") is not None
    ]
    alphas_rank = sorted({float(r["resolution_scale"]) for r in nom_tau_rows})
    for a in alphas_rank:
        sub = [r for r in nom_tau_rows if abs(float(r["resolution_scale"]) - a) < 1e-12]
        soft = [float(r["j_esdp"]) for r in sub]
        hard = [
            float(r["final_j_shgdp"]) if r.get("final_j_shgdp") is not None else float("inf")
            for r in sub
        ]
        finite = [(s, h) for s, h in zip(soft, hard) if math.isfinite(s) and math.isfinite(h)]
        rho = float("nan")
        if len(finite) >= 3:
            rho = float(spearmanr([x[0] for x in finite], [x[1] for x in finite]).correlation or math.nan)
        order = sorted(range(len(sub)), key=lambda i: soft[i])
        topk = order[: min(10, len(order))]
        hp = sum(1 for i in topk if bool(sub[i].get("final_hard_pass")))
        best_all = min((h for h in hard if math.isfinite(h)), default=float("inf"))
        best_top = min((hard[i] for i in topk if math.isfinite(hard[i])), default=float("inf"))
        rank_by_alpha[str(a)] = {
            "n": len(sub),
            "spearman_esdp_vs_shgdp": rho,
            "top10_hard_pass": hp / max(1, len(topk)),
            "top10_best_j_shgdp": best_top,
            "pool_best_j_shgdp": best_all,
        }

    write_json(out_dir / "e07_soft_stability.json", {
        "rel_errs": rel_errs, "rho_vs_alpha1": rho_curve, "rank_vs_resolution": rank_by_alpha,
    })
    write_json(out_dir / "e07_summary.json", {
        "hard_pass_heatmap": heat_mean,
        "rho_vs_alpha1": rho_curve,
        "rank_vs_resolution": rank_by_alpha,
        "nominal_tau_deg": nominal_tau,
        "tau_grid_deg": tau_grid,
        "alpha_grid": alpha_grid,
        "nominal_stratum_counts": {
            s: sum(1 for v in nominal_label.values() if v == s) for s in strata
        },
        "zero_release_retention": zero_retention,
        "stratum_transition_counts": transition,
        "stratum_transition_rates": transition_rate,
        "stratum_transition_by_alpha_at_nominal_tau": transition_by_alpha,
        "nominal_quality": quality,
        "n_tasks": len(nominal_label),
        "config_hash": cfg.config_hash,
    })
    print(
        f"[e07] rows={len(rows)} n_tasks={len(nominal_label)} "
        f"strata={ {s: sum(1 for v in nominal_label.values() if v == s) for s in strata} } "
        f"rho={rho_curve} zero_ret={zero_retention}"
    )


if __name__ == "__main__":
    main()
