"""E07 on ral_v2 objects: HG-DP grid + J_esdp ranking vs resolution."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from new_experiment.common.config import load_config
from new_experiment.common.pool_utils import make_repair_config
from new_experiment.common.resume import JsonlResume
from new_experiment.common.results_io import annotate_row, write_json
from new_experiment.core.bspline import fit_initial_spline, resample_once
from new_experiment.core.discretization_v2 import scaled_resample_kwargs
from new_experiment.core.ebm_bridge import load_calibrated_runtime, load_grasp_features, make_local_cost_fn
from new_experiment.core.mode_index import ModeIndex, action_matrix
from new_experiment.core.proposal import ProposalWeights, compute_j_pr
from new_experiment.core.repair_v2 import RepairConfig, _verify_se2
from new_experiment.paths import ensure_pythonpath
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT, load_grasp_manifest
from new_experiment.ral_v2.objects import get_object
from new_experiment.ral_v2.attach_full40_masks import _load_robot_and_object
from new_experiment.ral_v2.rescore_e02_without_beta import _pool_by_hash
from new_experiment.ral_v2.run_e02_surrogate import _ordered_task_ids

ensure_pythonpath()

ALPHA_GRID = (0.5, 0.75, 1.0, 1.25, 1.5)
TAU_GRID = (10.0, 12.5, 15.0, 17.2, 20.0)
N_TASKS = 35
MAX_NEW = 5
RECYCLE = 75


def _stratum(hard_pass: bool, c_star) -> str:
    if not hard_pass:
        return "hard_fail"
    if c_star is not None and float(c_star) == 0.0:
        return "zero_release"
    return "positive_cost"


def _task_ids(object_id: str) -> list[str]:
    for name in ("e02_diagnostic_cohorts.json", "paired_cohorts.json"):
        p = RAL_V2_ROOT / object_id / name
        if p.is_file():
            cohorts = json.loads(p.read_text())
            if name == "e02_diagnostic_cohorts.json":
                return list(cohorts.get("diagnostic_test") or [])[:N_TASKS]
            ids = (
                list(cohorts.get("optimization_sensitivity_refinement") or [])
                + list(cohorts.get("optimization_sensitivity_repair") or [])
            )
            return ids[:N_TASKS]
    return []


def _rank(rows: list[dict], nominal_tau: float) -> dict:
    nom = [
        r for r in rows
        if abs(float(r["tau_joint_deg"]) - nominal_tau) < 0.6 and r.get("j_esdp") is not None
    ]
    out = {}
    for a in sorted({float(r["resolution_scale"]) for r in nom}):
        sub = [r for r in nom if abs(float(r["resolution_scale"]) - a) < 1e-12]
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
        out[str(a)] = {
            "n": len(sub),
            "spearman_esdp_vs_shgdp": rho,
            "top10_hard_pass": hp / max(1, len(topk)),
            "top10_best_j_shgdp": best_top,
            "pool_best_j_shgdp": best_all,
        }
    return out


def run_object(object_id: str, max_new: int) -> int:
    cfg = load_config(f"new_experiment/configs/experiment_ral_v2_{object_id}.yaml")
    out_dir = RAL_V2_ROOT / object_id / "results" / "e07_discretization_paired_v1"
    out_dir.mkdir(parents=True, exist_ok=True)
    tids = _task_ids(object_id)
    bank = RAL_V2_ROOT / object_id / "e02_diagnostic_bank_v1"
    if not (bank / "endpoints.json").is_file():
        raise FileNotFoundError(f"{object_id}: missing E02 diagnostic bank")
    e02_dir = RAL_V2_ROOT / object_id / "results" / "RAL_E02_paired_G20"
    rows = [
        json.loads(line)
        for line in (e02_dir / "e02_candidates.jsonl").read_text().splitlines()
        if line.strip()
    ]
    rows_by_task = {}
    for row in rows:
        rows_by_task.setdefault(row["endpoint_id"], []).append(row)
    diagnostic_cohorts = json.loads(
        (RAL_V2_ROOT / object_id / "e02_diagnostic_cohorts.json").read_text()
    )
    ordered_ids = _ordered_task_ids(
        diagnostic_cohorts, ("diagnostic_calibration", "diagnostic_test")
    )
    order_index = {task_id: i for i, task_id in enumerate(ordered_ids)}
    tids = [
        task_id
        for task_id in tids
        if any(
            bool(row["hard_pass"])
            and float((row.get("candidate_meta") or {}).get("amplitude", 0.0)) > 0.0
            for row in rows_by_task.get(task_id, [])
        )
    ][:N_TASKS]
    write_json(out_dir / "e07_selected_tasks.json", {
        "task_ids": tids,
        "n": len(tids),
        "target_n": N_TASKS,
        "source": "E02 diagnostic-test curved hard-pass candidates",
    })
    spec = get_object(object_id)
    gman = load_grasp_manifest(object_id)
    subset = list(gman[f"{cfg.grasp_subset}_indices"])
    robot, obj_cmodel, grasp_by_id_all, _, _, _ = _load_robot_and_object(object_id)
    grasp_by_id = {i: grasp_by_id_all[g] for i, g in enumerate(subset)}
    grasp_ids = list(range(len(subset)))
    fa_rt, h_e, t_e = load_calibrated_runtime(cfg.paths.family_aware_checkpoint, torch.device(cfg.device))
    grasp_feat = torch.as_tensor(load_grasp_features(str(spec.grasp_fps40_path)), dtype=torch.float32)[subset]
    mode_index = ModeIndex(num_grasps=len(grasp_ids), num_families=8)
    base_cfg = make_repair_config(cfg)
    A = action_matrix(mode_index, base_cfg.mu_rg, base_cfg.mu_sw, dtype=torch.float64)
    weights = ProposalWeights(
        lambda_sdp=1.0, lambda_pos=0.0, lambda_btl=0.0, lambda_dev=0.0, lambda_cmp=0.0,
        lambda_ctl=0.0, t_s=1.0, t_p=1.0, t_b=0.3,
    )
    settings = [(a, math.radians(td), td) for a in ALPHA_GRID for td in TAU_GRID]
    seed = int(cfg.seed)
    ckpt = JsonlResume(
        out_dir / "e07_rows.jsonl", ("task_id", "method", "seed"),
        config_hash=cfg.config_hash, resume=True,
    )
    n_new = 0
    for tid in tids:
        npz = dict(np.load(bank / f"{tid}.npz", allow_pickle=False))
        se2_line = np.asarray(npz["se2"], dtype=np.float64)
        pos0 = torch.as_tensor(npz["pos0"], dtype=torch.float32)
        rot0 = torch.as_tensor(npz["rot0"], dtype=torch.float32)
        task_rows = rows_by_task.get(tid) or []
        candidates = [
            row
            for row in task_rows
            if bool(row["hard_pass"])
            and float((row.get("candidate_meta") or {}).get("amplitude", 0.0)) > 0.0
        ]
        if not candidates:
            raise RuntimeError(f"{object_id} {tid}: no held-out curved hard-pass spline")
        selected = min(
            candidates,
            key=lambda row: (
                float(row["c_star"]),
                float(row["j_shgdp"]),
                int(row["candidate_i"]),
            ),
        )
        amplitudes = sorted({
            float((row.get("candidate_meta") or {})["amplitude"])
            for row in task_rows
            if "amplitude" in (row.get("candidate_meta") or {})
        })
        pool = _pool_by_hash(
            se2_line,
            cfg,
            object_radius=float(spec.object_radius),
            seed=int(cfg.seed) + 1000 * int(order_index[tid]),
            amplitudes=np.asarray(amplitudes, dtype=np.float64),
            max_direction_trial=3000,
            need_hashes={selected["candidate_hash"]},
        )
        se2 = np.asarray(pool[selected["candidate_hash"]][0], dtype=np.float64)
        fa_fn = make_local_cost_fn(
            fa_rt, grasp_feat, grasp_ids, pos0, rot0, h_e, t_e,
            gamma_e=float(cfg.surrogate.gamma_e),
        )
        ctrl = fit_initial_spline(se2, cfg.proposal.n_ctrl, degree=cfg.proposal.degree)
        for alpha, tau_j, tau_deg in settings:
            method = f"a{alpha}_t{tau_deg}"
            if ckpt.has(tid, method, seed):
                continue
            if n_new >= max_new:
                write_json(out_dir / "e07_summary.json", {
                    "object_id": object_id, "n_rows": len(ckpt.rows),
                    "rank_vs_resolution": _rank(ckpt.rows, 17.2), "partial": True,
                })
                return RECYCLE
            print(f"[e07] {object_id} {tid} alpha={alpha} tau={tau_deg}", flush=True)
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
            h = _verify_se2(robot, obj_cmodel, grasp_by_id, grasp_ids, se2_r.se2, pos0, rot0, mode_index, rcfg)
            p_bar = torch.as_tensor(se2_r.se2, dtype=torch.float64)
            n_int = rcfg.n_ctrl - 2
            _, terms = compute_j_pr(
                p_bar, se2_r.s_values, fa_fn, A,
                torch.as_tensor(ctrl, dtype=torch.float64),
                torch.zeros(n_int, 3, dtype=torch.float64),
                weights, mode_index=mode_index, lambda_rg=rcfg.lambda_rg, lambda_sw=rcfg.lambda_sw,
            )
            c_star = float(h.c_star) if h.hard_pass else None
            ckpt.commit(annotate_row({
                "experiment_id": "e07", "object_id": object_id, "task_id": tid,
                "split": "sensitivity", "seed": seed, "method": method,
                "resolution_scale": alpha, "tau_joint_deg": tau_deg,
                "final_hard_pass": bool(h.hard_pass),
                "final_c_star": c_star,
                "final_n_regrasp": h.n_rg_star, "final_n_switch": h.n_sw_star,
                "final_j_shgdp": float(h.j_shgdp) if math.isfinite(h.j_shgdp) else None,
                "j_esdp": float(terms.j_sdp),
                "stratum": _stratum(bool(h.hard_pass), c_star),
            }, config_hash=cfg.config_hash))
            n_new += 1
    write_json(out_dir / "e07_summary.json", {
        "object_id": object_id, "n_rows": len(ckpt.rows), "n_tasks": len(tids),
        "rank_vs_resolution": _rank(ckpt.rows, 17.2), "partial": False,
    })
    print(f"[e07] {object_id} done rows={len(ckpt.rows)}", flush=True)
    return 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--object-id", required=True)
    ap.add_argument("--max-new", type=int, default=MAX_NEW)
    args = ap.parse_args()
    raise SystemExit(run_object(args.object_id, args.max_new))


if __name__ == "__main__":
    main()
