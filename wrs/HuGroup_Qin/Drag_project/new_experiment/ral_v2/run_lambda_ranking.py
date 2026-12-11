"""E02-pool Lambda ranking: rho(J_esdp, J_shgdp(Λ)), Top-10 hard-pass / best J."""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from new_experiment.common.config import load_config
from new_experiment.common.pool_utils import make_repair_config
from new_experiment.common.resume import JsonlResume
from new_experiment.common.results_io import annotate_row, write_json
from new_experiment.core.ebm_bridge import (
    load_calibrated_runtime,
    load_grasp_features,
    make_local_cost_fn,
)
from new_experiment.core.hgdp_spectrum import log_w_by_rs, s_h_from_log_w
from new_experiment.core.mode_index import ModeIndex
from new_experiment.core.repair_v2 import RepairConfig, verify_se2_with_inputs
from new_experiment.core.transition_prior import layer_probabilities, num_release_layers, prior_lambdas
from new_experiment.paths import ensure_pythonpath
from new_experiment.ral_v2.attach_full40_masks import _load_robot_and_object
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT, load_grasp_manifest
from new_experiment.ral_v2.objects import get_object
from new_experiment.ral_v2.rescore_e02_without_beta import _pool_by_hash
from new_experiment.ral_v2.run_e02_surrogate import _ordered_task_ids, _soft_scores
ensure_pythonpath()

LAMBDAS = (0.1, 0.25, 0.5, 1.0)
RECYCLE = 75


def _j_from_log_w(log_w, lam, mode_index, m_layers) -> float:
    lam_rg, lam_sw = prior_lambdas(float(lam))
    prior = layer_probabilities(lam_rg, lam_sw, mode_index, m_layers)
    sc = s_h_from_log_w(log_w, prior, num_modes=int(mode_index.num_modes))
    if not math.isfinite(sc.log_s_h):
        return float("inf")
    return float(-sc.log_s_h)


def _task_rank(rows: list[dict], lam: float) -> dict:
    hard_key = f"j_shgdp_{lam:g}"
    soft_key = f"j_esdp_{lam:g}"
    soft = [float(r[soft_key]) for r in rows]
    hard = [float(r[hard_key]) for r in rows]
    finite = [(s, h) for s, h in zip(soft, hard) if math.isfinite(s) and math.isfinite(h)]
    rho = float("nan")
    if len(finite) >= 3:
        rho = float(spearmanr([x[0] for x in finite], [x[1] for x in finite]).correlation or math.nan)
    order = sorted(range(len(rows)), key=lambda i: soft[i])
    topk = order[: min(10, len(order))]
    hp = sum(1 for i in topk if bool(rows[i]["hard_pass"]))
    best_all = min((h for h in hard if math.isfinite(h)), default=float("inf"))
    best_top = min((hard[i] for i in topk if math.isfinite(hard[i])), default=float("inf"))
    return {
        "n": len(rows),
        "spearman_esdp_vs_shgdp": rho,
        "top10_hard_pass": hp / max(1, len(topk)),
        "top10_best_j_shgdp": best_top,
        "pool_best_j_shgdp": best_all,
    }


def _summarize(rows: list[dict]) -> dict:
    by = {}
    for r in rows:
        by.setdefault(r["endpoint_id"], []).append(r)
    out = {}
    for lam in LAMBDAS:
        mets = [_task_rank(rs, lam) for rs in by.values() if len(rs) >= 3]
        if not mets:
            out[f"{lam:g}"] = {"n_tasks": 0}
            continue
        out[f"{lam:g}"] = {
            "n_tasks": len(mets),
            "mean_spearman": float(np.nanmean([m["spearman_esdp_vs_shgdp"] for m in mets])),
            "mean_top10_hard_pass": float(np.mean([m["top10_hard_pass"] for m in mets])),
            "mean_top10_best_j_shgdp": float(np.nanmean([m["top10_best_j_shgdp"] for m in mets])),
            "mean_pool_best_j_shgdp": float(np.nanmean([m["pool_best_j_shgdp"] for m in mets])),
        }
    return out


def run_object(object_id: str, max_new: int) -> int:
    cfg = load_config(f"new_experiment/configs/experiment_ral_v2_{object_id}.yaml")
    root = RAL_V2_ROOT / object_id
    e02_dir = root / "results" / "RAL_E02_paired_G20"
    if not (e02_dir / "e02_run_meta.json").is_file():
        e02_dir = root / "results" / "RAL_E02"
    e02_meta = json.loads((e02_dir / "e02_run_meta.json").read_text())
    e02_rows = [json.loads(l) for l in (e02_dir / "e02_candidates.jsonl").open() if l.strip()]
    by_eid = {}
    for r in e02_rows:
        by_eid.setdefault(r["endpoint_id"], []).append(r)
    coh = root / "e02_diagnostic_cohorts.json"
    if not coh.is_file():
        coh = root / "cohorts.json"
    cohorts = json.loads(coh.read_text())
    ordered_ids = _ordered_task_ids(
        cohorts, ("diagnostic_calibration", "diagnostic_test")
    )
    order_index = {endpoint_id: i for i, endpoint_id in enumerate(ordered_ids)}
    task_ids = [
        endpoint_id
        for endpoint_id in cohorts["diagnostic_test"]
        if endpoint_id in by_eid
    ]
    cfg = replace(cfg, stretch_max=float(e02_meta["candidate_protocol"]["stretch_max"]))
    out_dir = root / "results" / "lambda_ranking_paired_v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = get_object(object_id)
    gman = load_grasp_manifest(object_id)
    subset = list(gman["G20_indices"])
    robot, obj_cmodel, grasp_by_id_all, _, _, _ = _load_robot_and_object(object_id)
    grasp_by_id = {i: grasp_by_id_all[g] for i, g in enumerate(subset)}
    grasp_ids = list(range(len(subset)))
    mode_index = ModeIndex(num_grasps=len(grasp_ids), num_families=8)
    rcfg = make_repair_config(cfg)
    fa_rt, h_e, t_e = load_calibrated_runtime(
        cfg.paths.family_aware_checkpoint, torch.device(cfg.device)
    )
    grasp_feat = torch.as_tensor(
        load_grasp_features(str(spec.grasp_fps40_path)), dtype=torch.float32
    )[subset]
    vcfg = RepairConfig(
        weights=rcfg.weights, mu_rg=1.0, mu_sw=1.0,
        lambda_rg=rcfg.lambda_rg, lambda_sw=rcfg.lambda_sw,
        tau_joint=float(np.deg2rad(cfg.graph.tau_joint_deg)),
        family_joints=(0, 2, 4),
    )
    bank = root / "e02_diagnostic_bank_v1"
    if not (bank / "endpoints.json").is_file():
        bank = root / "straight_bank"
    ckpt = JsonlResume(
        out_dir / "lambda_rank_rows.jsonl",
        ("endpoint_id", "candidate_i"),
        config_hash="lambda_rank_v2",
        resume=True,
    )
    miss_path = out_dir / "missing_hashes.json"
    missing_keys = {
        (a, int(b)) for a, b in (json.loads(miss_path.read_text()) if miss_path.is_file() else [])
    }
    n_new = 0
    for ti, eid in enumerate(task_ids):
        pending = [
            r for r in by_eid[eid]
            if not ckpt.has(eid, int(r["candidate_i"]))
            and (eid, int(r["candidate_i"])) not in missing_keys
        ]
        if not pending:
            continue
        npz = dict(np.load(bank / f"{eid}.npz", allow_pickle=False))
        se2_line = np.asarray(npz["se2"], dtype=np.float64)
        pos0 = torch.as_tensor(npz["pos0"], dtype=torch.float32)
        rot0 = torch.as_tensor(npz["rot0"], dtype=torch.float32)
        local_cost_fn = make_local_cost_fn(
            fa_rt, grasp_feat, grasp_ids, pos0, rot0, h_e, t_e,
            gamma_e=float(cfg.surrogate.gamma_e),
        )
        amps = sorted({
            float(r["candidate_meta"]["amplitude"])
            for r in by_eid[eid]
            if "amplitude" in r.get("candidate_meta", {})
        })
        by_hash = _pool_by_hash(
            se2_line, cfg, object_radius=float(spec.object_radius),
            seed=int(cfg.seed) + 1000 * int(order_index[eid]),
            amplitudes=np.asarray(amps, dtype=np.float64) if amps else np.geomspace(5e-3, 3.0, 28),
            max_direction_trial=3000, need_hashes={r["candidate_hash"] for r in pending},
            strict=False,
        )
        for e02r in pending:
            if n_new >= max_new:
                write_json(out_dir / "lambda_rank_summary.json", {
                    "object_id": object_id, "n_rows": len(ckpt.rows),
                    "by_lambda": _summarize(ckpt.rows), "partial": True,
                })
                return RECYCLE
            pair = by_hash.get(e02r["candidate_hash"])
            ci = int(e02r["candidate_i"])
            if pair is None:
                missing_keys.add((eid, ci))
                miss_path.write_text(json.dumps(sorted(missing_keys), indent=2) + "\n")
                print(f"[lambda] {object_id} {eid[:8]} c{ci} hash miss", flush=True)
                continue
            hres, inputs = verify_se2_with_inputs(
                robot, obj_cmodel, grasp_by_id, grasp_ids,
                pair[0], pos0, rot0, mode_index, vcfg,
            )
            m_layers = num_release_layers(int(inputs.valid.shape[0]))
            log_w = log_w_by_rs(inputs.valid, inputs.drag_valid, mode_index)
            row = {
                "endpoint_id": eid, "candidate_i": ci,
                "hard_pass": bool(hres.hard_pass),
                "c_star": float(hres.c_star) if hres.c_star is not None else float("inf"),
            }
            with torch.no_grad():
                for lam in LAMBDAS:
                    lam_rg, lam_sw = prior_lambdas(lam)
                    rcfg_lam = replace(
                        rcfg, lambda_rg=lam_rg, lambda_sw=lam_sw
                    )
                    row[f"j_esdp_{lam:g}"] = _soft_scores(
                        pair[0], pair[1], local_cost_fn, mode_index, rcfg_lam
                    )["j_esdp"]
                    row[f"j_shgdp_{lam:g}"] = _j_from_log_w(
                        log_w, lam, mode_index, m_layers
                    )
            ckpt.commit(annotate_row(row, config_hash="lambda_rank_v2"))
            n_new += 1
            print(f"[lambda] {object_id} {eid[:8]} c{ci} pass={hres.hard_pass}", flush=True)
    write_json(out_dir / "lambda_rank_summary.json", {
        "object_id": object_id, "n_rows": len(ckpt.rows), "n_tasks": len(task_ids),
        "lambdas": list(LAMBDAS), "by_lambda": _summarize(ckpt.rows), "partial": False,
    })
    print(f"[lambda] {object_id} done rows={len(ckpt.rows)}", flush=True)
    return 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--object-id", required=True)
    ap.add_argument("--max-new", type=int, default=8)
    args = ap.parse_args()
    raise SystemExit(run_object(args.object_id, args.max_new))


if __name__ == "__main__":
    main()
