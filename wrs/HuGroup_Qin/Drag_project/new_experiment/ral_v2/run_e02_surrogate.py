"""RAL-E02: matched compact-path surrogate ranking against hard scores."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import kendalltau, spearmanr

from dataclasses import replace

from new_experiment.common.config import load_config
from new_experiment.common.pool_utils import make_repair_config
from new_experiment.core.ebm_bridge import (
    load_calibrated_runtime,
    load_grasp_features,
    make_local_cost_fn,
)
from new_experiment.core.mode_index import ModeIndex, action_matrix
from new_experiment.core.proposal import ProposalWeights, compute_j_pr
from new_experiment.core.repair_v2 import RepairConfig, verify_se2_with_inputs
from new_experiment.core.softdp import (
    local_cost_normalized,
    pointwise_term,
    pose_score,
    two_stage_softdp_fast,
)
from new_experiment.core.transition_prior import prior_lambdas, prior_spec
from new_experiment.paths import NEW_EXPERIMENT_ROOT, ensure_pythonpath
from new_experiment.ral_v2 import GAMMA_E_PROPOSED, PROTOCOL_VERSION
from new_experiment.ral_v2.campaign import CAMPAIGN, write_job_done
from new_experiment.ral_v2.attach_full40_masks import _load_robot_and_object
from new_experiment.ral_v2.e02_candidates import (
    CANDIDATES_PER_TARGET,
    generate_compact_candidates,
    protocol_meta,
    stretch_targets,
)
from new_experiment.ral_v2.atomic_io import write_json_atomic
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT, load_grasp_manifest
from new_experiment.ral_v2.hash_utils import file_sha1, stable_hash
from new_experiment.ral_v2.objects import get_object
from new_experiment.ral_v2.stretch import stretch_ratio

ensure_pythonpath()

COHORT_TASK_LIMITS = {
    "diagnostic_calibration": 20,
    "diagnostic_test": 40,
}
COHORT_RESUME_PREFIX_LIMITS = {
    "diagnostic_calibration": 10,
    "diagnostic_test": 20,
}
TASK_ORDER_POLICY = "existing_30_then_extension_v1"


def _ordered_task_ids(cohorts: dict, cohort_keys: tuple[str, ...]) -> list[str]:
    prefix = []
    extension = []
    for key in cohort_keys:
        ids = list(cohorts.get(key) or [])
        limit = min(len(ids), COHORT_TASK_LIMITS.get(key, len(ids)))
        prefix_limit = min(limit, COHORT_RESUME_PREFIX_LIMITS.get(key, limit))
        prefix.extend(ids[:prefix_limit])
        extension.extend(ids[prefix_limit:limit])
    return prefix + extension


def _rank_corr(soft: list[float], hard: list[float]) -> dict:
    s = np.asarray(soft, dtype=np.float64)
    h = np.asarray(hard, dtype=np.float64)
    if s.size < 3 or np.unique(h).size < 2:
        return {"spearman": float("nan"), "kendall": float("nan"), "n": int(s.size)}
    rho = spearmanr(s, h).correlation
    tau = kendalltau(s, h).correlation
    return {
        "spearman": float(rho) if rho == rho else float("nan"),
        "kendall": float(tau) if tau == tau else float("nan"),
        "n": int(s.size),
    }


def _soft_scores(se2, s_values, local_cost_fn, mode_index, rcfg) -> dict:
    A = action_matrix(mode_index, rcfg.mu_rg, rcfg.mu_sw, dtype=torch.float64)
    p = torch.as_tensor(se2, dtype=torch.float64)
    s = torch.as_tensor(s_values, dtype=torch.float64)
    ctrl0 = torch.zeros(int(rcfg.n_ctrl), 3, dtype=torch.float64)
    delta = torch.zeros(int(rcfg.n_ctrl) - 2, 3, dtype=torch.float64)
    weights = ProposalWeights(
        lambda_sdp=1.0, lambda_pos=0.0, lambda_btl=0.0, lambda_dev=0.0
    )
    j_pr, terms = compute_j_pr(
        p, s, local_cost_fn, A, ctrl0, delta, weights,
        mode_index=mode_index,
        lambda_rg=rcfg.lambda_rg,
        lambda_sw=rcfg.lambda_sw,
    )
    c = local_cost_fn(p)
    c_bar = local_cost_normalized(c, c.shape[0])
    j_esdp, _ = two_stage_softdp_fast(
        c_bar, mode_index, rcfg.lambda_rg, rcfg.lambda_sw, 1.0
    )
    return {
        "j_pr": float(j_pr.item()),
        "j_esdp": float(j_esdp.item()),
        "j_pos": float(pointwise_term(pose_score(c, 1.0)).item()),
        "j_best": float(terms.j_best),
    }


def _task_metrics(rows: list[dict]) -> dict:
    hard_c = [
        float(r["c_star"]) if math.isfinite(float(r["c_star"])) else 1e6
        for r in rows
    ]
    hard_j = [
        float(r["j_shgdp"]) if math.isfinite(float(r["j_shgdp"])) else 1e6
        for r in rows
    ]
    scores = {
        "j_esdp": [float(r["j_esdp"]) for r in rows],
        "j_pos": [float(r["j_pos"]) for r in rows],
        "j_best": [float(r["j_best"]) for r in rows],
    }
    if all("j_esdp_without_beta" in r for r in rows):
        scores["j_esdp_without_beta"] = [
            float(r["j_esdp_without_beta"]) for r in rows
        ]
    return {
        "endpoint_id": rows[0]["endpoint_id"],
        "n_candidates": len(rows),
        "mean_stretch": float(np.mean([float(r["stretch"]) for r in rows])),
        "scores": {
            name: {
                "rank_vs_c_star": _rank_corr(values, hard_c),
                "rank_vs_j_shgdp": _rank_corr(values, hard_j),
            }
            for name, values in scores.items()
        },
    }


def _mean_finite(task_metrics: list[dict], score: str, target: str, stat: str) -> float:
    values = [
        t["scores"][score][target][stat]
        for t in task_metrics
        if score in t["scores"]
        and math.isfinite(t["scores"][score][target][stat])
    ]
    return float(np.mean(values)) if values else float("nan")


def run_e02(
    object_id: str,
    *,
    config_path: Path,
    out_dir: Path,
    grasp_subset: str = "G20",
    max_tasks: int | None = None,
    gamma_e: float = GAMMA_E_PROPOSED,
    cohort_keys: tuple[str, ...] = ("diagnostic_calibration", "diagnostic_test"),
    bank_dir: Path | None = None,
    cohorts_path: Path | None = None,
    stretch_max: float | None = None,
    heartbeat_path: Path | None = None,
    campaign: str = CAMPAIGN,
) -> Path:
    cfg = load_config(str(config_path), data_mode="full")
    if stretch_max is not None:
        cfg = replace(cfg, stretch_max=float(stretch_max))
    rcfg = make_repair_config(cfg)
    spec = get_object(object_id)
    manifest = load_grasp_manifest(object_id)
    cohort_file = Path(cohorts_path) if cohorts_path else (RAL_V2_ROOT / object_id / "cohorts.json")
    cohorts = json.loads(cohort_file.read_text())
    bank = Path(bank_dir) if bank_dir else (RAL_V2_ROOT / object_id / "straight_bank")
    task_ids = _ordered_task_ids(cohorts, cohort_keys)
    if max_tasks is not None:
        task_ids = task_ids[: int(max_tasks)]

    subset_idxs = list(manifest[f"{grasp_subset}_indices"])
    K = len(subset_idxs)
    mode_index = ModeIndex(num_grasps=K, num_families=8)
    lam_rg, lam_sw = prior_lambdas(float(cfg.graph.lambda_eval))
    expected_candidates = 1 + len(stretch_targets(float(cfg.stretch_max))) * CANDIDATES_PER_TARGET

    go_ckpt = str(getattr(cfg.paths, "grasp_only_checkpoint", "") or "")
    has_grasp_only = bool(go_ckpt and Path(go_ckpt).is_file())
    run_meta = {
        "experiment_id": "RAL_E02",
        "protocol_version": PROTOCOL_VERSION,
        "campaign": campaign,
        "prior_spec": prior_spec(float(cfg.graph.lambda_eval)),
        "object_id": object_id,
        "candidate_protocol": protocol_meta(cfg, float(spec.object_radius)),
        "cohort_split_hash": cohorts.get("split_hash"),
        "task_ids_hash": stable_hash(task_ids),
        "n_tasks": len(task_ids),
        "cohort_task_limits": COHORT_TASK_LIMITS,
        "cohort_resume_prefix_limits": COHORT_RESUME_PREFIX_LIMITS,
        "task_order_policy": TASK_ORDER_POLICY,
        "grasp_subset": grasp_subset,
        "grasp_indices": subset_idxs,
        "gamma_e": float(gamma_e),
        "score_protocol": [
            "j_esdp",
            "j_pos",
            "j_best",
            "j_esdp_without_beta_if_available",
        ],
        "lambda_eval": float(cfg.graph.lambda_eval),
        "tau_joint_deg": float(cfg.graph.tau_joint_deg),
        "family_aware_checkpoint_hash": file_sha1(cfg.paths.family_aware_checkpoint),
        "grasp_only_checkpoint_hash": file_sha1(go_ckpt) if has_grasp_only else None,
    }
    run_meta["run_hash"] = stable_hash(run_meta)

    out_dir.mkdir(parents=True, exist_ok=True)
    rows_path = out_dir / "e02_candidates.jsonl"
    metrics_path = out_dir / "e02_task_metrics.jsonl"
    meta_path = out_dir / "e02_run_meta.json"
    if (rows_path.is_file() or metrics_path.is_file()) and not meta_path.is_file():
        raise RuntimeError(f"{out_dir}: legacy rows lack e02_run_meta.json")
    if meta_path.is_file():
        old_meta = json.loads(meta_path.read_text())
        if old_meta.get("run_hash") != run_meta["run_hash"]:
            raise RuntimeError(
                f"E02 resume hash mismatch: {old_meta.get('run_hash')} "
                f"!= {run_meta['run_hash']}"
            )
    else:
        meta_path.write_text(json.dumps(run_meta, indent=2, sort_keys=True) + "\n")

    existing_by_eid: dict[str, list[dict]] = {}
    if rows_path.is_file():
        for line in rows_path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("run_hash") != run_meta["run_hash"]:
                    raise RuntimeError(f"{row.get('endpoint_id')}: row run hash mismatch")
                existing_by_eid.setdefault(row["endpoint_id"], []).append(row)
    dropped = False
    keep: dict[str, list[dict]] = {}
    for eid, rows in existing_by_eid.items():
        indices = sorted(int(r["candidate_i"]) for r in rows)
        if indices == list(range(expected_candidates)):
            keep[eid] = rows
            continue
        dropped = True
        print(f"{eid[:8]} drop incomplete {indices}", flush=True)
    if dropped:
        tmp = rows_path.with_suffix(".jsonl.tmp")
        with tmp.open("w", encoding="utf-8") as f:
            for rows in keep.values():
                for row in sorted(rows, key=lambda r: int(r["candidate_i"])):
                    f.write(json.dumps(row, sort_keys=True) + "\n")
        tmp.replace(rows_path)
    existing_by_eid = keep
    if heartbeat_path is not None:
        write_json_atomic(heartbeat_path, {"ts": time.time(), "stage": "e02", "n_done": len(existing_by_eid)})

    existing_metrics: dict[str, dict] = {}
    for eid, rows in existing_by_eid.items():
        existing_metrics[eid] = _task_metrics(
            sorted(rows, key=lambda r: int(r["candidate_i"]))
        )
    with metrics_path.open("w", encoding="utf-8") as f:
        for eid in task_ids:
            if eid in existing_metrics:
                f.write(json.dumps(existing_metrics[eid], sort_keys=True) + "\n")

    if heartbeat_path is not None:
        write_json_atomic(heartbeat_path, {"ts": time.time(), "stage": "e02", "phase": "load"})
    robot, obj_cmodel, grasp_by_id_all, _, _, _ = _load_robot_and_object(object_id)
    grasp_by_id = {i: grasp_by_id_all[g] for i, g in enumerate(subset_idxs)}
    grasp_ids = list(range(K))
    fa_rt, h_e, t_e = load_calibrated_runtime(
        cfg.paths.family_aware_checkpoint, torch.device(cfg.device)
    )
    go_rt = go_h = go_t = None
    if has_grasp_only:
        go_rt, go_h, go_t = load_calibrated_runtime(
            go_ckpt, torch.device(cfg.device)
        )
    grasp_feat = torch.as_tensor(
        load_grasp_features(str(spec.grasp_fps40_path)), dtype=torch.float32
    )[subset_idxs]

    skipped: list[str] = []
    for ti, eid in enumerate(task_ids):
        if eid in existing_by_eid:
            print(f"[{ti + 1}/{len(task_ids)}] {eid[:8]} skip (resume)", flush=True)
            continue
        npz = dict(np.load(bank / f"{eid}.npz", allow_pickle=False))
        se2_line = np.asarray(npz["se2"], dtype=np.float64)
        pos0 = torch.as_tensor(npz["pos0"], dtype=torch.float32)
        rot0 = torch.as_tensor(npz["rot0"], dtype=torch.float32)
        if heartbeat_path is not None:
            write_json_atomic(heartbeat_path, {
                "ts": time.time(), "stage": "e02", "eid": eid, "phase": "candidates",
            })
        bundle = generate_compact_candidates(
            se2_line,
            cfg,
            object_radius=float(spec.object_radius),
            seed=int(cfg.seed) + 1000 * ti,
            strict=False,
        )
        if bundle is None:
            print(f"[{ti + 1}/{len(task_ids)}] {eid[:8]} skip (stretch bins)", flush=True)
            skipped.append(eid)
            continue
        local_cost_fn = make_local_cost_fn(
            fa_rt, grasp_feat, grasp_ids, pos0, rot0, h_e, t_e,
            gamma_e=float(gamma_e),
        )
        go_fn = None
        if go_rt is not None:
            go_fn = make_local_cost_fn(
                go_rt, grasp_feat, grasp_ids, pos0, rot0, go_h, go_t,
                gamma_e=float(gamma_e),
            )

        task_rows = []
        for ci, se2 in enumerate(bundle.se2_list):
            if heartbeat_path is not None:
                write_json_atomic(heartbeat_path, {
                    "ts": time.time(), "stage": "e02", "eid": eid, "ci": ci,
                })
            soft = _soft_scores(
                se2, bundle.s_values[ci], local_cost_fn, mode_index, rcfg
            )
            if go_fn is not None:
                soft["j_esdp_without_beta"] = _soft_scores(
                    se2, bundle.s_values[ci], go_fn, mode_index, rcfg
                )["j_esdp"]
            hres, _ = verify_se2_with_inputs(
                robot, obj_cmodel, grasp_by_id, grasp_ids, se2, pos0, rot0,
                mode_index,
                RepairConfig(
                    weights=rcfg.weights,
                    mu_rg=1.0,
                    mu_sw=1.0,
                    lambda_rg=lam_rg,
                    lambda_sw=lam_sw,
                    tau_joint=float(np.deg2rad(cfg.graph.tau_joint_deg)),
                    family_joints=(0, 2, 4),
                ),
            )
            task_rows.append({
                "endpoint_id": eid,
                "candidate_i": ci,
                "candidate_hash": bundle.meta[ci]["candidate_hash"],
                "candidate_meta": bundle.meta[ci],
                "run_hash": run_meta["run_hash"],
                "campaign": campaign,
                "prior_spec": run_meta["prior_spec"],
                "gamma_e": float(gamma_e),
                "K": K,
                "grasp_subset": grasp_subset,
                "n_ctrl": int(rcfg.n_ctrl),
                **soft,
                "c_star": (
                    float(hres.c_star) if hres.c_star is not None else float("inf")
                ),
                "j_shgdp": (
                    float(hres.j_shgdp)
                    if hres.j_shgdp is not None
                    else float("inf")
                ),
                "hard_pass": bool(hres.hard_pass),
                "stretch": float(stretch_ratio(
                    se2, se2_line, float(spec.object_radius)
                )),
                "self_intersects_xy": False,
            })

        metric = _task_metrics(task_rows)
        with rows_path.open("a", encoding="utf-8") as f:
            for row in task_rows:
                f.write(json.dumps(row, sort_keys=True) + "\n")
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(metric, sort_keys=True) + "\n")
        existing_by_eid[eid] = task_rows
        existing_metrics[eid] = metric
        tau = metric["scores"]["j_esdp"]["rank_vs_j_shgdp"]["kendall"]
        print(
            f"[{ti + 1}/{len(task_ids)}] {eid[:8]} "
            f"n={len(task_rows)} tau_j={tau:.3f}",
            flush=True,
        )

    task_metrics = [existing_metrics[eid] for eid in task_ids if eid in existing_metrics]
    score_names = ["j_esdp", "j_pos", "j_best"]
    if has_grasp_only:
        score_names.append("j_esdp_without_beta")
    summary = {
        **run_meta,
        "status": "ok",
        "n_skip": len(skipped),
        "skipped_ids": skipped,
        "n_candidates_per_task": expected_candidates,
        "score_summary": {
            score: {
                "mean_spearman_vs_c_star": _mean_finite(
                    task_metrics, score, "rank_vs_c_star", "spearman"
                ),
                "mean_kendall_vs_c_star": _mean_finite(
                    task_metrics, score, "rank_vs_c_star", "kendall"
                ),
                "mean_spearman_vs_j_shgdp": _mean_finite(
                    task_metrics, score, "rank_vs_j_shgdp", "spearman"
                ),
                "mean_kendall_vs_j_shgdp": _mean_finite(
                    task_metrics, score, "rank_vs_j_shgdp", "kendall"
                ),
            }
            for score in score_names
        },
        "task_metrics": task_metrics,
        "candidates_jsonl": str(rows_path),
    }
    out = out_dir / "e02_results.json"
    out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    if set(existing_by_eid) | set(skipped) >= set(task_ids):
        write_job_done(
            out_dir / "e02.done.json",
            job=f"e02_{object_id}_{grasp_subset}",
            artifact=rows_path,
            n=len(existing_by_eid),
            extra={
                "config_hash": run_meta["run_hash"],
                "run_hash": run_meta["run_hash"],
                "n_tasks": len(task_ids),
                "n_skip": len(skipped),
            },
        )
    return out


def main():
    ap = argparse.ArgumentParser(description="RAL-E02 compact surrogate ranking")
    ap.add_argument("--object-id", required=True)
    ap.add_argument("--config", default="")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--grasp-subset", default="G20")
    ap.add_argument("--max-tasks", type=int, default=None)
    ap.add_argument("--gamma-e", type=float, default=GAMMA_E_PROPOSED)
    ap.add_argument("--bank-dir", default="")
    ap.add_argument("--cohorts-path", default="")
    ap.add_argument("--stretch-max", type=float)
    args = ap.parse_args()
    cfg_path = Path(args.config) if args.config else (
        NEW_EXPERIMENT_ROOT
        / "configs"
        / f"experiment_ral_v2_{args.object_id}.yaml"
    )
    out_dir = Path(args.out_dir) if args.out_dir else (
        RAL_V2_ROOT / args.object_id / "results" / "RAL_E02"
    )
    print("wrote", run_e02(
        args.object_id,
        config_path=cfg_path,
        out_dir=out_dir,
        grasp_subset=args.grasp_subset,
        max_tasks=args.max_tasks,
        gamma_e=args.gamma_e,
        bank_dir=Path(args.bank_dir) if args.bank_dir else None,
        cohorts_path=Path(args.cohorts_path) if args.cohorts_path else None,
        stretch_max=args.stretch_max,
        campaign=CAMPAIGN,
    ))


if __name__ == "__main__":
    main()
