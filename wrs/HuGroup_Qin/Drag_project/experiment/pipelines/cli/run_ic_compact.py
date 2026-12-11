"""Compact IC Union-repair campaign CLI (raw-recovery redesign).

Actions:
  sanity     — fixed high-recovery baseline (0.25, 2, 0, 0, 0.1) on primary panel
  surrogate  — per-arm Optuna (sdp/pos/noise; dev=cmp=0) + Union verify; pick winner
  ablation   — alias of surrogate
  stage1     — CP Optuna (sdp/pos/dev/noise; cmp=0), 30 unique
  stage2     — 6 diverse configs under Union progressive shell
  pareto     — R_raw gate + 2D utopia knee
  cmp_sweep  — freeze knee; sweep lambda_cmp only
  seed_reval — seed-1 for endpoints+knee; seed-2 for final knee
  holdout    — final knee on frozen holdout × 3 seeds
  summarize  — write tables / status
  campaign   — run stages in order (resume-safe)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiment.lib.core.config import load_experiment_config
from experiment.pipelines.cli import run_bo_v2 as bo_v2_cli
from experiment.pipelines.cli.run_bo_ic import _build_tasks
from experiment.pipelines.experiments.bo_common import BORunner
from experiment.protocol_v2.bo_ic import IC_FIXED_RUNTIME, RECOVERY_GATE_TOLERANCE
from experiment.protocol_v2.bo_objectives import FixedScales
from experiment.protocol_v2.bo_v2 import CalibrationTask
from experiment.protocol_v2.ebm_bridge import load_calibrated_runtime
from experiment.protocol_v2.ic_compact import (
    ABLATION_BASE_PARAMS,
    CMP_SCREEN_N_TASKS,
    CUT_WINDOW,
    K_VERIFY,
    LAMBDA_CMP_GRID_COMPACT,
    MAX_PATCHES,
    N_CTRL,
    OPT_STEPS,
    PROTOCOL_TAG,
    R_THETA,
    SANITY_BASE_PARAMS,
    S_CHAINS,
    STAGE1_UNIQUE_COMPACT,
    STAGE2_DIVERSE_COMPACT,
    SURROGATE_ARM_IDS,
    SURROGATE_ARMS,
    SURROGATE_UNIQUE_COMPACT,
    SURROGATE_VERIFY_TOP,
    aggregate_panel_metrics,
    arm_params,
    bo_proxy_stage1_ic,
    compact_base_cfg,
    evaluate_trial_stage1_ic,
    freeze_knee_raw,
    pack_task_row,
    params_fingerprint_compact,
    primary_panel_ids,
    run_union_repair_one,
    sample_weights_compact,
    search_space_compact,
    search_space_surrogate,
    select_ablation_winner,
    select_cmp_weight,
    select_stage2_candidates_from_stage1,
    selection_scales_from_fixed,
    weights_from_params_compact,
)
from experiment.protocol_v2.proposal import ComponentScales, ProposalWeights
from experiment.protocol_v2.repair_v2 import PROTOCOL_VERSION


DEFAULT_OUT = "experiment/results/paper/bo_ic/ic_repair_compact_v2_raw"
DEFAULT_BO_DIR = "experiment/results/paper/bo_ic"
DEFAULT_BASE = "experiment/pipelines/pipeline_configs/core_exp.example.json"
DEFAULT_FA = "family_aware_ebm/checkpoints/family_aware_ebm/best.pt"
DEFAULT_GO = "family_aware_ebm/checkpoints/grasp_only_ebm/best.pt"


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--action", required=True, choices=(
        "sanity", "surrogate", "ablation", "stage1", "stage2", "pareto",
        "cmp_sweep", "seed_reval", "holdout", "summarize", "campaign",
    ))
    p.add_argument("--out_root", default=DEFAULT_OUT)
    p.add_argument("--bo_dir", default=DEFAULT_BO_DIR)
    p.add_argument("--base_config", default=DEFAULT_BASE)
    p.add_argument("--cache", default=bo_v2_cli._DEFAULT_CACHE)
    p.add_argument("--family_aware_checkpoint", default=DEFAULT_FA)
    p.add_argument("--grasp_only_checkpoint", default=DEFAULT_GO)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--seed_base", type=int, default=0)
    p.add_argument("--n_unique", type=int, default=None, help="Override unique Optuna budget")
    p.add_argument("--stage2_top", type=int, default=STAGE2_DIVERSE_COMPACT)
    p.add_argument("--max_tasks", type=int, default=None, help="Smoke: limit panel size")
    p.add_argument("--arm", default=None, help="Single arm for sanity/surrogate")
    p.add_argument("--winner_arm", default=None)
    return p


def _json_dump(path: Path, blob: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(blob, indent=2) + "\n", encoding="utf-8")


def _update_status(out_root: Path, **fields: Any) -> None:
    path = out_root / "STATUS.json"
    blob = {}
    if path.exists():
        blob = json.loads(path.read_text(encoding="utf-8"))
    blob.update(fields)
    blob["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    blob["protocol_tag"] = PROTOCOL_TAG
    _json_dump(path, blob)


def _resolve_ckpt(path: str) -> str:
    p = Path(path)
    if p.is_file():
        return str(p.resolve())
    root = Path(__file__).resolve().parents[3]
    alt = root / path
    if alt.is_file():
        return str(alt.resolve())
    raise SystemExit(f"checkpoint not found: {path}")


def _load_runner(args: argparse.Namespace) -> tuple[BORunner, float, float, str]:
    cfg = load_experiment_config(str(Path(args.base_config).expanduser().resolve()))
    if args.device is not None:
        cfg.device = args.device
    fa = _resolve_ckpt(args.family_aware_checkpoint)
    runner = BORunner(cfg, args.cache, family_aware_checkpoint=fa)
    h_e, t_e = bo_v2_cli._load_calibration(fa, runner.fa_rt.device, fa_rt=runner.fa_rt)
    return runner, float(h_e), float(t_e), fa


def _load_scales(bo_dir: Path) -> tuple[ComponentScales, FixedScales]:
    knee = json.loads((bo_dir / "knee.json").read_text(encoding="utf-8"))
    cal = json.loads((bo_dir / "calibration.json").read_text(encoding="utf-8"))
    scales = ComponentScales(**knee["component_scales"])
    bo_scales = FixedScales(**knee.get("bo_scales", cal["bo_scales"]))
    return scales, bo_scales


def _calibration_task_ids(bo_dir: Path) -> list[str]:
    cal = json.loads((bo_dir / "calibration.json").read_text(encoding="utf-8"))
    return list(cal["task_ids"])


def _holdout_task_ids(out_root: Path) -> list[str]:
    path = out_root / "holdout_task_ids.json"
    blob = json.loads(path.read_text(encoding="utf-8"))
    return list(blob["task_ids"])


def _base_cfg_with_scales(runner, scales, bo_scales) -> Any:
    cfg = compact_base_cfg(runner)
    return replace(
        cfg,
        scales=scales,
        selection_scales=selection_scales_from_fixed(bo_scales, scales),
        n_ctrl=8,  # build tasks at 8; refine to 13 per repair call
        S=S_CHAINS,
        K=K_VERIFY,
        opt_steps=OPT_STEPS,
        r_theta=R_THETA,
    )


def _load_arm_runtime(
    arm_id: str,
    *,
    runner: BORunner,
    fa_h_e: float,
    fa_t_e: float,
    grasp_ckpt: str,
) -> tuple[Any, float, float]:
    meta = SURROGATE_ARMS[arm_id]
    if meta["uses_grasp_only"]:
        fa_rt, h_e, t_e = load_calibrated_runtime(grasp_ckpt, device=runner.fa_rt.device)
        return fa_rt, float(h_e), float(t_e)
    return runner.fa_rt, float(fa_h_e), float(fa_t_e)


def _maybe_limit(ids: list[str], max_tasks: int | None) -> list[str]:
    if max_tasks is None:
        return ids
    return ids[: int(max_tasks)]


def _winner_arm_id(args: argparse.Namespace, out_root: Path) -> str:
    if args.winner_arm:
        return str(args.winner_arm)
    path = out_root / "winner_surrogate.json"
    if path.exists():
        return str(json.loads(path.read_text(encoding="utf-8"))["winner_arm_id"])
    raise SystemExit("winner_surrogate.json missing; run surrogate first or pass --winner_arm")


def _rebuild_tasks_for_arm(arm_id: str, tasks: list, fa_rt, runner, h_e: float, t_e: float) -> list:
    if not SURROGATE_ARMS[arm_id]["uses_grasp_only"]:
        return tasks
    from experiment.protocol_v2.ebm_bridge import make_local_cost_fn
    rebuilt: list[CalibrationTask] = []
    for task in tasks:
        ctx = task.context
        assert ctx is not None
        local = make_local_cost_fn(
            fa_rt, runner.gf_cpu, task.grasp_ids, task.pos0, task.rot0, h_e, t_e,
        )
        new_ctx = replace(ctx, local_cost_fn=local)
        rebuilt.append(replace(task, context=new_ctx))
    return rebuilt


def _eval_panel_union(
    *,
    tasks: list,
    cfg,
    runner: BORunner,
    fa_rt,
    h_e: float,
    t_e: float,
    params: dict[str, float],
    force_pos0: bool,
    seed_base: int,
    bo_scales: FixedScales,
    partial_path: Path | None = None,
    label: str = "",
) -> tuple[list[dict[str, Any]], dict[str, Any], float]:
    weights, noise, lr = weights_from_params_compact(params, force_lambda_pos_zero=force_pos0)
    t0 = time.perf_counter()
    done_map: dict[str, dict] = {}
    if partial_path is not None and partial_path.exists():
        done_map = {
            str(r["task_id"]): r
            for r in json.loads(partial_path.read_text(encoding="utf-8")).get("per_task", [])
        }
    for task in tasks:
        tid = str(task.task_id)
        if tid in done_map:
            continue
        res = run_union_repair_one(
            task, cfg,
            robot=runner.robot, obj_cmodel=runner.obj_cmodel,
            fa_rt=fa_rt, gf_cpu=runner.gf_cpu, h_e=h_e, t_e=t_e,
            weights=weights, noise_std=noise, lr=lr,
            seed_base=int(seed_base),
            n_ctrl=N_CTRL, cut_window=CUT_WINDOW, max_patches=MAX_PATCHES,
        )
        row = pack_task_row(res)
        done_map[tid] = row
        if partial_path is not None:
            per_task = [done_map[str(t.task_id)] for t in tasks if str(t.task_id) in done_map]
            _json_dump(partial_path, {"per_task": per_task, "label": label})
        print(
            f"  [{label}] {tid} raw={row['raw_recovery']} clean={row['clean_recovery']} "
            f"si={row['self_intersects']} t={row['elapsed_sec']:.1f}s",
            flush=True,
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    per_task = [done_map[str(t.task_id)] for t in tasks]
    metrics = aggregate_panel_metrics(per_task, bo_scales=bo_scales)
    return per_task, metrics, float(time.perf_counter() - t0)


def _run_optuna_unique(
    *,
    out_dir: Path,
    study_name: str,
    mode: str,
    force_pos0: bool,
    target_unique: int,
    seed: int,
    runner: BORunner,
    fa_rt,
    h_e: float,
    t_e: float,
    tasks: list,
    cfg,
) -> tuple[list[dict[str, Any]], dict[str, list]]:
    import optuna
    from optuna.trial import TrialState

    storage = f"sqlite:///{out_dir / f'{study_name}.db'}"
    study = optuna.create_study(
        directions=["minimize", "minimize"],
        study_name=study_name,
        storage=storage,
        load_if_exists=True,
        sampler=optuna.samplers.NSGAIISampler(seed=seed),
    )
    space = search_space_surrogate() if mode == "surrogate" else search_space_compact(
        include_lambda_pos=not force_pos0,
    )

    def _decoded(trial) -> dict[str, float]:
        params = {
            "lambda_sdp": float(trial.user_attrs.get("lambda_sdp", 0.0)),
            "lambda_pos": 0.0 if force_pos0 else float(trial.user_attrs.get("lambda_pos", 0.0)),
            "lambda_dev": 0.0 if mode == "surrogate" else float(trial.user_attrs.get("lambda_dev", 0.0)),
            "lambda_cmp": 0.0,
            "noise_std": float(trial.user_attrs.get("noise_std", 0.0)),
            "lr": float(IC_FIXED_RUNTIME["lr"]),
        }
        for name, choices in space.items():
            if params.get(name, None) in (None, 0.0) and f"{name}_idx" in trial.params:
                params[name] = float(choices[int(trial.params[f"{name}_idx"])])
        if force_pos0:
            params["lambda_pos"] = 0.0
        if mode == "surrogate":
            params["lambda_dev"] = 0.0
        params["lambda_cmp"] = 0.0
        return params

    def _unique_fps() -> set[tuple]:
        seen: set[tuple] = set()
        for t in study.trials:
            if t.state != TrialState.COMPLETE:
                continue
            seen.add(params_fingerprint_compact(
                _decoded(t), force_lambda_pos_zero=force_pos0, mode=mode,
            ))
        return seen

    def objective(trial: "optuna.Trial"):
        weights, noise_std, lr = sample_weights_compact(
            trial, force_lambda_pos_zero=force_pos0, mode=mode,
        )
        params = {
            "lambda_sdp": float(weights.lambda_sdp),
            "lambda_pos": float(weights.lambda_pos),
            "lambda_dev": float(weights.lambda_dev),
            "lambda_cmp": 0.0,
            "noise_std": float(noise_std),
            "lr": float(lr),
        }
        fp = params_fingerprint_compact(params, force_lambda_pos_zero=force_pos0, mode=mode)
        trial.set_user_attr("fingerprint", list(fp))
        if fp in _unique_fps():
            for t in study.trials:
                if t.state != TrialState.COMPLETE or t.values is None:
                    continue
                if params_fingerprint_compact(
                    _decoded(t), force_lambda_pos_zero=force_pos0, mode=mode,
                ) == fp:
                    return float(t.values[0]), float(t.values[1])
        outcomes = evaluate_trial_stage1_ic(
            runner.robot, runner.obj_cmodel, fa_rt, runner.gf_cpu,
            h_e, t_e, tasks, cfg, weights, noise_std, lr,
        )
        f_conn, f_pre = bo_proxy_stage1_ic(outcomes)
        trial.set_user_attr("F_conn_surr", float(f_conn))
        trial.set_user_attr("F_pre_surr", float(f_pre))
        return float(f_conn), float(f_pre)

    try:
        for t in list(study.trials):
            if t.state == TrialState.RUNNING:
                study.tell(t.number, state=TrialState.FAIL)
    except Exception as exc:  # pragma: no cover
        print(f"[{study_name}] warn prune RUNNING: {exc}", flush=True)

    max_attempts = max(target_unique * 5, target_unique + 50)
    attempts = 0
    while len(_unique_fps()) < target_unique and attempts < max_attempts:
        need = target_unique - len(_unique_fps())
        batch = min(5, need)
        print(f"[{study_name}] unique={len(_unique_fps())}/{target_unique}; +{batch}", flush=True)
        study.optimize(objective, n_trials=batch)
        attempts += batch

    rows = []
    seen: set[tuple] = set()
    for trial in study.trials:
        if trial.state != TrialState.COMPLETE or trial.values is None:
            continue
        params = _decoded(trial)
        fp = params_fingerprint_compact(params, force_lambda_pos_zero=force_pos0, mode=mode)
        if fp in seen:
            continue
        seen.add(fp)
        rows.append({
            "config_id": f"s1_{trial.number}",
            "trial_number": trial.number,
            "F_conn_surr": float(trial.values[0]),
            "F_pre_surr": float(trial.values[1]),
            "params": params,
            "fingerprint": list(fp),
        })
    return rows, {k: list(v) for k, v in space.items()}


# ---------------------------------------------------------------------------
# Sanity
# ---------------------------------------------------------------------------

def run_sanity(args: argparse.Namespace) -> int:
    out_root = Path(args.out_root)
    out_dir = out_root / "sanity"
    out_dir.mkdir(parents=True, exist_ok=True)
    _update_status(out_root, phase="sanity")

    runner, fa_h_e, fa_t_e, _fa = _load_runner(args)
    scales, bo_scales = _load_scales(Path(args.bo_dir))
    cfg = _base_cfg_with_scales(runner, scales, bo_scales)
    task_ids = _maybe_limit(list(primary_panel_ids()), args.max_tasks)
    tasks = _build_tasks(runner, task_ids, fa_h_e, fa_t_e, cfg)
    grasp_ckpt = _resolve_ckpt(args.grasp_only_checkpoint)
    arms = [args.arm] if args.arm else list(SURROGATE_ARM_IDS)
    summaries = []

    for arm_id in arms:
        path = out_dir / f"{arm_id}_seed{args.seed}.json"
        if path.exists():
            blob = json.loads(path.read_text(encoding="utf-8"))
            if blob.get("protocol_tag") == PROTOCOL_TAG and blob.get("task_ids") == task_ids:
                print(f"[sanity] resume {arm_id}", flush=True)
                summaries.append(blob)
                continue
        params = arm_params(arm_id, SANITY_BASE_PARAMS)
        force_pos0 = bool(SURROGATE_ARMS[arm_id]["force_lambda_pos_zero"])
        fa_rt, h_e, t_e = _load_arm_runtime(
            arm_id, runner=runner, fa_h_e=fa_h_e, fa_t_e=fa_t_e, grasp_ckpt=grasp_ckpt,
        )
        print(
            f"[sanity] START {arm_id} params={params} n_tasks={len(tasks)}",
            flush=True,
        )
        partial = out_dir / f"{arm_id}_seed{args.seed}.partial.json"
        _per, metrics, elapsed = _eval_panel_union(
            tasks=tasks, cfg=cfg, runner=runner, fa_rt=fa_rt, h_e=h_e, t_e=t_e,
            params=params, force_pos0=force_pos0,
            seed_base=int(args.seed_base) + int(args.seed) * 1000,
            bo_scales=bo_scales, partial_path=partial, label=f"sanity:{arm_id}",
        )
        blob = {
            "protocol_version": PROTOCOL_VERSION,
            "protocol_tag": PROTOCOL_TAG,
            "arm_id": arm_id,
            "arm_meta": SURROGATE_ARMS[arm_id],
            "seed": int(args.seed),
            "task_ids": task_ids,
            "params": params,
            "metrics": metrics,
            "elapsed_sec": elapsed,
            "n_ctrl": N_CTRL,
            "cut_window": CUT_WINDOW,
            "region_mode": "union_regions",
            "note": "fixed high-recovery baseline; lambda_dev=lambda_cmp=0",
        }
        _json_dump(path, blob)
        if partial.exists():
            partial.unlink()
        summaries.append(blob)
        print(
            f"[sanity] DONE {arm_id} R_raw={metrics['R_raw']:.3f} "
            f"R_clean={metrics['R_clean']:.3f} si={metrics['self_intersect_rate']:.3f}",
            flush=True,
        )

    out_blob = {
        "protocol_version": PROTOCOL_VERSION,
        "protocol_tag": PROTOCOL_TAG,
        "sanity_base_params": SANITY_BASE_PARAMS,
        "arms": summaries,
    }
    _json_dump(out_dir / "sanity.json", out_blob)
    _update_status(out_root, phase="sanity_done")
    return 0


# ---------------------------------------------------------------------------
# Surrogate (fair per-arm tune + Union verify)
# ---------------------------------------------------------------------------

def run_surrogate(args: argparse.Namespace) -> int:
    out_root = Path(args.out_root)
    out_dir = out_root / "surrogate_ablation"
    out_dir.mkdir(parents=True, exist_ok=True)
    _update_status(out_root, phase="surrogate")

    runner, fa_h_e, fa_t_e, _fa = _load_runner(args)
    scales, bo_scales = _load_scales(Path(args.bo_dir))
    cfg = _base_cfg_with_scales(runner, scales, bo_scales)
    cal_ids = _maybe_limit(_calibration_task_ids(Path(args.bo_dir)), args.max_tasks)
    panel_ids = _maybe_limit(list(primary_panel_ids()), args.max_tasks)
    cal_tasks = _build_tasks(runner, cal_ids, fa_h_e, fa_t_e, cfg)
    panel_tasks = _build_tasks(runner, panel_ids, fa_h_e, fa_t_e, cfg)
    grasp_ckpt = _resolve_ckpt(args.grasp_only_checkpoint)
    target = int(args.n_unique) if args.n_unique is not None else SURROGATE_UNIQUE_COMPACT
    arms = [args.arm] if args.arm else list(SURROGATE_ARM_IDS)
    summaries: list[dict[str, Any]] = []

    for arm_id in arms:
        arm_summary_path = out_dir / f"{arm_id}_verify.json"
        if arm_summary_path.exists():
            blob = json.loads(arm_summary_path.read_text(encoding="utf-8"))
            if blob.get("protocol_tag") == PROTOCOL_TAG:
                print(f"[surrogate] resume verify {arm_id}", flush=True)
                summaries.append(blob)
                continue

        force_pos0 = bool(SURROGATE_ARMS[arm_id]["force_lambda_pos_zero"])
        fa_rt, h_e, t_e = _load_arm_runtime(
            arm_id, runner=runner, fa_h_e=fa_h_e, fa_t_e=fa_t_e, grasp_ckpt=grasp_ckpt,
        )
        arm_cal = _rebuild_tasks_for_arm(arm_id, cal_tasks, fa_rt, runner, h_e, t_e)
        search_dir = out_dir / f"{arm_id}_search"
        search_dir.mkdir(parents=True, exist_ok=True)
        print(f"[surrogate] SEARCH {arm_id} unique={target}", flush=True)
        rows, space = _run_optuna_unique(
            out_dir=search_dir,
            study_name=f"ic_surrogate_{arm_id}",
            mode="surrogate",
            force_pos0=force_pos0,
            target_unique=target,
            seed=int(args.seed),
            runner=runner, fa_rt=fa_rt, h_e=h_e, t_e=t_e,
            tasks=arm_cal, cfg=cfg,
        )
        _json_dump(search_dir / "trials.json", {
            "protocol_tag": PROTOCOL_TAG,
            "arm_id": arm_id,
            "n_unique": len(rows),
            "target_unique": target,
            "search_space": space,
            "trials": rows,
        })
        diverse = select_stage2_candidates_from_stage1(rows, k=SURROGATE_VERIFY_TOP)
        _json_dump(search_dir / "diverse.json", {
            "protocol_tag": PROTOCOL_TAG,
            "arm_id": arm_id,
            "k": SURROGATE_VERIFY_TOP,
            "configs": diverse,
        })

        verify_rows = []
        for i, entry in enumerate(diverse):
            cid = str(entry.get("config_id", f"{arm_id}_v{i}"))
            vpath = out_dir / f"{arm_id}_{cid}_seed{args.seed}.json"
            if vpath.exists():
                verify_rows.append(json.loads(vpath.read_text(encoding="utf-8")))
                print(f"[surrogate] resume verify {arm_id}/{cid}", flush=True)
                continue
            params_e = dict(entry.get("params") or {})
            params_e["lambda_dev"] = 0.0
            params_e["lambda_cmp"] = 0.0
            print(f"[surrogate] VERIFY {arm_id}/{cid} params={params_e}", flush=True)
            partial = out_dir / f"{arm_id}_{cid}_seed{args.seed}.partial.json"
            per_task, metrics, elapsed = _eval_panel_union(
                tasks=panel_tasks, cfg=cfg, runner=runner, fa_rt=fa_rt, h_e=h_e, t_e=t_e,
                params=params_e, force_pos0=force_pos0,
                seed_base=int(args.seed_base) + int(args.seed) * 1000,
                bo_scales=bo_scales, partial_path=partial, label=f"surr:{arm_id}:{cid}",
            )
            blob = {
                "protocol_version": PROTOCOL_VERSION,
                "protocol_tag": PROTOCOL_TAG,
                "arm_id": arm_id,
                "config_id": cid,
                "params": {
                    "lambda_sdp": params_e["lambda_sdp"],
                    "lambda_pos": params_e.get("lambda_pos", 0.0),
                    "lambda_dev": 0.0,
                    "lambda_cmp": 0.0,
                    "noise_std": params_e["noise_std"],
                    "lr": float(params_e.get("lr", IC_FIXED_RUNTIME["lr"])),
                },
                "fingerprint": list(params_fingerprint_compact(
                    params_e, force_lambda_pos_zero=force_pos0, mode="surrogate",
                )),
                "task_ids": panel_ids,
                "metrics": metrics,
                "elapsed_sec": elapsed,
                "seed": int(args.seed),
            }
            _json_dump(vpath, blob)
            if partial.exists():
                partial.unlink()
            verify_rows.append(blob)
            print(
                f"[surrogate] VERIFY DONE {arm_id}/{cid} R_raw={metrics['R_raw']:.3f}",
                flush=True,
            )

        # Best verified config for this arm.
        best = min(
            verify_rows,
            key=lambda r: (
                -float(r["metrics"]["R_raw"]),
                float(r["metrics"]["mean_j_shgdp_raw"]),
                float(r["metrics"]["mean_j_dev_raw"]),
                float(r["metrics"]["total_elapsed_sec"]),
                str(r["config_id"]),
            ),
        )
        arm_blob = {
            "protocol_version": PROTOCOL_VERSION,
            "protocol_tag": PROTOCOL_TAG,
            "arm_id": arm_id,
            "arm_meta": SURROGATE_ARMS[arm_id],
            "seed": int(args.seed),
            "task_ids": panel_ids,
            "params": best["params"],
            "best_config_id": best["config_id"],
            "metrics": best["metrics"],
            "elapsed_sec": float(best["elapsed_sec"]),
            "n_ctrl": N_CTRL,
            "cut_window": CUT_WINDOW,
            "region_mode": "union_regions",
            "search_unique": len(rows),
            "verified_configs": [
                {
                    "config_id": r["config_id"],
                    "params": r["params"],
                    "R_raw": r["metrics"]["R_raw"],
                    "mean_j_shgdp_raw": r["metrics"]["mean_j_shgdp_raw"],
                    "mean_j_dev_raw": r["metrics"]["mean_j_dev_raw"],
                    "self_intersect_rate": r["metrics"]["self_intersect_rate"],
                }
                for r in verify_rows
            ],
            "note": "fair per-arm surrogate tune; lambda_dev=lambda_cmp=0",
        }
        _json_dump(arm_summary_path, arm_blob)
        summaries.append(arm_blob)

    decision = select_ablation_winner(summaries)
    out_blob = {
        "protocol_version": PROTOCOL_VERSION,
        "protocol_tag": PROTOCOL_TAG,
        "seed": int(args.seed),
        "arms": summaries,
        "decision": decision,
        "ablation_base_params": ABLATION_BASE_PARAMS,
        "surrogate_unique": target,
        "surrogate_verify_top": SURROGATE_VERIFY_TOP,
    }
    _json_dump(out_dir / "surrogate_ablation.json", out_blob)
    _json_dump(out_root / "winner_surrogate.json", {
        "protocol_tag": PROTOCOL_TAG,
        "winner_arm_id": decision["winner_arm_id"],
        "winner_params": decision["winner"]["params"],
        "results_close": decision["results_close"],
        "decision": decision,
    })
    _update_status(
        out_root, phase="surrogate_done",
        winner_arm_id=decision["winner_arm_id"],
        results_close=decision["results_close"],
    )
    print(json.dumps({
        "winner": decision["winner_arm_id"],
        "close": decision["results_close"],
        "params": decision["winner"]["params"],
    }, indent=2))
    return 0


run_ablation = run_surrogate


# ---------------------------------------------------------------------------
# Stage-1 CP search (lambda_cmp fixed 0)
# ---------------------------------------------------------------------------

def run_stage1(args: argparse.Namespace) -> int:
    out_root = Path(args.out_root)
    out_dir = out_root / "weight_search"
    out_dir.mkdir(parents=True, exist_ok=True)
    arm_id = _winner_arm_id(args, out_root)
    force_pos0 = bool(SURROGATE_ARMS[arm_id]["force_lambda_pos_zero"])
    _update_status(out_root, phase="stage1", winner_arm_id=arm_id)

    runner, fa_h_e, fa_t_e, _fa = _load_runner(args)
    scales, bo_scales = _load_scales(Path(args.bo_dir))
    cfg = _base_cfg_with_scales(runner, scales, bo_scales)
    task_ids = _maybe_limit(_calibration_task_ids(Path(args.bo_dir)), args.max_tasks)
    tasks = _build_tasks(runner, task_ids, fa_h_e, fa_t_e, cfg)
    grasp_ckpt = _resolve_ckpt(args.grasp_only_checkpoint)
    fa_rt, h_e, t_e = _load_arm_runtime(
        arm_id, runner=runner, fa_h_e=fa_h_e, fa_t_e=fa_t_e, grasp_ckpt=grasp_ckpt,
    )
    tasks = _rebuild_tasks_for_arm(arm_id, tasks, fa_rt, runner, h_e, t_e)
    target = int(args.n_unique) if args.n_unique is not None else STAGE1_UNIQUE_COMPACT

    rows, space = _run_optuna_unique(
        out_dir=out_dir,
        study_name="ic_compact_stage1_cp",
        mode="cp",
        force_pos0=force_pos0,
        target_unique=target,
        seed=int(args.seed),
        runner=runner, fa_rt=fa_rt, h_e=h_e, t_e=t_e,
        tasks=tasks, cfg=cfg,
    )
    _json_dump(out_dir / "stage1_trials.json", {
        "protocol_version": PROTOCOL_VERSION,
        "protocol_tag": PROTOCOL_TAG,
        "winner_arm_id": arm_id,
        "force_lambda_pos_zero": force_pos0,
        "n_unique": len(rows),
        "target_unique": target,
        "search_space": space,
        "lambda_cmp_fixed": 0.0,
        "trials": rows,
    })
    diverse = select_stage2_candidates_from_stage1(rows, k=int(args.stage2_top))
    _json_dump(out_dir / "stage1_diverse.json", {
        "protocol_version": PROTOCOL_VERSION,
        "protocol_tag": PROTOCOL_TAG,
        "k": int(args.stage2_top),
        "winner_arm_id": arm_id,
        "configs": diverse,
    })
    _update_status(out_root, phase="stage1_done", n_unique=len(rows), n_diverse=len(diverse))
    print(f"[stage1] done unique={len(rows)} diverse={len(diverse)}", flush=True)
    return 0


# ---------------------------------------------------------------------------
# Stage-2 Union shell
# ---------------------------------------------------------------------------

def run_stage2(args: argparse.Namespace) -> int:
    out_root = Path(args.out_root)
    out_dir = out_root / "weight_search"
    diverse_path = out_dir / "stage1_diverse.json"
    if not diverse_path.exists():
        raise SystemExit(f"missing {diverse_path}; run stage1 first")
    diverse = json.loads(diverse_path.read_text(encoding="utf-8"))
    entries = list(diverse["configs"])
    arm_id = str(diverse.get("winner_arm_id") or _winner_arm_id(args, out_root))
    force_pos0 = bool(SURROGATE_ARMS[arm_id]["force_lambda_pos_zero"])
    _update_status(out_root, phase="stage2", winner_arm_id=arm_id)

    runner, fa_h_e, fa_t_e, _fa = _load_runner(args)
    scales, bo_scales = _load_scales(Path(args.bo_dir))
    cfg = _base_cfg_with_scales(runner, scales, bo_scales)
    task_ids = _maybe_limit(_calibration_task_ids(Path(args.bo_dir)), args.max_tasks)
    tasks = _build_tasks(runner, task_ids, fa_h_e, fa_t_e, cfg)
    grasp_ckpt = _resolve_ckpt(args.grasp_only_checkpoint)
    fa_rt, h_e, t_e = _load_arm_runtime(
        arm_id, runner=runner, fa_h_e=fa_h_e, fa_t_e=fa_t_e, grasp_ckpt=grasp_ckpt,
    )

    partial_path = out_dir / "stage2_union_results.partial.json"
    done: dict[str, dict] = {}
    if partial_path.exists():
        done = {
            str(r["config_id"]): r
            for r in json.loads(partial_path.read_text(encoding="utf-8")).get("results", [])
        }
    results: list[dict[str, Any]] = list(done.values())

    for i, entry in enumerate(entries):
        config_id = str(entry.get("config_id", f"cfg{i}"))
        if config_id in done:
            print(f"[stage2] resume {config_id}", flush=True)
            continue
        params_e = dict(entry.get("params") or {})
        params_e["lambda_cmp"] = 0.0
        weights, noise, lr = weights_from_params_compact(params_e, force_lambda_pos_zero=force_pos0)
        print(
            f"[stage2] START {config_id} w=({weights.lambda_sdp},{weights.lambda_pos},"
            f"{weights.lambda_dev},{weights.lambda_cmp}) noise={noise}",
            flush=True,
        )
        t0 = time.perf_counter()
        per_task: list[dict[str, Any]] = []
        for task in tasks:
            res = run_union_repair_one(
                task, cfg,
                robot=runner.robot, obj_cmodel=runner.obj_cmodel,
                fa_rt=fa_rt, gf_cpu=runner.gf_cpu, h_e=h_e, t_e=t_e,
                weights=weights, noise_std=noise, lr=lr,
                seed_base=int(args.seed_base),
            )
            per_task.append(pack_task_row(res))
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        metrics = aggregate_panel_metrics(per_task, bo_scales=bo_scales)
        row = {
            "config_id": config_id,
            "params": {
                "lambda_sdp": weights.lambda_sdp,
                "lambda_pos": weights.lambda_pos,
                "lambda_dev": weights.lambda_dev,
                "lambda_cmp": 0.0,
                "noise_std": noise,
                "lr": lr,
            },
            "fingerprint": list(params_fingerprint_compact(
                params_e, force_lambda_pos_zero=force_pos0, mode="cp",
            )),
            "metrics": metrics,
            "n_ctrl": N_CTRL,
            "cut_window": CUT_WINDOW,
            "region_mode": "union_regions",
            "winner_arm_id": arm_id,
            "seed": int(args.seed),
            "elapsed_sec": float(time.perf_counter() - t0),
            "protocol_version": PROTOCOL_VERSION,
            "protocol_tag": PROTOCOL_TAG,
        }
        results.append(row)
        done[config_id] = row
        _json_dump(partial_path, {"results": list(done.values())})
        print(
            f"[stage2] DONE {config_id} R_raw={metrics['R_raw']:.3f} "
            f"R_clean={metrics['R_clean']:.3f} t={row['elapsed_sec']:.1f}s",
            flush=True,
        )

    _json_dump(out_dir / "stage2_union_results.json", {
        "protocol_version": PROTOCOL_VERSION,
        "protocol_tag": PROTOCOL_TAG,
        "winner_arm_id": arm_id,
        "results": results,
    })
    _update_status(out_root, phase="stage2_done", n_stage2=len(results))
    return 0


# ---------------------------------------------------------------------------
# Pareto / knee (R_raw)
# ---------------------------------------------------------------------------

def run_pareto(args: argparse.Namespace) -> int:
    out_root = Path(args.out_root)
    out_dir = out_root / "weight_search"
    results_path = out_dir / "stage2_union_results.json"
    if not results_path.exists():
        raise SystemExit(f"missing {results_path}")
    blob = json.loads(results_path.read_text(encoding="utf-8"))
    results = list(blob["results"])
    decision = freeze_knee_raw(results, tolerance=RECOVERY_GATE_TOLERANCE)
    _json_dump(out_dir / "stage2_pareto.json", {
        "protocol_version": PROTOCOL_VERSION,
        "protocol_tag": PROTOCOL_TAG,
        **{k: v for k, v in decision.items() if k not in ("knee", "connectivity_endpoint", "preserve_endpoint")},
        "knee_params": None if decision["knee"] is None else decision["knee"]["params"],
        "connectivity_endpoint_params": (
            None if decision["connectivity_endpoint"] is None
            else decision["connectivity_endpoint"]["params"]
        ),
        "preserve_endpoint_params": (
            None if decision["preserve_endpoint"] is None
            else decision["preserve_endpoint"]["params"]
        ),
        "all_stage2_rows": [
            {
                "config_id": r["config_id"],
                "params": r["params"],
                "R_raw": r["metrics"]["R_raw"],
                "R_clean": r["metrics"]["R_clean"],
                "mean_j_shgdp_rec": r["metrics"]["mean_j_shgdp_rec"],
                "mean_j_dev_rec": r["metrics"]["mean_j_dev_rec"],
                "self_intersect_rate": r["metrics"]["self_intersect_rate"],
            }
            for r in results
        ],
    })
    knee_out = {
        "protocol_version": PROTOCOL_VERSION,
        "protocol_tag": PROTOCOL_TAG,
        "case": "infeasible_connectivity",
        "bo_stage": "2_union_regions_shell_compact_raw",
        "provisional": True,
        "winner_arm_id": blob.get("winner_arm_id"),
        "best_params": None if decision["knee"] is None else dict(decision["knee"]["params"]),
        "metrics": None if decision["knee"] is None else decision["knee"]["metrics"],
        "config_id": decision["knee_config_id"],
        "connectivity_endpoint_id": decision["connectivity_endpoint_id"],
        "preserve_endpoint_id": decision["preserve_endpoint_id"],
        "n_ctrl": N_CTRL,
        "cut_window": CUT_WINDOW,
        "region_mode": "union_regions",
        "gate_metric": "R_raw",
        "gate_tolerance": RECOVERY_GATE_TOLERANCE,
        "n_gated": decision["n_gated"],
        "n_pareto": decision["n_pareto"],
        "ideal_distances": decision["ideal_distances"],
        "paired_sensitivity": decision["paired_sensitivity"],
    }
    _json_dump(out_dir / "knee_provisional.json", knee_out)
    _json_dump(out_root / "knee_provisional.json", knee_out)
    _update_status(
        out_root, phase="pareto_done",
        knee_config_id=decision["knee_config_id"],
        n_pareto=decision["n_pareto"],
    )
    print(json.dumps({
        "knee": decision["knee_config_id"],
        "conn_end": decision["connectivity_endpoint_id"],
        "preserve_end": decision["preserve_endpoint_id"],
        "gate_metric": "R_raw",
        "n_gated": decision["n_gated"],
        "n_pareto": decision["n_pareto"],
    }, indent=2), flush=True)
    return 0


# ---------------------------------------------------------------------------
# J_cmp sweep (freeze CP knee)
# ---------------------------------------------------------------------------

def run_cmp_sweep(args: argparse.Namespace) -> int:
    out_root = Path(args.out_root)
    out_dir = out_root / "cmp_sweep"
    out_dir.mkdir(parents=True, exist_ok=True)
    knee_path = out_root / "knee_provisional.json"
    if not knee_path.exists():
        raise SystemExit("missing knee_provisional.json; run pareto first")
    knee = json.loads(knee_path.read_text(encoding="utf-8"))
    base_params = dict(knee["best_params"] or {})
    base_params["lambda_cmp"] = 0.0
    arm_id = str(knee.get("winner_arm_id") or _winner_arm_id(args, out_root))
    force_pos0 = bool(SURROGATE_ARMS[arm_id]["force_lambda_pos_zero"])
    _update_status(out_root, phase="cmp_sweep", winner_arm_id=arm_id)

    runner, fa_h_e, fa_t_e, _fa = _load_runner(args)
    scales, bo_scales = _load_scales(Path(args.bo_dir))
    cfg = _base_cfg_with_scales(runner, scales, bo_scales)
    panel_ids = _maybe_limit(list(primary_panel_ids()), args.max_tasks)
    screen_ids = panel_ids[: min(CMP_SCREEN_N_TASKS, len(panel_ids))]
    screen_tasks = _build_tasks(runner, screen_ids, fa_h_e, fa_t_e, cfg)
    grasp_ckpt = _resolve_ckpt(args.grasp_only_checkpoint)
    fa_rt, h_e, t_e = _load_arm_runtime(
        arm_id, runner=runner, fa_h_e=fa_h_e, fa_t_e=fa_t_e, grasp_ckpt=grasp_ckpt,
    )

    screen_rows = []
    for lam in LAMBDA_CMP_GRID_COMPACT:
        cid = f"cmp_{lam:g}"
        path = out_dir / f"screen_{cid}_seed0.json"
        if path.exists():
            screen_rows.append(json.loads(path.read_text(encoding="utf-8")))
            print(f"[cmp_sweep] resume screen {cid}", flush=True)
            continue
        params = dict(base_params)
        params["lambda_cmp"] = float(lam)
        print(f"[cmp_sweep] SCREEN {cid} on {len(screen_ids)} tasks", flush=True)
        partial = out_dir / f"screen_{cid}_seed0.partial.json"
        _per, metrics, elapsed = _eval_panel_union(
            tasks=screen_tasks, cfg=cfg, runner=runner, fa_rt=fa_rt, h_e=h_e, t_e=t_e,
            params=params, force_pos0=force_pos0, seed_base=0,
            bo_scales=bo_scales, partial_path=partial, label=f"cmp_screen:{cid}",
        )
        blob = {
            "protocol_tag": PROTOCOL_TAG,
            "config_id": cid,
            "params": params,
            "task_ids": screen_ids,
            "metrics": metrics,
            "elapsed_sec": elapsed,
            "stage": "screen_8task",
        }
        _json_dump(path, blob)
        if partial.exists():
            partial.unlink()
        screen_rows.append(blob)
        print(f"[cmp_sweep] SCREEN DONE {cid} R_raw={metrics['R_raw']:.3f}", flush=True)

    screen_decision = select_cmp_weight(screen_rows, baseline_lambda_cmp=0.0)
    # Confirm: baseline 0 + up to 3 accepted positive + chosen.
    confirm_lams = {0.0, float(screen_decision["chosen_lambda_cmp"])}
    for c in screen_decision["candidates"]:
        if c["accepted"] and c["lambda_cmp"] > 0.0:
            confirm_lams.add(float(c["lambda_cmp"]))
        if len(confirm_lams) >= 4:
            break
    confirm_lams = sorted(confirm_lams)[:4]

    panel_tasks = _build_tasks(runner, panel_ids, fa_h_e, fa_t_e, cfg)
    confirm_rows = []
    for lam in confirm_lams:
        cid = f"cmp_{lam:g}"
        seed_metrics = {}
        for seed_i, seed_base in enumerate((0, 1000, 2000)):
            path = out_dir / f"confirm_{cid}_seed{seed_i}.json"
            if path.exists():
                blob = json.loads(path.read_text(encoding="utf-8"))
                seed_metrics[str(seed_i)] = blob
                print(f"[cmp_sweep] resume confirm {cid} seed{seed_i}", flush=True)
                continue
            params = dict(base_params)
            params["lambda_cmp"] = float(lam)
            print(f"[cmp_sweep] CONFIRM {cid} seed{seed_i} n={len(panel_ids)}", flush=True)
            partial = out_dir / f"confirm_{cid}_seed{seed_i}.partial.json"
            _per, metrics, elapsed = _eval_panel_union(
                tasks=panel_tasks, cfg=cfg, runner=runner, fa_rt=fa_rt, h_e=h_e, t_e=t_e,
                params=params, force_pos0=force_pos0, seed_base=seed_base,
                bo_scales=bo_scales, partial_path=partial, label=f"cmp_confirm:{cid}:s{seed_i}",
            )
            blob = {
                "protocol_tag": PROTOCOL_TAG,
                "config_id": cid,
                "params": params,
                "task_ids": panel_ids,
                "seed_index": seed_i,
                "metrics": metrics,
                "elapsed_sec": elapsed,
                "stage": "confirm_13task",
            }
            _json_dump(path, blob)
            if partial.exists():
                partial.unlink()
            seed_metrics[str(seed_i)] = blob
            print(
                f"[cmp_sweep] CONFIRM DONE {cid} seed{seed_i} R_raw={metrics['R_raw']:.3f}",
                flush=True,
            )
        # Aggregate over seeds for selection.
        ms = [seed_metrics[k]["metrics"] for k in sorted(seed_metrics.keys())]
        agg = {
            "config_id": cid,
            "params": dict(base_params) | {"lambda_cmp": float(lam)},
            "metrics": {
                "R_raw": float(np.mean([m["R_raw"] for m in ms])),
                "R_clean": float(np.mean([m["R_clean"] for m in ms])),
                "mean_j_shgdp_raw": float(np.mean([m["mean_j_shgdp_raw"] for m in ms])),
                "mean_j_dev_raw": float(np.mean([m["mean_j_dev_raw"] for m in ms])),
                "mean_j_cmp_raw": float(np.mean([m["mean_j_cmp_raw"] for m in ms])),
                "mean_j_shgdp_rec": float(np.mean([m["mean_j_shgdp_rec"] for m in ms])),
                "mean_j_dev_rec": float(np.mean([m["mean_j_dev_rec"] for m in ms])),
                "mean_j_cmp_rec": float(np.mean([m["mean_j_cmp_rec"] for m in ms])),
                "self_intersect_rate": float(np.mean([m["self_intersect_rate"] for m in ms])),
                "total_elapsed_sec": float(np.sum([m["total_elapsed_sec"] for m in ms])),
                "n_tasks": ms[0]["n_tasks"],
            },
            "seed_metrics": {
                k: {
                    "R_raw": v["metrics"]["R_raw"],
                    "mean_j_shgdp_raw": v["metrics"]["mean_j_shgdp_raw"],
                    "mean_j_dev_raw": v["metrics"]["mean_j_dev_raw"],
                    "mean_j_cmp_raw": v["metrics"]["mean_j_cmp_raw"],
                    "self_intersect_rate": v["metrics"]["self_intersect_rate"],
                }
                for k, v in seed_metrics.items()
            },
        }
        confirm_rows.append(agg)

    confirm_decision = select_cmp_weight(confirm_rows, baseline_lambda_cmp=0.0)
    chosen = float(confirm_decision["chosen_lambda_cmp"])
    chosen_params = dict(base_params)
    chosen_params["lambda_cmp"] = chosen
    out_blob = {
        "protocol_version": PROTOCOL_VERSION,
        "protocol_tag": PROTOCOL_TAG,
        "winner_arm_id": arm_id,
        "cp_knee_params": base_params,
        "lambda_cmp_grid": list(LAMBDA_CMP_GRID_COMPACT),
        "screen": {
            "task_ids": screen_ids,
            "rows": [
                {
                    "config_id": r["config_id"],
                    "params": r["params"],
                    "R_raw": r["metrics"]["R_raw"],
                    "mean_j_shgdp_raw": r["metrics"]["mean_j_shgdp_raw"],
                    "mean_j_dev_raw": r["metrics"]["mean_j_dev_raw"],
                    "mean_j_cmp_raw": r["metrics"]["mean_j_cmp_raw"],
                    "self_intersect_rate": r["metrics"]["self_intersect_rate"],
                }
                for r in screen_rows
            ],
            "decision": {k: v for k, v in screen_decision.items() if k != "chosen_row"},
        },
        "confirm": {
            "task_ids": panel_ids,
            "lambda_cmp_values": confirm_lams,
            "rows": confirm_rows,
            "decision": {k: v for k, v in confirm_decision.items() if k != "chosen_row"},
        },
        "chosen_lambda_cmp": chosen,
        "chosen_params": chosen_params,
        "note": "CP Pareto/knee frozen; J_cmp is post-hoc only and does not redraw the front",
    }
    _json_dump(out_dir / "cmp_sweep.json", out_blob)
    _json_dump(out_root / "cmp_choice.json", {
        "protocol_tag": PROTOCOL_TAG,
        "chosen_lambda_cmp": chosen,
        "chosen_params": chosen_params,
        "winner_arm_id": arm_id,
        "cp_knee_config_id": knee.get("config_id"),
    })
    _update_status(out_root, phase="cmp_sweep_done", chosen_lambda_cmp=chosen)
    print(json.dumps({"chosen_lambda_cmp": chosen, "params": chosen_params}, indent=2), flush=True)
    return 0


# ---------------------------------------------------------------------------
# Seed reval + holdout
# ---------------------------------------------------------------------------

def _eval_config_on_tasks(
    *,
    args: argparse.Namespace,
    runner: BORunner,
    tasks: list,
    cfg,
    fa_rt,
    h_e: float,
    t_e: float,
    params: dict[str, float],
    force_pos0: bool,
    seed_base: int,
    bo_scales: FixedScales,
    label: str,
) -> dict[str, Any]:
    weights, noise, lr = weights_from_params_compact(params, force_lambda_pos_zero=force_pos0)
    t0 = time.perf_counter()
    per_task = []
    for task in tasks:
        res = run_union_repair_one(
            task, cfg,
            robot=runner.robot, obj_cmodel=runner.obj_cmodel,
            fa_rt=fa_rt, gf_cpu=runner.gf_cpu, h_e=h_e, t_e=t_e,
            weights=weights, noise_std=noise, lr=lr,
            seed_base=int(seed_base),
        )
        per_task.append(pack_task_row(res))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    metrics = aggregate_panel_metrics(per_task, bo_scales=bo_scales)
    return {
        "label": label,
        "params": {
            "lambda_sdp": weights.lambda_sdp,
            "lambda_pos": weights.lambda_pos,
            "lambda_dev": weights.lambda_dev,
            "lambda_cmp": weights.lambda_cmp,
            "noise_std": noise,
            "lr": lr,
        },
        "seed_base": int(seed_base),
        "metrics": metrics,
        "elapsed_sec": float(time.perf_counter() - t0),
    }


def _final_params(out_root: Path, knee_params: dict[str, float]) -> dict[str, float]:
    """Merge optional post-hoc lambda_cmp choice into CP knee params."""
    params = dict(knee_params)
    cmp_path = out_root / "cmp_choice.json"
    if cmp_path.exists():
        chosen = json.loads(cmp_path.read_text(encoding="utf-8"))
        params["lambda_cmp"] = float(chosen.get("chosen_lambda_cmp", params.get("lambda_cmp", 0.0)))
    else:
        params.setdefault("lambda_cmp", 0.0)
    return params


def run_seed_reval(args: argparse.Namespace) -> int:
    out_root = Path(args.out_root)
    prov = json.loads((out_root / "knee_provisional.json").read_text(encoding="utf-8"))
    pareto = json.loads((out_root / "weight_search" / "stage2_pareto.json").read_text(encoding="utf-8"))
    stage2 = json.loads((out_root / "weight_search" / "stage2_union_results.json").read_text(encoding="utf-8"))
    by_id = {str(r["config_id"]): r for r in stage2["results"]}
    arm_id = str(prov.get("winner_arm_id") or _winner_arm_id(args, out_root))
    force_pos0 = bool(SURROGATE_ARMS[arm_id]["force_lambda_pos_zero"])

    key_ids = [
        pareto.get("connectivity_endpoint_id"),
        pareto.get("preserve_endpoint_id"),
        pareto.get("knee_config_id"),
    ]
    seen: set[str] = set()
    configs: list[tuple[str, dict]] = []
    for cid in key_ids:
        if cid is None or cid in seen:
            continue
        seen.add(cid)
        configs.append((cid, by_id[cid]))

    out_dir = out_root / "seed_reval"
    out_dir.mkdir(parents=True, exist_ok=True)
    _update_status(out_root, phase="seed_reval")

    runner, fa_h_e, fa_t_e, _fa = _load_runner(args)
    scales, bo_scales = _load_scales(Path(args.bo_dir))
    cfg = _base_cfg_with_scales(runner, scales, bo_scales)
    task_ids = _maybe_limit(_calibration_task_ids(Path(args.bo_dir)), args.max_tasks)
    tasks = _build_tasks(runner, task_ids, fa_h_e, fa_t_e, cfg)
    grasp_ckpt = _resolve_ckpt(args.grasp_only_checkpoint)
    fa_rt, h_e, t_e = _load_arm_runtime(
        arm_id, runner=runner, fa_h_e=fa_h_e, fa_t_e=fa_t_e, grasp_ckpt=grasp_ckpt,
    )

    seed1_rows = []
    for cid, row0 in configs:
        path = out_dir / f"{cid}_seed1.json"
        if path.exists():
            seed1_rows.append(json.loads(path.read_text(encoding="utf-8")))
            print(f"[seed_reval] resume seed1 {cid}", flush=True)
            continue
        print(f"[seed_reval] seed1 START {cid}", flush=True)
        # Keep CP params for knee re-selection (cmp applied only to final operating point).
        params = dict(row0["params"])
        params["lambda_cmp"] = 0.0
        blob = _eval_config_on_tasks(
            args=args, runner=runner, tasks=tasks, cfg=cfg,
            fa_rt=fa_rt, h_e=h_e, t_e=t_e,
            params=params, force_pos0=force_pos0,
            seed_base=1000, bo_scales=bo_scales, label=cid,
        )
        blob["config_id"] = cid
        blob["seed0_metrics"] = row0["metrics"]
        _json_dump(path, blob)
        seed1_rows.append(blob)
        print(
            f"[seed_reval] seed1 DONE {cid} R_raw={blob['metrics']['R_raw']:.3f}",
            flush=True,
        )

    agg_points = []
    for blob in seed1_rows:
        cid = blob["config_id"]
        m0 = blob["seed0_metrics"]
        m1 = blob["metrics"]
        r_raw = 0.5 * (float(m0["R_raw"]) + float(m1["R_raw"]))
        j_n = 0.5 * (float(m0["mean_j_shgdp_rec_n"]) + float(m1["mean_j_shgdp_rec_n"]))
        d_n = 0.5 * (float(m0["mean_j_dev_rec_n"]) + float(m1["mean_j_dev_rec_n"]))
        agg_points.append({
            "config_id": cid,
            "params": blob["params"],
            "metrics": {
                "R_raw": r_raw,
                "R_5": r_raw,
                "R_clean": 0.5 * (float(m0["R_clean"]) + float(m1["R_clean"])),
                "mean_j_shgdp_rec_n": j_n,
                "mean_j_dev_rec_n": d_n,
                "mean_j_shgdp_rec": 0.5 * (float(m0["mean_j_shgdp_rec"]) + float(m1["mean_j_shgdp_rec"])),
                "mean_j_dev_rec": 0.5 * (float(m0["mean_j_dev_rec"]) + float(m1["mean_j_dev_rec"])),
                "mean_j_cmp_rec": 0.5 * (
                    float(m0.get("mean_j_cmp_rec", float("inf")))
                    + float(m1.get("mean_j_cmp_rec", float("inf")))
                ),
                "self_intersect_rate": 0.5 * (
                    float(m0.get("self_intersect_rate", 0.0))
                    + float(m1.get("self_intersect_rate", 0.0))
                ),
                "per_task": m1.get("per_task", []),
                "recovered_task_ids": m1.get("recovered_task_ids", []),
            },
            "fingerprint": list(params_fingerprint_compact(
                blob["params"], force_lambda_pos_zero=force_pos0, mode="cp",
            )),
        })

    decision = freeze_knee_raw(agg_points, tolerance=RECOVERY_GATE_TOLERANCE)
    final_id = decision["knee_config_id"]
    final_params = None if decision["knee"] is None else dict(decision["knee"]["params"])
    if final_params is not None:
        final_params = _final_params(out_root, final_params)

    seed2_path = out_dir / f"{final_id}_seed2.json"
    if seed2_path.exists():
        seed2 = json.loads(seed2_path.read_text(encoding="utf-8"))
    else:
        print(f"[seed_reval] seed2 START final knee {final_id}", flush=True)
        seed2 = _eval_config_on_tasks(
            args=args, runner=runner, tasks=tasks, cfg=cfg,
            fa_rt=fa_rt, h_e=h_e, t_e=t_e,
            params=final_params or {}, force_pos0=force_pos0,
            seed_base=2000, bo_scales=bo_scales, label=str(final_id),
        )
        seed2["config_id"] = final_id
        _json_dump(seed2_path, seed2)

    m0 = by_id[final_id]["metrics"]
    m1 = next(b["metrics"] for b in seed1_rows if b["config_id"] == final_id)
    m2 = seed2["metrics"]
    final_knee = {
        "protocol_version": PROTOCOL_VERSION,
        "protocol_tag": PROTOCOL_TAG,
        "case": "infeasible_connectivity",
        "bo_stage": "compact_seed_aggregated_raw",
        "provisional": False,
        "winner_arm_id": arm_id,
        "config_id": final_id,
        "best_params": final_params,
        "n_ctrl": N_CTRL,
        "cut_window": CUT_WINDOW,
        "region_mode": "union_regions",
        "gate_metric": "R_raw",
        "seed_metrics": {
            "0": {"R_clean": m0["R_clean"], "R_raw": m0["R_raw"],
                  "mean_j_shgdp_rec": m0["mean_j_shgdp_rec"], "mean_j_dev_rec": m0["mean_j_dev_rec"],
                  "mean_j_cmp_rec": m0.get("mean_j_cmp_rec"),
                  "self_intersect_rate": m0.get("self_intersect_rate")},
            "1": {"R_clean": m1["R_clean"], "R_raw": m1["R_raw"],
                  "mean_j_shgdp_rec": m1["mean_j_shgdp_rec"], "mean_j_dev_rec": m1["mean_j_dev_rec"],
                  "mean_j_cmp_rec": m1.get("mean_j_cmp_rec"),
                  "self_intersect_rate": m1.get("self_intersect_rate")},
            "2": {"R_clean": m2["R_clean"], "R_raw": m2["R_raw"],
                  "mean_j_shgdp_rec": m2["mean_j_shgdp_rec"], "mean_j_dev_rec": m2["mean_j_dev_rec"],
                  "mean_j_cmp_rec": m2.get("mean_j_cmp_rec"),
                  "self_intersect_rate": m2.get("self_intersect_rate")},
        },
        "metrics": {
            "R_clean": float(np.mean([m0["R_clean"], m1["R_clean"], m2["R_clean"]])),
            "R_raw": float(np.mean([m0["R_raw"], m1["R_raw"], m2["R_raw"]])),
            "mean_j_shgdp_rec": float(np.mean([
                m0["mean_j_shgdp_rec"], m1["mean_j_shgdp_rec"], m2["mean_j_shgdp_rec"],
            ])),
            "mean_j_dev_rec": float(np.mean([
                m0["mean_j_dev_rec"], m1["mean_j_dev_rec"], m2["mean_j_dev_rec"],
            ])),
            "self_intersect_rate": float(np.mean([
                m0.get("self_intersect_rate", 0.0),
                m1.get("self_intersect_rate", 0.0),
                m2.get("self_intersect_rate", 0.0),
            ])),
        },
        "seed_reval_decision": {
            "knee_config_id": decision["knee_config_id"],
            "connectivity_endpoint_id": decision["connectivity_endpoint_id"],
            "preserve_endpoint_id": decision["preserve_endpoint_id"],
            "n_gated": decision["n_gated"],
            "n_pareto": decision["n_pareto"],
        },
    }
    _json_dump(out_dir / "final_knee.json", final_knee)
    _json_dump(out_root / "final_knee.json", final_knee)
    _update_status(out_root, phase="seed_reval_done", final_knee_id=final_id)
    print(json.dumps({"final_knee": final_id, "R_raw_mean": final_knee["metrics"]["R_raw"]}, indent=2))
    return 0


def run_holdout(args: argparse.Namespace) -> int:
    out_root = Path(args.out_root)
    knee = json.loads((out_root / "final_knee.json").read_text(encoding="utf-8"))
    arm_id = str(knee["winner_arm_id"])
    force_pos0 = bool(SURROGATE_ARMS[arm_id]["force_lambda_pos_zero"])
    params = dict(knee["best_params"])
    out_dir = out_root / "holdout"
    out_dir.mkdir(parents=True, exist_ok=True)
    _update_status(out_root, phase="holdout")

    runner, fa_h_e, fa_t_e, _fa = _load_runner(args)
    scales, bo_scales = _load_scales(Path(args.bo_dir))
    cfg = _base_cfg_with_scales(runner, scales, bo_scales)
    task_ids = _maybe_limit(_holdout_task_ids(out_root), args.max_tasks)
    tasks = _build_tasks(runner, task_ids, fa_h_e, fa_t_e, cfg)
    grasp_ckpt = _resolve_ckpt(args.grasp_only_checkpoint)
    fa_rt, h_e, t_e = _load_arm_runtime(
        arm_id, runner=runner, fa_h_e=fa_h_e, fa_t_e=fa_t_e, grasp_ckpt=grasp_ckpt,
    )

    seed_blobs = []
    for seed_i, seed_base in enumerate((0, 1000, 2000)):
        path = out_dir / f"holdout_seed{seed_i}.json"
        if path.exists():
            seed_blobs.append(json.loads(path.read_text(encoding="utf-8")))
            print(f"[holdout] resume seed{seed_i}", flush=True)
            continue
        print(f"[holdout] START seed{seed_i}", flush=True)
        blob = _eval_config_on_tasks(
            args=args, runner=runner, tasks=tasks, cfg=cfg,
            fa_rt=fa_rt, h_e=h_e, t_e=t_e,
            params=params, force_pos0=force_pos0,
            seed_base=seed_base, bo_scales=bo_scales, label=f"holdout_s{seed_i}",
        )
        blob["seed_index"] = seed_i
        blob["task_ids"] = task_ids
        blob["winner_arm_id"] = arm_id
        blob["config_id"] = knee.get("config_id")
        _json_dump(path, blob)
        seed_blobs.append(blob)
        print(
            f"[holdout] DONE seed{seed_i} R_raw={blob['metrics']['R_raw']:.3f}",
            flush=True,
        )

    summary = {
        "protocol_version": PROTOCOL_VERSION,
        "protocol_tag": PROTOCOL_TAG,
        "winner_arm_id": arm_id,
        "config_id": knee.get("config_id"),
        "best_params": params,
        "n_tasks": len(task_ids),
        "seeds": {
            str(b["seed_index"]): {
                "R_clean": b["metrics"]["R_clean"],
                "R_raw": b["metrics"]["R_raw"],
                "mean_j_shgdp_rec": b["metrics"]["mean_j_shgdp_rec"],
                "mean_j_dev_rec": b["metrics"]["mean_j_dev_rec"],
                "mean_j_cmp_rec": b["metrics"].get("mean_j_cmp_rec"),
                "self_intersect_rate": b["metrics"].get("self_intersect_rate"),
            }
            for b in seed_blobs
        },
        "mean": {
            "R_clean": float(np.mean([b["metrics"]["R_clean"] for b in seed_blobs])),
            "R_raw": float(np.mean([b["metrics"]["R_raw"] for b in seed_blobs])),
            "mean_j_shgdp_rec": float(np.mean([b["metrics"]["mean_j_shgdp_rec"] for b in seed_blobs])),
            "mean_j_dev_rec": float(np.mean([b["metrics"]["mean_j_dev_rec"] for b in seed_blobs])),
            "self_intersect_rate": float(np.mean([
                b["metrics"].get("self_intersect_rate", 0.0) for b in seed_blobs
            ])),
        },
    }
    _json_dump(out_dir / "holdout_summary.json", summary)
    _json_dump(out_root / "holdout_summary.json", summary)
    _update_status(out_root, phase="holdout_done", holdout_R_raw=summary["mean"]["R_raw"])
    print(json.dumps(summary["mean"], indent=2), flush=True)
    return 0


def run_summarize(args: argparse.Namespace) -> int:
    out_root = Path(args.out_root)
    tables_dir = out_root / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    abl_path = out_root / "surrogate_ablation" / "surrogate_ablation.json"
    if abl_path.exists():
        abl = json.loads(abl_path.read_text(encoding="utf-8"))
        rows = []
        for arm in abl["arms"]:
            m = arm["metrics"]
            rows.append({
                "arm_id": arm["arm_id"],
                "params": arm.get("params"),
                "R_raw": m["R_raw"],
                "R_clean": m["R_clean"],
                "mean_j_shgdp_raw": m["mean_j_shgdp_raw"],
                "mean_j_dev_raw": m["mean_j_dev_raw"],
                "self_intersect_rate": m["self_intersect_rate"],
                "total_elapsed_sec": m["total_elapsed_sec"],
            })
        _json_dump(tables_dir / "table_surrogate_ablation.json", {
            "caption": "Fair surrogate tune on primary 13-task panel (seed 0; lambda_dev=lambda_cmp=0)",
            "winner_arm_id": abl["decision"]["winner_arm_id"],
            "rows": rows,
        })

    pareto_path = out_root / "weight_search" / "stage2_pareto.json"
    if pareto_path.exists():
        par = json.loads(pareto_path.read_text(encoding="utf-8"))
        _json_dump(tables_dir / "table_cp_pareto.json", {
            "caption": "Connectivity--Preserve Stage-2 under R_raw gate",
            "gate_metric": par.get("gate_metric"),
            "knee_config_id": par.get("knee_config_id"),
            "connectivity_endpoint_id": par.get("connectivity_endpoint_id"),
            "preserve_endpoint_id": par.get("preserve_endpoint_id"),
            "gated_config_ids": par.get("gated_config_ids"),
            "pareto_config_ids": par.get("pareto_config_ids"),
            "ideal_distances": par.get("ideal_distances"),
            "all_stage2_rows": par.get("all_stage2_rows"),
        })

    cmp_path = out_root / "cmp_sweep" / "cmp_sweep.json"
    if cmp_path.exists():
        cmp = json.loads(cmp_path.read_text(encoding="utf-8"))
        _json_dump(tables_dir / "table_cmp_sweep.json", {
            "caption": "Post-hoc J_cmp sweep with frozen CP knee",
            "chosen_lambda_cmp": cmp.get("chosen_lambda_cmp"),
            "chosen_params": cmp.get("chosen_params"),
            "screen": cmp.get("screen"),
            "confirm": {
                "lambda_cmp_values": cmp.get("confirm", {}).get("lambda_cmp_values"),
                "decision": cmp.get("confirm", {}).get("decision"),
                "rows": [
                    {
                        "config_id": r["config_id"],
                        "lambda_cmp": r["params"]["lambda_cmp"],
                        "R_raw": r["metrics"]["R_raw"],
                        "mean_j_shgdp_raw": r["metrics"]["mean_j_shgdp_raw"],
                        "mean_j_dev_raw": r["metrics"]["mean_j_dev_raw"],
                        "mean_j_cmp_raw": r["metrics"]["mean_j_cmp_raw"],
                        "self_intersect_rate": r["metrics"]["self_intersect_rate"],
                    }
                    for r in cmp.get("confirm", {}).get("rows", [])
                ],
            },
        })

    knee_path = out_root / "final_knee.json"
    hold_path = out_root / "holdout_summary.json"
    if knee_path.exists() and hold_path.exists():
        knee = json.loads(knee_path.read_text(encoding="utf-8"))
        hold = json.loads(hold_path.read_text(encoding="utf-8"))
        _json_dump(tables_dir / "table_final_knee_holdout.json", {
            "caption": "Final knee weights and holdout metrics (R_raw primary)",
            "winner_arm_id": knee["winner_arm_id"],
            "config_id": knee["config_id"],
            "best_params": knee["best_params"],
            "calibration_mean": knee["metrics"],
            "holdout_mean": hold["mean"],
            "holdout_seeds": hold["seeds"],
        })

    _update_status(out_root, phase="summarize_done")
    print(f"[summarize] wrote tables under {tables_dir}", flush=True)
    return 0


def run_campaign(args: argparse.Namespace) -> int:
    """Resume-safe full pipeline."""
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    steps = [
        ("sanity", run_sanity, out_root / "sanity" / "sanity.json"),
        ("surrogate", run_surrogate, out_root / "surrogate_ablation" / "surrogate_ablation.json"),
        ("stage1", run_stage1, out_root / "weight_search" / "stage1_diverse.json"),
        ("stage2", run_stage2, out_root / "weight_search" / "stage2_union_results.json"),
        ("pareto", run_pareto, out_root / "knee_provisional.json"),
        ("cmp_sweep", run_cmp_sweep, out_root / "cmp_choice.json"),
        ("seed_reval", run_seed_reval, out_root / "final_knee.json"),
        ("holdout", run_holdout, out_root / "holdout_summary.json"),
        ("summarize", run_summarize, out_root / "tables" / "table_surrogate_ablation.json"),
    ]
    for name, fn, marker in steps:
        if marker.exists():
            print(f"[campaign] skip {name} (found {marker.name})", flush=True)
            continue
        print(f"[campaign] === {name} ===", flush=True)
        rc = fn(args)
        if rc != 0:
            return rc
    _update_status(out_root, phase="campaign_complete")
    return 0


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    Path(args.out_root).mkdir(parents=True, exist_ok=True)
    dispatch = {
        "sanity": run_sanity,
        "surrogate": run_surrogate,
        "ablation": run_ablation,
        "stage1": run_stage1,
        "stage2": run_stage2,
        "pareto": run_pareto,
        "cmp_sweep": run_cmp_sweep,
        "seed_reval": run_seed_reval,
        "holdout": run_holdout,
        "summarize": run_summarize,
        "campaign": run_campaign,
    }
    return int(dispatch[args.action](args))


if __name__ == "__main__":
    raise SystemExit(main())
