"""Two-stage FP/FC BO CLI (``j_shgdp_v5_cmp_twostage``).

Stage 1: ``--n_trials`` Optuna trials without proposal HG-DP.
Stage 2: HG-DP-verify the top ``--stage2_top`` unique Stage-1 configs.

Usage:
    python -m experiment.pipelines.cli.run_bo_v5 \\
        --base_config experiment/pipelines/pipeline_configs/core_exp.example.json \\
        --case feasible_connectivity --n_cal 30 --n_trials 60 --stage2_top 8 \\
        --out_dir experiment/results/paper/bo_v5_cmp/feasible_connectivity
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch

from experiment.lib.core.config import load_experiment_config
from experiment.pipelines.cli import run_bo_v2 as bo_v2_cli
from experiment.pipelines.experiments.bo_common import BORunner
from experiment.pipelines.experiments.repair_common import trajectory_row_to_trajectory
from experiment.protocol_v2.bo_objectives import FixedScales, bo_proxy_stage1, default_eps_t
from experiment.protocol_v2.bo_v2 import CalibrationTask, compute_bo_fixed_scales
from experiment.protocol_v2.bo_v2 import weights_for_scale_reference
from experiment.protocol_v2.bo_v5 import (
    CASE_SEARCH_SPACE_V5,
    PROTOCOL_VERSION_V5,
    V5_FIXED_RUNTIME,
    evaluate_trial_stage1,
    evaluate_trial_stage2,
    params_fingerprint,
    sample_weights_v5,
    serialize_search_space_v5,
    stage2_objective,
    weights_from_params_v5,
)
from experiment.protocol_v2.proposal import ComponentScales
from experiment.protocol_v2.repair_v2 import (
    RepairConfig,
    compute_calibration_scales,
    precompute_task_context,
)

PROTOCOL_VERSION = PROTOCOL_VERSION_V5

_CASES = ("feasible_preserve", "feasible_connectivity")


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base_config", required=True)
    p.add_argument("--cache", default=bo_v2_cli._DEFAULT_CACHE)
    p.add_argument("--family_aware_checkpoint", default=None)
    p.add_argument("--case", required=True, choices=_CASES)
    p.add_argument("--n_cal", type=int, default=30)
    p.add_argument("--n_trials", type=int, default=60, help="Stage-1 Optuna trials")
    p.add_argument("--stage2_top", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eps_t", type=float, default=None)
    p.add_argument("--S", type=int, default=10)
    p.add_argument("--K", type=int, default=5)
    p.add_argument("--opt_steps", type=int, default=10)
    p.add_argument("--grad_clip_norm", type=float, default=5.0)
    p.add_argument("--noise_anneal_final_frac", type=float, default=0.3)
    p.add_argument("--r_theta", type=float, default=1.0)
    p.add_argument("--opt_scale_xy", type=float, default=0.05)
    p.add_argument("--opt_scale_theta", type=float, default=0.3)
    p.add_argument("--init_perturb_std", type=float, default=0.1)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--device", default=None)
    p.add_argument(
        "--stage",
        choices=("both", "1", "2"),
        default="both",
        help="Run Stage 1, Stage 2 only (requires stage1 ranking), or both",
    )
    return p


def _base_cfg(args, runner: BORunner) -> RepairConfig:
    return RepairConfig(
        weights=weights_for_scale_reference(args.case),
        S=args.S, K=args.K, opt_steps=args.opt_steps,
        lr=float(V5_FIXED_RUNTIME["lr"]), noise_std=0.02, n_ctrl=8, degree=3,
        mu_rg=1.0, mu_sw=1.0, t_h=0.5, tau_joint=runner.tau_joint,
        family_joints=runner.family_joints, b_pre=0.05, optimizer="langevin",
        r_theta=args.r_theta,
        grad_clip_norm=(args.grad_clip_norm if args.grad_clip_norm > 0 else None),
        noise_anneal_final_frac=args.noise_anneal_final_frac,
        apply_fp_projection=False,
        opt_scale_xy=args.opt_scale_xy,
        opt_scale_theta=args.opt_scale_theta,
        init_perturb_std=args.init_perturb_std,
        init_corr_length=float(V5_FIXED_RUNTIME["init_corr_length"]),
        verify_topk=True,
        gamma_cmp=float(V5_FIXED_RUNTIME["gamma_cmp"]),
    )


def _build_tasks(runner, tids, h_e, t_e, base_cfg) -> list[CalibrationTask]:
    tasks: list[CalibrationTask] = []
    for tid in tids:
        tr = runner.trs_by_id[tid]
        tau0 = trajectory_row_to_trajectory(tr)
        grasp_ids = sorted(int(k) for k in tr["grasps"].keys())
        grasp_by_id = {gid: runner.grasp_collect._grasp_list[gid] for gid in grasp_ids}
        pos0 = torch.as_tensor(tau0.pos[0], dtype=torch.float32)
        rot0 = torch.as_tensor(tau0.rotmat[0], dtype=torch.float32)
        ctx = precompute_task_context(
            runner.robot, runner.obj_cmodel, grasp_by_id, grasp_ids, tau0.se2, pos0, rot0,
            runner.fa_rt, runner.gf_cpu, h_e, t_e, base_cfg, task_id=tid,
        )
        tasks.append(CalibrationTask(
            task_id=tid, grasp_by_id=grasp_by_id, grasp_ids=grasp_ids,
            initial_se2=tau0.se2, pos0=pos0, rot0=rot0, context=ctx,
        ))
    return tasks


def _decoded_params(trial) -> dict[str, float]:
    attrs = dict(trial.user_attrs)
    # Prefer decoded user attrs written by sample_weights_v5.
    out = {}
    for key in ("lambda_sdp", "lambda_pos", "lambda_dev", "lambda_cmp", "noise_std"):
        if key in attrs:
            out[key] = float(attrs[key])
    out.setdefault("lr", float(V5_FIXED_RUNTIME["lr"]))
    return out


def run_stage1(args, runner, tasks, base_cfg, scales, bo_scales, out_dir: Path) -> Path:
    import optuna

    preference = "preserve" if args.case.endswith("preserve") else "connectivity"
    fa_ckpt = args.family_aware_checkpoint or str(getattr(args, "_fa_ckpt", "") or "")
    h_e, t_e = bo_v2_cli._load_calibration(fa_ckpt, runner.fa_rt.device, fa_rt=runner.fa_rt)
    cfg = replace(base_cfg, scales=scales)
    storage = f"sqlite:///{out_dir / (args.case + '_v5_stage1_study.db')}"
    study = optuna.create_study(
        direction="minimize",
        study_name=f"{args.case}_v5_stage1",
        storage=storage,
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=args.seed),
    )

    def objective(trial: "optuna.Trial") -> float:
        weights, noise_std, lr = sample_weights_v5(trial, args.case)
        outcomes = evaluate_trial_stage1(
            runner.robot, runner.obj_cmodel, runner.fa_rt, runner.gf_cpu,
            h_e, t_e, tasks, preference, cfg, weights, noise_std, lr,
        )
        if args.case == "feasible_connectivity":
            return bo_proxy_stage1(args.case, outcomes, scales=bo_scales)
        return bo_proxy_stage1(args.case, outcomes)

    # Drop crashed RUNNING trials so resume does not under-count COMPLETE work.
    try:
        from optuna.trial import TrialState

        for t in list(study.trials):
            if t.state == TrialState.RUNNING:
                # Optuna tell() expects a trial number (or live Trial), not FrozenTrial.
                study.tell(t.number, state=TrialState.FAIL)
                print(f"[run_bo_v5] marked stalled RUNNING trial {t.number} as FAIL", flush=True)
    except Exception as exc:  # pragma: no cover - best-effort resume hygiene
        print(f"[run_bo_v5] warn: could not prune RUNNING trials: {exc}", flush=True)

    n_complete = sum(1 for t in study.trials if t.state.name == "COMPLETE")
    remaining = max(0, int(args.n_trials) - n_complete)
    print(
        f"[run_bo_v5] Stage-1: {remaining} trials "
        f"(complete={n_complete}, stored={len(study.trials)})",
        flush=True,
    )
    if remaining > 0:
        study.optimize(objective, n_trials=remaining)

    ranked = []
    seen = set()
    for trial in sorted(study.trials, key=lambda t: (t.value is None, t.value if t.value is not None else 1e300)):
        if trial.value is None:
            continue
        params = _decoded_params(trial)
        # Fill missing dims from categorical indices if needed.
        space = CASE_SEARCH_SPACE_V5[args.case]
        for name, choices in space.items():
            if name not in params and f"{name}_idx" in trial.params:
                params[name] = float(choices[int(trial.params[f"{name}_idx"])])
        fp = params_fingerprint(params)
        if fp in seen:
            continue
        seen.add(fp)
        ranked.append({
            "trial_number": trial.number,
            "value": float(trial.value),
            "params": params,
        })

    rank_path = out_dir / f"{args.case}_stage1_ranking.json"
    rank_path.write_text(json.dumps({
        "protocol_version": PROTOCOL_VERSION,
        "case": args.case,
        "stage": 1,
        "n_trials": len(study.trials),
        "search_space": serialize_search_space_v5(args.case),
        "ranking": ranked,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"[run_bo_v5] wrote {rank_path} ({len(ranked)} unique configs)", flush=True)
    return rank_path


def run_stage2(args, runner, tasks, base_cfg, scales, bo_scales, out_dir: Path, rank_path: Path) -> Path:
    preference = "preserve" if args.case.endswith("preserve") else "connectivity"
    fa_ckpt = args.family_aware_checkpoint or str(getattr(args, "_fa_ckpt", "") or "")
    h_e, t_e = bo_v2_cli._load_calibration(fa_ckpt, runner.fa_rt.device, fa_rt=runner.fa_rt)
    cfg = replace(base_cfg, scales=scales)
    ranking = json.loads(rank_path.read_text(encoding="utf-8"))["ranking"]
    top = ranking[: int(args.stage2_top)]
    print(f"[run_bo_v5] Stage-2: verifying top {len(top)} configs", flush=True)

    results = []
    best = None
    for i, entry in enumerate(top):
        params = dict(entry["params"])
        weights, noise_std, lr = weights_from_params_v5(args.case, params)
        t0 = time.perf_counter()
        outcomes = evaluate_trial_stage2(
            runner.robot, runner.obj_cmodel, runner.fa_rt, runner.gf_cpu,
            h_e, t_e, tasks, preference, cfg, weights, noise_std, lr,
        )
        value = stage2_objective(
            args.case, outcomes, bo_scales,
            eps_t=args.eps_t if args.eps_t is not None else default_eps_t(args.case),
        )
        row = {
            "rank": i,
            "stage1_value": entry["value"],
            "stage2_value": float(value),
            "params": params,
            "elapsed_sec": time.perf_counter() - t0,
            "n_selected": sum(1 for o in outcomes if o.recovered_or_selected),
            "mean_j_cmp": float(sum(o.j_cmp for o in outcomes if o.recovered_or_selected) /
                               max(1, sum(1 for o in outcomes if o.recovered_or_selected))),
        }
        results.append(row)
        print(
            f"[run_bo_v5] stage2 rank={i} value={value:.4g} params={params}",
            flush=True,
        )
        if best is None or value < best["stage2_value"]:
            best = row

    assert best is not None
    stage2_path = out_dir / f"{args.case}_stage2_results.json"
    stage2_path.write_text(json.dumps({
        "protocol_version": PROTOCOL_VERSION,
        "case": args.case,
        "stage": 2,
        "results": results,
        "best": best,
    }, indent=2) + "\n", encoding="utf-8")

    best_path = out_dir / f"{args.case}_best.json"
    best_params = dict(best["params"])
    # Persist case-fixed structure weights for FC.
    if args.case == "feasible_connectivity":
        best_params.setdefault("lambda_dev", 0.0)
        best_params.setdefault("lambda_len", 1.0)
        best_params.setdefault("lambda_cur", 1.0)
    else:
        best_params.setdefault("lambda_cmp", 0.0)
    best_blob = {
        "protocol_version": PROTOCOL_VERSION,
        "case": args.case,
        "bo_stage": "2",
        "best_value": best["stage2_value"],
        "best_params": best_params,
        "component_scales": {
            "scale_sdp": scales.scale_sdp,
            "scale_pos": scales.scale_pos,
            "scale_btl": scales.scale_btl,
            "scale_dev": scales.scale_dev,
            "scale_cmp": scales.scale_cmp,
        },
        "r_theta": args.r_theta,
        "grad_clip_norm": args.grad_clip_norm if args.grad_clip_norm > 0 else None,
        "noise_anneal_final_frac": args.noise_anneal_final_frac,
        "opt_scale_xy": args.opt_scale_xy,
        "opt_scale_theta": args.opt_scale_theta,
        "init_perturb_std": args.init_perturb_std,
        "init_corr_length": float(V5_FIXED_RUNTIME["init_corr_length"]),
        "apply_fp_projection": False,
        "calibration_task_ids": [t.task_id for t in tasks],
        "n_cal": args.n_cal,
        "seed": args.seed,
        "search_space": serialize_search_space_v5(args.case),
        "stage1_ranking_path": str(rank_path),
        "stage2_results_path": str(stage2_path),
    }
    best_path.write_text(json.dumps(best_blob, indent=2) + "\n", encoding="utf-8")
    print(f"[run_bo_v5] wrote {best_path}", flush=True)
    return best_path


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.case not in CASE_SEARCH_SPACE_V5:
        raise SystemExit(f"v5 BO supports only {tuple(CASE_SEARCH_SPACE_V5)}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_experiment_config(str(Path(args.base_config).expanduser().resolve()))
    if args.device is not None:
        cfg.device = args.device
    extra = getattr(cfg, "extra", None) or {}
    fa_ckpt = (
        args.family_aware_checkpoint
        or str(getattr(cfg, "family_aware_checkpoint", "") or "")
        or str(extra.get("family_aware_checkpoint", "") or "")
    )
    if not fa_ckpt:
        raise SystemExit("--family_aware_checkpoint (or config field) is required")
    runner = BORunner(cfg, args.cache, family_aware_checkpoint=fa_ckpt)
    args._fa_ckpt = fa_ckpt
    h_e, t_e = bo_v2_cli._load_calibration(fa_ckpt, runner.fa_rt.device, fa_rt=runner.fa_rt)
    base_cfg = _base_cfg(args, runner)

    tids, scales, bo_scales, contexts = bo_v2_cli._load_or_build_calibration(
        args, runner, h_e, t_e, base_cfg,
    )
    # Rebuild CalibrationTask list (contexts may be None when reusing JSON).
    if contexts is None:
        tasks = _build_tasks(runner, tids, h_e, t_e, replace(base_cfg, scales=scales))
    else:
        tasks = []
        for tid, ctx in zip(tids, contexts):
            tr = runner.trs_by_id[tid]
            tau0 = trajectory_row_to_trajectory(tr)
            grasp_ids = sorted(int(k) for k in tr["grasps"].keys())
            grasp_by_id = {gid: runner.grasp_collect._grasp_list[gid] for gid in grasp_ids}
            pos0 = torch.as_tensor(tau0.pos[0], dtype=torch.float32)
            rot0 = torch.as_tensor(tau0.rotmat[0], dtype=torch.float32)
            tasks.append(CalibrationTask(
                task_id=tid, grasp_by_id=grasp_by_id, grasp_ids=grasp_ids,
                initial_se2=tau0.se2, pos0=pos0, rot0=rot0, context=ctx,
            ))

    rank_path = out_dir / f"{args.case}_stage1_ranking.json"
    if args.stage in ("both", "1"):
        rank_path = run_stage1(args, runner, tasks, base_cfg, scales, bo_scales, out_dir)
    if args.stage in ("both", "2"):
        if not rank_path.exists():
            raise SystemExit(f"missing Stage-1 ranking: {rank_path}")
        run_stage2(args, runner, tasks, base_cfg, scales, bo_scales, out_dir, rank_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
