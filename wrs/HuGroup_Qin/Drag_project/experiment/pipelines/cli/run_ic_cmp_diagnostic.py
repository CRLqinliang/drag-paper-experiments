"""8-task paired IC diagnostic for J_dev / J_cmp adoption.

Requires ``knee.json`` and ``calibration.json`` from ``run_bo_ic``.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import torch

from experiment.lib.core.config import load_experiment_config
from experiment.pipelines.cli import run_bo_v2 as bo_v2_cli
from experiment.pipelines.cli.run_bo_ic import _base_cfg, _build_tasks
from experiment.pipelines.experiments.bo_common import BORunner
from experiment.protocol_v2.bo_ic import (
    CASE_IC,
    evaluate_trial_stage2_ic,
    selection_scales_from_fixed,
    stage2_metrics,
    weights_from_params_ic,
)
from experiment.protocol_v2.bo_objectives import FixedScales
from experiment.protocol_v2.ic_diagnostic import (
    LAMBDA_CMP_GRID,
    baseline_difficulty,
    condition_weights,
    evaluate_adoption_rule,
    select_diagnostic_tasks,
)
from experiment.protocol_v2.proposal import ComponentScales, ProposalWeights
from experiment.protocol_v2.repair_v2 import PROTOCOL_VERSION


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base_config", required=True)
    p.add_argument("--cache", default=bo_v2_cli._DEFAULT_CACHE)
    p.add_argument("--family_aware_checkpoint", default=None)
    p.add_argument("--bo_dir", required=True, help="Directory with knee.json + calibration.json")
    p.add_argument("--out_dir", default=None, help="Defaults to <bo_dir>/diagnostic")
    p.add_argument("--device", default=None)
    p.add_argument("--S", type=int, default=10)
    p.add_argument("--K", type=int, default=5)
    p.add_argument("--opt_steps", type=int, default=10)
    p.add_argument("--include_dev0_cmp", action="store_true")
    p.add_argument(
        "--n_diagnostic", type=int, default=8,
        help="Number of paired diagnostic tasks (default 8; lower for smoke)",
    )
    return p


def _run_condition(
    runner, tasks, base_cfg, scales, bo_scales, h_e, t_e, params, *,
    plot_task_id: str | None = None,
):
    from experiment.protocol_v2.repair_v2 import repair_trajectory_v2

    weights, noise_std, lr = weights_from_params_ic(params)
    # Sync structure weights with lambda_cmp.
    if float(weights.lambda_cmp) > 0.0:
        weights = replace(weights, lambda_len=1.0, lambda_cur=1.0)
    else:
        weights = replace(weights, lambda_len=0.0, lambda_cur=0.0)
    cfg = replace(
        base_cfg,
        scales=scales,
        selection_scales=selection_scales_from_fixed(bo_scales, scales),
        weights=weights,
        noise_std=noise_std,
        lr=lr,
        verify_topk=True,
        init_corr_length=float(base_cfg.init_corr_length),
    )
    outcomes = evaluate_trial_stage2_ic(
        runner.robot, runner.obj_cmodel, runner.fa_rt, runner.gf_cpu,
        h_e, t_e, tasks, cfg, weights, noise_std, lr,
    )
    plot_blob = None
    if plot_task_id is not None:
        task = next(t for t in tasks if t.task_id == plot_task_id)
        out = repair_trajectory_v2(
            runner.robot, runner.obj_cmodel, task.grasp_by_id, task.grasp_ids,
            task.initial_se2, task.pos0, task.rot0, runner.fa_rt, runner.gf_cpu,
            h_e, t_e, "connectivity", cfg, precomputed=task.context,
        )
        sel = out.selection.selected
        plot_blob = {
            "task_id": plot_task_id,
            "initial_se2": out.initial_se2.tolist(),
            "selected_se2": None if out.selected_se2 is None else out.selected_se2.tolist(),
            "hard_pass": bool(out.selection.ok),
            "j_shgdp": None if sel is None else float(sel.j_shgdp),
            "j_dev": None if sel is None else float(sel.dev),
            "j_cmp": None if sel is None else float(sel.j_cmp),
        }
    return outcomes, stage2_metrics(outcomes, bo_scales), plot_blob


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    bo_dir = Path(args.bo_dir)
    out_dir = Path(args.out_dir) if args.out_dir else bo_dir / "diagnostic"
    out_dir.mkdir(parents=True, exist_ok=True)

    knee = json.loads((bo_dir / "knee.json").read_text(encoding="utf-8"))
    cal = json.loads((bo_dir / "calibration.json").read_text(encoding="utf-8"))
    if knee.get("protocol_version") != PROTOCOL_VERSION:
        raise SystemExit(
            f"knee protocol {knee.get('protocol_version')!r} != {PROTOCOL_VERSION!r}"
        )
    if cal.get("protocol_version") != PROTOCOL_VERSION:
        raise SystemExit(
            f"calibration protocol {cal.get('protocol_version')!r} != {PROTOCOL_VERSION!r}"
        )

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
        raise SystemExit("--family_aware_checkpoint required")
    runner = BORunner(cfg, args.cache, family_aware_checkpoint=fa_ckpt)
    h_e, t_e = bo_v2_cli._load_calibration(fa_ckpt, runner.fa_rt.device, fa_rt=runner.fa_rt)

    # Monkey-patch args fields used by _base_cfg.
    args.r_theta = float(knee.get("r_theta", 1.0))
    args.grad_clip_norm = float(knee["grad_clip_norm"]) if knee.get("grad_clip_norm") is not None else 5.0
    args.noise_anneal_final_frac = float(knee.get("noise_anneal_final_frac", 0.3))
    args.opt_scale_xy = float(knee.get("opt_scale_xy", 0.05))
    args.opt_scale_theta = float(knee.get("opt_scale_theta", 0.3))
    args.init_perturb_std = float(knee.get("init_perturb_std", 0.1))
    base_cfg = _base_cfg(args, runner)
    base_cfg = replace(base_cfg, S=args.S, K=args.K, opt_steps=args.opt_steps)

    scales = ComponentScales(**knee["component_scales"])
    bo_scales = FixedScales(**knee["bo_scales"]) if "bo_scales" in knee else FixedScales(
        j_scale=float(cal["bo_scales"]["j_scale"]),
        dev_scale=float(cal["bo_scales"]["dev_scale"]),
    )

    all_ids = list(cal["task_ids"])
    # Prefer Stage-2 knee per-task difficulty if available; else SoftDP from calibration order.
    knee_per = (knee.get("knee_metrics") or {}).get("per_task") or []
    if knee_per:
        diffs = baseline_difficulty(knee_per)
    else:
        diffs = {tid: float(i) for i, tid in enumerate(all_ids)}
    n_diag = min(int(args.n_diagnostic), len(all_ids))
    pick = select_diagnostic_tasks(all_ids, diffs, n=n_diag)
    task_ids_path = out_dir / "task_ids.json"
    task_ids_path.write_text(json.dumps({
        "protocol_version": PROTOCOL_VERSION,
        "task_ids": pick.task_ids,
        "plot_task_id": pick.plot_task_id,
        "difficulties": pick.difficulties,
        "quantiles": pick.quantiles,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"[ic_diagnostic] wrote {task_ids_path}", flush=True)

    tasks = _build_tasks(runner, pick.task_ids, h_e, t_e, replace(base_cfg, scales=scales))
    knee_params = dict(knee["best_params"])

    raw: dict[str, dict] = {}
    plots: dict[str, dict] = {}

    def _pack(name, params, outs, met, plot_blob):
        raw[name] = {
            "params": params,
            "metrics": met,
            "outcomes": [o.__dict__ for o in outs],
        }
        if plot_blob is not None:
            plots[name] = plot_blob

    # Base
    params_base = condition_weights(knee_params, condition="base")
    outs_base, met_base, plot_base = _run_condition(
        runner, tasks, base_cfg, scales, bo_scales, h_e, t_e, params_base,
        plot_task_id=pick.plot_task_id,
    )
    _pack("base", params_base, outs_base, met_base, plot_base)

    # +Dev
    params_dev = condition_weights(knee_params, condition="plus_dev")
    outs_dev, met_dev, plot_dev = _run_condition(
        runner, tasks, base_cfg, scales, bo_scales, h_e, t_e, params_dev,
        plot_task_id=pick.plot_task_id,
    )
    _pack("plus_dev", params_dev, outs_dev, met_dev, plot_dev)

    cmp_by_lam = {}
    for lam in LAMBDA_CMP_GRID:
        params_cmp = condition_weights(knee_params, condition="plus_cmp", lambda_cmp=lam)
        outs_cmp, met_cmp, plot_cmp = _run_condition(
            runner, tasks, base_cfg, scales, bo_scales, h_e, t_e, params_cmp,
            plot_task_id=pick.plot_task_id,
        )
        key = f"plus_cmp_{lam:g}"
        _pack(key, params_cmp, outs_cmp, met_cmp, plot_cmp)
        cmp_by_lam[float(lam)] = outs_cmp

    if args.include_dev0_cmp:
        for lam in LAMBDA_CMP_GRID:
            params_x = condition_weights(knee_params, condition="dev0_cmp", lambda_cmp=lam)
            outs_x, met_x, plot_x = _run_condition(
                runner, tasks, base_cfg, scales, bo_scales, h_e, t_e, params_x,
                plot_task_id=pick.plot_task_id,
            )
            _pack(f"dev0_cmp_{lam:g}", params_x, outs_x, met_x, plot_x)

    decision = evaluate_adoption_rule(outs_dev, cmp_by_lam, bo_scales)
    (out_dir / "raw.json").write_text(json.dumps({
        "protocol_version": PROTOCOL_VERSION,
        "case": CASE_IC,
        "plot_task_id": pick.plot_task_id,
        "conditions": raw,
        "plot_trajectories": plots,
    }, indent=2) + "\n", encoding="utf-8")
    (out_dir / "adoption_decision.json").write_text(
        json.dumps(decision, indent=2) + "\n", encoding="utf-8",
    )
    print(
        f"[ic_diagnostic] adopt={decision['adopt']} lambda_cmp={decision['lambda_cmp']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
