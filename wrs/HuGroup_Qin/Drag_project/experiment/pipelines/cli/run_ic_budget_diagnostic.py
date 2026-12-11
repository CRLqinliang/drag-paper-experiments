"""Small paired diagnostic for IC search-budget failure modes.

The default four tasks contain one Stage-2 recovery and three low-surrogate
failures.  Run one condition per process so native HG-DP memory is reclaimed:

    python -m experiment.pipelines.cli.run_ic_budget_diagnostic ... --condition baseline
    python -m experiment.pipelines.cli.run_ic_budget_diagnostic ... --condition summarize
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import torch

from experiment.lib.core.config import load_experiment_config
from experiment.pipelines.cli import run_bo_v2 as bo_v2_cli
from experiment.pipelines.cli.run_bo_ic import _base_cfg, _build_tasks
from experiment.pipelines.experiments.bo_common import BORunner
from experiment.protocol_v2.bo_ic import (
    selection_scales_from_fixed,
    weights_from_params_ic,
)
from experiment.protocol_v2.bo_objectives import FixedScales
from experiment.protocol_v2.proposal import ComponentScales
from experiment.protocol_v2.repair_v2 import PROTOCOL_VERSION, repair_trajectory_v2


DEFAULT_TASK_IDS = (
    # Recovered by every canonical Stage-2 configuration.
    "simple_00194_a001388_s0.0100",
    # Low Stage-1 surrogate values, but never recovered in Stage 2.
    "simple_00047_a000181_s0.0100",
    "simple_00019_a000105_s0.0100",
    "simple_00180_a001225_s0.0100",
)

CONDITIONS: dict[str, dict[str, int]] = {
    "baseline": {"S": 10, "K": 5, "opt_steps": 5},
    "steps10": {"S": 10, "K": 5, "opt_steps": 10},
    "verify_all": {"S": 10, "K": 10, "opt_steps": 5},
    "steps10_verify_all": {"S": 10, "K": 10, "opt_steps": 10},
    "more_chains": {"S": 30, "K": 10, "opt_steps": 5},
}


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base_config", required=True)
    p.add_argument("--cache", default=bo_v2_cli._DEFAULT_CACHE)
    p.add_argument("--family_aware_checkpoint", default=None)
    p.add_argument("--bo_dir", required=True)
    p.add_argument("--out_dir", default=None)
    p.add_argument("--device", default=None)
    p.add_argument(
        "--condition",
        required=True,
        choices=tuple(CONDITIONS) + ("summarize",),
    )
    p.add_argument("--task_ids", nargs="*", default=list(DEFAULT_TASK_IDS))
    return p


def _json_float(value: float) -> float | None:
    value = float(value)
    return value if value == value and abs(value) != float("inf") else None


def _pack_task(task_id: str, out: Any, elapsed_sec: float) -> dict[str, Any]:
    topk = []
    for rank, proposal in enumerate(out.proposal_results):
        verified = rank < len(out.topk_results)
        verified_result = out.topk_results[rank] if verified else None
        terms = proposal.terms
        topk.append({
            "rank": rank,
            "verified": verified,
            "hard_pass": bool(verified_result.hard_pass) if verified_result is not None else None,
            "failure_reason": (
                verified_result.failure_reason if verified_result is not None else "not_verified"
            ),
            "j_shgdp": (
                _json_float(verified_result.j_shgdp) if verified_result is not None else None
            ),
            "j_pr": _json_float(proposal.j_pr),
            "j_sdp_n": _json_float(terms.j_sdp_n),
            "j_pos_n": _json_float(terms.j_pos_n),
            "j_dev": _json_float(terms.j_dev),
            "j_dev_n": _json_float(terms.j_dev_n),
        })

    selected = out.selection.selected
    recovered = bool(
        out.selection.ok and selected is not None and not selected.is_initial
    )
    hard_ranks = [
        row["rank"] for row in topk
        if row["verified"] and row["hard_pass"]
    ]
    return {
        "task_id": task_id,
        "elapsed_sec": float(elapsed_sec),
        "initial_hard_pass": bool(out.initial_hard_pass),
        "recovered": recovered,
        "selection_failure_reason": out.selection.failure_reason,
        "selected_candidate_id": None if selected is None else selected.candidate_id,
        "selected_j_shgdp": None if selected is None else _json_float(selected.j_shgdp),
        "selected_j_dev": None if selected is None else _json_float(selected.dev),
        "n_hard_pass_verified": len(hard_ranks),
        "first_hard_pass_rank": min(hard_ranks) if hard_ranks else None,
        "proposals": topk,
    }


def _load_common(args: argparse.Namespace):
    bo_dir = Path(args.bo_dir)
    knee = json.loads((bo_dir / "knee.json").read_text(encoding="utf-8"))
    cal = json.loads((bo_dir / "calibration.json").read_text(encoding="utf-8"))
    if knee.get("protocol_version") != PROTOCOL_VERSION:
        raise SystemExit(
            f"knee protocol {knee.get('protocol_version')!r} != {PROTOCOL_VERSION!r}"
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
    h_e, t_e = bo_v2_cli._load_calibration(
        fa_ckpt, runner.fa_rt.device, fa_rt=runner.fa_rt,
    )
    # Fields consumed by run_bo_ic._base_cfg.
    args.r_theta = float(knee.get("r_theta", 1.0))
    args.grad_clip_norm = (
        float(knee["grad_clip_norm"]) if knee.get("grad_clip_norm") is not None else 5.0
    )
    args.noise_anneal_final_frac = float(knee.get("noise_anneal_final_frac", 0.3))
    args.opt_scale_xy = float(knee.get("opt_scale_xy", 0.05))
    args.opt_scale_theta = float(knee.get("opt_scale_theta", 0.3))
    args.init_perturb_std = float(knee.get("init_perturb_std", 0.1))
    args.S = 10
    args.K = 5
    args.opt_steps = 5
    base_cfg = _base_cfg(args, runner)

    scales = ComponentScales(**knee["component_scales"])
    bo_scales = FixedScales(**knee.get("bo_scales", cal["bo_scales"]))
    params = dict(knee["best_params"])
    weights, noise_std, lr = weights_from_params_ic(params)
    selection_scales = selection_scales_from_fixed(bo_scales, scales)

    unknown = sorted(set(args.task_ids) - set(cal["task_ids"]))
    if unknown:
        raise SystemExit(f"diagnostic task IDs are not in frozen calibration: {unknown}")
    return runner, h_e, t_e, base_cfg, scales, selection_scales, params, weights, noise_std, lr


def _run_condition(args: argparse.Namespace, out_dir: Path) -> int:
    runtime = CONDITIONS[args.condition]
    output_path = out_dir / f"{args.condition}.json"
    existing: dict[str, Any] = {}
    if output_path.exists():
        blob = json.loads(output_path.read_text(encoding="utf-8"))
        if (
            blob.get("protocol_version") == PROTOCOL_VERSION
            and blob.get("runtime") == runtime
            and blob.get("task_ids") == args.task_ids
        ):
            existing = {row["task_id"]: row for row in blob.get("tasks", [])}

    (
        runner, h_e, t_e, base_cfg, scales, selection_scales,
        params, weights, noise_std, lr,
    ) = _load_common(args)
    cfg = replace(
        base_cfg,
        S=runtime["S"],
        K=runtime["K"],
        opt_steps=runtime["opt_steps"],
        scales=scales,
        selection_scales=selection_scales,
        weights=weights,
        noise_std=noise_std,
        lr=lr,
        verify_topk=True,
    )
    tasks = _build_tasks(runner, args.task_ids, h_e, t_e, cfg)

    rows = []
    for task in tasks:
        if task.task_id in existing:
            rows.append(existing[task.task_id])
            print(f"[ic_budget] {args.condition} resume {task.task_id}", flush=True)
            continue
        t0 = time.perf_counter()
        out = repair_trajectory_v2(
            runner.robot, runner.obj_cmodel, task.grasp_by_id, task.grasp_ids,
            task.initial_se2, task.pos0, task.rot0, runner.fa_rt, runner.gf_cpu,
            h_e, t_e, "connectivity", cfg, precomputed=task.context,
        )
        row = _pack_task(task.task_id, out, time.perf_counter() - t0)
        rows.append(row)
        blob = {
            "protocol_version": PROTOCOL_VERSION,
            "condition": args.condition,
            "runtime": runtime,
            "params": params,
            "task_ids": list(args.task_ids),
            "complete": False,
            "tasks": rows,
        }
        output_path.write_text(json.dumps(blob, indent=2) + "\n", encoding="utf-8")
        print(
            f"[ic_budget] {args.condition} {task.task_id} "
            f"recovered={row['recovered']} hard={row['n_hard_pass_verified']}",
            flush=True,
        )
        del out
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    blob = {
        "protocol_version": PROTOCOL_VERSION,
        "condition": args.condition,
        "runtime": runtime,
        "params": params,
        "task_ids": list(args.task_ids),
        "complete": True,
        "n_recovered": sum(bool(row["recovered"]) for row in rows),
        "recovered_task_ids": [row["task_id"] for row in rows if row["recovered"]],
        "elapsed_sec": sum(float(row["elapsed_sec"]) for row in rows),
        "tasks": rows,
    }
    output_path.write_text(json.dumps(blob, indent=2) + "\n", encoding="utf-8")
    print(
        f"[ic_budget] {args.condition} done "
        f"recovered={blob['n_recovered']}/{len(rows)} -> {output_path}",
        flush=True,
    )
    return 0


def _summarize(out_dir: Path) -> int:
    blobs = {}
    for name in CONDITIONS:
        path = out_dir / f"{name}.json"
        if not path.exists():
            raise SystemExit(f"missing condition output: {path}")
        blob = json.loads(path.read_text(encoding="utf-8"))
        if not blob.get("complete"):
            raise SystemExit(f"incomplete condition output: {path}")
        blobs[name] = blob

    baseline = set(blobs["baseline"]["recovered_task_ids"])
    conditions = {}
    all_task_ids = blobs["baseline"]["task_ids"]
    for name, blob in blobs.items():
        recovered = set(blob["recovered_task_ids"])
        conditions[name] = {
            "runtime": blob["runtime"],
            "n_recovered": blob["n_recovered"],
            "recovered_task_ids": sorted(recovered),
            "new_vs_baseline": sorted(recovered - baseline),
            "lost_vs_baseline": sorted(baseline - recovered),
            "elapsed_sec": blob["elapsed_sec"],
        }

    per_task = []
    for task_id in all_task_ids:
        row = {"task_id": task_id}
        for name, blob in blobs.items():
            task = next(item for item in blob["tasks"] if item["task_id"] == task_id)
            row[name] = {
                "recovered": task["recovered"],
                "n_hard_pass_verified": task["n_hard_pass_verified"],
                "first_hard_pass_rank": task["first_hard_pass_rank"],
            }
        per_task.append(row)

    summary = {
        "protocol_version": PROTOCOL_VERSION,
        "task_ids": all_task_ids,
        "conditions": conditions,
        "per_task": per_task,
        "interpretation": {
            "steps_effect": conditions["steps10"]["new_vs_baseline"],
            "topk_effect": conditions["verify_all"]["new_vs_baseline"],
            "steps_and_topk_effect": conditions["steps10_verify_all"]["new_vs_baseline"],
            "more_chains_effect_vs_verify_all": sorted(
                set(conditions["more_chains"]["recovered_task_ids"])
                - set(conditions["verify_all"]["recovered_task_ids"])
            ),
        },
    }
    path = out_dir / "summary.json"
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary["interpretation"], indent=2))
    print(f"[ic_budget] wrote {path}", flush=True)
    return 0


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    out_dir = (
        Path(args.out_dir) if args.out_dir
        else Path(args.bo_dir) / "budget_diagnostic"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.condition == "summarize":
        return _summarize(out_dir)
    return _run_condition(args, out_dir)


if __name__ == "__main__":
    raise SystemExit(main())
