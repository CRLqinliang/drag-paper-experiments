"""IC diagnostic for multi-scale init multistart and hard-task oracle.

Measures the Connectivity--Preserve tradeoff observed when widening
``init_perturb_std``: recovery can rise while selected ``J_dev`` grows.

Conditions:
  - ``uniform_05``: 20 chains at init=0.5 (single-scale upper baseline)
  - ``mix_a``: 5 chains each at init in {0.1, 0.3, 0.5, 0.7}
  - ``mix_b``: 5 chains each at init in {0.1, 0.3, 0.5, 1.0}
  - ``oracle_stubborn``: only the two stubborn tasks; 25 chains each at
    init in {0.5, 0.75, 1.0} (repairability oracle)

One condition per process; write JSON after each task for resume.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiment.pipelines.cli import run_bo_v2 as bo_v2_cli
from experiment.pipelines.cli.run_bo_ic import _build_tasks
from experiment.pipelines.cli.run_ic_budget_diagnostic import _json_float, _load_common
from experiment.protocol_v2.proposal import ProposalResult
from experiment.protocol_v2.repair_v2 import PROTOCOL_VERSION, RepairConfig, repair_trajectory_v2
from experiment.protocol_v2.selection import Candidate, select


DEFAULT_TASK_IDS = (
    "simple_00194_a001388_s0.0100",
    "simple_00154_a000782_s0.0100",
    "simple_00047_a000181_s0.0100",
    "simple_00019_a000105_s0.0100",
    "simple_00180_a001225_s0.0100",
    "simple_00054_a000209_s0.0100",
    "simple_00187_a001366_s0.0100",
    "simple_00078_a000353_s0.0100",
)

STUBBORN_TASK_IDS = (
    "simple_00054_a000209_s0.0100",
    "simple_00078_a000353_s0.0100",
)

# Each condition: list of (init_perturb_std, n_chains). Total chains = sum(n).
CONDITIONS: dict[str, dict[str, Any]] = {
    "uniform_05": {
        "scales": [(0.5, 20)],
        "opt_steps": 10,
        "noise_std": 0.1,
        "lr": 0.02,
        "task_ids": list(DEFAULT_TASK_IDS),
    },
    "mix_a": {
        "scales": [(0.1, 5), (0.3, 5), (0.5, 5), (0.7, 5)],
        "opt_steps": 10,
        "noise_std": 0.1,
        "lr": 0.02,
        "task_ids": list(DEFAULT_TASK_IDS),
    },
    "mix_b": {
        "scales": [(0.1, 5), (0.3, 5), (0.5, 5), (1.0, 5)],
        "opt_steps": 10,
        "noise_std": 0.1,
        "lr": 0.02,
        "task_ids": list(DEFAULT_TASK_IDS),
    },
    "oracle_stubborn": {
        "scales": [(0.5, 25), (0.75, 25), (1.0, 25)],
        "opt_steps": 5,
        "noise_std": 0.1,
        "lr": 0.02,
        "task_ids": list(STUBBORN_TASK_IDS),
    },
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
        "--condition", required=True,
        choices=tuple(CONDITIONS) + ("summarize",),
    )
    p.add_argument("--task_ids", nargs="*", default=None)
    return p


def _merge_and_select(
    *,
    proposal_rows: list[dict[str, Any]],
    proposals: list[ProposalResult],
    verified,
    initial_hard_pass: bool,
    initial_j_shgdp: float,
    cfg: RepairConfig,
) -> dict[str, Any]:
    """IC select over the union of verified proposals from all init scales."""
    order = sorted(range(len(proposals)), key=lambda i: float(proposals[i].j_pr))
    ranked_props = [proposals[i] for i in order]
    ranked_ver = [verified[i] for i in order]
    ranked_meta = [proposal_rows[i] for i in order]

    hard_passed = []
    for i, (p, res) in enumerate(zip(ranked_props, ranked_ver)):
        hard_passed.append(Candidate(
            f"p{i}",
            j_shgdp=float(res.j_shgdp),
            dev=float(p.terms.j_dev),
            hard_pass=bool(res.hard_pass),
            j_cmp=float(p.terms.j_cmp),
        ))
    initial = Candidate(
        "tau0", j_shgdp=float(initial_j_shgdp), dev=0.0,
        hard_pass=bool(initial_hard_pass), is_initial=True, j_cmp=0.0,
    )
    case = f"{'feasible' if initial_hard_pass else 'infeasible'}_connectivity"
    sel = select(
        case, hard_passed, initial,
        initial_hard_pass=initial_hard_pass, b_pre=cfg.b_pre,
        gamma_cmp=cfg.gamma_cmp,
        lambda_dev=float(cfg.weights.lambda_dev),
        lambda_cmp=float(cfg.weights.lambda_cmp),
        selection_scales=cfg.selection_scales,
    )
    selected = sel.selected
    recovered = bool(sel.ok and selected is not None and not selected.is_initial)
    hard_ranks = [i for i, c in enumerate(hard_passed) if c.hard_pass]
    selected_init = None
    selected_rank = None
    if recovered and selected is not None and selected.candidate_id.startswith("p"):
        selected_rank = int(selected.candidate_id[1:])
        selected_init = ranked_meta[selected_rank].get("init_perturb_std")
    return {
        "recovered": recovered,
        "selection_failure_reason": sel.failure_reason,
        "selected_candidate_id": None if selected is None else selected.candidate_id,
        "selected_j_shgdp": None if selected is None else _json_float(selected.j_shgdp),
        "selected_j_dev": None if selected is None else _json_float(selected.dev),
        "selected_init_perturb_std": selected_init,
        "selected_j_pr_rank": selected_rank,
        "n_hard_pass_verified": len(hard_ranks),
        "first_hard_pass_rank": min(hard_ranks) if hard_ranks else None,
        "hard_pass_by_init": _hard_by_init(ranked_meta, ranked_ver),
        "proposals": [
            {
                "rank": i,
                "init_perturb_std": ranked_meta[i]["init_perturb_std"],
                "hard_pass": bool(ranked_ver[i].hard_pass),
                "failure_reason": ranked_ver[i].failure_reason,
                "j_shgdp": _json_float(ranked_ver[i].j_shgdp),
                "j_pr": _json_float(ranked_props[i].j_pr),
                "j_dev": _json_float(ranked_props[i].terms.j_dev),
            }
            for i in range(len(ranked_props))
        ],
    }


def _hard_by_init(meta: list[dict], verified) -> dict[str, int]:
    counts: dict[str, int] = {}
    for m, res in zip(meta, verified):
        key = f"{float(m['init_perturb_std']):g}"
        counts.setdefault(key, 0)
        if res.hard_pass:
            counts[key] += 1
    return counts


def _evaluate_task(task, cfg_base: RepairConfig, scales_plan: list[tuple[float, int]],
                   opt_steps: int, noise_std: float, lr: float,
                   robot, obj_cmodel, fa_rt, gf_cpu, h_e, t_e) -> dict[str, Any]:
    proposals: list[ProposalResult] = []
    verified = []
    meta_rows: list[dict[str, Any]] = []
    seed_offset = 0
    initial_hard_pass = None
    initial_j = None
    t0 = time.perf_counter()
    for init_std, n_chains in scales_plan:
        cfg = replace(
            cfg_base,
            S=int(n_chains),
            K=int(n_chains),
            opt_steps=int(opt_steps),
            init_perturb_std=float(init_std),
            noise_std=float(noise_std),
            lr=float(lr),
            seed_offset=int(seed_offset),
            verify_topk=True,
        )
        out = repair_trajectory_v2(
            robot, obj_cmodel, task.grasp_by_id, task.grasp_ids,
            task.initial_se2, task.pos0, task.rot0, fa_rt, gf_cpu,
            h_e, t_e, "connectivity", cfg, precomputed=task.context,
        )
        if initial_hard_pass is None:
            initial_hard_pass = bool(out.initial_hard_pass)
            initial_j = float(out.initial_result.j_shgdp)
        # proposal_results is the full sorted list; topk_results aligns with [:K].
        for p, res in zip(out.proposal_results[: len(out.topk_results)], out.topk_results):
            proposals.append(p)
            verified.append(res)
            meta_rows.append({"init_perturb_std": float(init_std)})
        seed_offset += int(n_chains)
        del out
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    packed = _merge_and_select(
        proposal_rows=meta_rows,
        proposals=proposals,
        verified=verified,
        initial_hard_pass=bool(initial_hard_pass),
        initial_j_shgdp=float(initial_j if initial_j is not None else float("inf")),
        cfg=replace(cfg_base, verify_topk=True, noise_std=float(noise_std), lr=float(lr)),
    )
    packed.update({
        "task_id": task.task_id,
        "elapsed_sec": float(time.perf_counter() - t0),
        "initial_hard_pass": bool(initial_hard_pass),
        "n_proposals": len(proposals),
    })
    return packed


def _run_condition(args: argparse.Namespace, out_dir: Path) -> int:
    spec = CONDITIONS[args.condition]
    task_ids = list(args.task_ids) if args.task_ids else list(spec["task_ids"])
    args.task_ids = task_ids
    runtime = {
        "scales": [list(x) for x in spec["scales"]],
        "opt_steps": spec["opt_steps"],
        "noise_std": spec["noise_std"],
        "lr": spec["lr"],
        "n_chains_total": int(sum(n for _, n in spec["scales"])),
    }
    output_path = out_dir / f"{args.condition}.json"
    existing: dict[str, Any] = {}
    if output_path.exists():
        blob = json.loads(output_path.read_text(encoding="utf-8"))
        if (
            blob.get("protocol_version") == PROTOCOL_VERSION
            and blob.get("runtime") == runtime
            and blob.get("task_ids") == task_ids
        ):
            existing = {row["task_id"]: row for row in blob.get("tasks", [])}

    (
        runner, h_e, t_e, base_cfg, scales, selection_scales,
        params, weights, _knee_noise, _knee_lr,
    ) = _load_common(args)
    cfg_base = replace(
        base_cfg,
        scales=scales,
        selection_scales=selection_scales,
        weights=weights,
        verify_topk=True,
    )
    tasks = _build_tasks(runner, task_ids, h_e, t_e, cfg_base)
    rows = []
    for task in tasks:
        if task.task_id in existing:
            rows.append(existing[task.task_id])
            print(f"[ic_tradeoff] {args.condition} resume {task.task_id}", flush=True)
            continue
        row = _evaluate_task(
            task, cfg_base, list(spec["scales"]),
            int(spec["opt_steps"]), float(spec["noise_std"]), float(spec["lr"]),
            runner.robot, runner.obj_cmodel, runner.fa_rt, runner.gf_cpu, h_e, t_e,
        )
        rows.append(row)
        output_path.write_text(json.dumps({
            "protocol_version": PROTOCOL_VERSION,
            "condition": args.condition,
            "runtime": runtime,
            "knee_params": params,
            "task_ids": task_ids,
            "complete": False,
            "tasks": rows,
        }, indent=2) + "\n", encoding="utf-8")
        print(
            f"[ic_tradeoff] {args.condition} {task.task_id} "
            f"recovered={row['recovered']} hard={row['n_hard_pass_verified']} "
            f"dev={row['selected_j_dev']} init_src={row['selected_init_perturb_std']}",
            flush=True,
        )

    recovered_rows = [r for r in rows if r["recovered"]]
    blob = {
        "protocol_version": PROTOCOL_VERSION,
        "condition": args.condition,
        "runtime": runtime,
        "knee_params": params,
        "task_ids": task_ids,
        "complete": True,
        "n_recovered": len(recovered_rows),
        "recovered_task_ids": [r["task_id"] for r in recovered_rows],
        "mean_selected_j_dev_rec": (
            float(np.mean([r["selected_j_dev"] for r in recovered_rows]))
            if recovered_rows else None
        ),
        "mean_selected_j_shgdp_rec": (
            float(np.mean([r["selected_j_shgdp"] for r in recovered_rows]))
            if recovered_rows else None
        ),
        "elapsed_sec": float(sum(r["elapsed_sec"] for r in rows)),
        "tasks": rows,
    }
    output_path.write_text(json.dumps(blob, indent=2) + "\n", encoding="utf-8")
    print(
        f"[ic_tradeoff] {args.condition} done recovered={blob['n_recovered']}/{len(rows)} "
        f"mean_dev={blob['mean_selected_j_dev_rec']}",
        flush=True,
    )
    return 0


def _summarize(out_dir: Path) -> int:
    names = [n for n in CONDITIONS if n != "oracle_stubborn"]
    blobs = {}
    for name in names:
        path = out_dir / f"{name}.json"
        if not path.exists():
            raise SystemExit(f"missing {path}")
        blob = json.loads(path.read_text(encoding="utf-8"))
        if not blob.get("complete"):
            raise SystemExit(f"incomplete {path}")
        blobs[name] = blob

    baseline = set(blobs["uniform_05"]["recovered_task_ids"])
    conditions = {}
    for name, blob in blobs.items():
        recovered = set(blob["recovered_task_ids"])
        conditions[name] = {
            "runtime": blob["runtime"],
            "n_recovered": blob["n_recovered"],
            "recovered_task_ids": sorted(recovered),
            "new_vs_uniform_05": sorted(recovered - baseline),
            "lost_vs_uniform_05": sorted(baseline - recovered),
            "mean_selected_j_dev_rec": blob.get("mean_selected_j_dev_rec"),
            "mean_selected_j_shgdp_rec": blob.get("mean_selected_j_shgdp_rec"),
            "elapsed_sec": blob["elapsed_sec"],
        }

    per_task = []
    for task_id in blobs["uniform_05"]["task_ids"]:
        row: dict[str, Any] = {"task_id": task_id}
        for name, blob in blobs.items():
            task = next(t for t in blob["tasks"] if t["task_id"] == task_id)
            row[name] = {
                "recovered": task["recovered"],
                "n_hard_pass_verified": task["n_hard_pass_verified"],
                "selected_j_dev": task["selected_j_dev"],
                "selected_j_shgdp": task["selected_j_shgdp"],
                "selected_init_perturb_std": task.get("selected_init_perturb_std"),
                "hard_pass_by_init": task.get("hard_pass_by_init"),
            }
        per_task.append(row)

    oracle_path = out_dir / "oracle_stubborn.json"
    oracle = None
    if oracle_path.exists():
        oracle = json.loads(oracle_path.read_text(encoding="utf-8"))

    summary = {
        "protocol_version": PROTOCOL_VERSION,
        "task_ids": blobs["uniform_05"]["task_ids"],
        "conditions": conditions,
        "per_task": per_task,
        "oracle_stubborn": None if oracle is None or not oracle.get("complete") else {
            "n_recovered": oracle["n_recovered"],
            "recovered_task_ids": oracle["recovered_task_ids"],
            "tasks": [
                {
                    "task_id": t["task_id"],
                    "recovered": t["recovered"],
                    "n_hard_pass_verified": t["n_hard_pass_verified"],
                    "selected_j_dev": t["selected_j_dev"],
                    "hard_pass_by_init": t.get("hard_pass_by_init"),
                }
                for t in oracle["tasks"]
            ],
        },
    }
    path = out_dir / "summary.json"
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(conditions, indent=2))
    if summary["oracle_stubborn"] is not None:
        print("oracle_stubborn", json.dumps(summary["oracle_stubborn"], indent=2))
    print(f"[ic_tradeoff] wrote {path}", flush=True)
    return 0


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    out_dir = (
        Path(args.out_dir) if args.out_dir
        else Path(args.bo_dir) / "tradeoff_diagnostic"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.condition == "summarize":
        return _summarize(out_dir)
    return _run_condition(args, out_dir)


if __name__ == "__main__":
    raise SystemExit(main())
