"""Eight-task IC diagnostic for exploration scale and Langevin step size."""
from __future__ import annotations

import argparse
import gc
import json
import time
from dataclasses import replace
from pathlib import Path

import torch

from experiment.pipelines.cli import run_bo_v2 as bo_v2_cli
from experiment.pipelines.cli.run_bo_ic import _build_tasks
from experiment.pipelines.cli.run_ic_budget_diagnostic import _load_common, _pack_task
from experiment.protocol_v2.repair_v2 import PROTOCOL_VERSION, repair_trajectory_v2


# All eight are live initially-hard-fail calibration trajectories.  The first
# two are positive controls recovered in canonical Stage 2; the remaining six
# have low Stage-1 surrogate scores but no canonical hard-pass proposal.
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

CONDITIONS: dict[str, dict[str, float | int]] = {
    "scale_baseline": {
        "S": 20, "K": 20, "opt_steps": 10,
        "init_perturb_std": 0.1, "noise_std": 0.1, "lr": 0.02,
    },
    "init_03": {
        "S": 20, "K": 20, "opt_steps": 10,
        "init_perturb_std": 0.3, "noise_std": 0.1, "lr": 0.02,
    },
    "init_05": {
        "S": 20, "K": 20, "opt_steps": 10,
        "init_perturb_std": 0.5, "noise_std": 0.1, "lr": 0.02,
    },
    "init03_noise03": {
        "S": 20, "K": 20, "opt_steps": 10,
        "init_perturb_std": 0.3, "noise_std": 0.3, "lr": 0.02,
    },
    "init03_lr05": {
        "S": 20, "K": 20, "opt_steps": 10,
        "init_perturb_std": 0.3, "noise_std": 0.1, "lr": 0.05,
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
    p.add_argument("--task_ids", nargs="*", default=list(DEFAULT_TASK_IDS))
    return p


def _run_condition(args: argparse.Namespace, out_dir: Path) -> int:
    runtime = CONDITIONS[args.condition]
    output_path = out_dir / f"{args.condition}.json"
    existing = {}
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
        params, weights, _knee_noise, _knee_lr,
    ) = _load_common(args)
    cfg = replace(
        base_cfg,
        S=int(runtime["S"]),
        K=int(runtime["K"]),
        opt_steps=int(runtime["opt_steps"]),
        init_perturb_std=float(runtime["init_perturb_std"]),
        scales=scales,
        selection_scales=selection_scales,
        weights=weights,
        noise_std=float(runtime["noise_std"]),
        lr=float(runtime["lr"]),
        verify_topk=True,
    )
    tasks = _build_tasks(runner, args.task_ids, h_e, t_e, cfg)
    rows = []
    for task in tasks:
        if task.task_id in existing:
            rows.append(existing[task.task_id])
            print(f"[ic_explore] {args.condition} resume {task.task_id}", flush=True)
            continue
        started = time.perf_counter()
        out = repair_trajectory_v2(
            runner.robot, runner.obj_cmodel, task.grasp_by_id, task.grasp_ids,
            task.initial_se2, task.pos0, task.rot0, runner.fa_rt, runner.gf_cpu,
            h_e, t_e, "connectivity", cfg, precomputed=task.context,
        )
        row = _pack_task(task.task_id, out, time.perf_counter() - started)
        rows.append(row)
        output_path.write_text(json.dumps({
            "protocol_version": PROTOCOL_VERSION,
            "condition": args.condition,
            "runtime": runtime,
            "knee_params": params,
            "task_ids": list(args.task_ids),
            "complete": False,
            "tasks": rows,
        }, indent=2) + "\n", encoding="utf-8")
        print(
            f"[ic_explore] {args.condition} {task.task_id} "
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
        "knee_params": params,
        "task_ids": list(args.task_ids),
        "complete": True,
        "n_recovered": sum(bool(row["recovered"]) for row in rows),
        "recovered_task_ids": [row["task_id"] for row in rows if row["recovered"]],
        "elapsed_sec": sum(float(row["elapsed_sec"]) for row in rows),
        "tasks": rows,
    }
    output_path.write_text(json.dumps(blob, indent=2) + "\n", encoding="utf-8")
    print(
        f"[ic_explore] {args.condition} done "
        f"recovered={blob['n_recovered']}/{len(rows)}",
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

    baseline = set(blobs["scale_baseline"]["recovered_task_ids"])
    conditions = {}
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
    for task_id in blobs["scale_baseline"]["task_ids"]:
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
        "task_ids": blobs["scale_baseline"]["task_ids"],
        "conditions": conditions,
        "per_task": per_task,
    }
    path = out_dir / "summary.json"
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(conditions, indent=2))
    print(f"[ic_explore] wrote {path}", flush=True)
    return 0


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    out_dir = (
        Path(args.out_dir) if args.out_dir
        else Path(args.bo_dir) / "exploration_diagnostic"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.condition == "summarize":
        return _summarize(out_dir)
    return _run_condition(args, out_dir)


if __name__ == "__main__":
    raise SystemExit(main())
