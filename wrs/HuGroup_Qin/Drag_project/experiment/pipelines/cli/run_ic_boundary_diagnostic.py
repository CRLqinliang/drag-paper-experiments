"""Targeted init-boundary sweep on persistent empty-Omega IC tasks.

Runs after the K=5 multi-scale bridge.  Default task set is the 17 tasks that
were empty-Omega under every ``multi_k5`` seed.  Each condition uses
``S=K=10`` and ``opt_steps=5`` so truncation cannot hide generated hard-pass
proposals.

Conditions:
  - ``current``: {0.1, 0.3, 0.5, 1.0}  (multi-scale control)
  - ``expand_15``: {0.1, 0.3, 0.7, 1.5}
  - ``oracle_20``: {0.3, 0.7, 1.5, 2.0}
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from experiment.pipelines.cli import run_bo_v2 as bo_v2_cli
from experiment.pipelines.cli.run_bo_ic import _build_tasks
from experiment.pipelines.cli.run_ic_bridge_diagnostic import (
    OPT_STEPS,
    SEED_BASES,
    SEED_REPS,
    _evaluate_task,
)
from experiment.pipelines.cli.run_ic_budget_diagnostic import _load_common
from experiment.protocol_v2.repair_v2 import PROTOCOL_VERSION
from dataclasses import replace


# Persistent empty-Omega under all three multi_k5 seed reps.
DEFAULT_TASK_IDS = (
    "simple_00002_a000023_s0.0100",
    "simple_00021_a000108_s0.0100",
    "simple_00032_a000132_s0.0100",
    "simple_00063_a000302_s0.0100",
    "simple_00068_a000320_s0.0100",
    "simple_00070_a000327_s0.0100",
    "simple_00078_a000353_s0.0100",
    "simple_00080_a000358_s0.0100",
    "simple_00112_a000552_s0.0100",
    "simple_00134_a000695_s0.0100",
    "simple_00152_a000754_s0.0100",
    "simple_00159_a000797_s0.0100",
    "simple_00178_a001194_s0.0100",
    "simple_00181_a001231_s0.0100",
    "simple_00183_a001287_s0.0100",
    "simple_00191_a001385_s0.0100",
    "simple_00193_a001387_s0.0100",
)

# Seed-rotated S=10 allocations; mass shifts toward the upper init.
CONDITIONS: dict[str, tuple[tuple[tuple[float, int], ...], ...]] = {
    "current": (
        ((0.1, 3), (0.3, 3), (0.5, 2), (1.0, 2)),
        ((0.1, 2), (0.3, 3), (0.5, 3), (1.0, 2)),
        ((0.1, 2), (0.3, 2), (0.5, 3), (1.0, 3)),
    ),
    "expand_15": (
        ((0.1, 3), (0.3, 3), (0.7, 2), (1.5, 2)),
        ((0.1, 2), (0.3, 3), (0.7, 3), (1.5, 2)),
        ((0.1, 2), (0.3, 2), (0.7, 3), (1.5, 3)),
    ),
    "oracle_20": (
        ((0.3, 3), (0.7, 3), (1.5, 2), (2.0, 2)),
        ((0.3, 2), (0.7, 3), (1.5, 3), (2.0, 2)),
        ((0.3, 2), (0.7, 2), (1.5, 3), (2.0, 3)),
    ),
}

K_VERIFY = 10  # verify all proposals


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
    p.add_argument("--seed_rep", type=int, choices=SEED_REPS, default=None)
    p.add_argument("--task_ids", nargs="*", default=None)
    return p


def _cell_name(condition: str, seed_rep: int) -> str:
    return f"{condition}_r{int(seed_rep)}"


def _run_cell(args: argparse.Namespace, out_dir: Path) -> int:
    if args.seed_rep is None:
        raise SystemExit("--seed_rep required for a condition run")
    task_ids = list(args.task_ids) if args.task_ids else list(DEFAULT_TASK_IDS)
    args.task_ids = task_ids
    scales_plan = [tuple(x) for x in CONDITIONS[args.condition][int(args.seed_rep)]]
    runtime = {
        "condition": args.condition,
        "seed_rep": int(args.seed_rep),
        "S": int(sum(n for _, n in scales_plan)),
        "K": K_VERIFY,
        "opt_steps": OPT_STEPS,
        "scales": [list(x) for x in scales_plan],
        "seed_base": int(SEED_BASES[int(args.seed_rep)]),
    }
    cell = _cell_name(args.condition, int(args.seed_rep))
    output_path = out_dir / f"{cell}.json"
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
        params, weights, knee_noise, knee_lr,
    ) = _load_common(args)
    noise_std = float(params.get("noise_std", knee_noise))
    lr = float(params.get("lr", knee_lr))
    runtime["noise_std"] = noise_std
    runtime["lr"] = lr

    cfg_base = replace(
        base_cfg,
        scales=scales,
        selection_scales=selection_scales,
        weights=weights,
        verify_topk=False,
    )
    tasks = _build_tasks(runner, task_ids, h_e, t_e, cfg_base)
    rows: list[dict[str, Any]] = []
    for task in tasks:
        if task.task_id in existing:
            rows.append(existing[task.task_id])
            print(f"[ic_boundary] {cell} resume {task.task_id}", flush=True)
            continue
        row = _evaluate_task(
            task, cfg_base, scales_plan,
            k=K_VERIFY,
            opt_steps=OPT_STEPS,
            noise_std=noise_std,
            lr=lr,
            seed_base=int(SEED_BASES[int(args.seed_rep)]),
            robot=runner.robot,
            obj_cmodel=runner.obj_cmodel,
            fa_rt=runner.fa_rt,
            gf_cpu=runner.gf_cpu,
            h_e=h_e,
            t_e=t_e,
        )
        rows.append(row)
        output_path.write_text(json.dumps({
            "protocol_version": PROTOCOL_VERSION,
            "cell": cell,
            "runtime": runtime,
            "knee_params": params,
            "task_ids": task_ids,
            "complete": False,
            "tasks": rows,
        }, indent=2) + "\n", encoding="utf-8")
        print(
            f"[ic_boundary] {cell} {task.task_id} "
            f"recovered={row['recovered']} empty_omega={row['empty_omega']} "
            f"hard={row['n_hard_pass_verified']} first_hp={row['first_hard_pass_rank']} "
            f"dev={row['selected_j_dev']} init_src={row['selected_init_perturb_std']}",
            flush=True,
        )

    recovered_rows = [r for r in rows if r["recovered"]]
    empty_rows = [r for r in rows if r["empty_omega"]]
    blob = {
        "protocol_version": PROTOCOL_VERSION,
        "cell": cell,
        "runtime": runtime,
        "knee_params": params,
        "task_ids": task_ids,
        "complete": True,
        "n_tasks": len(rows),
        "n_recovered": len(recovered_rows),
        "r_k": float(len(recovered_rows) / len(rows)) if rows else 0.0,
        "n_empty_omega": len(empty_rows),
        "empty_omega_rate": float(len(empty_rows) / len(rows)) if rows else 0.0,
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
        f"[ic_boundary] {cell} done R_K={blob['n_recovered']}/{blob['n_tasks']} "
        f"empty_omega={blob['n_empty_omega']} mean_dev={blob['mean_selected_j_dev_rec']}",
        flush=True,
    )
    return 0


def _summarize(out_dir: Path) -> int:
    cells: dict[str, Any] = {}
    missing = []
    for condition in CONDITIONS:
        for seed_rep in SEED_REPS:
            name = _cell_name(condition, seed_rep)
            path = out_dir / f"{name}.json"
            if not path.exists():
                missing.append(name)
                continue
            blob = json.loads(path.read_text(encoding="utf-8"))
            if not blob.get("complete"):
                missing.append(name)
                continue
            cells[name] = blob

    groups: dict[str, list[dict[str, Any]]] = {}
    for name, blob in cells.items():
        groups.setdefault(blob["runtime"]["condition"], []).append(blob)

    aggregate = {}
    for condition, blobs in sorted(groups.items()):
        rks = [b["r_k"] for b in blobs]
        sets = [set(b["recovered_task_ids"]) for b in blobs]
        aggregate[condition] = {
            "n_seed_reps": len(blobs),
            "r_k_mean": float(np.mean(rks)),
            "r_k_std": float(np.std(rks)),
            "r_k_per_seed": {b["runtime"]["seed_rep"]: b["r_k"] for b in blobs},
            "empty_omega_rate_mean": float(np.mean([b["empty_omega_rate"] for b in blobs])),
            "mean_selected_j_dev_rec_mean": float(np.mean([
                b["mean_selected_j_dev_rec"] for b in blobs
                if b["mean_selected_j_dev_rec"] is not None
            ])) if any(b["mean_selected_j_dev_rec"] is not None for b in blobs) else None,
            "n_recovered_intersection": len(set.intersection(*sets)) if sets else 0,
            "n_recovered_union": len(set.union(*sets)) if sets else 0,
            "recovered_intersection": sorted(set.intersection(*sets)) if sets else [],
            "recovered_union": sorted(set.union(*sets)) if sets else [],
        }

    # Paired vs current control.
    paired = {}
    for seed_rep in SEED_REPS:
        cur = cells.get(_cell_name("current", seed_rep))
        if cur is None:
            continue
        for condition in ("expand_15", "oracle_20"):
            other = cells.get(_cell_name(condition, seed_rep))
            if other is None:
                continue
            c_map = {t["task_id"]: t for t in cur["tasks"]}
            o_map = {t["task_id"]: t for t in other["tasks"]}
            only_other, only_cur, both = [], [], []
            for tid in cur["task_ids"]:
                cr, orr = c_map[tid]["recovered"], o_map[tid]["recovered"]
                if orr and not cr:
                    only_other.append(tid)
                elif cr and not orr:
                    only_cur.append(tid)
                elif cr and orr:
                    both.append(tid)
            paired[f"{condition}_vs_current_r{seed_rep}"] = {
                "current_r_k": cur["r_k"],
                "other_r_k": other["r_k"],
                "delta_r_k": other["r_k"] - cur["r_k"],
                "n_both": len(both),
                "n_only_other": len(only_other),
                "n_only_current": len(only_cur),
                "only_other": only_other,
                "only_current": only_cur,
            }

    summary = {
        "protocol_version": PROTOCOL_VERSION,
        "n_complete_cells": len(cells),
        "missing_cells": missing,
        "task_ids": list(DEFAULT_TASK_IDS),
        "aggregate": aggregate,
        "paired_vs_current": paired,
        "cells": {
            name: {
                "r_k": b["r_k"],
                "n_recovered": b["n_recovered"],
                "n_empty_omega": b["n_empty_omega"],
                "mean_selected_j_dev_rec": b["mean_selected_j_dev_rec"],
                "recovered_task_ids": b["recovered_task_ids"],
                "runtime": b["runtime"],
            }
            for name, b in cells.items()
        },
    }
    path = out_dir / "summary.json"
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "aggregate": aggregate,
        "paired_vs_current": paired,
        "missing_cells": missing,
    }, indent=2))
    print(f"[ic_boundary] wrote {path}", flush=True)
    return 0


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    out_dir = (
        Path(args.out_dir) if args.out_dir
        else Path(args.bo_dir) / "boundary_diagnostic"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.condition == "summarize":
        return _summarize(out_dir)
    return _run_cell(args, out_dir)


if __name__ == "__main__":
    raise SystemExit(main())
