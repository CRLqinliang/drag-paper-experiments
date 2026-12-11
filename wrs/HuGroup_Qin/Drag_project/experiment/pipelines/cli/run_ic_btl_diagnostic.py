"""Targeted λ_btl sweep on persistent empty-Ω IC tasks (wide multi-scale).

Frozen knee weights except ``lambda_btl``.  Proposal generation uses wide
scales ``{0.3,0.7,1.5,2.0}`` with ``S=K=10``, ``opt_steps=5``.  Final IC
selection remains Connectivity with knee ``lambda_dev=0``.

Conditions: ``lambda_btl`` in {0, 0.25, 0.5, 1, 2, 4} × seed_rep in {0,1,2}.
``summarize`` gates at most two candidates that improve recovery vs λ=0 on
≥2 seeds without single-task / extreme-Dev dependence; optionally rechecks
winners on the full 30-task set via ``--condition recheck``.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from experiment.pipelines.cli import run_bo_v2 as bo_v2_cli
from experiment.pipelines.cli.run_bo_ic import _build_tasks
from experiment.pipelines.cli.run_ic_boundary_diagnostic import DEFAULT_TASK_IDS
from experiment.pipelines.cli.run_ic_bridge_diagnostic import (
    OPT_STEPS,
    SEED_BASES,
    SEED_REPS,
    _evaluate_task,
)
from experiment.pipelines.cli.run_ic_budget_diagnostic import _load_common
from experiment.protocol_v2.repair_v2 import PROTOCOL_VERSION


LAMBDA_BTL_GRID = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
WIDE_ALLOCS: tuple[tuple[tuple[float, int], ...], ...] = (
    ((0.3, 3), (0.7, 3), (1.5, 2), (2.0, 2)),
    ((0.3, 2), (0.7, 3), (1.5, 3), (2.0, 2)),
    ((0.3, 2), (0.7, 2), (1.5, 3), (2.0, 3)),
)
K_VERIFY = 10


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
        choices=("run", "summarize", "recheck"),
    )
    p.add_argument("--lambda_btl", type=float, default=None)
    p.add_argument("--seed_rep", type=int, choices=SEED_REPS, default=None)
    p.add_argument("--task_ids", nargs="*", default=None)
    return p


def _cell_name(lambda_btl: float, seed_rep: int) -> str:
    tag = f"{float(lambda_btl):g}".replace(".", "p")
    return f"btl_{tag}_r{int(seed_rep)}"


def _run_cell(args: argparse.Namespace, out_dir: Path) -> int:
    if args.lambda_btl is None or args.seed_rep is None:
        raise SystemExit("--lambda_btl and --seed_rep required for --condition run")
    if float(args.lambda_btl) not in LAMBDA_BTL_GRID:
        raise SystemExit(f"lambda_btl must be one of {LAMBDA_BTL_GRID}")

    task_ids = list(args.task_ids) if args.task_ids else list(DEFAULT_TASK_IDS)
    args.task_ids = task_ids
    scales_plan = [tuple(x) for x in WIDE_ALLOCS[int(args.seed_rep)]]
    runtime = {
        "lambda_btl": float(args.lambda_btl),
        "seed_rep": int(args.seed_rep),
        "S": int(sum(n for _, n in scales_plan)),
        "K": K_VERIFY,
        "opt_steps": OPT_STEPS,
        "scales": [list(x) for x in scales_plan],
        "seed_base": int(SEED_BASES[int(args.seed_rep)]),
    }
    cell = _cell_name(float(args.lambda_btl), int(args.seed_rep))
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

    gen_weights = replace(weights, lambda_btl=float(args.lambda_btl))
    # λ_btl only changes proposal generation; Connectivity select uses J_shgdp/Dev.
    cfg_base = replace(
        base_cfg,
        scales=scales,
        selection_scales=selection_scales,
        weights=gen_weights,
        verify_topk=False,
    )
    tasks = _build_tasks(runner, task_ids, h_e, t_e, cfg_base)
    rows: list[dict[str, Any]] = []
    for task in tasks:
        if task.task_id in existing:
            rows.append(existing[task.task_id])
            print(f"[ic_btl] {cell} resume {task.task_id}", flush=True)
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
        # Initial cut anatomy is already exported by failure_anatomy/; skip a
        # redundant live verify here to keep the sweep on-budget.
        row["lambda_btl"] = float(args.lambda_btl)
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
            f"[ic_btl] {cell} {task.task_id} recovered={row['recovered']} "
            f"empty={row['empty_omega']} hard={row['n_hard_pass_verified']} "
            f"dev={row['selected_j_dev']}",
            flush=True,
        )

    recovered = [r for r in rows if r["recovered"]]
    blob = {
        "protocol_version": PROTOCOL_VERSION,
        "cell": cell,
        "runtime": runtime,
        "knee_params": params,
        "task_ids": task_ids,
        "complete": True,
        "n_tasks": len(rows),
        "n_recovered": len(recovered),
        "r_k": len(recovered) / max(1, len(rows)),
        "n_empty_omega": sum(1 for r in rows if r["empty_omega"]),
        "recovered_task_ids": [r["task_id"] for r in recovered],
        "mean_selected_j_dev_rec": (
            None if not recovered else
            float(sum(r["selected_j_dev"] for r in recovered if r["selected_j_dev"] is not None)
                  / max(1, sum(1 for r in recovered if r["selected_j_dev"] is not None)))
        ),
        "tasks": rows,
    }
    output_path.write_text(json.dumps(blob, indent=2) + "\n", encoding="utf-8")
    print(f"[ic_btl] wrote {output_path} r_k={blob['r_k']:.3f}", flush=True)
    return 0


def _summarize(out_dir: Path) -> int:
    cells: dict[tuple[float, int], dict[str, Any]] = {}
    for path in sorted(out_dir.glob("btl_*_r*.json")):
        blob = json.loads(path.read_text(encoding="utf-8"))
        if not blob.get("complete"):
            continue
        rt = blob["runtime"]
        cells[(float(rt["lambda_btl"]), int(rt["seed_rep"]))] = blob

    by_lam: dict[float, dict[str, Any]] = {}
    for lam in LAMBDA_BTL_GRID:
        seeds = [cells[(lam, r)] for r in SEED_REPS if (lam, r) in cells]
        if not seeds:
            continue
        rates = [float(s["r_k"]) for s in seeds]
        unions: set[str] = set()
        inter: set[str] | None = None
        per_seed_ids = []
        for s in seeds:
            ids = set(s.get("recovered_task_ids") or [])
            per_seed_ids.append(ids)
            unions |= ids
            inter = ids if inter is None else (inter & ids)
        by_lam[lam] = {
            "n_seed_reps": len(seeds),
            "r_k_mean": sum(rates) / len(rates),
            "r_k_std": (
                0.0 if len(rates) == 1 else
                float(
                    (sum((x - sum(rates) / len(rates)) ** 2 for x in rates)
                     / (len(rates) - 1)) ** 0.5
                )
            ),
            "r_k_per_seed": {str(r): float(cells[(lam, r)]["r_k"])
                            for r in SEED_REPS if (lam, r) in cells},
            "n_recovered_union": len(unions),
            "n_recovered_intersection": 0 if inter is None else len(inter),
            "recovered_union": sorted(unions),
            "recovered_intersection": sorted(inter or []),
            "mean_selected_j_dev_rec_mean": (
                None if not any(s.get("mean_selected_j_dev_rec") is not None for s in seeds)
                else float(sum(
                    s["mean_selected_j_dev_rec"] for s in seeds
                    if s.get("mean_selected_j_dev_rec") is not None
                ) / max(1, sum(
                    1 for s in seeds if s.get("mean_selected_j_dev_rec") is not None
                )))
            ),
        }

    baseline = by_lam.get(0.0)
    gated: list[dict[str, Any]] = []
    if baseline is not None:
        for lam, stats in by_lam.items():
            if lam == 0.0:
                continue
            # Improve recovery vs λ=0 on at least two seeds.
            improve_seeds = 0
            for r in SEED_REPS:
                key = (lam, r)
                base_key = (0.0, r)
                if key not in cells or base_key not in cells:
                    continue
                if float(cells[key]["r_k"]) > float(cells[base_key]["r_k"]) + 1e-12:
                    improve_seeds += 1
            # Not single-task dependent: union size gain >= 2 OR mean rate gain
            # with union growth >= 1 and not only one extra task across seeds.
            union0 = set(baseline["recovered_union"])
            union1 = set(stats["recovered_union"])
            only_new = sorted(union1 - union0)
            # Extreme Dev filter: reject if mean selected Dev > 3x baseline
            # (when baseline Dev defined) or absolute > 0.8.
            dev0 = baseline.get("mean_selected_j_dev_rec_mean")
            dev1 = stats.get("mean_selected_j_dev_rec_mean")
            extreme_dev = False
            if dev1 is not None:
                if float(dev1) > 0.8:
                    extreme_dev = True
                if dev0 is not None and float(dev0) > 0 and float(dev1) > 3.0 * float(dev0):
                    extreme_dev = True
            ok = (
                improve_seeds >= 2
                and len(only_new) >= 1
                and not (len(only_new) == 1 and stats["r_k_mean"] <= baseline["r_k_mean"] + 1e-12)
                and not extreme_dev
            )
            # Prefer candidates with mean recovery gain.
            gated.append({
                "lambda_btl": lam,
                "improve_seeds": improve_seeds,
                "delta_r_k_mean": float(stats["r_k_mean"] - baseline["r_k_mean"]),
                "only_new_vs_lambda0": only_new,
                "extreme_dev": extreme_dev,
                "pass_gate": bool(ok and stats["r_k_mean"] > baseline["r_k_mean"]),
                "stats": stats,
            })

    gated_sorted = sorted(
        gated,
        key=lambda d: (d["pass_gate"], d["delta_r_k_mean"], d["improve_seeds"]),
        reverse=True,
    )
    selected = [d for d in gated_sorted if d["pass_gate"]][:2]

    summary = {
        "protocol_version": PROTOCOL_VERSION,
        "n_complete_cells": len(cells),
        "lambda_grid": list(LAMBDA_BTL_GRID),
        "by_lambda": {str(k): v for k, v in by_lam.items()},
        "gate": {
            "rule": (
                "pass if improves r_k vs lambda_btl=0 on >=2 seeds, "
                "not single-task / extreme-Dev only; keep at most 2"
            ),
            "candidates": gated_sorted,
            "selected_lambda_btl": [d["lambda_btl"] for d in selected],
        },
    }
    out_path = out_dir / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[ic_btl] wrote {out_path}", flush=True)
    print(f"[ic_btl] selected_lambda_btl={summary['gate']['selected_lambda_btl']}", flush=True)
    return 0


def _recheck(args: argparse.Namespace, out_dir: Path) -> int:
    """Recheck gated λ_btl on full 30 tasks for seed_rep=0 (smoke of generality)."""
    summary_path = out_dir / "summary.json"
    if not summary_path.exists():
        raise SystemExit("run --condition summarize first")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    selected = list(summary.get("gate", {}).get("selected_lambda_btl") or [])
    if not selected:
        print("[ic_btl] no gated lambda_btl; skip recheck", flush=True)
        return 0
    cal = json.loads((Path(args.bo_dir) / "calibration.json").read_text(encoding="utf-8"))
    args.task_ids = list(cal["task_ids"])
    args.seed_rep = 0
    for lam in selected:
        args.lambda_btl = float(lam)
        # Write into recheck_* cells
        print(f"[ic_btl] recheck lambda_btl={lam} on 30 tasks", flush=True)
        # Temporarily redirect cell naming by monkeypatching via out subdir
        sub = out_dir / "recheck"
        sub.mkdir(parents=True, exist_ok=True)
        # Run into sub by swapping out_dir
        _run_cell(args, sub)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    out_dir = Path(
        args.out_dir or str(Path(args.bo_dir) / "btl_diagnostic")
    ).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.condition == "run":
        return _run_cell(args, out_dir)
    if args.condition == "summarize":
        return _summarize(out_dir)
    return _recheck(args, out_dir)


if __name__ == "__main__":
    raise SystemExit(main())
