"""IC bridge confirmation: uniform vs multi-scale under formal budget.

Paired comparison on the frozen 30-task IC calibration set, using the
existing Stage-2 knee weights.  Proposal generation is protocol-faithful:

  1. generate ``S`` Langevin chains (uniform or multi-scale init)
  2. rank by soft ``J_pr``
  3. live-verify only the top ``K``
  4. IC weight-consistent selection on the verified hard-pass set

Conditions (``--protocol`` x ``--K`` x ``--seed_rep``):
  - ``uniform``: all chains at ``init_perturb_std=0.1``
  - ``multi``: mixed ``{0.1, 0.3, 0.5, 1.0}`` with seed-rotated counts

Formal budget defaults: ``S=10``, ``opt_steps=5``, knee ``noise/lr``.
Run one (protocol, K, seed_rep) per process; ``--condition summarize``
aggregates completed runs.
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
from experiment.protocol_v2.repair_v2 import (
    PROTOCOL_VERSION,
    RepairConfig,
    _verify_se2,
    repair_trajectory_v2,
)
from experiment.protocol_v2.selection import Candidate, select


PROTOCOLS = ("uniform", "multi")
K_CHOICES = (5, 10)
SEED_REPS = (0, 1, 2)

# S=10 multi-scale allocations; seed_rep rotates mass toward larger inits.
MULTI_ALLOCS: tuple[tuple[tuple[float, int], ...], ...] = (
    ((0.1, 3), (0.3, 3), (0.5, 2), (1.0, 2)),
    ((0.1, 2), (0.3, 3), (0.5, 3), (1.0, 2)),
    ((0.1, 2), (0.3, 2), (0.5, 3), (1.0, 3)),
)
SEED_BASES = (0, 1000, 2000)

OPT_STEPS = 5
S_TOTAL = 10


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
        choices=("run", "summarize"),
        help="'run' one protocol/K/seed_rep cell; 'summarize' aggregates.",
    )
    p.add_argument("--protocol", choices=PROTOCOLS, default=None)
    p.add_argument("--K", type=int, choices=K_CHOICES, default=None)
    p.add_argument("--seed_rep", type=int, choices=SEED_REPS, default=None)
    p.add_argument("--task_ids", nargs="*", default=None)
    return p


def _scales_plan(protocol: str, seed_rep: int) -> list[tuple[float, int]]:
    if protocol == "uniform":
        return [(0.1, S_TOTAL)]
    return [tuple(x) for x in MULTI_ALLOCS[int(seed_rep)]]


def _cell_name(protocol: str, k: int, seed_rep: int) -> str:
    return f"{protocol}_k{int(k)}_r{int(seed_rep)}"


def _hard_by_init(meta: list[dict], verified_flags: list[bool | None]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for m, hp in zip(meta, verified_flags):
        key = f"{float(m['init_perturb_std']):g}"
        counts.setdefault(key, 0)
        if hp:
            counts[key] += 1
    return counts


def _select_ic(
    *,
    ranked_props: list[ProposalResult],
    ranked_meta: list[dict[str, Any]],
    verified_results: list[Any],
    k: int,
    initial_hard_pass: bool,
    initial_j_shgdp: float,
    cfg: RepairConfig,
) -> dict[str, Any]:
    """Select using only the verified top-K; keep soft ranks for all S."""
    topk_props = ranked_props[:k]
    topk_meta = ranked_meta[:k]
    topk_ver = verified_results[:k]

    hard_passed = [
        Candidate(
            f"p{i}",
            j_shgdp=float(res.j_shgdp),
            dev=float(p.terms.j_dev),
            hard_pass=bool(res.hard_pass),
            j_cmp=float(p.terms.j_cmp),
        )
        for i, (p, res) in enumerate(zip(topk_props, topk_ver))
    ]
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
        selected_init = topk_meta[selected_rank].get("init_perturb_std")

    verified_flags: list[bool | None] = [
        bool(res.hard_pass) if i < k else None
        for i, res in enumerate(list(topk_ver) + [None] * (len(ranked_props) - k))
    ]
    # Only top-K entries are verified; pad flags for hard_pass_by_init over verified.
    topk_flags = [bool(res.hard_pass) for res in topk_ver]

    empty_omega = (not initial_hard_pass) and (len(hard_ranks) == 0)
    return {
        "recovered": recovered,
        "empty_omega": empty_omega,
        "selection_failure_reason": sel.failure_reason,
        "selected_candidate_id": None if selected is None else selected.candidate_id,
        "selected_j_shgdp": None if selected is None else _json_float(selected.j_shgdp),
        "selected_j_dev": None if selected is None else _json_float(selected.dev),
        "selected_init_perturb_std": selected_init,
        "selected_j_pr_rank": selected_rank,
        "n_hard_pass_verified": len(hard_ranks),
        "first_hard_pass_rank": min(hard_ranks) if hard_ranks else None,
        "hard_pass_buried_below_k": (
            # True only if we verified K and found zero hard-pass; cannot know
            # about ranks > K without extra verifies. Reported via k5 vs k10.
            False if hard_ranks else None
        ),
        "hard_pass_by_init": _hard_by_init(topk_meta, topk_flags),
        "proposals": [
            {
                "rank": i,
                "verified": i < k,
                "init_perturb_std": ranked_meta[i]["init_perturb_std"],
                "hard_pass": (bool(topk_ver[i].hard_pass) if i < k else None),
                "failure_reason": (
                    topk_ver[i].failure_reason if i < k else "not_verified"
                ),
                "j_shgdp": (
                    _json_float(topk_ver[i].j_shgdp) if i < k else None
                ),
                "j_pr": _json_float(ranked_props[i].j_pr),
                "j_dev": _json_float(ranked_props[i].terms.j_dev),
            }
            for i in range(len(ranked_props))
        ],
        "_verified_flags_unused": verified_flags,  # stripped before write
    }


def _evaluate_task(
    task,
    cfg_base: RepairConfig,
    scales_plan: list[tuple[float, int]],
    *,
    k: int,
    opt_steps: int,
    noise_std: float,
    lr: float,
    seed_base: int,
    robot,
    obj_cmodel,
    fa_rt,
    gf_cpu,
    h_e,
    t_e,
) -> dict[str, Any]:
    proposals: list[ProposalResult] = []
    meta_rows: list[dict[str, Any]] = []
    seed_offset = int(seed_base)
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
            verify_topk=False,  # generate only; verify top-K after merge
        )
        out = repair_trajectory_v2(
            robot, obj_cmodel, task.grasp_by_id, task.grasp_ids,
            task.initial_se2, task.pos0, task.rot0, fa_rt, gf_cpu,
            h_e, t_e, "connectivity", cfg, precomputed=task.context,
        )
        if initial_hard_pass is None:
            initial_hard_pass = bool(out.initial_hard_pass)
            initial_j = float(out.initial_result.j_shgdp)
        for p in out.proposal_results:
            proposals.append(p)
            meta_rows.append({"init_perturb_std": float(init_std)})
        seed_offset += int(n_chains)
        del out
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    order = sorted(range(len(proposals)), key=lambda i: float(proposals[i].j_pr))
    ranked_props = [proposals[i] for i in order]
    ranked_meta = [meta_rows[i] for i in order]

    cfg_verify = replace(
        cfg_base,
        verify_topk=True,
        noise_std=float(noise_std),
        lr=float(lr),
        K=int(k),
        S=len(ranked_props),
        opt_steps=int(opt_steps),
    )
    mode_index = task.context.mode_index
    verified = []
    se2_to_result: dict[bytes, Any] = {}
    for p in ranked_props[:k]:
        key = np.ascontiguousarray(np.asarray(p.se2, dtype=np.float64)).tobytes()
        cached = se2_to_result.get(key)
        if cached is not None:
            verified.append(cached)
            continue
        res = _verify_se2(
            robot, obj_cmodel, task.grasp_by_id, task.grasp_ids,
            p.se2, task.pos0, task.rot0, mode_index, cfg_verify,
        )
        se2_to_result[key] = res
        verified.append(res)

    packed = _select_ic(
        ranked_props=ranked_props,
        ranked_meta=ranked_meta,
        verified_results=verified,
        k=int(k),
        initial_hard_pass=bool(initial_hard_pass),
        initial_j_shgdp=float(initial_j if initial_j is not None else float("inf")),
        cfg=cfg_verify,
    )
    packed.pop("_verified_flags_unused", None)
    packed.update({
        "task_id": task.task_id,
        "elapsed_sec": float(time.perf_counter() - t0),
        "initial_hard_pass": bool(initial_hard_pass),
        "n_proposals": len(proposals),
        "K": int(k),
    })
    return packed


def _run_cell(args: argparse.Namespace, out_dir: Path) -> int:
    if args.protocol is None or args.K is None or args.seed_rep is None:
        raise SystemExit("--protocol, --K, and --seed_rep are required for --condition run")

    cal = json.loads((Path(args.bo_dir) / "calibration.json").read_text(encoding="utf-8"))
    task_ids = list(args.task_ids) if args.task_ids else list(cal["task_ids"])
    args.task_ids = task_ids

    scales_plan = _scales_plan(args.protocol, int(args.seed_rep))
    if sum(n for _, n in scales_plan) != S_TOTAL:
        raise SystemExit(f"scales_plan must sum to S={S_TOTAL}, got {scales_plan}")

    runtime = {
        "protocol": args.protocol,
        "K": int(args.K),
        "seed_rep": int(args.seed_rep),
        "S": S_TOTAL,
        "opt_steps": OPT_STEPS,
        "scales": [list(x) for x in scales_plan],
        "seed_base": int(SEED_BASES[int(args.seed_rep)]),
    }
    cell = _cell_name(args.protocol, int(args.K), int(args.seed_rep))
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
    # Prefer knee noise/lr (already returned); keep explicit for runtime log.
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
            print(f"[ic_bridge] {cell} resume {task.task_id}", flush=True)
            continue
        row = _evaluate_task(
            task, cfg_base, scales_plan,
            k=int(args.K),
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
            f"[ic_bridge] {cell} {task.task_id} "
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
        "mean_first_hard_pass_rank_rec": (
            float(np.mean([
                r["first_hard_pass_rank"] for r in recovered_rows
                if r["first_hard_pass_rank"] is not None
            ])) if recovered_rows else None
        ),
        "elapsed_sec": float(sum(r["elapsed_sec"] for r in rows)),
        "tasks": rows,
    }
    output_path.write_text(json.dumps(blob, indent=2) + "\n", encoding="utf-8")
    print(
        f"[ic_bridge] {cell} done R_K={blob['n_recovered']}/{blob['n_tasks']} "
        f"empty_omega={blob['n_empty_omega']} mean_dev={blob['mean_selected_j_dev_rec']}",
        flush=True,
    )
    return 0


def _summarize(out_dir: Path) -> int:
    cells: dict[str, Any] = {}
    missing = []
    for protocol in PROTOCOLS:
        for k in K_CHOICES:
            for seed_rep in SEED_REPS:
                name = _cell_name(protocol, k, seed_rep)
                path = out_dir / f"{name}.json"
                if not path.exists():
                    missing.append(name)
                    continue
                blob = json.loads(path.read_text(encoding="utf-8"))
                if not blob.get("complete"):
                    missing.append(name)
                    continue
                cells[name] = blob

    if missing:
        print(f"[ic_bridge] incomplete cells: {missing}", flush=True)

    # Aggregate by (protocol, K) across seed_reps.
    groups: dict[str, list[dict[str, Any]]] = {}
    for name, blob in cells.items():
        key = f"{blob['runtime']['protocol']}_k{blob['runtime']['K']}"
        groups.setdefault(key, []).append(blob)

    aggregate = {}
    for key, blobs in sorted(groups.items()):
        rks = [b["r_k"] for b in blobs]
        empty = [b["empty_omega_rate"] for b in blobs]
        devs = [b["mean_selected_j_dev_rec"] for b in blobs if b["mean_selected_j_dev_rec"] is not None]
        # Union / intersection of recovered sets across seeds.
        sets = [set(b["recovered_task_ids"]) for b in blobs]
        aggregate[key] = {
            "n_seed_reps": len(blobs),
            "r_k_mean": float(np.mean(rks)),
            "r_k_std": float(np.std(rks)),
            "r_k_per_seed": {b["runtime"]["seed_rep"]: b["r_k"] for b in blobs},
            "empty_omega_rate_mean": float(np.mean(empty)),
            "mean_selected_j_dev_rec_mean": float(np.mean(devs)) if devs else None,
            "recovered_intersection": sorted(set.intersection(*sets)) if sets else [],
            "recovered_union": sorted(set.union(*sets)) if sets else [],
            "n_recovered_intersection": len(set.intersection(*sets)) if sets else 0,
            "n_recovered_union": len(set.union(*sets)) if sets else 0,
        }

    # Paired K=5: uniform vs multi, per seed_rep and pooled.
    paired = {}
    for seed_rep in SEED_REPS:
        u = cells.get(_cell_name("uniform", 5, seed_rep))
        m = cells.get(_cell_name("multi", 5, seed_rep))
        if u is None or m is None:
            continue
        u_map = {t["task_id"]: t for t in u["tasks"]}
        m_map = {t["task_id"]: t for t in m["tasks"]}
        both = []
        only_multi = []
        only_uniform = []
        paired_dev = []
        for tid in u["task_ids"]:
            ur, mr = u_map[tid], m_map[tid]
            if ur["recovered"] and mr["recovered"]:
                both.append(tid)
                paired_dev.append(float(mr["selected_j_dev"]) - float(ur["selected_j_dev"]))
            elif mr["recovered"] and not ur["recovered"]:
                only_multi.append(tid)
            elif ur["recovered"] and not mr["recovered"]:
                only_uniform.append(tid)
        paired[f"k5_r{seed_rep}"] = {
            "uniform_r_k": u["r_k"],
            "multi_r_k": m["r_k"],
            "delta_r_k": m["r_k"] - u["r_k"],
            "n_both": len(both),
            "n_only_multi": len(only_multi),
            "n_only_uniform": len(only_uniform),
            "only_multi": only_multi,
            "only_uniform": only_uniform,
            "mean_delta_dev_both": float(np.mean(paired_dev)) if paired_dev else None,
        }

    # K=5 vs K=10 truncation signal for multi.
    truncation = {}
    for seed_rep in SEED_REPS:
        k5 = cells.get(_cell_name("multi", 5, seed_rep))
        k10 = cells.get(_cell_name("multi", 10, seed_rep))
        if k5 is None or k10 is None:
            continue
        k5_set = set(k5["recovered_task_ids"])
        k10_set = set(k10["recovered_task_ids"])
        truncation[f"multi_r{seed_rep}"] = {
            "k5_r_k": k5["r_k"],
            "k10_r_k": k10["r_k"],
            "delta_r_k": k10["r_k"] - k5["r_k"],
            "gained_by_k10": sorted(k10_set - k5_set),
            "lost_by_k10": sorted(k5_set - k10_set),
        }

    summary = {
        "protocol_version": PROTOCOL_VERSION,
        "n_complete_cells": len(cells),
        "missing_cells": missing,
        "aggregate": aggregate,
        "paired_uniform_vs_multi_k5": paired,
        "truncation_multi_k5_vs_k10": truncation,
        "cells": {
            name: {
                "r_k": b["r_k"],
                "n_recovered": b["n_recovered"],
                "n_empty_omega": b["n_empty_omega"],
                "mean_selected_j_dev_rec": b["mean_selected_j_dev_rec"],
                "mean_first_hard_pass_rank_rec": b.get("mean_first_hard_pass_rank_rec"),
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
        "paired_uniform_vs_multi_k5": paired,
        "truncation_multi_k5_vs_k10": truncation,
        "missing_cells": missing,
    }, indent=2))
    print(f"[ic_bridge] wrote {path}", flush=True)
    return 0


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    out_dir = (
        Path(args.out_dir) if args.out_dir
        else Path(args.bo_dir) / "bridge_diagnostic"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.condition == "summarize":
        return _summarize(out_dir)
    return _run_cell(args, out_dir)


if __name__ == "__main__":
    raise SystemExit(main())
