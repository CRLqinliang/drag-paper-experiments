"""Fixed three-round adaptive IC repair evaluation.

Development seeds ``{0,1000,2000}`` (seed_rep 0/1/2) and confirmation seeds
``{3000,4000,5000}`` (seed_rep 0/1/2 mapped to those bases).  Reports cumulative
recovery R1/R2/R3 plus per-round incremental recovery for gate decisions.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from experiment.pipelines.cli import run_bo_v2 as bo_v2_cli
from experiment.pipelines.cli.run_bo_ic import _build_tasks
from experiment.pipelines.cli.run_ic_budget_diagnostic import _json_float, _load_common
from experiment.protocol_v2.adaptive_repair import adaptive_repair_ic
from experiment.protocol_v2.repair_v2 import PROTOCOL_VERSION


DEV_SEED_BASES = (0, 1000, 2000)
CONFIRM_SEED_BASES = (3000, 4000, 5000)
# If BTL gate selects nothing, keep knee λ_btl=0 and rely on cut-guided Round 3.
DEFAULT_LAMBDA_BTL = 0.0
DEFAULT_CUT_WINDOW = 1
S_PER_ROUND = 10
K_PER_ROUND = 5
OPT_STEPS = 5
MAX_ROUNDS = 3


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
    )
    p.add_argument(
        "--phase",
        choices=("development", "confirmation"),
        default="development",
    )
    p.add_argument("--seed_rep", type=int, default=None)
    p.add_argument("--lambda_btl", type=float, default=None)
    p.add_argument("--cut_window", type=int, default=DEFAULT_CUT_WINDOW)
    p.add_argument("--task_ids", nargs="*", default=None)
    p.add_argument(
        "--btl_summary",
        default=None,
        help="Path to btl_diagnostic/summary.json to pick gated lambda_btl",
    )
    return p


def _seed_bases(phase: str) -> tuple[int, ...]:
    return DEV_SEED_BASES if phase == "development" else CONFIRM_SEED_BASES


def _resolve_lambda_btl(args: argparse.Namespace) -> float:
    if args.lambda_btl is not None:
        return float(args.lambda_btl)
    paths = []
    if args.btl_summary:
        paths.append(Path(args.btl_summary))
    paths.append(Path(args.bo_dir) / "btl_diagnostic" / "summary.json")
    for path in paths:
        if path.exists():
            summary = json.loads(path.read_text(encoding="utf-8"))
            selected = summary.get("gate", {}).get("selected_lambda_btl") or []
            if selected:
                return float(selected[0])
            break
    # Plan: if no gated candidate, do not expand the lambda grid — proceed with
    # knee λ_btl=0 into cut-guided repair.
    return float(DEFAULT_LAMBDA_BTL)


def _knee_runtime_fields(bo_dir: Path) -> dict[str, float]:
    """Read noise/lr/knee λ_btl from frozen knee before constructing the runner."""
    knee = json.loads((bo_dir / "knee.json").read_text(encoding="utf-8"))
    params = dict(knee.get("best_params") or {})
    # IC knee freezes lambda_btl=0 in fixed_nuisance; fall back to best_params.
    knee_lambda_btl = float(
        params.get(
            "lambda_btl",
            (knee.get("search_space") or {})
            .get("fixed_nuisance", {})
            .get("lambda_btl", 0.0),
        )
    )
    return {
        "noise_std": float(params.get("noise_std", knee.get("init_perturb_std", 0.1))),
        "lr": float(params.get("lr", (knee.get("search_space") or {})
                              .get("fixed_runtime", {})
                              .get("lr", 0.02))),
        "knee_lambda_btl": knee_lambda_btl,
    }


def build_runtime(
    *,
    phase: str,
    seed_rep: int,
    seed_base: int,
    lambda_btl: float,
    cut_window: int,
    noise_std: float,
    lr: float,
    knee_lambda_btl: float,
) -> dict[str, Any]:
    """Full runtime manifest written to and matched against cell JSON."""
    return {
        "phase": str(phase),
        "seed_rep": int(seed_rep),
        "seed_base": int(seed_base),
        "lambda_btl": float(lambda_btl),
        "cut_window": int(cut_window),
        "S_per_round": int(S_PER_ROUND),
        "K_per_round": int(K_PER_ROUND),
        "opt_steps": int(OPT_STEPS),
        "max_rounds": int(MAX_ROUNDS),
        "noise_std": float(noise_std),
        "lr": float(lr),
        "knee_lambda_btl": float(knee_lambda_btl),
    }


def resume_compatible(
    blob: dict[str, Any],
    *,
    runtime: dict[str, Any],
    task_ids: list[str],
) -> bool:
    """True when an on-disk partial/complete cell can be resumed."""
    return (
        blob.get("protocol_version") == PROTOCOL_VERSION
        and blob.get("runtime") == runtime
        and list(blob.get("task_ids") or []) == list(task_ids)
    )


def new_by_round_from_tasks(tasks: list[dict[str, Any]]) -> dict[str, list[str]]:
    return {
        "round1": [r["task_id"] for r in tasks if r.get("success_round") == 1],
        "round2": [r["task_id"] for r in tasks if r.get("success_round") == 2],
        "round3": [r["task_id"] for r in tasks if r.get("success_round") == 3],
    }


def cell_round_increments(cell: dict[str, Any]) -> dict[str, Any]:
    """Per-seed incremental recovery counts and Round-3 new IDs."""
    tasks = list(cell.get("tasks") or [])
    new_by = cell.get("new_by_round") or new_by_round_from_tasks(tasks)
    r1_ids = list(new_by.get("round1") or [])
    r2_ids = list(new_by.get("round2") or [])
    r3_ids = list(new_by.get("round3") or [])
    n_r2_cum = sum(
        1 for t in tasks
        if t.get("success_round") is not None and int(t["success_round"]) <= 2
    )
    n_r3_cum = sum(1 for t in tasks if t.get("recovered"))
    return {
        "seed_rep": int(cell.get("runtime", {}).get("seed_rep", -1)),
        "n_new_round1": len(r1_ids),
        "n_new_round2": len(r2_ids),
        "n_new_round3": len(r3_ids),
        "n_recovered_r2": int(n_r2_cum),
        "n_recovered_r3": int(n_r3_cum),
        "delta3": int(n_r3_cum - n_r2_cum),
        "new_round3_task_ids": sorted(r3_ids),
        "new_by_round": {
            "round1": sorted(r1_ids),
            "round2": sorted(r2_ids),
            "round3": sorted(r3_ids),
        },
    }


def summarize_cells(
    cells: list[dict[str, Any]],
    *,
    phase: str,
    n_expected_seeds: int,
) -> dict[str, Any]:
    def _mean(xs: list[float]) -> float:
        return float(sum(xs) / max(1, len(xs)))

    def _std(xs: list[float]) -> float:
        if len(xs) <= 1:
            return 0.0
        m = _mean(xs)
        return float((sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5)

    r3s = [float(c["R3"]) for c in cells]
    unions: set[str] = set()
    inter: set[str] | None = None
    for c in cells:
        ids = set(c.get("recovered_task_ids") or [])
        unions |= ids
        inter = ids if inter is None else (inter & ids)

    per_seed = [cell_round_increments(c) for c in cells]
    r3_new_union: set[str] = set()
    r3_new_inter: set[str] | None = None
    for inc in per_seed:
        ids = set(inc["new_round3_task_ids"])
        r3_new_union |= ids
        r3_new_inter = ids if r3_new_inter is None else (r3_new_inter & ids)

    # Tasks that appear as Round-3 new recoveries in at least two seeds.
    r3_counts: dict[str, int] = {}
    for inc in per_seed:
        for tid in inc["new_round3_task_ids"]:
            r3_counts[tid] = r3_counts.get(tid, 0) + 1
    r3_repeated = sorted(tid for tid, n in r3_counts.items() if n >= 2)

    n_seeds_delta3_ge2 = sum(1 for inc in per_seed if int(inc["delta3"]) >= 2)
    gate_a_seed0 = None
    seed0 = next((inc for inc in per_seed if int(inc["seed_rep"]) == 0), None)
    if seed0 is not None:
        gate_a_seed0 = {
            "delta3": int(seed0["delta3"]),
            "pass": bool(int(seed0["delta3"]) >= 2),
            "new_round3_task_ids": list(seed0["new_round3_task_ids"]),
        }

    reproducible_round3 = (
        n_seeds_delta3_ge2 >= 2
        and len(r3_repeated) >= 1
        and len(per_seed) >= min(2, n_expected_seeds)
    )
    pass_24 = (
        len(cells) == n_expected_seeds
        and all(float(c["R3"]) >= 24 / 30 for c in cells)
    )

    stop_notes: list[str] = []
    if phase == "development":
        if seed0 is not None and int(seed0["delta3"]) < 2:
            stop_notes.append(
                "Gate A FAIL: seed0 Round-3 new recoveries < 2; "
                "stop adaptive campaign under n_ctrl=8"
            )
        elif seed0 is not None:
            stop_notes.append(
                "Gate A PASS: seed0 Round-3 new recoveries >= 2"
            )
        if len(cells) >= 2:
            if reproducible_round3:
                stop_notes.append(
                    "Round-3 reproducibility PASS: >=2 seeds with Δ3>=2 "
                    "and at least one repeated Round-3 task"
                )
            else:
                stop_notes.append(
                    "Round-3 reproducibility FAIL: need Δ3>=2 on >=2 seeds "
                    "and a repeated Round-3 task"
                )
        r3_mean = _mean(r3s)
        if pass_24:
            stop_notes.append(
                "Development 24/30 PASS on all complete seeds: freeze for confirmation"
            )
        elif len(cells) == n_expected_seeds:
            stop_notes.append(
                "Development 24/30 FAIL: do not run confirmation; "
                "consider a separate control-resolution plan"
            )
        elif r3_mean < 0.80:
            stop_notes.append(
                "R3_mean < 0.80 on incomplete/complete development cells"
            )
    else:
        if pass_24:
            stop_notes.append(
                "CONFIRMATION PASS: each seed >= 24/30; re-run formal IC BO from Stage 1"
            )
        else:
            stop_notes.append(
                "CONFIRMATION FAIL: not every seed reached 24/30; do not claim 80%"
            )

    return {
        "protocol_version": PROTOCOL_VERSION,
        "phase": phase,
        "n_complete_cells": len(cells),
        "R1_mean": _mean([float(c["R1"]) for c in cells]),
        "R2_mean": _mean([float(c["R2"]) for c in cells]),
        "R3_mean": _mean(r3s),
        "R3_std": _std(r3s),
        "R3_per_seed": {
            str(c["runtime"]["seed_rep"]): float(c["R3"]) for c in cells
        },
        "n_recovered_intersection": 0 if inter is None else len(inter),
        "n_recovered_union": len(unions),
        "recovered_intersection": sorted(inter or []),
        "recovered_union": sorted(unions),
        "per_seed_increments": per_seed,
        "round3_new_union": sorted(r3_new_union),
        "round3_new_intersection": sorted(r3_new_inter or []),
        "round3_new_repeated_across_seeds": r3_repeated,
        "n_seeds_delta3_ge2": int(n_seeds_delta3_ge2),
        "gate_a_seed0": gate_a_seed0,
        "round3_reproducible": bool(reproducible_round3),
        "pass_24_of_30_each_seed": (
            None if phase != "confirmation" and len(cells) < n_expected_seeds
            else bool(pass_24)
        ),
        "mean_n_chains": _mean([float(c["mean_n_chains"]) for c in cells]),
        "mean_n_verifies": _mean([float(c["mean_n_verifies"]) for c in cells]),
        "runtime_example": cells[0]["runtime"],
        "stop_notes": stop_notes,
    }


def _pack_result(res) -> dict[str, Any]:
    return {
        "task_id": res.task_id,
        "recovered": bool(res.recovered),
        "success_round": res.success_round,
        "selected_j_shgdp": _json_float(res.selected_j_shgdp)
        if res.selected_j_shgdp is not None else None,
        "selected_j_dev": _json_float(res.selected_j_dev)
        if res.selected_j_dev is not None else None,
        "selected_init_perturb_std": res.selected_init_perturb_std,
        "initial_anatomy": res.initial_anatomy,
        "rounds": [asdict(r) for r in res.rounds],
        "n_chains_total": int(res.n_chains_total),
        "n_verifies_total": int(res.n_verifies_total),
        "elapsed_sec": float(res.elapsed_sec),
        "empty_omega": bool(res.empty_omega),
        "cumulative_by_round": {
            "R1": bool(res.success_round is not None and res.success_round <= 1),
            "R2": bool(res.success_round is not None and res.success_round <= 2),
            "R3": bool(res.recovered),
        },
    }


def _run(args: argparse.Namespace, out_dir: Path) -> int:
    if args.seed_rep is None:
        raise SystemExit("--seed_rep required for --condition run")
    bases = _seed_bases(args.phase)
    if int(args.seed_rep) < 0 or int(args.seed_rep) >= len(bases):
        raise SystemExit(f"--seed_rep must be in 0..{len(bases)-1} for phase={args.phase}")

    bo_dir = Path(args.bo_dir)
    cal = json.loads((bo_dir / "calibration.json").read_text(encoding="utf-8"))
    task_ids = list(args.task_ids) if args.task_ids else list(cal["task_ids"])
    args.task_ids = task_ids
    lambda_btl = _resolve_lambda_btl(args)
    seed_base = int(bases[int(args.seed_rep)])
    knee_rt = _knee_runtime_fields(bo_dir)
    runtime = build_runtime(
        phase=args.phase,
        seed_rep=int(args.seed_rep),
        seed_base=seed_base,
        lambda_btl=float(lambda_btl),
        cut_window=int(args.cut_window),
        noise_std=float(knee_rt["noise_std"]),
        lr=float(knee_rt["lr"]),
        knee_lambda_btl=float(knee_rt["knee_lambda_btl"]),
    )
    cell = f"{args.phase}_r{int(args.seed_rep)}"
    output_path = out_dir / f"{cell}.json"
    existing: dict[str, Any] = {}
    if output_path.exists():
        blob = json.loads(output_path.read_text(encoding="utf-8"))
        if resume_compatible(blob, runtime=runtime, task_ids=task_ids):
            existing = {row["task_id"]: row for row in blob.get("tasks", [])}

    (
        runner, h_e, t_e, base_cfg, scales, selection_scales,
        params, weights, knee_noise, knee_lr,
    ) = _load_common(args)
    # Prefer frozen knee.json fields already baked into runtime; keep consistency
    # with _load_common if they differ (should not under a valid knee).
    noise_std = float(runtime["noise_std"])
    lr = float(runtime["lr"])
    if abs(float(params.get("noise_std", knee_noise)) - noise_std) > 1e-12:
        print(
            f"[ic_adapt] WARNING: knee noise_std mismatch "
            f"runtime={noise_std} params={params.get('noise_std')}",
            flush=True,
        )
    if abs(float(params.get("lr", knee_lr)) - lr) > 1e-12:
        print(
            f"[ic_adapt] WARNING: knee lr mismatch "
            f"runtime={lr} params={params.get('lr')}",
            flush=True,
        )

    cfg_base = replace(
        base_cfg,
        scales=scales,
        selection_scales=selection_scales,
        weights=weights,
        noise_std=noise_std,
        lr=lr,
        verify_topk=False,
    )
    tasks = _build_tasks(runner, task_ids, h_e, t_e, cfg_base)
    rows: list[dict[str, Any]] = []
    for task in tasks:
        if task.task_id in existing:
            rows.append(existing[task.task_id])
            print(f"[ic_adapt] {cell} resume {task.task_id}", flush=True)
            continue
        res = adaptive_repair_ic(
            task, cfg_base,
            robot=runner.robot,
            obj_cmodel=runner.obj_cmodel,
            fa_rt=runner.fa_rt,
            gf_cpu=runner.gf_cpu,
            h_e=h_e,
            t_e=t_e,
            lambda_btl=float(lambda_btl),
            seed_base=seed_base,
            cut_window=int(args.cut_window),
            noise_std=noise_std,
            lr=lr,
        )
        row = _pack_result(res)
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
            f"[ic_adapt] {cell} {task.task_id} recovered={row['recovered']} "
            f"round={row['success_round']} chains={row['n_chains_total']} "
            f"verifies={row['n_verifies_total']} "
            f"cut={row['initial_anatomy'].get('cut_kind')} "
            f"dev={row['selected_j_dev']}",
            flush=True,
        )

    n = len(rows)
    r1 = sum(1 for r in rows if r["cumulative_by_round"]["R1"])
    r2 = sum(1 for r in rows if r["cumulative_by_round"]["R2"])
    r3 = sum(1 for r in rows if r["cumulative_by_round"]["R3"])
    recovered_ids = [r["task_id"] for r in rows if r["recovered"]]
    new_by = new_by_round_from_tasks(rows)
    blob = {
        "protocol_version": PROTOCOL_VERSION,
        "cell": cell,
        "runtime": runtime,
        "knee_params": params,
        "task_ids": task_ids,
        "complete": True,
        "n_tasks": n,
        "R1": r1 / max(1, n),
        "R2": r2 / max(1, n),
        "R3": r3 / max(1, n),
        "n_recovered": r3,
        "recovered_task_ids": recovered_ids,
        "mean_n_chains": float(sum(r["n_chains_total"] for r in rows) / max(1, n)),
        "mean_n_verifies": float(sum(r["n_verifies_total"] for r in rows) / max(1, n)),
        "mean_elapsed_sec": float(sum(r["elapsed_sec"] for r in rows) / max(1, n)),
        "new_by_round": new_by,
        "round_increments": cell_round_increments({
            "runtime": runtime,
            "tasks": rows,
            "new_by_round": new_by,
        }),
        "tasks": rows,
    }
    output_path.write_text(json.dumps(blob, indent=2) + "\n", encoding="utf-8")
    print(
        f"[ic_adapt] wrote {output_path} "
        f"R1={blob['R1']:.3f} R2={blob['R2']:.3f} R3={blob['R3']:.3f} "
        f"Δ3={blob['round_increments']['delta3']}",
        flush=True,
    )
    return 0


def _summarize(args: argparse.Namespace, out_dir: Path) -> int:
    phase = args.phase
    bases = _seed_bases(phase)
    cells = []
    for r in range(len(bases)):
        path = out_dir / f"{phase}_r{r}.json"
        if not path.exists():
            continue
        blob = json.loads(path.read_text(encoding="utf-8"))
        if blob.get("complete"):
            cells.append(blob)
    if not cells:
        raise SystemExit(f"no complete {phase} cells in {out_dir}")

    summary = summarize_cells(
        cells, phase=phase, n_expected_seeds=len(bases),
    )
    out_path = out_dir / f"summary_{phase}.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"[ic_adapt] wrote {out_path}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    out_dir = Path(
        args.out_dir or str(Path(args.bo_dir) / "adaptive_repair")
    ).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.condition == "run":
        return _run(args, out_dir)
    return _summarize(args, out_dir)


if __name__ == "__main__":
    raise SystemExit(main())
