"""Helpers for recovery_regions_v2: structure screen, matched baseline, union cal."""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from experiment.pipelines.cli import run_bo_v2 as bo_v2_cli
from experiment.pipelines.cli.run_bo_ic import _build_tasks
from experiment.pipelines.cli.run_ic_budget_diagnostic import _load_common
from experiment.protocol_v2.bo_ic import stage2_metrics
from experiment.protocol_v2.bo_objectives import FixedScales, TaskOutcome
from experiment.protocol_v2.progressive_repair import progressive_repair_ic
from experiment.protocol_v2.proposal import ProposalWeights
from experiment.protocol_v2.recovery85 import build_refined_task_context, override_task_context
from experiment.protocol_v2.repair_v2 import PROTOCOL_VERSION


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out_root", required=True)
    p.add_argument(
        "--action",
        required=True,
        choices=("summarize_structure", "summarize_matched", "union_cal"),
    )
    p.add_argument("--bo_dir", default="experiment/results/paper/bo_ic")
    p.add_argument("--base_config", default="experiment/pipelines/pipeline_configs/core_exp.example.json")
    p.add_argument("--cache", default=bo_v2_cli._DEFAULT_CACHE)
    p.add_argument("--family_aware_checkpoint", default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed_base", type=int, default=0)
    p.add_argument(
        "--max_configs",
        type=int,
        default=4,
        help="Max Stage-1 diverse configs to re-score under union shell (includes knee).",
    )
    return p


def _load_cell(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def summarize_structure(out_root: Path) -> int:
    rows = []
    for n_ctrl in (8, 13):
        for win in (0, 1):
            cell = f"n{n_ctrl}_w{win}"
            blob = _load_cell(out_root / "structure_screen" / cell / "union_regions_r0.json")
            if blob is None or not blob.get("complete"):
                rows.append({
                    "cell": cell, "n_ctrl": n_ctrl, "cut_window": win,
                    "complete": False, "n_recovered": None, "n_tasks": None,
                    "mean_j_dev_rec": None, "n_self_intersect": None,
                    "mean_elapsed": None,
                })
                continue
            tasks = blob.get("tasks") or []
            rec = [t for t in tasks if t.get("recovered")]
            jdev = [
                float(t["selected_j_dev"]) for t in rec
                if t.get("selected_j_dev") is not None
            ]
            n_si = sum(1 for t in tasks if t.get("self_intersects"))
            rows.append({
                "cell": cell,
                "n_ctrl": n_ctrl,
                "cut_window": win,
                "complete": True,
                "n_recovered": len(rec),
                "n_tasks": len(tasks),
                "recovery_rate": len(rec) / max(1, len(tasks)),
                "mean_j_dev_rec": float(np.mean(jdev)) if jdev else None,
                "n_self_intersect": int(n_si),
                "mean_elapsed": float(np.mean([t["elapsed_sec"] for t in tasks])),
            })

    complete = [r for r in rows if r.get("complete")]
    selected = None
    if complete:
        # Primary: recovery; then fewer self-intersections; then lower J_dev; then faster.
        complete_sorted = sorted(
            complete,
            key=lambda r: (
                -int(r["n_recovered"]),
                int(r["n_self_intersect"]),
                float(r["mean_j_dev_rec"] if r["mean_j_dev_rec"] is not None else 1e9),
                float(r["mean_elapsed"] or 1e9),
                int(r["n_ctrl"]),  # prefer smaller n_ctrl on ties
            ),
        )
        selected = {
            "n_ctrl": int(complete_sorted[0]["n_ctrl"]),
            "cut_window": int(complete_sorted[0]["cut_window"]),
            "cell": complete_sorted[0]["cell"],
            "n_recovered": int(complete_sorted[0]["n_recovered"]),
            "n_tasks": int(complete_sorted[0]["n_tasks"]),
            "selection_rule": "max_recovery, then min_self_intersect, then min_j_dev, then runtime, then n_ctrl",
        }

    summary = {
        "protocol_tag": "recovery_regions_v2",
        "rows": rows,
        "selected": selected,
    }
    out = out_root / "structure_screen" / "summary.json"
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if selected is not None:
        (out_root / "structure_screen" / "selected.json").write_text(
            json.dumps(selected, indent=2) + "\n", encoding="utf-8",
        )
    print(json.dumps(summary, indent=2), flush=True)
    return 0


def summarize_matched(out_root: Path) -> int:
    summary: dict[str, Any] = {"protocol_tag": "recovery_regions_v2", "modes": {}}
    for mode in ("first_cut", "union_regions"):
        per_seed = {}
        for seed in range(3):
            fname = (
                f"{'progressive' if mode == 'first_cut' else 'union_regions'}_r{seed}.json"
            )
            blob = _load_cell(out_root / "matched_baseline" / mode / fname)
            if blob is None or not blob.get("complete"):
                per_seed[seed] = {"complete": False}
                continue
            tasks = blob["tasks"]
            rec = [t for t in tasks if t.get("recovered")]
            per_seed[seed] = {
                "complete": True,
                "n_recovered": len(rec),
                "n_tasks": len(tasks),
                "recovery_rate": len(rec) / max(1, len(tasks)),
                "recovered_task_ids": sorted(t["task_id"] for t in rec),
            }
        summary["modes"][mode] = per_seed

    # Paired task-level gain/loss on seed 0 if both complete.
    fc = summary["modes"]["first_cut"].get(0) or {}
    ur = summary["modes"]["union_regions"].get(0) or {}
    if fc.get("complete") and ur.get("complete"):
        fc_set = set(fc["recovered_task_ids"])
        ur_set = set(ur["recovered_task_ids"])
        summary["paired_seed0"] = {
            "union_only": sorted(ur_set - fc_set),
            "first_cut_only": sorted(fc_set - ur_set),
            "both": sorted(fc_set & ur_set),
            "delta_recovery": int(len(ur_set) - len(fc_set)),
        }
    path = out_root / "matched_baseline" / "summary.json"
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


def _prepare_task_nctrl(task, cfg, n_ctrl, runner, h_e, t_e):
    if int(n_ctrl) == int(cfg.n_ctrl) and int(task.context.ctrl0.shape[0]) == int(n_ctrl):
        return task
    cfg_n = replace(cfg, n_ctrl=int(n_ctrl))
    ctx, _diag = build_refined_task_context(
        task, cfg_n,
        robot=runner.robot, obj_cmodel=runner.obj_cmodel,
        fa_rt=runner.fa_rt, gf_cpu=runner.gf_cpu, h_e=h_e, t_e=t_e,
        refinement_mode="knot_insertion" if int(n_ctrl) != 8 else "uniform_refit",
        source_n_ctrl=8,
    )
    return override_task_context(task, ctx)


def union_cal(args: argparse.Namespace, out_root: Path) -> int:
    """Re-score Stage-2 diverse configs under union_regions progressive shell."""
    bo_dir = Path(args.bo_dir)
    diverse_path = bo_dir / "stage1_diverse12.json"
    if not diverse_path.exists():
        raise SystemExit(f"missing {diverse_path}")
    diverse = json.loads(diverse_path.read_text(encoding="utf-8"))
    entries = diverse.get("configs") or diverse.get("candidates") or diverse
    if isinstance(entries, dict):
        entries = entries.get("configs") or []
    if not isinstance(entries, list) or not entries:
        raise SystemExit(f"unrecognized diverse format in {diverse_path}")

    # Prefer the frozen all-interior knee fingerprint, then diversify by params.
    knee_blob = json.loads((bo_dir / "knee.json").read_text(encoding="utf-8"))
    knee_params = dict(knee_blob.get("best_params") or {})
    def _fp(params: dict[str, Any]) -> tuple:
        return (
            float(params.get("lambda_sdp", params.get("lambda_esdp", 0.0))),
            float(params.get("lambda_pos", 0.0)),
            float(params.get("lambda_dev", 0.0)),
            float(params.get("noise_std", 0.0)),
        )

    ranked: list[dict[str, Any]] = []
    seen: set[tuple] = set()
    # Inject knee as an explicit config if missing.
    knee_entry = {
        "config_id": "knee_all_interior",
        "params": knee_params,
    }
    for entry in [knee_entry, *entries]:
        params_e = dict(entry.get("params") or entry.get("best_params") or entry)
        fp = _fp(params_e)
        if fp in seen:
            continue
        seen.add(fp)
        ranked.append({
            "config_id": str(entry.get("config_id", entry.get("id", f"cfg{len(ranked)}"))),
            "params": params_e,
        })
        if len(ranked) >= int(getattr(args, "max_configs", 4) or 4):
            break
    entries = ranked
    print(
        f"[union_cal] evaluating {len(entries)} configs under union shell: "
        f"{[e['config_id'] for e in entries]}",
        flush=True,
    )

    selected = {}
    sel_path = out_root / "structure_screen" / "selected.json"
    if sel_path.exists():
        selected = json.loads(sel_path.read_text(encoding="utf-8"))
    n_ctrl = int(selected.get("n_ctrl", 8))
    cut_window = int(selected.get("cut_window", 1))

    cal = json.loads((bo_dir / "calibration.json").read_text(encoding="utf-8"))
    task_ids = list(cal["task_ids"])
    # Build a Namespace compatible with _load_common / _build_tasks.
    ns = argparse.Namespace(
        base_config=args.base_config,
        cache=args.cache,
        family_aware_checkpoint=args.family_aware_checkpoint,
        bo_dir=str(bo_dir),
        device=args.device,
        task_ids=task_ids,
    )
    (
        runner, h_e, t_e, base_cfg, scales, selection_scales,
        params, weights0, noise0, lr0,
    ) = _load_common(ns)
    cfg = replace(
        base_cfg, n_ctrl=8, scales=scales, selection_scales=selection_scales,
        weights=replace(weights0, lambda_btl=0.0), verify_topk=True,
    )
    tasks = _build_tasks(runner, task_ids, h_e, t_e, cfg)

    knee = json.loads((bo_dir / "knee.json").read_text(encoding="utf-8"))
    bo_scales = FixedScales(
        j_scale=float((knee.get("bo_scales") or {}).get("j_scale", 1.0)),
        dev_scale=float((knee.get("bo_scales") or {}).get("dev_scale", 1.0)),
    )

    out_dir = out_root / "union_cal"
    out_dir.mkdir(parents=True, exist_ok=True)
    partial_path = out_dir / "stage2_union_results.partial.json"
    done: dict[str, dict] = {}
    if partial_path.exists():
        done = {
            str(r["config_id"]): r
            for r in json.loads(partial_path.read_text(encoding="utf-8")).get("results", [])
        }

    results: list[dict[str, Any]] = list(done.values())
    for i, entry in enumerate(entries):
        params_e = dict(entry.get("params") or entry.get("best_params") or entry)
        config_id = str(entry.get("config_id", entry.get("id", f"cfg{i}")))
        if config_id in done:
            print(f"[union_cal] resume {config_id}", flush=True)
            continue
        w = ProposalWeights(
            lambda_sdp=float(params_e.get("lambda_sdp", params_e.get("lambda_esdp", 1.0))),
            lambda_pos=float(params_e.get("lambda_pos", 1.0)),
            lambda_btl=0.0,
            lambda_dev=float(params_e.get("lambda_dev", 0.0)),
            lambda_cmp=float(params_e.get("lambda_cmp", 0.0)),
        )
        noise = float(params_e.get("noise_std", noise0))
        lr = float(params_e.get("lr", lr0))
        print(
            f"[union_cal] START {config_id} w=({w.lambda_sdp},{w.lambda_pos},"
            f"{w.lambda_dev}) noise={noise} lr={lr}",
            flush=True,
        )
        t0 = time.perf_counter()
        outcomes: list[TaskOutcome] = []
        per_task = []
        for task in tasks:
            work = _prepare_task_nctrl(task, cfg, n_ctrl, runner, h_e, t_e)
            cfg_n = replace(cfg, n_ctrl=n_ctrl, weights=w, noise_std=noise, lr=lr)
            res = progressive_repair_ic(
                work, cfg_n,
                robot=runner.robot, obj_cmodel=runner.obj_cmodel,
                fa_rt=runner.fa_rt, gf_cpu=runner.gf_cpu, h_e=h_e, t_e=t_e,
                mode="union_regions", max_patches=3,
                seed_base=int(args.seed_base), cut_window=cut_window,
                noise_std=noise, lr=lr, k_verify=5,
                use_cut_btl=False,
            )
            ok = bool(res.recovered)
            outcomes.append(TaskOutcome(
                task.task_id,
                ok,
                float(res.selected_j_shgdp) if ok and res.selected_j_shgdp is not None else float("inf"),
                float(res.selected_j_dev) if ok and res.selected_j_dev is not None else float("inf"),
                selected_is_initial=False,
                j_cmp=float("inf"),
            ))
            per_task.append({
                "task_id": task.task_id,
                "recovered": ok,
                "j_shgdp": res.selected_j_shgdp,
                "j_dev": res.selected_j_dev,
                "n_patches_run": res.n_patches_run,
                "elapsed_sec": res.elapsed_sec,
                "final_failure_type": res.final_failure_type,
            })
        metrics = stage2_metrics(outcomes, bo_scales)
        row = {
            "config_id": config_id,
            "params": {
                "lambda_sdp": w.lambda_sdp,
                "lambda_pos": w.lambda_pos,
                "lambda_dev": w.lambda_dev,
                "lambda_cmp": w.lambda_cmp,
                "noise_std": noise,
                "lr": lr,
            },
            "metrics": metrics,
            "per_task": per_task,
            "n_ctrl": n_ctrl,
            "cut_window": cut_window,
            "region_mode": "union_regions",
            "elapsed_sec": float(time.perf_counter() - t0),
            "protocol_version": PROTOCOL_VERSION,
            "protocol_tag": "recovery_regions_v2",
        }
        results.append(row)
        done[config_id] = row
        partial_path.write_text(
            json.dumps({"results": list(done.values())}, indent=2) + "\n",
            encoding="utf-8",
        )
        print(
            f"[union_cal] DONE {config_id} R5={metrics['R_5']:.3f} "
            f"n_rec={metrics['n_recovered']} t={row['elapsed_sec']:.1f}s",
            flush=True,
        )

    results_path = out_dir / "stage2_union_results.json"
    results_path.write_text(json.dumps({"results": results}, indent=2) + "\n", encoding="utf-8")

    # Recovery-gated knee among union-evaluated configs.
    r_vals = [float(r["metrics"]["R_5"]) for r in results]
    r_max = max(r_vals) if r_vals else 0.0
    gated = [r for r in results if float(r["metrics"]["R_5"]) >= r_max - 1.0 / 30.0]
    if not gated:
        gated = list(results)

    def _knee_key(r: dict[str, Any]) -> tuple:
        m = r["metrics"]
        return (
            float(m.get("mean_j_shgdp_rec_n") or 1e9),
            float(m.get("mean_j_dev_rec_n") or 1e9),
            -float(m.get("R_5") or 0.0),
        )

    knee_row = min(gated, key=_knee_key)
    # Also call shared freezer if shape matches; otherwise write local knee.
    knee_out = {
        "protocol_version": PROTOCOL_VERSION,
        "protocol_tag": "recovery_regions_v2",
        "case": "infeasible_connectivity",
        "bo_stage": "2_union_regions_shell",
        "best_params": dict(knee_row["params"]),
        "metrics": knee_row["metrics"],
        "config_id": knee_row["config_id"],
        "n_ctrl": n_ctrl,
        "cut_window": cut_window,
        "region_mode": "union_regions",
        "r_max": r_max,
        "n_gated": len(gated),
        "bo_scales": {
            "j_scale": float(bo_scales.j_scale),
            "dev_scale": float(bo_scales.dev_scale),
        },
        "source_diverse": str(diverse_path),
        "note": "Knee re-selected under union_regions progressive shell; not all-interior.",
    }
    (out_dir / "knee_union.json").write_text(
        json.dumps(knee_out, indent=2) + "\n", encoding="utf-8",
    )
    # Convenience copy used by campaign runtime if present.
    (out_root / "knee_union.json").write_text(
        json.dumps(knee_out, indent=2) + "\n", encoding="utf-8",
    )
    print(json.dumps({"selected_knee": knee_out}, indent=2), flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    out_root = Path(args.out_root)
    if args.action == "summarize_structure":
        return summarize_structure(out_root)
    if args.action == "summarize_matched":
        return summarize_matched(out_root)
    if args.action == "union_cal":
        return union_cal(args, out_root)
    raise SystemExit(f"unknown action {args.action}")


if __name__ == "__main__":
    raise SystemExit(main())
