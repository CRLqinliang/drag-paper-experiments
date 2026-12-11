"""Generalization experiment harness (Exp3/4/5) — scaffold only, use --dry_run first.

Per setting: (optional) cache build -> build_dataset -> proposed four-case eval
-> per-setting summary -> aggregate master JSON.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from experiment.lib.core.config import load_experiment_config
from experiment.pipelines.experiments.bo_common import BORunner, weights_for_method
from experiment.pipelines.experiments.core_exp import (
    _build_result_rows,
    _compute_summary,
    _write_summary_json,
)
from experiment.pipelines.experiments.dataset_utils import (
    filter_eval_set_to_cache,
    load_eval_set,
    require_cache_intersection,
    resolve_dataset_dir,
)
from experiment.pipelines.experiments.generalization_common import (
    Setting,
    aggregate_settings,
    load_settings,
    planned_commands,
    write_cache_builder_config,
)

_PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _run_cmd(argv: list[str], *, dry_run: bool) -> None:
    print("[gen] $ " + " ".join(argv), flush=True)
    if dry_run:
        return
    subprocess.run(argv, cwd=str(_PROJECT_ROOT), check=True)


def _build_cache(setting: Setting, sweep_out: Path, *, dry_run: bool) -> None:
    cfg_path = write_cache_builder_config(
        setting,
        sweep_out / "cache_configs" / f"{setting.name}.json",
        smoke=setting.smoke,
    )
    _run_cmd([
        sys.executable, "-m", "experiment.trajectory_cache",
        "--config", str(cfg_path),
        "--job-index", "0",
        "--no-subprocess-jobs",
    ], dry_run=dry_run)


def _build_dataset(setting: Setting, *, dry_run: bool) -> None:
    argv = [
        sys.executable, "-m", "experiment.pipelines.cli.build_dataset",
        "--base_config", setting.base_config,
        "--precomputed", setting.precomputed_cache,
        "--dataset_dir", setting.dataset_dir,
        "--family_aware_checkpoint", setting.family_aware_checkpoint,
    ]
    if setting.smoke:
        argv.append("--smoke")
    _run_cmd(argv, dry_run=dry_run)


def _eval_setting(
    setting: Setting,
    *,
    weights_mode: str,
    bottle_preset_weights: str | None,
    seed: int,
) -> dict[str, Any]:
    cfg = load_experiment_config(setting.base_config)
    # Override object/grasp paths for this setting.
    ex = dict(cfg.extra) if cfg.extra else {}
    ex["object_mesh_path"] = setting.object_mesh_path
    cfg.extra = ex
    cfg.grasp_pickle = setting.grasp_pickle

    runner = BORunner(
        cfg,
        setting.precomputed_cache,
        family_aware_checkpoint=setting.family_aware_checkpoint,
    )
    avail = set(runner.all_trajectory_ids())
    ds = resolve_dataset_dir(setting.dataset_dir)
    eval_path = ds / "eval_set.json"
    if not eval_path.exists():
        raise SystemExit(f"[gen] eval_set missing for {setting.name}: {eval_path}")
    vset = filter_eval_set_to_cache(load_eval_set(eval_path), avail, label=setting.name)
    tids = require_cache_intersection(
        list(vset["feasible"]) + list(vset["infeasible"]),
        avail,
        label=f"gen/{setting.name}",
    )

    preset_path = None
    if weights_mode == "zeroshot_bottle":
        if not bottle_preset_weights or not Path(bottle_preset_weights).exists():
            raise SystemExit(
                f"[gen] zeroshot_bottle requires --bottle_preset_weights "
                f"(missing: {bottle_preset_weights})"
            )
        preset_path = bottle_preset_weights
    elif weights_mode == "per_setting":
        cand = Path(setting.dataset_dir) / "preset_weights.json"
        if cand.exists():
            preset_path = str(cand)

    all_rows: list[dict[str, Any]] = []
    job_summaries: dict[str, Any] = {}
    for case_type, preference in (
        ("feasible", "preserve"),
        ("feasible", "connectivity"),
        ("infeasible", "preserve"),
        ("infeasible", "connectivity"),
    ):
        ctids = [t for t in tids if t in set(vset[case_type])]
        if not ctids:
            continue
        w = weights_for_method(
            "proposed",
            preset=preference,
            case_type=case_type,
            preset_weights_path=preset_path,
        )
        rows_raw = runner.run_on_set("proposed", ctids, w)
        bundled = {"proposed": {"per_trajectory": rows_raw}}
        rows = _build_result_rows(bundled, seed, ["proposed"])
        summary = _compute_summary(rows, ["proposed"])
        job_key = f"{case_type}_{preference}"
        job_summaries[job_key] = summary
        all_rows.extend(rows)

    # Pooled summary across all trajectories for this setting.
    pooled = _compute_summary(all_rows, ["proposed"]) if all_rows else {}
    pooled_entry = pooled.get("all/proposed") or pooled.get("feasible/proposed") or {}
    return {
        "name": setting.name,
        "experiment_id": setting.experiment_id,
        "grasp_max": setting.grasp_max,
        "object_mesh_path": setting.object_mesh_path,
        "grasp_pickle": setting.grasp_pickle,
        "summary": pooled_entry,
        "jobs": job_summaries,
        "n_traj": len(tids),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Generalization harness (Exp3/4/5)")
    p.add_argument("--settings", type=str, required=True, help="Settings manifest JSON")
    p.add_argument("--sweep_out", type=str, required=True)
    p.add_argument("--weights_mode", type=str, default="zeroshot_bottle",
                   choices=["zeroshot_bottle", "per_setting"])
    p.add_argument("--bottle_preset_weights", type=str, default=None,
                   help="preset_weights.json from bottle BO (for zeroshot_bottle)")
    p.add_argument("--only", type=str, default=None, help="Run a single setting by name")
    p.add_argument("--skip_cache_build", action="store_true")
    p.add_argument("--skip_dataset_build", action="store_true")
    p.add_argument("--dry_run", action="store_true",
                   help="Print planned commands only; do not execute")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    sweep_out = Path(args.sweep_out)
    sweep_out.mkdir(parents=True, exist_ok=True)
    meta, settings = load_settings(args.settings)
    if args.only:
        settings = [s for s in settings if s.name == args.only]
        if not settings:
            raise SystemExit(f"[gen] --only {args.only!r} not found in settings file")

    bottle_pw = args.bottle_preset_weights
    if not bottle_pw:
        default_pw = _PROJECT_ROOT / "experiment/results/paper/dataset/preset_weights.json"
        if default_pw.exists():
            bottle_pw = str(default_pw)

    if args.dry_run:
        print(f"[gen] DRY RUN: {meta.get('experiment_id')} ({len(settings)} settings)")
        for s in settings:
            write_cache_builder_config(s, sweep_out / "cache_configs" / f"{s.name}.json", smoke=s.smoke)
            for argv in planned_commands(
                s, sweep_out=sweep_out, weights_mode=args.weights_mode,
                bottle_preset_weights=bottle_pw, skip_cache_build=args.skip_cache_build,
            ):
                print("[gen] $ " + " ".join(argv))
        return

    results: list[dict[str, Any]] = []
    for s in settings:
        print(f"\n[gen] === {s.name} ({s.experiment_id}) ===", flush=True)
        if not args.skip_cache_build and not Path(s.precomputed_cache).exists():
            _build_cache(s, sweep_out, dry_run=False)
        if not args.skip_dataset_build:
            _build_dataset(s, dry_run=False)
        result = _eval_setting(
            s,
            weights_mode=args.weights_mode,
            bottle_preset_weights=bottle_pw,
            seed=args.seed,
        )
        out_path = sweep_out / f"{s.name}_summary.json"
        _write_summary_json(result, out_path)
        results.append(result)
        print(f"[gen] wrote {out_path}", flush=True)

    master = aggregate_settings(
        results,
        experiment_id=str(meta.get("experiment_id", "")),
        title=str(meta.get("title", "")),
        weights_mode=args.weights_mode,
    )
    master_path = sweep_out / "generalization_master.json"
    with open(master_path, "w", encoding="utf-8") as f:
        json.dump(master, f, indent=2, default=str)
    print(f"[gen] master -> {master_path}")

    from experiment.pipelines.experiments.paper_export import (
        write_grasp_count_curve,
        write_table_generalization,
    )
    write_table_generalization(sweep_out, master)
    write_grasp_count_curve(sweep_out, master)


if __name__ == "__main__":
    main()
