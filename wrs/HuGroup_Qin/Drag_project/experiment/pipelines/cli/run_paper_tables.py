"""Run paper evaluation tables (Exp2/Exp3 + appendix) with resume support."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from experiment.lib.core.config import load_experiment_config
from experiment.pipelines.experiments.bo_common import BORunner, weights_for_method
from experiment.pipelines.experiments.core_exp import (
    _build_result_rows,
    _compute_summary,
    _write_jsonl,
    _write_summary_json,
)
from experiment.pipelines.experiments.dataset_utils import (
    dataset_paths,
    filter_eval_set_to_cache,
    load_eval_set,
    require_cache_intersection,
    resolve_dataset_dir,
)
from experiment.pipelines.experiments.method_registry import PAPER_TABLES
from experiment.pipelines.experiments.paper_export import write_paper_latex_tables

_DEFAULT_CACHE = (
    "experiment/trajectory_cache/data/bspline_near_infeasible_smoke_bottle_57.pkl"
)

# Per the current paper/main.tex, the main body only reports Exp.1 (common-
# pool ranking, driven by run_consistency.py) and Exp.2 (four operating
# cases). The component/optimizer ablation (table_c_ablation) is
# APPENDIX-only (plan Sec. 7, "附录（原 Exp3 降级 + 新增）"); the retired
# representation x region table (table_a_repr_region) no longer exists in
# method_registry.PAPER_TABLES.
_MAIN_TABLES = ("table_b_four_case",)
_APPENDIX_TABLES = ("table_c_ablation",)
_ALL_TABLES = _MAIN_TABLES + _APPENDIX_TABLES


def _vset_from_cache(runner: BORunner) -> dict[str, list[str]]:
    feas: list[str] = []
    infeas: list[str] = []
    for tid in runner.all_trajectory_ids():
        ctx = runner.prepare(tid)
        (feas if ctx.initial_feasible else infeas).append(tid)
    return {"feasible": sorted(feas), "infeasible": sorted(infeas)}


def _tids_for_table(table_key: str, vset: dict[str, list[str]], *, case_filter: str | None) -> list[str]:
    if case_filter == "infeasible":
        return list(vset["infeasible"])
    if case_filter == "feasible":
        return list(vset["feasible"])
    return list(vset["feasible"]) + list(vset["infeasible"])


def _run_method_job(
    runner: BORunner,
    mname: str,
    tids: list[str],
    *,
    weights: dict[str, Any],
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows_raw = runner.run_on_set(mname, tids, weights)
    bundled = {mname: {"per_trajectory": rows_raw}}
    rows = _build_result_rows(bundled, seed, [mname])
    summary = _compute_summary(rows, [mname])
    return rows, summary


def _save_job(out_dir: Path, job_key: str, rows: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(rows, out_dir / f"{job_key}_rows.jsonl")
    _write_summary_json({"summary": summary, "job": job_key}, out_dir / f"{job_key}_summary.json")


def _job_done(out_dir: Path, job_key: str) -> bool:
    return (out_dir / f"{job_key}_summary.json").exists()


def run_table(
    table_key: str,
    runner: BORunner,
    vset: dict[str, list[str]],
    out_dir: Path,
    *,
    seed: int,
    max_traj: int | None,
    weights_path: str | None,
    preset_weights_path: str | None,
    resume: bool,
) -> dict[str, Any]:
    spec = PAPER_TABLES[table_key]
    table_out = out_dir / table_key
    table_out.mkdir(parents=True, exist_ok=True)
    all_summaries: dict[str, Any] = {"table": table_key, "title": spec.get("title"), "jobs": {}}

    if table_key == "table_b_four_case":
        for case_type, preference, mname in spec["runs"]:
            tids = list(vset["feasible" if case_type == "feasible" else "infeasible"])
            if max_traj and max_traj > 0:
                tids = tids[:max_traj]
            require_cache_intersection(tids, set(runner.all_trajectory_ids()), label=f"{table_key}/{case_type}_{preference}")
            job_key = f"{case_type}_{preference}"
            if resume and _job_done(table_out, job_key):
                with open(table_out / f"{job_key}_summary.json", encoding="utf-8") as f:
                    all_summaries["jobs"][job_key] = json.load(f)
                print(f"[paper] skip done {table_key}/{job_key}")
                continue
            w = weights_for_method(
                mname, preset=preference, case_type=case_type,
                weights_path=weights_path, preset_weights_path=preset_weights_path,
            )
            print(f"[paper] {table_key}/{job_key} method={mname} n={len(tids)} preset={preference}")
            t0 = time.perf_counter()
            rows, summary = _run_method_job(runner, mname, tids, weights=w, seed=seed)
            _save_job(table_out, job_key, rows, summary)
            all_summaries["jobs"][job_key] = {"summary": summary, "elapsed_sec": time.perf_counter() - t0}
    else:
        methods = spec["methods"]
        case_filter = spec.get("case_filter")
        preset = spec.get("weight_preset")
        tids = _tids_for_table(table_key, vset, case_filter=case_filter)
        if max_traj and max_traj > 0:
            tids = tids[:max_traj]
        require_cache_intersection(tids, set(runner.all_trajectory_ids()), label=table_key)
        for mname in methods:
            job_key = mname
            if resume and _job_done(table_out, job_key):
                with open(table_out / f"{job_key}_summary.json", encoding="utf-8") as f:
                    all_summaries["jobs"][job_key] = json.load(f)
                print(f"[paper] skip done {table_key}/{job_key}")
                continue
            w = weights_for_method(
                mname, preset=preset, case_type=case_filter,
                weights_path=weights_path, preset_weights_path=preset_weights_path,
            )
            print(f"[paper] {table_key}/{mname} n={len(tids)} preset={preset}")
            t0 = time.perf_counter()
            rows, summary = _run_method_job(runner, mname, tids, weights=w, seed=seed)
            _save_job(table_out, job_key, rows, summary)
            all_summaries["jobs"][job_key] = {"summary": summary, "elapsed_sec": time.perf_counter() - t0}

    with open(table_out / "table_summary.json", "w", encoding="utf-8") as f:
        json.dump(all_summaries, f, indent=2, default=str)
    return all_summaries


def main() -> None:
    p = argparse.ArgumentParser(description="Run paper tables Exp2/Exp3 (+ appendix)")
    p.add_argument("--base_config", type=str, required=True)
    p.add_argument("--precomputed", type=str, default=_DEFAULT_CACHE)
    p.add_argument("--family_aware_checkpoint", type=str, default=None)
    p.add_argument("--dataset_dir", type=str, default=None)
    p.add_argument("--weights_path", type=str, default=None, help="Legacy single-weight override (avoid for four-case)")
    p.add_argument("--preset_weights_path", type=str, default=None,
                   help="preset_weights.json from apply_bo_to_presets")
    p.add_argument("--table", type=str, default="main",
                   choices=["main", "all", "appendix", "table_b_four_case", "table_c_ablation"])
    p.add_argument("--sweep_out", type=str, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_traj", type=int, default=0, help="0 = all eval trajectories per group")
    p.add_argument("--resume", action="store_true", default=True)
    p.add_argument("--use_cache_ids", action="store_true",
                   help="Ignore eval_set; split from cache (legacy smoke)")
    p.add_argument("--no_resume", action="store_true")
    args = p.parse_args()

    out_dir = Path(args.sweep_out)
    out_dir.mkdir(parents=True, exist_ok=True)
    resume = bool(args.resume and not args.no_resume)
    max_traj = int(args.max_traj) if args.max_traj > 0 else None

    ds = resolve_dataset_dir(args.dataset_dir)
    paths = dataset_paths(ds)
    preset_path = args.preset_weights_path
    if not preset_path:
        candidate = paths["root"] / "preset_weights.json"
        if candidate.exists():
            preset_path = str(candidate)

    cfg = load_experiment_config(str(Path(args.base_config).expanduser().resolve()))
    precomputed = args.precomputed
    if precomputed == _DEFAULT_CACHE:
        cfg_pre = str(getattr(cfg, "exp1_precomputed_path", "") or "").strip()
        if cfg_pre and Path(cfg_pre).exists():
            precomputed = cfg_pre
    runner = BORunner(cfg, precomputed, family_aware_checkpoint=args.family_aware_checkpoint)
    avail = set(runner.all_trajectory_ids())

    if args.use_cache_ids:
        vset = _vset_from_cache(runner)
        print(f"[paper] use_cache_ids feasible={len(vset['feasible'])} infeasible={len(vset['infeasible'])}")
    elif paths["eval_set_path"].exists():
        vset = load_eval_set(paths["eval_set_path"])
        vset = filter_eval_set_to_cache(vset, avail, label=str(paths["eval_set_path"]))
    else:
        raise SystemExit(
            f"eval_set not found: {paths['eval_set_path']}. "
            "Run build_dataset.py first or pass --use_cache_ids for legacy smoke."
        )

    if args.table == "main":
        tables = list(_MAIN_TABLES)
    elif args.table == "appendix":
        tables = list(_APPENDIX_TABLES)
    elif args.table == "all":
        tables = list(_ALL_TABLES)
    else:
        tables = [args.table]

    master: dict[str, Any] = {}
    for tk in tables:
        master[tk] = run_table(
            tk, runner, vset, out_dir,
            seed=args.seed, max_traj=max_traj,
            weights_path=args.weights_path,
            preset_weights_path=preset_path,
            resume=resume,
        )

    with open(out_dir / "paper_tables_master.json", "w", encoding="utf-8") as f:
        json.dump(master, f, indent=2, default=str)
    write_paper_latex_tables(out_dir, master)
    print(f"[paper] done -> {out_dir}")


if __name__ == "__main__":
    main()
