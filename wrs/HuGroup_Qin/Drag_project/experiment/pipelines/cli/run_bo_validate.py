"""Post-BO validation: re-evaluate top weight sets on fresh validation subsets.

Works with output from ``run_bo.py`` (``infeasible_ctrl_best.json``,
``feasible_connectivity_best.json``).

Usage::
    PYTHONPATH=. python3 -m experiment.pipelines.cli.run_bo_validate \\
        --sweep_out experiment/results/paper/bo_infeasible \\
        --base_config experiment/pipelines/pipeline_configs/core_exp.example.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from experiment.lib.core.config import load_experiment_config
from experiment.pipelines.experiments.bo_common import (
    BASELINE_METHODS,
    BORunner,
    build_validation_set,
    load_or_build_feasibility_index,
    merge_weights,
    score_feasible_connectivity,
    score_infeasible_ctrl,
    summarize_rows,
)
from experiment.pipelines.experiments.core_exp import (
    _print_summary_table,
    _write_csv,
    _write_jsonl,
    _write_latex,
    _write_summary_json,
)

from experiment.pipelines.experiments.dataset_utils import (
    dataset_paths,
    load_eval_set,
    resolve_dataset_dir,
)

_DEFAULT_CACHE = (
    "experiment/trajectory_cache/data/bspline_near_infeasible_smoke_bottle_57.pkl"
)

_STUDY_TO_CASE = {
    "infeasible_ctrl": "infeasible",
    "feasible_connectivity": "feasible",
}
_SCORE_FN = {
    "infeasible": score_infeasible_ctrl,
    "feasible": score_feasible_connectivity,
}


def _load_top_candidates(sweep_out: Path, study: str, top_k: int) -> list[dict[str, Any]]:
    best_path = sweep_out / f"{study}_best.json"
    if not best_path.exists():
        return []
    with open(best_path, encoding="utf-8") as f:
        blob = json.load(f)
    cands = []
    for entry in (blob.get("top5") or [])[:top_k]:
        cands.append({
            "number": entry.get("number"),
            "value": entry.get("value"),
            "params": merge_weights(entry.get("params") or {}),
        })
    if not cands and blob.get("best_params"):
        cands.append({
            "number": None,
            "value": blob.get("best_value"),
            "params": merge_weights(blob["best_params"]),
        })
    return cands


def _reval_candidates(
    runner: BORunner,
    case_type: str,
    candidates: list[dict[str, Any]],
    *,
    index: dict[str, Any],
    exclude_ids: dict[str, list[str]],
    n_traj: int,
    n_repeat_seeds: int,
    seed_start: int,
    j_weight: float,
    dev_weight: float,
) -> list[dict[str, Any]]:
    if case_type == "infeasible":
        score_fn = lambda s: score_infeasible_ctrl(s, j_weight=j_weight, dev_weight=dev_weight)
    else:
        score_fn = score_feasible_connectivity
    out = []
    for cand in candidates:
        scores = []
        for i in range(n_repeat_seeds):
            vset = build_validation_set(
                index,
                n_feasible=n_traj if case_type == "feasible" else 0,
                n_infeasible=n_traj if case_type == "infeasible" else 0,
                seed=seed_start + i,
                exclude=exclude_ids,
            )
            tids = vset[case_type]
            rows = runner.run_proposed_on_set(tids, cand["params"])
            summary_entry = summarize_rows(rows, "proposed", case_type)
            scores.append(score_fn(summary_entry))
        mean_score = float(sum(scores) / len(scores)) if scores else float("-1e6")
        out.append({**cand, "reval_scores": scores, "reval_mean": mean_score})
        print(
            f"[bo-validate:{case_type}] trial={cand.get('number')} "
            f"orig_value={cand.get('value')} reval_mean={mean_score:.4f} reval_scores={scores}"
        )
    out.sort(key=lambda c: c["reval_mean"], reverse=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Re-evaluate run_bo top candidates")
    p.add_argument("--sweep_out", type=str, required=True)
    p.add_argument("--base_config", type=str, required=True)
    p.add_argument("--precomputed", type=str, default=_DEFAULT_CACHE)
    p.add_argument("--family_aware_checkpoint", type=str, default=None)
    p.add_argument("--dataset_dir", type=str, default=None)
    p.add_argument("--studies", type=str, default="infeasible_ctrl,feasible_connectivity")
    p.add_argument("--top_k", type=int, default=3)
    p.add_argument("--n_traj", type=int, default=10, help="Fresh validation subset size per repeat")
    p.add_argument("--n_repeat_seeds", type=int, default=3)
    p.add_argument("--seed_start", type=int, default=100)
    p.add_argument("--j_score_weight", type=float, default=0.01)
    p.add_argument("--dev_score_weight", type=float, default=0.5)
    p.add_argument("--final_limit", type=int, default=0, help="0 = all cache trajectories for final table")
    args = p.parse_args()

    sweep_out = Path(args.sweep_out)
    cfg = load_experiment_config(str(Path(args.base_config).expanduser().resolve()))
    ds = resolve_dataset_dir(args.dataset_dir)
    paths = dataset_paths(ds)
    runner = BORunner(cfg, args.precomputed, family_aware_checkpoint=args.family_aware_checkpoint)

    fixed_vset = load_eval_set(paths["eval_set_path"])
    index = load_or_build_feasibility_index(runner, paths["index_path"])

    studies = [s.strip() for s in args.studies.split(",") if s.strip()]
    best_weights: dict[str, dict[str, Any]] = {}
    reval_report: dict[str, Any] = {}

    for study in studies:
        case_type = _STUDY_TO_CASE[study]
        cands = _load_top_candidates(sweep_out, study, args.top_k)
        if not cands:
            print(f"[bo-validate] skip {study}: no candidates")
            continue
        ranked = _reval_candidates(
            runner, case_type, cands,
            index=index,
            exclude_ids=fixed_vset,
            n_traj=args.n_traj,
            n_repeat_seeds=args.n_repeat_seeds,
            seed_start=args.seed_start,
            j_weight=args.j_score_weight,
            dev_weight=args.dev_score_weight,
        )
        reval_report[study] = ranked
        best_weights[case_type] = ranked[0]["params"]

    with open(sweep_out / "bo_reval_report.json", "w", encoding="utf-8") as f:
        json.dump(reval_report, f, indent=2, default=str)

    if not best_weights:
        print("[bo-validate] no weights selected, exiting")
        return

    # Final comparison on full cache (or capped subset) with conditional policy.
    all_ids = runner.all_trajectory_ids()
    if args.final_limit > 0:
        all_ids = all_ids[: args.final_limit]
    inf_w = best_weights.get("infeasible") or merge_weights()
    fea_w = best_weights.get("feasible") or merge_weights()

    print(f"[bo-validate] final run n_traj={len(all_ids)}")
    proposed_rows = runner.run_conditional_proposed(all_ids, fea_w, inf_w)
    baseline_rows: dict[str, list[dict[str, Any]]] = {}
    for mname in BASELINE_METHODS:
        baseline_rows[mname] = runner.run_on_set(mname, all_ids, merge_weights())

    bundled: dict[str, dict[str, Any]] = {"proposed": {"per_trajectory": proposed_rows}}
    bundled.update({m: {"per_trajectory": rows} for m, rows in baseline_rows.items()})
    methods = tuple(bundled.keys())

    from experiment.pipelines.experiments.core_exp import _build_result_rows, _compute_summary
    flat = _build_result_rows(bundled, seed=0, methods=methods)
    summary = _compute_summary(flat, methods)

    out_dir = sweep_out / "validate_final"
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(flat, out_dir / "results.csv")
    _write_jsonl(flat, out_dir / "results.jsonl")
    _write_summary_json({"summary": summary, "best_weights": best_weights}, out_dir / "summary.json")
    _write_latex(summary, methods, out_dir / "table.tex")
    _print_summary_table(summary, methods)
    print(f"[bo-validate] done -> {out_dir}")


if __name__ == "__main__":
    main()
