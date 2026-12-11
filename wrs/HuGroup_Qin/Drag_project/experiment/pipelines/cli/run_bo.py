"""Reduced-dimension Bayesian optimization for paper ``proposed`` method.

Four independent studies (feasible/infeasible x preserve/connectivity), each
with its own objective and parameter search space -- see
.cursor/plans/experiment_pipeline_redesign_e7cb327b.plan.md:
  - feasible_preserve:      minimize Dev, don't regress HCP/J_sFDP
  - feasible_connectivity:  maximize Imp@K / better delta-J, Dev penalized
  - infeasible_preserve:    Rec@K first, strong Dev penalty
  - infeasible_ctrl:        Rec@K first, light Dev penalty (global B-spline)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from experiment.lib.core.config import load_experiment_config
from experiment.pipelines.experiments.bo_common import (
    BORunner,
    REDUCED_PARAM_SPACES,
    apply_bo_to_presets,
    merge_weights,
    sample_weights,
    score_feasible_connectivity,
    score_feasible_preserve,
    score_infeasible_ctrl,
    score_infeasible_preserve,
    summarize_rows,
)
from experiment.pipelines.experiments.dataset_utils import (
    dataset_paths,
    filter_eval_set_to_cache,
    load_eval_set,
    require_cache_intersection,
    resolve_dataset_dir,
)

_DEFAULT_CACHE = (
    "experiment/trajectory_cache/data/bspline_near_infeasible_smoke_bottle_57.pkl"
)

ALL_STUDIES: tuple[str, ...] = (
    "feasible_preserve", "feasible_connectivity", "infeasible_preserve", "infeasible_ctrl",
)

# BO trial search only: stop hard-verifying further Top-K candidates once
# this many have passed for a trajectory (see
# repair_common._run_topk_proposal_method / bo_common.BO_SEARCH_TOP_K_PROPOSALS).
# Not used by baselines/four-case table/qualitative/ablation.
BO_EARLY_STOP_AFTER_N_PASSED = 2


def _case_type_for(study: str) -> str:
    return "infeasible" if study.startswith("infeasible") else "feasible"


def _score_fn_for(study: str, *, j_weight: float, dev_weight: float):
    if study == "infeasible_ctrl":
        return lambda s: score_infeasible_ctrl(s, j_weight=j_weight, dev_weight=dev_weight)
    if study == "infeasible_preserve":
        return score_infeasible_preserve
    if study == "feasible_connectivity":
        return score_feasible_connectivity
    if study == "feasible_preserve":
        return score_feasible_preserve
    raise ValueError(f"unknown study: {study}")


def _run_study(
    runner: BORunner,
    study: str,
    tids: list[str],
    *,
    n_trials: int,
    seed: int,
    out_dir: Path,
    j_weight: float,
    dev_weight: float,
) -> dict[str, Any]:
    import optuna

    space = REDUCED_PARAM_SPACES[study]
    score_fn = _score_fn_for(study, j_weight=j_weight, dev_weight=dev_weight)
    case_type = _case_type_for(study)

    trial_log = out_dir / f"{study}_trials.jsonl"
    log_f = open(trial_log, "a", encoding="utf-8")
    storage = f"sqlite:///{(out_dir / f'{study}_study.db').resolve()}"
    sampler = optuna.samplers.TPESampler(seed=seed)

    def objective(trial: "optuna.Trial") -> float:
        weights = sample_weights(trial, space, fixed_lambdas=True)
        t0 = time.perf_counter()
        rows = runner.run_on_set(
            "proposed", tids, weights,
            early_stop_after_n_passed=BO_EARLY_STOP_AFTER_N_PASSED,
        )
        elapsed = time.perf_counter() - t0
        summary_entry = summarize_rows(rows, "proposed", case_type, seed=seed)
        score = score_fn(summary_entry)
        log_f.write(json.dumps({
            "trial": trial.number, "weights": weights, "score": score,
            "summary": summary_entry, "elapsed_sec": elapsed,
        }, default=str) + "\n")
        log_f.flush()
        print(f"[bo:{study}] trial={trial.number} score={score:.4f} elapsed={elapsed:.1f}s", flush=True)
        return score

    study_obj = optuna.create_study(
        direction="maximize", sampler=sampler, storage=storage,
        study_name=study, load_if_exists=True,
    )
    done = len([t for t in study_obj.trials if t.state.name == "COMPLETE"])
    remaining = max(0, n_trials - done)
    if remaining > 0:
        study_obj.optimize(objective, n_trials=remaining)
    log_f.close()

    top5 = sorted(study_obj.trials, key=lambda t: (t.value if t.value is not None else -1e18), reverse=True)[:5]
    result = {
        "study": study, "method": "proposed", "n_trials": n_trials,
        "j_score_weight": j_weight, "dev_score_weight": dev_weight,
        "best_value": study_obj.best_value,
        "best_params": merge_weights(study_obj.best_trial.params),
        "top5": [{"number": t.number, "value": t.value, "params": t.params} for t in top5],
    }
    with open(out_dir / f"{study}_best.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return result


def main() -> None:
    p = argparse.ArgumentParser(description="Reduced BO for paper proposed method")
    p.add_argument("--base_config", type=str, required=True)
    p.add_argument("--precomputed", type=str, default=_DEFAULT_CACHE)
    p.add_argument("--family_aware_checkpoint", type=str, default=None)
    p.add_argument("--dataset_dir", type=str, default=None)
    p.add_argument("--study", type=str, required=True,
                   choices=[*ALL_STUDIES, "all4"])
    p.add_argument("--n_trials", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--j_score_weight", type=float, default=0.01)
    p.add_argument("--dev_score_weight", type=float, default=0.5)
    p.add_argument("--max_traj", type=int, default=0, help="Smoke: limit trajectories per study")
    p.add_argument("--apply_presets", action="store_true",
                   help="After both studies, write preset_weights.json to dataset_dir")
    p.add_argument("--sweep_out", type=str, required=True)
    args = p.parse_args()

    out_dir = Path(args.sweep_out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = resolve_dataset_dir(args.dataset_dir)
    paths = dataset_paths(ds)

    cfg = load_experiment_config(str(Path(args.base_config).expanduser().resolve()))
    precomputed = args.precomputed
    if precomputed == _DEFAULT_CACHE:
        cfg_pre = str(getattr(cfg, "exp1_precomputed_path", "") or "").strip()
        if cfg_pre and Path(cfg_pre).exists():
            precomputed = cfg_pre
    runner = BORunner(cfg, precomputed, family_aware_checkpoint=args.family_aware_checkpoint)
    avail = set(runner.all_trajectory_ids())

    if paths["eval_set_path"].exists():
        vset = load_eval_set(paths["eval_set_path"])
        vset = filter_eval_set_to_cache(vset, avail, label=str(paths["eval_set_path"]))
    else:
        feas, infeas = [], []
        for tid in runner.all_trajectory_ids():
            ctx = runner.prepare(tid)
            (feas if ctx.initial_feasible else infeas).append(tid)
        vset = {"feasible": sorted(feas), "infeasible": sorted(infeas)}
        print(f"[bo] no eval_set; cache split feasible={len(feas)} infeasible={len(infeas)}")

    studies = list(ALL_STUDIES) if args.study == "all4" else [args.study]
    results: dict[str, Any] = {}
    for study in studies:
        ct = _case_type_for(study)
        tids = list(vset[ct])
        if args.max_traj > 0:
            tids = tids[: args.max_traj]
        tids = require_cache_intersection(tids, avail, label=f"bo/{study}", requested=len(tids))
        print(f"\n[bo] === {study} n_traj={len(tids)} n_trials={args.n_trials} ===")
        results[study] = _run_study(
            runner, study, tids,
            n_trials=args.n_trials, seed=args.seed, out_dir=out_dir,
            j_weight=args.j_score_weight, dev_weight=args.dev_score_weight,
        )

    with open(out_dir / "bo_summary.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)

    if args.apply_presets or args.study == "all4":
        best_paths = {s: out_dir / f"{s}_best.json" for s in ALL_STUDIES}
        if all(p.exists() for p in best_paths.values()):
            preset_out = paths["root"] / "preset_weights.json"
            apply_bo_to_presets(
                best_paths["feasible_preserve"],
                best_paths["feasible_connectivity"],
                best_paths["infeasible_preserve"],
                best_paths["infeasible_ctrl"],
                preset_out,
            )
            print(f"[bo] preset_weights -> {preset_out}")
        else:
            missing = [s for s, p in best_paths.items() if not p.exists()]
            print(f"[bo] apply_presets skipped, missing best.json for: {missing}")

    print(f"[bo] done -> {out_dir}")


if __name__ == "__main__":
    main()
