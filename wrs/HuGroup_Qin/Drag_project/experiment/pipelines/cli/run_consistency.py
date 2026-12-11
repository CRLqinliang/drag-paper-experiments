"""CLI for Exp1: surrogate–verifier consistency on D_cons."""
from __future__ import annotations

import argparse
from pathlib import Path

from experiment.lib.core.config import load_experiment_config
from experiment.pipelines.experiments.bo_common import BORunner
from experiment.pipelines.experiments.consistency import run_consistency_experiment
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


def main() -> None:
    p = argparse.ArgumentParser(description="Exp1 surrogate–verifier consistency")
    p.add_argument("--base_config", type=str, required=True)
    p.add_argument("--precomputed", type=str, default=_DEFAULT_CACHE)
    p.add_argument("--dataset_dir", type=str, default=None)
    p.add_argument("--family_aware_checkpoint", type=str, default=None)
    p.add_argument("--sweep_out", type=str, required=True)
    p.add_argument("--n_perturb", type=int, default=5)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_traj", type=int, default=0, help="Limit feasible trajectories (smoke)")
    p.add_argument("--resume", action="store_true", default=True)
    p.add_argument("--no_resume", action="store_true")
    args = p.parse_args()
    resume = bool(args.resume and not args.no_resume)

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
        feasible_tids = list(vset["feasible"])
    else:
        feasible_tids = sorted(
            tid for tid in runner.all_trajectory_ids() if runner.prepare(tid).initial_feasible
        )
        print(f"[consistency] no eval_set; using cache split feasible={len(feasible_tids)}")

    feasible_tids = require_cache_intersection(
        feasible_tids, avail, label="feasible", requested=args.max_traj or None,
    )
    if args.max_traj > 0:
        feasible_tids = feasible_tids[: args.max_traj]

    out_dir = Path(args.sweep_out)
    print(f"[consistency] n_feasible={len(feasible_tids)} n_perturb={args.n_perturb} k={args.k}")
    result = run_consistency_experiment(
        runner, feasible_tids, out_dir,
        n_perturb=args.n_perturb, k=args.k, seed=args.seed, resume=resume,
    )
    rm = result.get("ranking_methods", {})
    sdp = rm.get("ebm_softdp", {})
    print(
        f"[consistency] done -> {out_dir} "
        f"rho={sdp.get('spearman_rho')} enrich@K={sdp.get('enrich_at_k')} "
        f"elapsed={result.get('elapsed_sec', 0):.1f}s"
    )


if __name__ == "__main__":
    main()
