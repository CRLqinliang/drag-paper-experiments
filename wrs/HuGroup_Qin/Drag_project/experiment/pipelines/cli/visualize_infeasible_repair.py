"""Plot trajectories before vs after repair (top-down SE2).

Supports infeasible and feasible validation subsets, paper method names,
and optional BO weight JSON (``--weights_path``).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from experiment.lib.core.config import load_experiment_config
from experiment.pipelines.experiments.bo_common import BORunner, load_weights_json, weights_for_method
from experiment.pipelines.experiments.method_registry import CORE_REPAIR_METHODS
from experiment.pipelines.experiments.repair_viz_common import (
    run_geometry,
    save_one_panel,
    save_summary_grid,
)


def _load_tids(validation_path: Path, case_type: str) -> list[str]:
    with open(validation_path, encoding="utf-8") as f:
        vset = json.load(f)
    if case_type == "both":
        return list(vset["feasible"]) + list(vset["infeasible"])
    return list(vset[case_type])


def main() -> None:
    p = argparse.ArgumentParser(description="Plot traj before/after repair (feasible + infeasible)")
    p.add_argument("--base_config", type=str, required=True)
    p.add_argument("--precomputed", type=str,
                   default="experiment/trajectory_cache/data/bspline_near_infeasible_full_bottle_57.pkl")
    p.add_argument("--family_aware_checkpoint", type=str, default=None)
    p.add_argument("--validation_set", type=str,
                   default="experiment/results/bo/core_bo_20260705_140917/bo_validation_set.json")
    p.add_argument("--weights_path", type=str, default=None,
                   help="BO best JSON (best_params) or weights dict")
    p.add_argument("--weight_preset", type=str, default=None,
                   choices=["balanced", "preserve", "connectivity"])
    p.add_argument("--out_dir", type=str, default="experiment/results/paper/figures/repair_viz")
    p.add_argument("--case_type", type=str, default="infeasible",
                   choices=["infeasible", "feasible", "both"])
    p.add_argument("--tid", type=str, default=None, help="Single trajectory id")
    p.add_argument("--only_success", action="store_true",
                   help="Skip trajectories that neither recover nor improve")
    p.add_argument("--max_traj", type=int, default=0, help="0 = all")
    p.add_argument("--method", type=str, default="proposed", choices=CORE_REPAIR_METHODS)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    tids = _load_tids(Path(args.validation_set), args.case_type)
    if args.tid:
        tids = [args.tid]
    if args.max_traj > 0:
        tids = tids[: args.max_traj]

    if args.weights_path:
        w = load_weights_json(args.weights_path)
        weights = {**weights_for_method(args.method), **w}
    else:
        weights = weights_for_method(
            args.method,
            preset=args.weight_preset,
            case_type=args.case_type if args.case_type != "both" else None,
        )

    cfg = load_experiment_config(str(Path(args.base_config).expanduser().resolve()))
    runner = BORunner(cfg, args.precomputed, family_aware_checkpoint=args.family_aware_checkpoint)

    geoms: list[dict] = []
    for i, tid in enumerate(tids, 1):
        print(f"[viz] ({i}/{len(tids)}) {tid} ...", flush=True)
        g = run_geometry(runner, tid, weights, method=args.method)
        if args.only_success and not (g["recovered"] or g["improved"]):
            print("[viz] skip (no recovery/improvement)", flush=True)
            continue
        geoms.append(g)
        save_one_panel(g, out_dir / "per_traj" / f"{tid}.png")
        print(f"[viz] ({i}/{len(tids)}) {tid} done  {g['rg_sw']}", flush=True)

    if geoms:
        extra = ""
        if args.weights_path:
            extra = f", weights={Path(args.weights_path).name}"
        elif args.weight_preset:
            extra = f", preset={args.weight_preset}"
        save_summary_grid(
            geoms,
            out_dir / f"summary_{args.case_type}_{args.method}.png",
            suptitle=f"repair before/after ({args.method}{extra})  ok "
                     f"{sum(1 for g in geoms if g['recovered'] or g['improved'])}/{len(geoms)}",
        )
    print(f"[viz] wrote {len(geoms)} figures to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
