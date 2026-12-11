"""CLI for Exp1 SoftDP diagnostics (see
``.cursor/plans/exp1_softdp_diagnostics_db73ada9.plan.md``).

Phase E is pure offline re-slicing of an existing consistency
summary/progress JSON (no robot). Phases A/C/B/D/F instrument a fresh
``BORunner`` on a small fixed tid set and never touch the production Exp1
watchdog/worker (safe to run alongside it, but keep ``--max_traj`` small to
limit CPU/RAM contention).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from experiment.lib.core.config import load_experiment_config
from experiment.pipelines.experiments.bo_common import BORunner
from experiment.pipelines.experiments.dataset_utils import (
    dataset_paths,
    filter_eval_set_to_cache,
    load_eval_set,
    require_cache_intersection,
    resolve_dataset_dir,
)
from experiment.pipelines.experiments.exp1_diag_scoring import (
    phase_a_incremental_signal,
    phase_b_ebm_calibration,
    phase_c_false_connectivity,
    phase_d_soft_mass_pollution,
    phase_e_metric_split,
    phase_f_weight_grid,
)

_DEFAULT_CACHE = "experiment/trajectory_cache/data/bspline_near_infeasible_smoke_bottle_57.pkl"


def _write_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)
    print(f"[exp1_diag] wrote {path}")


def _load_entries_and_pools(summary_or_progress: str) -> tuple[list[dict[str, Any]], list[list[dict[str, Any]]]]:
    with open(summary_or_progress, encoding="utf-8") as f:
        d = json.load(f)
    entries = list(d.get("entries") or [])
    pools = list(d.get("proposal_pools") or [])
    return entries, pools


def _select_tids(args: argparse.Namespace, runner: BORunner) -> list[str]:
    ds = resolve_dataset_dir(args.dataset_dir)
    paths = dataset_paths(ds)
    avail = set(runner.all_trajectory_ids())
    if paths["eval_set_path"].exists():
        vset = load_eval_set(paths["eval_set_path"])
        vset = filter_eval_set_to_cache(vset, avail, label=str(paths["eval_set_path"]))
        feasible_tids = list(vset["feasible"])
    else:
        feasible_tids = sorted(tid for tid in runner.all_trajectory_ids() if runner.prepare(tid).initial_feasible)
    feasible_tids = require_cache_intersection(feasible_tids, avail, label="feasible", requested=args.max_traj or None)
    if args.max_traj > 0:
        feasible_tids = feasible_tids[: args.max_traj]
    return feasible_tids


def main() -> None:
    p = argparse.ArgumentParser(description="Exp1 SoftDP diagnostics (Phase E/A/C/B/D/F)")
    p.add_argument("--phase", type=str, required=True, choices=["E", "A", "C", "B", "D", "F"])
    p.add_argument("--summary_or_progress", type=str, default=None, help="Phase E input JSON path")
    p.add_argument(
        "--length_cache", type=str, default=None,
        help="Phase E only: optional trajectory-cache path to look up num_waypoints per tid "
        "for the length-normalization confound check (no WRS/robot init, just cache metadata).",
    )
    p.add_argument("--base_config", type=str, default=None, help="Required for phases A/C/B/D/F")
    p.add_argument("--precomputed", type=str, default=_DEFAULT_CACHE)
    p.add_argument("--dataset_dir", type=str, default=None)
    p.add_argument("--family_aware_checkpoint", type=str, default=None)
    p.add_argument("--max_traj", type=int, default=8, help="Number of tids for A/C/B/D/F (keep small)")
    p.add_argument("--n_perturb", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out_dir", type=str, default="experiment/results/paper/exp1_diag")
    args = p.parse_args()

    out_dir = Path(args.out_dir)

    if args.phase == "E":
        if not args.summary_or_progress:
            raise SystemExit("--summary_or_progress required for Phase E")
        entries, pools = _load_entries_and_pools(args.summary_or_progress)
        tid_to_len: dict[str, int] | None = None
        if args.length_cache:
            from experiment.lib.io.exp1_precomputed import load_any_cache

            blob = load_any_cache(Path(args.length_cache).expanduser().resolve())
            tid_to_len = {
                str(t.get("trajectory_id")): int((t.get("meta") or {}).get("num_waypoints") or 0)
                for t in (blob.get("trajectories") or [])
            }
        result = phase_e_metric_split(entries, pools, tid_to_num_waypoints=tid_to_len)
        result["_source_file"] = str(args.summary_or_progress)
        _write_json(out_dir / "phase_E_metric_split.json", result)
        print(f"[exp1_diag] Phase E verdict: {result.get('verdict')}")
        return

    if not args.base_config:
        raise SystemExit(f"--base_config required for Phase {args.phase}")
    cfg = load_experiment_config(str(Path(args.base_config).expanduser().resolve()))
    precomputed = args.precomputed
    if precomputed == _DEFAULT_CACHE:
        cfg_pre = str(getattr(cfg, "exp1_precomputed_path", "") or "").strip()
        if cfg_pre and Path(cfg_pre).exists():
            precomputed = cfg_pre
    runner = BORunner(cfg, precomputed, family_aware_checkpoint=args.family_aware_checkpoint)
    tids = _select_tids(args, runner)
    print(f"[exp1_diag] Phase {args.phase}: n_tids={len(tids)} tids={tids}")

    if args.phase == "A":
        result = phase_a_incremental_signal(runner, tids, n_perturb=args.n_perturb, seed=args.seed)
        _write_json(out_dir / "phase_A_incremental.json", result)
        print(
            f"[exp1_diag] Phase A: partial_corr(SDP|pose)={result.get('partial_corr_sdp_given_pose')} "
            f"corr(Nrg soft/hard)={result.get('corr_Nrg_soft_hard')} corr(Nsw soft/hard)={result.get('corr_Nsw_soft_hard')}"
        )
    elif args.phase == "C":
        result = phase_c_false_connectivity(runner, tids, n_perturb=min(args.n_perturb, 2), seed=args.seed)
        _write_json(out_dir / "phase_C_false_connectivity.json", result)
        print(f"[exp1_diag] Phase C: false_connectivity_rate_mean={result.get('false_connectivity_rate_mean')}")
    elif args.phase == "B":
        result = phase_b_ebm_calibration(runner, tids)
        _write_json(out_dir / "phase_B_calibration.json", result)
        print(f"[exp1_diag] Phase B: AUROC={result.get('auroc_energy_vs_feasible')} P@low10%={result.get('precision_at_lowest_10pct_energy')}")
    elif args.phase == "D":
        result = phase_d_soft_mass_pollution(runner, tids)
        _write_json(out_dir / "phase_D_soft_mass.json", result)
        print(f"[exp1_diag] Phase D: spearman(masked)={result.get('spearman_J_SDP_hard_masked')} vs raw={result.get('spearman_J_SDP')} vs pose={result.get('spearman_J_pose')}")
    elif args.phase == "F":
        result = phase_f_weight_grid(runner, tids, n_perturb=args.n_perturb, seed=args.seed)
        _write_json(out_dir / "phase_F_weight_grid.json", result)
        print(f"[exp1_diag] Phase F: any_cell_beats_pose_within_tid={result.get('any_cell_beats_pose_within_tid')} best_cell={result.get('best_cell')}")


if __name__ == "__main__":
    main()
