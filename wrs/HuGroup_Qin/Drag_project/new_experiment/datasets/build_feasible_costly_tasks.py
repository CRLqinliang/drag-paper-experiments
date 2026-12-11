"""Select initially hard-pass but positive-cost tasks for E4.

Harvests positive-cost hard-pass *candidates* from the common pool so the
cohort can reach the paper size (20 cal + 100 test). Zero-release inputs
are written separately for Exp.6 terminal-policy validation.

Usage:
  PYTHONPATH=. python -m new_experiment.datasets.build_feasible_costly_tasks
"""
from __future__ import annotations

import argparse
from pathlib import Path

from new_experiment.common.config import load_config
from new_experiment.common.results_io import load_pool_tasks, write_json
from new_experiment.paths import NEW_EXPERIMENT_ROOT, ensure_pythonpath


def _parse():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(NEW_EXPERIMENT_ROOT / "configs" / "experiment_default.yaml"))
    p.add_argument("--pool-dir", default=None)
    p.add_argument("--output", default=None)
    p.add_argument("--zero-output", default=None)
    p.add_argument(
        "--from-opt",
        action="store_true",
        help="Build from independent opt parent partition (see build_optimization_cohorts)",
    )
    return p.parse_args()


def _round_robin(by_task: dict[str, list[dict]], n: int) -> list[dict]:
    """Diversify across pool tasks."""
    keys = sorted(by_task)
    out, idx = [], {k: 0 for k in keys}
    while len(out) < n and keys:
        progressed = False
        for k in list(keys):
            i = idx[k]
            if i >= len(by_task[k]):
                keys.remove(k)
                continue
            out.append(by_task[k][i])
            idx[k] = i + 1
            progressed = True
            if len(out) >= n:
                break
        if not progressed:
            break
    return out


def main():
    ensure_pythonpath()
    args = _parse()
    if args.from_opt:
        from new_experiment.datasets.build_optimization_cohorts import main as _opt_main
        import sys
        sys.argv = [
            "build_optimization_cohorts",
            "--config", args.config,
        ]
        if args.output:
            sys.argv += ["--feasible-out", args.output]
        _opt_main()
        return
    cfg = load_config(args.config)
    pool_dir = Path(args.pool_dir) if args.pool_dir else NEW_EXPERIMENT_ROOT / "datasets" / "cache" / "common_pool"
    out = Path(args.output) if args.output else NEW_EXPERIMENT_ROOT / "datasets" / "cache" / "feasible_costly.json"
    zero_out = (
        Path(args.zero_output) if args.zero_output
        else NEW_EXPERIMENT_ROOT / "datasets" / "cache" / "zero_release_cohort.json"
    )

    costly_by_task: dict[str, list[dict]] = {}
    zero_release = []
    for t in load_pool_tasks(pool_dir):
        pool_tid = t["task_id"]
        for c in t["candidates"]:
            if not c.get("hard_pass"):
                continue
            c_star = float(c["c_star"])
            cid = str(c.get("candidate_id") or "cand")
            entry = {
                "task_id": f"{pool_tid}__{cid}",
                "pool_task_id": pool_tid,
                "c_star": c_star,
                "j_shgdp": float(c["j_shgdp"]),
                "n_rg_star": c.get("n_rg_star"),
                "n_sw_star": c.get("n_sw_star"),
                "se2": c["se2"],
                # Exact spline representation: refitting se2 loses up to 8cm in
                # control-point space, which flips the discrete C*.
                "ctrl0": c["ctrl0"],
                "delta": c["delta"],
                "eligible": True,
                "source_candidate": cid,
            }
            if c_star == 0.0:
                zero_release.append(entry)
            elif c_star > 0.0:
                costly_by_task.setdefault(pool_tid, []).append(entry)

    # Prefer reference / lower-index candidates within each pool task.
    for tid in costly_by_task:
        costly_by_task[tid].sort(key=lambda e: str(e["source_candidate"]))

    n_cal = int(cfg.data.calibration_tasks_per_cohort)
    n_test = int(cfg.data.test_tasks_per_cohort)
    n_need = n_cal + n_test
    selected = _round_robin(costly_by_task, n_need)
    n_avail = sum(len(v) for v in costly_by_task.values())
    warning = None
    if len(selected) < n_need:
        warning = f"only {len(selected)} positive-cost candidates; need {n_need} (available={n_avail})"
        print(f"[feasible] WARNING: {warning}", flush=True)
    calib = selected[:n_cal]
    test = selected[n_cal:n_cal + n_test]
    write_json(out, {
        "calibration": calib,
        "test": test,
        "n_calibration": len(calib),
        "n_test": len(test),
        "n_available_positive_cost": n_avail,
        "warning": warning,
        "config_hash": cfg.config_hash,
    })
    write_json(zero_out, {
        "tasks": zero_release,
        "n_tasks": len(zero_release),
        "config_hash": cfg.config_hash,
    })
    print(
        f"[feasible] calib={len(calib)} test={len(test)} "
        f"available={n_avail} zero_release={len(zero_release)} -> {out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
