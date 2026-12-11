"""Watchdog for run_consistency (OOM restart + per-tid resume)."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from experiment.pipelines.cli.run_consistency import _DEFAULT_CACHE
from experiment.pipelines.cli.watchdog_utils import (
    log as _log,
    mem_available_gb,
    safe_restart,
    worker_pids,
)


def _is_done(out_dir: Path) -> bool:
    summary = out_dir / "consistency_summary.json"
    if not summary.exists():
        return False
    try:
        with open(summary, encoding="utf-8") as f:
            blob = json.load(f)
        tids = blob.get("feasible_tids") or []
        return bool(tids) and int(blob.get("n_entries", 0)) > 0
    except (json.JSONDecodeError, OSError):
        return False


def _start(args: argparse.Namespace, log_path: Path) -> None:
    cmd = [
        sys.executable, "-m", "experiment.pipelines.cli.run_consistency",
        "--base_config", args.base_config,
        "--precomputed", args.precomputed,
        "--sweep_out", args.sweep_out,
        "--n_perturb", str(args.n_perturb),
        "--k", str(args.k),
        "--seed", str(args.seed),
        "--resume",
    ]
    if args.dataset_dir:
        cmd.extend(["--dataset_dir", args.dataset_dir])
    if args.max_traj > 0:
        cmd.extend(["--max_traj", str(args.max_traj)])
    if args.family_aware_checkpoint:
        cmd.extend(["--family_aware_checkpoint", args.family_aware_checkpoint])
    run_log = Path(args.sweep_out) / "consistency_run.log"
    with open(run_log, "a", encoding="utf-8") as log_f:
        subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)
    _log(f"started: {' '.join(cmd)}", log_path)


def main() -> None:
    p = argparse.ArgumentParser(description="Watchdog for Exp1 consistency runner")
    p.add_argument("--base_config", type=str, required=True)
    p.add_argument("--precomputed", type=str, default=_DEFAULT_CACHE)
    p.add_argument("--family_aware_checkpoint", type=str, default=None)
    p.add_argument("--dataset_dir", type=str, default=None)
    p.add_argument("--sweep_out", type=str, required=True)
    p.add_argument("--n_perturb", type=int, default=5)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_traj", type=int, default=0)
    p.add_argument("--poll_sec", type=int, default=30)
    p.add_argument("--min_avail_gb", type=float, default=8.0)
    args = p.parse_args()

    out_dir = Path(args.sweep_out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "consistency_watchdog.log"
    _log("watchdog started", log_path)

    def refresh() -> list[int]:
        return worker_pids("run_consistency", args.sweep_out)

    while True:
        try:
            if _is_done(out_dir):
                _log("consistency_summary.json complete, exiting", log_path)
                return
            pids = refresh()
            avail = mem_available_gb()
            if len(pids) > 1:
                _log(f"WARNING: {len(pids)} workers alive {pids}; collapsing to one", log_path)
                safe_restart(
                    pids=pids, avail=avail,
                    log_fn=lambda m: _log(m, log_path),
                    start_fn=lambda: _start(args, log_path),
                    refresh_pids=refresh,
                )
            elif not pids:
                if avail < args.min_avail_gb:
                    _log(f"waiting for memory before start (avail={avail:.1f}G < {args.min_avail_gb}G)", log_path)
                else:
                    _log(f"worker not running (avail={avail:.1f}G), starting", log_path)
                    _start(args, log_path)
            elif avail < args.min_avail_gb:
                safe_restart(
                    pids=pids, avail=avail,
                    log_fn=lambda m: _log(m, log_path),
                    start_fn=lambda: _start(args, log_path),
                    refresh_pids=refresh,
                )
            else:
                _log(f"ok avail={avail:.1f}G pids={pids}", log_path)
        except Exception as exc:  # never let a transient error kill the watchdog
            _log(f"loop error (continuing): {type(exc).__name__}: {exc}", log_path)
        time.sleep(args.poll_sec)


if __name__ == "__main__":
    main()
