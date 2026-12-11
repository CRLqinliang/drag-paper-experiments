"""Watchdog for run_bo (OOM restart + sqlite resume).

Supports TWO CLIs, selected by ``--cli``:

- ``legacy`` (default): the original ``run_bo.py`` (``--study``/
  ``--sweep_out``/... raw-energy objective), unchanged behavior.
- ``v2``: the ``j_shgdp_v2_normalized`` ``run_bo_v2.py`` (``--case``/
  ``--out_dir``/``--n_cal``/``--S``/``--K``/...). ``run_bo_v2.py`` already
  has its own internal driver/worker-subprocess memory-safety loop (see its
  module docstring): a per-worker RSS circuit breaker plus a fresh worker
  subprocess every ``--trials_per_worker`` trials, and the driver process
  blocks on each worker via ``subprocess.run`` (so during normal operation
  BOTH a driver and a worker PID for the same case are expected to be alive
  simultaneously -- this is NOT the ">1 workers, collapse to one" anomaly
  the legacy watchdog guards against). This watchdog's job for ``v2`` is
  therefore simpler: just detect the case where EVERYTHING for a case has
  died (e.g. the host OOM-killed both driver and worker, or the driver hit
  an unhandled exception) and relaunch the SAME ``run_bo_v2`` command,
  which resumes from its persistent SQLite study automatically
  (``load_if_exists=True``) and does not repeat completed trials.
"""
from __future__ import annotations

import argparse
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

from experiment.pipelines.cli.run_bo import ALL_STUDIES, _DEFAULT_CACHE
from experiment.pipelines.cli.watchdog_utils import (
    log as _log,
    mem_available_gb,
    safe_restart,
    worker_pids,
)


def _n_complete(study: str, out_dir: Path) -> int:
    db = out_dir / f"{study}_study.db"
    if not db.exists():
        return 0
    conn = sqlite3.connect(db)
    n = conn.execute("SELECT COUNT(*) FROM trials WHERE state='COMPLETE'").fetchone()[0]
    conn.close()
    return int(n)


def _all_done(study: str, out_dir: Path, n_trials: int) -> bool:
    studies = list(ALL_STUDIES) if study == "all4" else [study]
    return all(_n_complete(s, out_dir) >= n_trials for s in studies)


# ---------------------------------------------------------------------------
# v2 ("j_shgdp_v2_normalized" / run_bo_v2.py) support
# ---------------------------------------------------------------------------

def _n_complete_v2(case: str, out_dir: Path) -> int:
    # Prefer the current v4 scaled study DB; fall back to legacy v3 name so
    # older in-progress directories are still counted correctly.
    for name in (f"{case}_v4_scaled_study.db", f"{case}_v3_study.db"):
        db = out_dir / name
        if not db.exists():
            continue
        conn = sqlite3.connect(db)
        try:
            n = conn.execute("SELECT COUNT(*) FROM trials WHERE state='COMPLETE'").fetchone()[0]
        finally:
            conn.close()
        return int(n)
    return 0


def _all_done_v2(case: str, out_dir: Path, n_trials: int) -> bool:
    return _n_complete_v2(case, out_dir) >= n_trials


def _v2_pids(out_dir: str) -> list[int]:
    """PIDs of any real ``python -m ...cli.run_bo_v2`` process (driver OR
    its current worker child -- both are expected alive at once, see module
    docstring) whose command line references THIS ``out_dir``.
    """
    try:
        out = subprocess.check_output(["pgrep", "-af", "cli.run_bo_v2"], text=True)
    except subprocess.CalledProcessError:
        return []
    needle_out_dir = Path(out_dir).as_posix()
    pids: list[int] = []
    for line in out.splitlines():
        if "cursorsandbox" in line or "builtin eval" in line or "watchdog" in line:
            continue
        if f"--out_dir {needle_out_dir}" not in line and f"--out_dir={needle_out_dir}" not in line:
            continue
        try:
            pids.append(int(line.split(None, 1)[0]))
        except ValueError:
            continue
    return pids


def _start_v2(args: argparse.Namespace, extra_args: list[str], log_path: Path) -> None:
    cmd = [
        sys.executable, "-m", "experiment.pipelines.cli.run_bo_v2",
        "--base_config", args.base_config,
        "--case", args.case,
        "--out_dir", args.out_dir,
        "--n_trials", str(args.n_trials),
        "--seed", str(args.seed),
    ]
    if args.precomputed and args.precomputed != _DEFAULT_CACHE:
        cmd += ["--cache", args.precomputed]
    if args.family_aware_checkpoint:
        cmd += ["--family_aware_checkpoint", args.family_aware_checkpoint]
    cmd += extra_args
    log_file = Path(args.out_dir) / "bo_v2_watchdog_run.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with open(log_file, "a", encoding="utf-8") as log_f:
        subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)
    _log(f"started run_bo_v2: {' '.join(cmd)}", log_path)


def _run_v2_watchdog(args: argparse.Namespace, extra_args: list[str]) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "bo_v2_watchdog.log"
    _log(f"v2 watchdog started for case={args.case} out_dir={args.out_dir}", log_path)

    while True:
        try:
            if _all_done_v2(args.case, out_dir, args.n_trials):
                _log("case complete, exiting", log_path)
                return
            pids = _v2_pids(args.out_dir)
            avail = mem_available_gb()
            if not pids:
                if avail < args.min_avail_gb:
                    _log(f"waiting for memory before (re)start (avail={avail:.1f}G < {args.min_avail_gb}G)", log_path)
                else:
                    n_done = _n_complete_v2(args.case, out_dir)
                    _log(f"no run_bo_v2 process alive for this case ({n_done}/{args.n_trials} trials done), (re)starting", log_path)
                    _start_v2(args, extra_args, log_path)
            elif avail < args.min_avail_gb:
                _log(f"WARNING: low memory (avail={avail:.1f}G) while pids={pids} alive; NOT force-killing "
                     f"run_bo_v2 (it has its own per-worker RSS circuit breaker); will keep monitoring.", log_path)
            else:
                _log(f"ok avail={avail:.1f}G pids={pids}", log_path)
        except Exception as exc:
            _log(f"loop error (continuing): {type(exc).__name__}: {exc}", log_path)
        time.sleep(args.poll_sec)


def _start(args: argparse.Namespace, log_path: Path) -> None:
    cmd = [
        sys.executable, "-m", "experiment.pipelines.cli.run_bo",
        "--base_config", args.base_config,
        "--precomputed", args.precomputed,
        "--study", args.study,
        "--seed", str(args.seed),
        "--n_trials", str(args.n_trials),
        "--j_score_weight", str(args.j_score_weight),
        "--dev_score_weight", str(args.dev_score_weight),
        "--sweep_out", args.sweep_out,
    ]
    if args.dataset_dir:
        cmd.extend(["--dataset_dir", args.dataset_dir])
    if args.max_traj > 0:
        cmd.extend(["--max_traj", str(args.max_traj)])
    if args.apply_presets:
        cmd.append("--apply_presets")
    if args.family_aware_checkpoint:
        cmd.extend(["--family_aware_checkpoint", args.family_aware_checkpoint])
    with open(Path(args.sweep_out) / "bo_run.log", "a", encoding="utf-8") as log_f:
        subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)
    _log(f"started BO: {' '.join(cmd)}", log_path)


def main() -> None:
    p = argparse.ArgumentParser(description="Watchdog for run_bo / run_bo_v2")
    p.add_argument("--cli", type=str, default="legacy", choices=["legacy", "v2"],
                   help="'legacy'=run_bo.py (default, unchanged); 'v2'=run_bo_v2.py (j_shgdp_v2_normalized).")
    p.add_argument("--base_config", type=str, required=True)
    p.add_argument("--precomputed", type=str, default=_DEFAULT_CACHE, help="Cache path (legacy: --precomputed, v2: --cache).")
    p.add_argument("--family_aware_checkpoint", type=str, default=None)
    p.add_argument("--dataset_dir", type=str, default=None)
    p.add_argument("--study", type=str, default="infeasible_ctrl",
                   choices=[*ALL_STUDIES, "all4"], help="legacy only")
    p.add_argument("--case", type=str, default=None,
                   choices=["feasible_preserve", "feasible_connectivity", "infeasible_preserve", "infeasible_connectivity"],
                   help="v2 only, required when --cli v2")
    p.add_argument("--n_trials", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--j_score_weight", type=float, default=0.01, help="legacy only")
    p.add_argument("--dev_score_weight", type=float, default=0.5, help="legacy only")
    p.add_argument("--max_traj", type=int, default=0, help="legacy only")
    p.add_argument("--apply_presets", action="store_true", help="legacy only")
    p.add_argument("--sweep_out", type=str, default=None, help="legacy only (v2 uses --out_dir)")
    p.add_argument("--out_dir", type=str, default=None, help="v2 only (legacy uses --sweep_out)")
    p.add_argument("--poll_sec", type=int, default=30)
    p.add_argument("--min_avail_gb", type=float, default=8.0)
    args, extra_args = p.parse_known_args()

    if args.cli == "v2":
        if not args.case or not args.out_dir:
            raise SystemExit("--cli v2 requires --case and --out_dir")
        # Anything not recognized above (e.g. --S/--K/--opt_steps/--n_cal/
        # --grad_clip_norm/--device/--trials_per_worker/--max_rss_mb) is
        # forwarded verbatim to run_bo_v2.py so this watchdog does not need
        # to duplicate every one of its flags.
        _run_v2_watchdog(args, extra_args)
        return

    if not args.sweep_out:
        raise SystemExit("--cli legacy requires --sweep_out")
    out_dir = Path(args.sweep_out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "bo_watchdog.log"
    _log("watchdog started", log_path)

    def refresh() -> list[int]:
        return worker_pids("run_bo", args.sweep_out)

    while True:
        try:
            if _all_done(args.study, out_dir, args.n_trials):
                _log("all studies complete, exiting", log_path)
                return
            pids = refresh()
            avail = mem_available_gb()
            if len(pids) > 1:
                _log(f"WARNING: {len(pids)} BO workers alive {pids}; collapsing to one", log_path)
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
                    _log(f"BO not running (avail={avail:.1f}G), starting", log_path)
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
        except Exception as exc:
            _log(f"loop error (continuing): {type(exc).__name__}: {exc}", log_path)
        time.sleep(args.poll_sec)


if __name__ == "__main__":
    main()
