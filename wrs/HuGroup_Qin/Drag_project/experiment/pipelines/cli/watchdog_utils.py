"""Shared helpers for OOM watchdogs.

Critical safety rule: NEVER start a new worker while any previous worker
is still alive. Kill failures must not cause process pile-up.
"""
from __future__ import annotations

import os
import signal
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Callable


def log(msg: str, log_path: Path) -> None:
    line = f"[watchdog {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def mem_available_gb() -> float:
    with open("/proc/meminfo", encoding="utf-8") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024 / 1024
    raise RuntimeError("MemAvailable not found")


def is_real_python_module(line: str, module: str) -> bool:
    """True only for real `python -m ...cli.<module>` workers (not shells/sandbox)."""
    if "cursorsandbox" in line or "builtin eval" in line:
        return False
    if f"watchdog" in line and module in line:
        # e.g. run_paper_tables_watchdog mentioning the worker module name
        if f"{module}_watchdog" in line or f"run_{module}_watchdog" in line:
            return False
        if "watchdog" in line.split()[0:]:  # cmdline contains watchdog module
            if f"cli.{module}_watchdog" in line or f"cli.run_{module}_watchdog" in line:
                return False
            if "run_consistency_watchdog" in line or "run_bo_watchdog" in line or "run_paper_tables_watchdog" in line:
                return False
    needle = f"-m experiment.pipelines.cli.{module}"
    alt = f"-mexperiment.pipelines.cli.{module}"
    return needle in line or alt in line


def worker_pids(module: str, sweep_out: str) -> list[int]:
    """PIDs of real python workers for this module+sweep_out."""
    try:
        out = subprocess.check_output(["pgrep", "-af", f"cli.{module}"], text=True)
    except subprocess.CalledProcessError:
        return []
    sweep = Path(sweep_out).as_posix()
    pids: list[int] = []
    for line in out.splitlines():
        if not is_real_python_module(line, module):
            continue
        if f"--sweep_out {sweep}" not in line and f"--sweep_out={sweep}" not in line:
            continue
        # exclude watchdog modules that embed the worker name
        if "watchdog" in line:
            continue
        try:
            pids.append(int(line.split(None, 1)[0]))
        except ValueError:
            continue
    return pids


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        # Exists but we cannot signal it — treat as still alive (do NOT start more).
        return True
    except OSError:
        return False


def kill_pids(pids: list[int], log_fn: Callable[[str], None], wait_sec: float = 8.0) -> list[int]:
    """SIGTERM then SIGKILL (and killpg). Returns PIDs still alive afterwards."""
    if not pids:
        return []
    for sig, label in ((signal.SIGTERM, "SIGTERM"), (signal.SIGKILL, "SIGKILL")):
        for pid in list(pids):
            if not _pid_alive(pid):
                continue
            # Prefer process-group kill: workers are started with start_new_session=True
            try:
                os.killpg(pid, sig)
                log_fn(f"killpg pid={pid} {label} sent")
            except (ProcessLookupError, PermissionError, OSError) as exc:
                log_fn(f"killpg pid={pid} {label} skipped: {exc}")
                try:
                    os.kill(pid, sig)
                    log_fn(f"kill pid={pid} {label} sent")
                except (ProcessLookupError, PermissionError, OSError) as exc2:
                    log_fn(f"kill pid={pid} {label} skipped: {exc2}")
        time.sleep(wait_sec if sig is signal.SIGTERM else 2.0)
    survivors = [pid for pid in pids if _pid_alive(pid)]
    if survivors:
        log_fn(f"WARNING: still alive after kill attempts: {survivors}")
    return survivors


def safe_restart(
    *,
    pids: list[int],
    avail: float,
    log_fn: Callable[[str], None],
    start_fn: Callable[[], None],
    refresh_pids: Callable[[], list[int]],
) -> None:
    """Kill existing workers; start a new one ONLY if none remain alive."""
    log_fn(f"low memory avail={avail:.1f}G, restarting worker pids={pids}")
    survivors = kill_pids(pids, log_fn)
    # Re-scan in case pgrep sees more / different PIDs
    survivors = refresh_pids() or survivors
    if survivors:
        log_fn(
            f"REFUSING to start new worker: {len(survivors)} still alive {survivors}. "
            "Will retry kill next poll (prevents pile-up OOM)."
        )
        # One more aggressive attempt without starting
        kill_pids(survivors, log_fn, wait_sec=5.0)
        return
    log_fn("all previous workers gone; starting fresh worker")
    start_fn()
