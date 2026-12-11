"""Process-group watchdog: RSS, free RAM, GPU, timeout, heartbeat."""
from __future__ import annotations

import argparse
import os
import signal
import subprocess
import time
from pathlib import Path

from new_experiment.ral_v2.atomic_io import write_json_atomic

RECYCLE_EXIT = 75


def _rss_mb(pid: int) -> float:
    total = 0.0
    queue = [pid]
    seen = set()
    while queue:
        p = queue.pop()
        if p in seen:
            continue
        seen.add(p)
        status = Path(f"/proc/{p}/status")
        if not status.is_file():
            continue
        for line in status.read_text().splitlines():
            if line.startswith("VmRSS:"):
                total += float(line.split()[1]) / 1024.0
        children = Path(f"/proc/{p}/task/{p}/children")
        if children.is_file():
            queue.extend(int(x) for x in children.read_text().split() if x)
    return total


def _mem_avail_mb() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return float(line.split()[1]) / 1024.0
    return float("inf")


def _gpu_used_mb() -> float:
    nvidia = Path("/usr/bin/nvidia-smi")
    if not nvidia.is_file():
        return 0.0
    p = subprocess.run(
        [str(nvidia), "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True,
    )
    if p.returncode != 0:
        return 0.0
    vals = [float(x.strip()) for x in p.stdout.splitlines() if x.strip()]
    return max(vals) if vals else 0.0


def _heartbeat_age(path: Path | None) -> float:
    if path is None or not path.is_file():
        return 0.0
    return time.time() - path.stat().st_mtime


def _kill_group(pid: int) -> None:
    os.killpg(pid, signal.SIGTERM)
    t0 = time.time()
    while time.time() - t0 < 8:
        if not Path(f"/proc/{pid}").exists():
            return
        time.sleep(0.2)
    os.killpg(pid, signal.SIGKILL)


def _wait_for_memory(start_mb: float, poll_s: float) -> None:
    if start_mb <= 0:
        return
    while _mem_avail_mb() < start_mb:
        print(
            f"[watchdog] wait avail={_mem_avail_mb():.0f}MB < {start_mb:.0f}MB",
            flush=True,
        )
        time.sleep(poll_s)


def run_watched(
    argv: list[str],
    *,
    rss_limit_mb: float = 20000,
    mem_floor_mb: float = 2000,
    gpu_limit_mb: float = 10000,
    timeout_s: float = 14400,
    heartbeat: Path | None = None,
    heartbeat_max_age_s: float = 180,
    poll_s: float = 10,
    cwd: str | Path | None = None,
    env: dict | None = None,
) -> int:
    proc = subprocess.Popen(
        argv,
        cwd=None if cwd is None else str(cwd),
        env=env,
        start_new_session=True,
    )
    t0 = time.time()
    reason = None
    while proc.poll() is None:
        time.sleep(poll_s)
        if proc.poll() is not None:
            break
        rss = _rss_mb(proc.pid)
        avail = _mem_avail_mb()
        gpu = _gpu_used_mb() if gpu_limit_mb > 0 else 0.0
        age = _heartbeat_age(heartbeat)
        elapsed = time.time() - t0
        print(
            f"[watchdog] pid={proc.pid} rss={rss:.0f}MB avail={avail:.0f}MB "
            f"gpu={gpu:.0f}MB age={age:.0f}s t={elapsed:.0f}s",
            flush=True,
        )
        if rss_limit_mb > 0 and rss > rss_limit_mb:
            reason = f"rss {rss:.0f}>{rss_limit_mb:.0f}"
        elif avail < mem_floor_mb:
            reason = f"mem_avail {avail:.0f}<{mem_floor_mb:.0f}"
        elif gpu_limit_mb > 0 and gpu > gpu_limit_mb:
            reason = f"gpu {gpu:.0f}>{gpu_limit_mb:.0f}"
        elif timeout_s > 0 and elapsed > timeout_s:
            reason = f"timeout {elapsed:.0f}>{timeout_s:.0f}"
        elif heartbeat is not None and heartbeat.is_file() and age > heartbeat_max_age_s:
            reason = f"heartbeat_stale {age:.0f}>{heartbeat_max_age_s:.0f}"
        if reason is not None:
            print(f"[watchdog] kill: {reason}", flush=True)
            _kill_group(proc.pid)
            proc.wait()
            return 137
    return int(proc.returncode)


def run_with_retries(
    argv: list[str],
    *,
    retries: int = 2,
    mem_start_mb: float = 0,
    log_path: Path | None = None,
    **kwargs,
) -> int:
    last = 1
    attempt = 0
    while True:
        _wait_for_memory(mem_start_mb, float(kwargs.get("poll_s", 10)))
        print(f"[watchdog] attempt={attempt} cmd={' '.join(argv)}", flush=True)
        last = run_watched(argv, **kwargs)
        if last == 0 or last == RECYCLE_EXIT:
            return last
        print(f"[watchdog] rc={last} attempt={attempt}", flush=True)
        if retries >= 0 and attempt >= retries:
            break
        attempt += 1
        time.sleep(3)
    if log_path is not None:
        write_json_atomic(log_path, {
            "argv": argv,
            "rc": last,
            "retries": retries,
        })
    return last


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rss-mb", type=float, default=20000)
    ap.add_argument("--mem-floor-mb", type=float, default=2000)
    ap.add_argument("--mem-start-mb", type=float, default=0)
    ap.add_argument("--gpu-mb", type=float, default=10000)
    ap.add_argument("--timeout", type=float, default=14400)
    ap.add_argument("--heartbeat", default="")
    ap.add_argument("--heartbeat-max-age", type=float, default=180)
    ap.add_argument("--poll", type=float, default=10)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--fail-log", default="")
    ap.add_argument("--cwd", default="")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    cmd = args.cmd
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        raise SystemExit("watchdog needs a command after --")
    hb = Path(args.heartbeat) if args.heartbeat else None
    fail = Path(args.fail_log) if args.fail_log else None
    rc = run_with_retries(
        cmd,
        retries=args.retries,
        mem_start_mb=args.mem_start_mb,
        log_path=fail,
        rss_limit_mb=args.rss_mb,
        mem_floor_mb=args.mem_floor_mb,
        gpu_limit_mb=args.gpu_mb,
        timeout_s=args.timeout,
        heartbeat=hb,
        heartbeat_max_age_s=args.heartbeat_max_age,
        poll_s=args.poll,
        cwd=args.cwd or None,
    )
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
