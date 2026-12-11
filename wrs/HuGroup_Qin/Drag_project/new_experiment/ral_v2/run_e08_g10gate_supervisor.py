"""Parallel Table II / E08 supervisor. One job per object. Does not import the runner."""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

from new_experiment.paths import DRAG_PROJECT_ROOT, ensure_pythonpath
from new_experiment.ral_v2.atomic_io import write_json_atomic
from new_experiment.ral_v2.watchdog import (
    _heartbeat_age,
    _kill_group,
    _mem_avail_mb,
    _rss_mb,
    run_with_retries,
)

ensure_pythonpath()

PY = "/home/lqin/miniconda3/envs/wrs/bin/python"
RAL = Path("/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project/ral_v2")
LOG = RAL / "logs" / "e08_g10gate"
OBJECT_IDS = ("bottle", "bunny", "big_screwer", "mug", "pitcher")
STAGES = ("collect", "pool", "verify", "plan")
BANK = "e08_g10gate_bank_v1"
POOL = "e08_g10gate_pool_v1"
OUT = "RAL_E08_g10gate_v1"
MID_TARGET = 40
MAX_JOBS = 3
MAX_PLAN = 2
LAUNCH_MEM_MB = 14000
PLAN_RSS_MB = 28000
LIGHT_RSS_MB = 16000
MEM_FLOOR_MB = 4000
HB_MAX_AGE_S = 7200
MARKERS = ("run_e08_g10gate", "e08_downstream_robot")

_slots: dict[str, dict] = {}
_lock = threading.Lock()


def _load(path: Path):
    return json.loads(path.read_text()) if path.is_file() else None


def _g10_cstar(ep: dict) -> float:
    v = ((ep.get("subset_scores") or {}).get("G10") or {}).get("c_star")
    return float(v) if v is not None else float("inf")


def _collect_done(oid: str) -> bool:
    eps = _load(RAL / oid / BANK / "endpoints.json") or []
    mid = [
        e for e in eps
        if e.get("masks_attached") and 0.0 < _g10_cstar(e) < float("inf")
    ]
    return len(mid) >= MID_TARGET


def _pool_done(oid: str) -> bool:
    return (RAL / oid / POOL / "tasks.json").is_file()


def _curves_pending(oid: str) -> int:
    n = 0
    for t in (_load(RAL / oid / POOL / "tasks.json") or {}).get("tasks") or []:
        for c in t.get("candidates") or []:
            if c.get("traj_type") == "curve" and not c.get("live_verified"):
                n += 1
    return n


def _verify_done(oid: str) -> bool:
    return _pool_done(oid) and _curves_pending(oid) == 0


def _usable(oid: str) -> set[str]:
    ids = set()
    for t in (_load(RAL / oid / POOL / "tasks.json") or {}).get("tasks") or []:
        js = []
        for c in t.get("candidates") or []:
            ss = (c.get("subset_scores") or {}).get("G10") or {}
            if float(ss.get("c_star", "inf")) != 1.0:
                continue
            sk = (c.get("skeleton_stats") or {}).get("G10") or {}
            if int(sk.get("n_skel_total") or 0) <= 0:
                continue
            js.append(float(ss["j_shgdp"]))
        if len(js) >= 2 and (max(js) - min(js)) > 1e-6:
            ids.add(t["task_id"])
    return ids


def _planned(oid: str) -> set[str]:
    p = RAL / oid / "results" / OUT / "e08_fixed_m_trials.jsonl"
    ids = set()
    if not p.is_file():
        return ids
    for line in p.read_text().splitlines():
        if line.strip():
            ids.add(json.loads(line)["task_id"])
    return ids


def _plan_done(oid: str) -> bool:
    u = _usable(oid)
    return len(u) >= 12 and u <= _planned(oid)


def _done(oid: str, stage: str) -> bool:
    if stage == "collect":
        return _collect_done(oid)
    if stage == "pool":
        return _pool_done(oid)
    if stage == "verify":
        return _verify_done(oid)
    return _plan_done(oid)


def _next_stage(oid: str) -> str | None:
    for st in STAGES:
        if not _done(oid, st):
            return st
    return None


def _hb_path(oid: str, stage: str) -> Path:
    trials = RAL / oid / "results" / OUT / "e08_fixed_m_trials.jsonl"
    if stage == "plan" and trials.is_file():
        return trials
    return RAL / oid / BANK / "heartbeat.json"


def _limits(stage: str) -> tuple[float, float]:
    if stage == "plan":
        return PLAN_RSS_MB, MEM_FLOOR_MB
    return LIGHT_RSS_MB, MEM_FLOOR_MB


def _live_pid(oid: str) -> int | None:
    me = os.getpid()
    hit: list[tuple[int, str]] = []
    for ent in Path("/proc").iterdir():
        if not ent.name.isdigit():
            continue
        pid = int(ent.name)
        if pid == me:
            continue
        cmdp = ent / "cmdline"
        if not cmdp.is_file():
            continue
        cmd = cmdp.read_bytes().replace(b"\x00", b" ").decode("utf-8", "replace")
        if f"--object-id {oid}" not in cmd and f"--object-id={oid}" not in cmd:
            continue
        if "run_e08_g10gate_supervisor" in cmd:
            continue
        if any(m in cmd for m in MARKERS):
            hit.append((pid, cmd))
    for pid, cmd in hit:
        if "run_e08_g10gate" in cmd and "--stage" in cmd:
            return pid
    return hit[0][0] if hit else None


def _adopt(oid: str, stage: str, pid: int) -> int:
    rss_lim, mem_floor = _limits(stage)
    hb = _hb_path(oid, stage)
    t0 = time.time()
    print(f"[e08] adopt {oid} {stage} pid={pid}", flush=True)
    while Path(f"/proc/{pid}").exists():
        time.sleep(20)
        rss = _rss_mb(pid)
        avail = _mem_avail_mb()
        age = _heartbeat_age(hb)
        elapsed = time.time() - t0
        print(
            f"[watchdog] adopt {oid} pid={pid} rss={rss:.0f}MB avail={avail:.0f}MB "
            f"age={age:.0f}s t={elapsed:.0f}s",
            flush=True,
        )
        reason = None
        if rss > rss_lim:
            reason = f"rss {rss:.0f}>{rss_lim:.0f}"
        elif avail < mem_floor:
            reason = f"mem_avail {avail:.0f}<{mem_floor:.0f}"
        elif hb.is_file() and age > HB_MAX_AGE_S:
            reason = f"heartbeat_stale {age:.0f}>{HB_MAX_AGE_S:.0f}"
        elif elapsed > 86400:
            reason = f"timeout {elapsed:.0f}"
        if reason is not None:
            print(f"[watchdog] adopt kill {oid}: {reason}", flush=True)
            _kill_group(os.getpgid(pid))
            return 137
    return 0 if _done(oid, stage) else 75


def _run_stage(oid: str, stage: str) -> int:
    LOG.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = f"/home/lqin/Desktop/wrs:{DRAG_PROJECT_ROOT}" + (
        f":{env['PYTHONPATH']}" if env.get("PYTHONPATH") else ""
    )
    env["PYTHONUNBUFFERED"] = "1"
    argv = [PY, "-m", "new_experiment.ral_v2.run_e08_g10gate", "--object-id", oid, "--stage", stage]
    print(f"[e08] {oid} {stage}", flush=True)
    hb = _hb_path(oid, stage)
    if hb.name == "heartbeat.json":
        hb.parent.mkdir(parents=True, exist_ok=True)
        hb.write_text(json.dumps({"ts": time.time(), "stage": stage, "fresh": True}) + "\n")
    rss_lim, mem_floor = _limits(stage)
    return run_with_retries(
        argv,
        retries=20,
        log_path=LOG / f"{oid}_{stage}.fail.json",
        rss_limit_mb=rss_lim,
        mem_floor_mb=mem_floor,
        gpu_limit_mb=0,
        timeout_s=86400,
        heartbeat=hb,
        heartbeat_max_age_s=HB_MAX_AGE_S,
        poll_s=20,
        cwd=DRAG_PROJECT_ROOT,
        env=env,
    )


def _worker(oid: str, stage: str, adopt_pid: int | None) -> None:
    rc = _adopt(oid, stage, adopt_pid) if adopt_pid else _run_stage(oid, stage)
    print(f"[e08] {oid} {stage} rc={rc}", flush=True)
    if rc == 137:
        time.sleep(20)


def _start(oid: str, stage: str, adopt_pid: int | None = None) -> None:
    th = threading.Thread(
        target=_worker, args=(oid, stage, adopt_pid), name=f"{oid}_{stage}", daemon=False,
    )
    _slots[oid] = {"stage": stage, "th": th, "adopt": adopt_pid}
    th.start()


def _reap() -> None:
    dead = [oid for oid, s in _slots.items() if not s["th"].is_alive()]
    for oid in dead:
        del _slots[oid]


def _write_status(left: list[tuple[str, str]]) -> None:
    running = {oid: s["stage"] for oid, s in _slots.items()}
    write_json_atomic(LOG / "supervisor.status", {
        "ts": time.time(),
        "running": running,
        "left": [f"{a}_{b}" for a, b in left],
        "avail_mb": round(_mem_avail_mb(), 1),
        "max_jobs": MAX_JOBS,
        "max_plan": MAX_PLAN,
    })


def main() -> None:
    LOG.mkdir(parents=True, exist_ok=True)
    (LOG / "supervisor.pid").write_text(str(os.getpid()) + "\n")
    while True:
        with _lock:
            _reap()
            for oid in OBJECT_IDS:
                if oid in _slots:
                    continue
                pid = _live_pid(oid)
                if pid is None:
                    continue
                _start(oid, _next_stage(oid) or "plan", adopt_pid=pid)
            left = [(oid, st) for oid in OBJECT_IDS if (st := _next_stage(oid))]
            _write_status(left)
            if not left and not _slots:
                print("[e08] all done", flush=True)
                return
            avail = _mem_avail_mb()
            n_plan = sum(1 for s in _slots.values() if s["stage"] == "plan")
            for oid in OBJECT_IDS:
                if oid in _slots or _live_pid(oid):
                    continue
                st = _next_stage(oid)
                if st is None:
                    continue
                if len(_slots) >= MAX_JOBS:
                    break
                if st == "plan" and n_plan >= MAX_PLAN:
                    continue
                if avail < LAUNCH_MEM_MB:
                    print(f"[e08] hold launch avail={avail:.0f}<{LAUNCH_MEM_MB}", flush=True)
                    break
                _start(oid, st)
                if st == "plan":
                    n_plan += 1
                avail = _mem_avail_mb()
        time.sleep(8)


if __name__ == "__main__":
    main()
