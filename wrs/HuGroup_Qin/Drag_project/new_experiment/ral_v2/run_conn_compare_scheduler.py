"""Watchdog scheduler for connectivity-definition comparison."""
from __future__ import annotations

import argparse
import os
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from new_experiment.paths import DRAG_PROJECT_ROOT, ensure_pythonpath
from new_experiment.ral_v2.atomic_io import write_json_atomic
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT
from new_experiment.ral_v2.objects import OBJECT_IDS

ensure_pythonpath()

PY = "/home/lqin/miniconda3/envs/wrs/bin/python"
ROOT = DRAG_PROJECT_ROOT
LOG = RAL_V2_ROOT / "logs" / "conn_compare_v1"
STATUS = LOG / "scheduler.status"
QUEUE = LOG / "scheduler_queue.json"
RECYCLE = 75
STAGES = ("collect", "grasp", "robust", "resolution", "perturb", "summarize")
DEPS = {
    "collect": [],
    "grasp": ["collect"],
    "robust": ["collect"],
    "resolution": ["collect"],
    "perturb": ["collect"],
    "summarize": ["grasp", "robust", "resolution", "perturb"],
}
TIMEOUT = {
    "collect": 14400,
    "grasp": 21600,
    "robust": 21600,
    "resolution": 172800,
    "perturb": 172800,
    "summarize": 1800,
}
PRIO = {
    "collect": 100,
    "grasp": 80,
    "robust": 80,
    "resolution": 60,
    "perturb": 60,
    "summarize": 20,
}


@dataclass
class Job:
    jid: str
    argv: list[str]
    object_id: str
    stage: str
    timeout: int
    deps: list[str]
    priority: int
    state: str = "pending"
    rc: int | None = None
    n_requeue: int = 0
    next_ts: float = 0.0
    reason: str = ""
    pid: int | None = None
    proc: subprocess.Popen | None = field(default=None, repr=False)


def _done_path(oid: str, stage: str) -> Path:
    return RAL_V2_ROOT / oid / "results" / "conn_compare_v1" / f"{stage}.done.json"


def _hb_path(oid: str) -> Path:
    return RAL_V2_ROOT / oid / "results" / "conn_compare_v1" / "heartbeat.json"


def _artifact_ok(j: Job) -> bool:
    return _done_path(j.object_id, j.stage).is_file()


def build_jobs(objects: list[str], n_per: int, recycle_after: int) -> dict[str, Job]:
    jobs: dict[str, Job] = {}
    for oid in objects:
        for st in STAGES:
            jid = f"{st}_{oid}"
            jobs[jid] = Job(
                jid=jid,
                argv=[
                    PY, "-m", "new_experiment.ral_v2.run_conn_compare",
                    "--object-id", oid, "--stage", st,
                    "--n-per-cstar", str(n_per),
                    "--recycle-after", str(recycle_after),
                ],
                object_id=oid, stage=st, timeout=TIMEOUT[st],
                deps=[f"{d}_{oid}" for d in DEPS[st]],
                priority=PRIO[st],
            )
    jobs["summarize_all"] = Job(
        jid="summarize_all",
        argv=[PY, "-m", "new_experiment.ral_v2.run_conn_compare_scheduler", "--merge-only"],
        object_id="all", stage="summarize_all", timeout=300,
        deps=[f"summarize_{oid}" for oid in objects],
        priority=10,
    )
    return jobs


def merge_summaries(objects: list[str]) -> None:
    import json
    rows = []
    for oid in objects:
        p = RAL_V2_ROOT / oid / "results" / "conn_compare_v1" / "summary.json"
        if p.is_file():
            rows.append(json.loads(p.read_text()))
    write_json_atomic(LOG / "summary_all.json", {"objects": objects, "rows": rows})
    write_json_atomic(LOG / "summarize_all.done.json", {"n": len(rows)})


def mark_done(jobs: dict[str, Job]) -> None:
    for j in jobs.values():
        if j.state == "done":
            continue
        if j.stage == "summarize_all" and (LOG / "summarize_all.done.json").is_file():
            j.state = "done"
            j.reason = "artifact"
        elif j.object_id != "all" and _artifact_ok(j):
            j.state = "done"
            j.reason = "artifact"


def _ready(jobs: dict[str, Job], j: Job, now: float) -> bool:
    if j.state == "retry_wait" and now >= j.next_ts:
        j.state = "pending"
    if j.state != "pending":
        return False
    return all(jobs[d].state == "done" for d in j.deps)


def _mem_avail() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return float(line.split()[1]) / 1024.0
    return 0.0


def _can_launch(jobs: dict[str, Job], j: Job, max_jobs: int, min_mem: float) -> str | None:
    running = [x for x in jobs.values() if x.state == "running"]
    if len(running) >= max_jobs:
        return "slots"
    if any(x.object_id == j.object_id and x.state == "running" for x in running):
        return "object_busy"
    if _mem_avail() < min_mem:
        return "mem"
    return None


def _launch(j: Job) -> None:
    LOG.mkdir(parents=True, exist_ok=True)
    log = LOG / f"{j.jid}.log"
    fail = LOG / f"{j.jid}.fail.json"
    hb = "" if j.object_id == "all" else str(_hb_path(j.object_id))
    cmd = [
        PY, "-m", "new_experiment.ral_v2.watchdog",
        "--rss-mb", "40000", "--mem-floor-mb", "2000", "--gpu-mb", "0",
        "--timeout", str(j.timeout), "--retries", "0",
        "--heartbeat", hb, "--heartbeat-max-age", "3600",
        "--fail-log", str(fail), "--cwd", str(ROOT), "--", *j.argv,
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = f"/home/lqin/Desktop/wrs:{ROOT}" + (
        f":{env['PYTHONPATH']}" if env.get("PYTHONPATH") else ""
    )
    env["PYTHONUNBUFFERED"] = "1"
    lf = log.open("a")
    proc = subprocess.Popen(
        cmd, cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    lf.close()
    j.pid = proc.pid
    j.proc = proc
    j.state = "running"
    j.reason = ""


def _classify(rc: int, log: Path) -> str:
    if rc == 0:
        return "done"
    if rc == RECYCLE:
        return "recycle"
    tail = log.read_text()[-8000:] if log.is_file() else ""
    if "OutOfMemoryError" in tail or rc == 137:
        return "oom"
    return "error"


def _reap(jobs: dict[str, Job], max_requeue: int) -> None:
    for j in jobs.values():
        if j.state != "running" or j.proc is None:
            continue
        rc = j.proc.poll()
        if rc is None:
            continue
        log = LOG / f"{j.jid}.log"
        kind = _classify(int(rc), log)
        j.rc = int(rc)
        j.proc = None
        j.pid = None
        if kind == "done" or rc == 0:
            if j.stage != "summarize_all" and not _artifact_ok(j):
                kind = "error"
            else:
                j.state = "done"
                j.reason = "ok"
                continue
        if kind == "recycle":
            j.state = "pending"
            j.reason = "recycle"
            continue
        j.n_requeue += 1
        if j.n_requeue > max_requeue:
            j.state = "failed"
            j.reason = f"{kind}_max"
        else:
            j.state = "retry_wait"
            j.reason = f"{kind} n={j.n_requeue}"
            j.next_ts = time.time() + 60.0


def _write_status(jobs: dict[str, Job]) -> None:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    by = {s: [j.jid for j in jobs.values() if j.state == s]
          for s in ("running", "pending", "retry_wait", "done", "failed")}
    lines = [
        now,
        f"done={len(by['done'])} run={len(by['running'])} pend={len(by['pending'])} "
        f"wait={len(by['retry_wait'])} fail={len(by['failed'])} mem={_mem_avail():.0f}MB",
        "running " + (", ".join(by["running"]) or "none"),
        "retry " + (", ".join(f"{i}:{jobs[i].reason}" for i in by["retry_wait"]) or "none"),
        "failed " + (", ".join(f"{i}:{jobs[i].reason}" for i in by["failed"]) or "none"),
        "",
    ]
    text = "\n".join(lines)
    print(text, flush=True)
    with STATUS.open("a") as f:
        f.write(text + "\n")
    write_json_atomic(QUEUE, {j.jid: {"state": j.state, "rc": j.rc, "reason": j.reason,
                                      "n_requeue": j.n_requeue} for j in jobs.values()})


def loop(objects: list[str], n_per: int, recycle_after: int, max_jobs: int, min_mem: float) -> int:
    LOG.mkdir(parents=True, exist_ok=True)
    os.chdir(ROOT)
    os.environ["PYTHONPATH"] = f"/home/lqin/Desktop/wrs:{ROOT}"
    os.environ["PYTHONUNBUFFERED"] = "1"
    jobs = build_jobs(objects, n_per, recycle_after)
    mark_done(jobs)
    print(f"[scheduler] {sum(j.state=='done' for j in jobs.values())}/{len(jobs)} already done", flush=True)
    while True:
        mark_done(jobs)
        _reap(jobs, max_requeue=8)
        now = time.time()
        ready = [j for j in jobs.values() if _ready(jobs, j, now)]
        ready.sort(key=lambda j: (-j.priority, j.n_requeue, j.jid))
        for j in ready:
            if _can_launch(jobs, j, max_jobs, min_mem):
                continue
            print(f"[scheduler] launch {j.jid}", flush=True)
            if j.stage == "summarize_all":
                merge_summaries(objects)
                j.state = "done"
                j.reason = "ok"
                continue
            _launch(j)
        _write_status(jobs)
        if all(j.state in ("done", "failed") for j in jobs.values()):
            fails = [j.jid for j in jobs.values() if j.state == "failed"]
            print("[scheduler] STOP failed=" + ",".join(fails), flush=True)
            return 1 if fails else 0
        time.sleep(10)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--objects", nargs="+", default=["bottle"])
    ap.add_argument("--n-per-cstar", type=int, default=10)
    ap.add_argument("--recycle-after", type=int, default=6)
    ap.add_argument("--max-jobs", type=int, default=2)
    ap.add_argument("--min-mem-mb", type=float, default=8000)
    ap.add_argument("--merge-only", action="store_true")
    args = ap.parse_args()
    for oid in args.objects:
        if oid != "all" and oid not in OBJECT_IDS:
            raise SystemExit(f"unknown object {oid}")
    if args.merge_only:
        merge_summaries([o for o in args.objects if o != "all"] or list(OBJECT_IDS[:1]))
        return
    raise SystemExit(loop(args.objects, args.n_per_cstar, args.recycle_after, args.max_jobs, args.min_mem_mb))


if __name__ == "__main__":
    main()
