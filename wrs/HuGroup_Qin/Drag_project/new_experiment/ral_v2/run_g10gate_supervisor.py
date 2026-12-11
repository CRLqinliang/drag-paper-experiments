"""Keep G10-gate E01/E02 running: watchdog + resume + retry until done."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from new_experiment.paths import DRAG_PROJECT_ROOT, ensure_pythonpath
from new_experiment.ral_v2.watchdog import run_with_retries

ensure_pythonpath()

PY = "/home/lqin/miniconda3/envs/wrs/bin/python"
RAL = Path("/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project/ral_v2")
LOG = RAL / "logs" / "g10gate"
OBJECT_IDS = ("bottle", "bunny", "big_screwer", "mug", "pitcher")
BANK_NAME = "g10gate_bank_v1"
E01_N = 100
E02_N = 80
STAGES = ("collect", "e01", "e02")


def _e01_done(oid: str) -> bool:
    p = RAL / oid / "results" / "RAL_E01_g10gate_v1" / "e01_summary.json"
    if not p.is_file():
        return False
    d = json.loads(p.read_text())
    return int(d.get("n", 0)) >= E01_N


def _e02_done(oid: str) -> bool:
    p = RAL / oid / "results" / "RAL_E02_g10gate_s2_G20" / "e02_results.json"
    if not p.is_file():
        return False
    return json.loads(p.read_text()).get("status") == "ok"


def _collect_done(oid: str) -> bool:
    p = RAL / oid / BANK_NAME / "split.json"
    if not p.is_file():
        return False
    d = json.loads(p.read_text())
    return len(d.get("e01", [])) >= E01_N and len(d.get("e02", [])) >= E02_N


def _done(oid: str, stage: str) -> bool:
    if stage == "collect":
        return _collect_done(oid)
    if stage == "e01":
        return _e01_done(oid)
    return _e02_done(oid)


def _heartbeat(oid: str, stage: str) -> Path:
    if stage == "e02":
        return RAL / oid / "results" / "RAL_E02_g10gate_s2_G20" / "heartbeat.json"
    return RAL / oid / BANK_NAME / "heartbeat.json"


def _run_stage(oid: str, stage: str) -> int:
    LOG.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = f"/home/lqin/Desktop/wrs:{DRAG_PROJECT_ROOT}" + (
        f":{env['PYTHONPATH']}" if env.get("PYTHONPATH") else ""
    )
    env["PYTHONUNBUFFERED"] = "1"
    argv = [
        PY, "-m", "new_experiment.ral_v2.run_g10gate_rerun",
        "--object-id", oid, "--stage", stage, "--subset", "G20",
    ]
    print(f"[supervisor] {oid} {stage}", flush=True)
    hb = _heartbeat(oid, stage)
    hb.parent.mkdir(parents=True, exist_ok=True)
    hb.write_text(json.dumps({"ts": time.time(), "stage": stage, "fresh": True}) + "\n")
    return run_with_retries(
        argv,
        retries=30,
        log_path=LOG / f"{oid}_{stage}.fail.json",
        rss_limit_mb=100000,
        mem_floor_mb=500,
        gpu_limit_mb=0,
        timeout_s=86400,
        heartbeat=_heartbeat(oid, stage),
        heartbeat_max_age_s=1200,
        poll_s=15,
        cwd=DRAG_PROJECT_ROOT,
        env=env,
    )


def main() -> None:
    LOG.mkdir(parents=True, exist_ok=True)
    while True:
        left = [(oid, st) for oid in OBJECT_IDS for st in STAGES if not _done(oid, st)]
        write = {
            "ts": time.time(),
            "left": [f"{a}_{b}" for a, b in left],
        }
        (LOG / "supervisor.status").write_text(json.dumps(write, indent=2) + "\n")
        if not left:
            print("[supervisor] all done", flush=True)
            return
        oid, stage = left[0]
        rc = _run_stage(oid, stage)
        print(f"[supervisor] {oid} {stage} rc={rc}", flush=True)
        if rc != 0 and _done(oid, stage):
            continue
        if rc != 0:
            time.sleep(10)


if __name__ == "__main__":
    main()
