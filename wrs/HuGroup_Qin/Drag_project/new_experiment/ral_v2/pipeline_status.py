"""One-screen paired_v1 rest pipeline snapshot."""
from __future__ import annotations

import json
import subprocess
from datetime import datetime
from pathlib import Path

from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT

OBJECTS = ("bottle", "bunny", "big_screwer", "mug", "pitcher")
SUBS = ("G10", "G20", "G40")
KINDS = ("refinement", "repair")
LOG = RAL_V2_ROOT / "logs" / "paired_v1"
STATUS = LOG / "pipeline.status"
E02_N = 55
OPT_PER_OBJ = 3 * 2 * 120 * 3


def _njsonl(path: Path, key: str | None = None) -> int:
    if not path.is_file():
        return 0
    if key is None:
        return sum(1 for l in path.read_text().splitlines() if l.strip())
    ids = set()
    for line in path.read_text().splitlines():
        if line.strip():
            ids.add(json.loads(line)[key])
    return len(ids)


def _running() -> list[str]:
    p = subprocess.run(["pgrep", "-af", "new_experiment.ral_v2."], capture_output=True, text=True)
    out = []
    for line in p.stdout.splitlines():
        if "watchdog" in line or "pipeline_status" in line or "cursorsandbox" in line:
            continue
        if "run_e02_paired" in line or "run_paired_optimization" in line or "run_full_plan" in line \
                or "run_downstream" in line or "run_optimization_sensitivity" in line \
                or "run_sensitivity_paired" in line or "run_alpha_e" in line:
            out.append(line.split("new_experiment.ral_v2.", 1)[-1][:80])
    return out


def snapshot() -> str:
    lines = [datetime.now().strftime("%Y-%m-%d %H:%M:%S")]
    e02 = []
    opt = []
    for oid in OBJECTS:
        e_done = 0
        for sub in SUBS:
            n = _njsonl(RAL_V2_ROOT / oid / "results" / f"RAL_E02_paired_{sub}" / "e02_task_metrics.jsonl")
            e_done += n
            e02.append(f"  {oid:12} {sub} {n:2}/{E02_N}")
        o_done = 0
        for sub in SUBS:
            for kind in KINDS:
                n = _njsonl(RAL_V2_ROOT / oid / "results" / f"RAL_paired_{sub}_{kind}" / "trials.jsonl")
                o_done += n
        opt.append(f"  {oid:12} opt {o_done:4}/{OPT_PER_OBJ}")
    e_tot = sum(_njsonl(RAL_V2_ROOT / o / "results" / f"RAL_E02_paired_{s}" / "e02_task_metrics.jsonl")
                for o in OBJECTS for s in SUBS)
    lines.append(f"E02 {e_tot}/{5 * 3 * E02_N}")
    lines.extend(e02)
    o_tot = sum(
        _njsonl(RAL_V2_ROOT / o / "results" / f"RAL_paired_{s}_{k}" / "trials.jsonl")
        for o in OBJECTS for s in SUBS for k in KINDS
    )
    lines.append(f"E03/E04 {o_tot}/{5 * OPT_PER_OBJ}")
    lines.extend(opt)
    live = _running()
    lines.append("running " + ("; ".join(live) if live else "none"))
    master = LOG / "rest_parallel.log"
    if master.is_file():
        last = [l for l in master.read_text().splitlines() if l.strip()]
        if last:
            lines.append("last " + last[-1])
    return "\n".join(lines) + "\n"


def main():
    import argparse
    import time
    ap = argparse.ArgumentParser()
    ap.add_argument("--loop", type=int, default=0)
    args = ap.parse_args()
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    while True:
        text = snapshot()
        print(text, flush=True)
        with STATUS.open("a") as f:
            f.write(text + "\n")
        if args.loop <= 0:
            return
        time.sleep(args.loop)


if __name__ == "__main__":
    main()
