"""Run ESDP-CMA on the witness-hidden paired bank."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from new_experiment.ral_v2.campaign import CAMPAIGN, log_dir, opt_dir
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT
from new_experiment.ral_v2.paired_schema import STRAIGHT_BANK_DIRNAME
from new_experiment.ral_v2.refinement_run import run_object


def _already_running(object_id: str, kind: str) -> bool:
    me = os.getpid()
    obj = f"--object-id {object_id}".encode()
    cohort = f"--cohort-kind {kind}".encode()
    for name in os.listdir("/proc"):
        if not name.isdigit() or int(name) == me:
            continue
        comm_p = Path("/proc") / name / "comm"
        cmd_p = Path("/proc") / name / "cmdline"
        if not comm_p.is_file() or not cmd_p.is_file():
            continue
        if not comm_p.read_text().startswith("python"):
            continue
        cmd = cmd_p.read_bytes().replace(b"\0", b" ")
        if b"spawn_main" in cmd or b"resource_tracker" in cmd or b"ral_v2.watchdog" in cmd:
            continue
        if b"run_paired_optimization" in cmd and obj in cmd and cohort in cmd:
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--object-id", required=True)
    ap.add_argument("--subset", default="G20", choices=("G10", "G20", "G40"))
    ap.add_argument("--cohort-kind", default="refinement", choices=("refinement", "repair"))
    ap.add_argument("--methods", nargs="+", default=["cma_j_esdp"])
    ap.add_argument("--max-new-trials", type=int, default=2)
    ap.add_argument("--max-tasks", type=int)
    ap.add_argument("--campaign", default=CAMPAIGN)
    ap.add_argument("--ts-anneal-final", type=float, default=None)
    args = ap.parse_args()
    if _already_running(args.object_id, args.cohort_kind):
        print(args.object_id, args.cohort_kind, "already running", flush=True)
        return
    out = opt_dir(args.object_id, args.subset, args.cohort_kind, args.campaign)
    run_object(
        args.object_id,
        split="test",
        cohort_kind=args.cohort_kind,
        methods=args.methods,
        max_tasks=args.max_tasks,
        out_dir=out,
        max_new_trials=args.max_new_trials,
        bank_dir=RAL_V2_ROOT / args.object_id / STRAIGHT_BANK_DIRNAME,
        cohorts_path=RAL_V2_ROOT / args.object_id / "paired_cohorts.json",
        grasp_subset=args.subset,
        campaign=args.campaign,
        ts_anneal_final=args.ts_anneal_final,
        heartbeat_path=log_dir(args.campaign) / f"opt_{args.object_id}_{args.subset}_{args.cohort_kind}.heartbeat.json",
    )
    print("wrote", out)


if __name__ == "__main__":
    main()
