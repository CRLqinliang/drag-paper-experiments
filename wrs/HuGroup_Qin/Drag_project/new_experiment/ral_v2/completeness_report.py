"""Completeness for paired_flat_v1 only."""
from __future__ import annotations

import argparse
import json

from new_experiment.ral_v2.atomic_io import write_json_atomic
from new_experiment.ral_v2.campaign import (
    CAMPAIGN,
    HARD_METHOD,
    KINDS,
    MAIN_METHOD,
    SOFT_OBJECTIVES,
    downstream_dir,
    downstream_policy_dir,
    e02_dir,
    e02_paper_dir,
    matching_rows,
    nova2_dir,
    opt_dir,
    prior_spec,
    summary_path,
    with_prior,
)
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT
from new_experiment.ral_v2.objects import OBJECT_IDS
from new_experiment.ral_v2.connectivity_policies import POLICIES

SUMMARY_VERSION = "paper_v2"


def _exists(*parts) -> bool:
    from pathlib import Path
    return Path(RAL_V2_ROOT.joinpath(*parts)).is_file()


def _down_n(oid: str, campaign: str) -> int:
    p = downstream_dir(oid, campaign) / "downstream.done.json"
    if not p.is_file():
        return 0
    return int(json.loads(p.read_text()).get("n") or 0)


def _policy_n(oid: str, campaign: str) -> int:
    p = downstream_policy_dir(oid, campaign) / "full_plan_policy.done.json"
    if not p.is_file():
        return 0
    return int(json.loads(p.read_text()).get("n") or 0)


def _policy_expected(oid: str) -> int:
    p = RAL_V2_ROOT / oid / "full_plan_policy_manifest.json"
    if not p.is_file():
        return 0
    return len(json.loads(p.read_text()).get("tasks") or []) * len(POLICIES)


def _summary_current(name: str, campaign: str) -> bool:
    p = summary_path(name, campaign)
    if not p.is_file():
        return False
    data = json.loads(p.read_text())
    current = (
        data.get("campaign") == campaign
        and data.get("prior_spec") == prior_spec()
        and data.get("summary_version") == SUMMARY_VERSION
    )
    return current and (name != "summary" or data.get("status") == "complete")


def _opt_n(oid: str, kind: str, methods) -> int:
    p = opt_dir(oid, "G20", kind) / "trials.jsonl"
    rows = matching_rows(p)
    return sum(1 for r in rows if r.get("method") in methods)


def _opt_expected(oid: str, kind: str, n_methods: int) -> int:
    cohorts = json.loads((RAL_V2_ROOT / oid / "paired_cohorts.json").read_text())
    return len(cohorts[f"{kind}_test"]) * len(cohorts["optimizer_seeds"]) * n_methods


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", default=CAMPAIGN)
    args = ap.parse_args()
    campaign = args.campaign
    rows = {}
    for oid in OBJECT_IDS:
        rows[oid] = {
            "e02_G20": (e02_dir(oid, "G20", campaign) / "e02.done.json").is_file(),
            "e02_paper": (e02_paper_dir(oid, "G20", campaign) / "e02.done.json").is_file(),
            "soft_obj": _opt_n(oid, "refinement", SOFT_OBJECTIVES),
            "main": {k: _opt_n(oid, k, (MAIN_METHOD,)) for k in KINDS},
            "hard": {k: _opt_n(oid, k, (HARD_METHOD,)) for k in KINDS},
            "downstream_equal_cstar": _down_n(oid, campaign),
            "downstream_policy": _policy_n(oid, campaign),
            "legacy_paired_v1_ignored": _exists(oid, "results", "RAL_E02_paired_G20", "e02_run_meta.json"),
        }
    nova2_summary = summary_path("nova2", campaign)
    nova2 = json.loads(nova2_summary.read_text()) if nova2_summary.is_file() else {}
    optimization_complete = all(
        rows[oid]["soft_obj"] >= _opt_expected(oid, "refinement", len(SOFT_OBJECTIVES))
        and all(rows[oid]["main"][kind] >= _opt_expected(oid, kind, 1) for kind in KINDS)
        for oid in OBJECT_IDS
    )
    hard_complete = all(
        all(rows[oid]["hard"][kind] >= _opt_expected(oid, kind, 1) for kind in KINDS)
        for oid in OBJECT_IDS
    )
    downstream_complete = all(
        rows[oid]["downstream_equal_cstar"] > 0
        and rows[oid]["downstream_policy"] >= _policy_expected(oid)
        for oid in OBJECT_IDS
    )
    report = with_prior({
        "summary_version": SUMMARY_VERSION,
        "protocol": campaign,
        "objects": rows,
        "e02_rank": summary_path("e02_rank_summary", campaign).is_file(),
        "e02_paper_rank": summary_path("e02_paper_rank_summary", campaign).is_file(),
        "jsum": summary_path("e02_table_summary", campaign).is_file(),
        "optimization": _summary_current("optimization", campaign) and optimization_complete,
        "deviation": _summary_current("deviation_budget", campaign) and optimization_complete,
        "time_r0": _summary_current("time_r0", campaign) and hard_complete,
        "downstream": _summary_current("downstream", campaign) and downstream_complete,
        "summary": _summary_current("summary", campaign),
        "nova2_tasks": all(
            (nova2_dir(campaign) / f"{oid}_tasks.json").is_file()
            for oid in ("bottle", "bunny", "pitcher")
        ),
        "nova2_complete": bool(nova2.get("objects")) and all(
            bool(v.get("complete")) for v in (nova2.get("objects") or {}).values()
        ),
        "reads_only_flat_v1": True,
        "automated_complete": optimization_complete and hard_complete and downstream_complete,
    })
    dest = summary_path("completeness", campaign)
    write_json_atomic(dest, report)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
