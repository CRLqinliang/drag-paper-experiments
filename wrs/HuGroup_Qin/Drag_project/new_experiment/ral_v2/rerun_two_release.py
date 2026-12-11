"""Isolated, resumable correction of Fig. 8(b,c)'s two-release outcomes.

Freeze existing task/selection records. Replan only evaluations that actually
entered the broken two-release branch. Other outcomes remain byte-for-byte
identical. Original experiment files are never overwritten.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing as mp
import shutil
import socket
import time
from pathlib import Path

import numpy as np

from new_experiment.ral_v2 import supplement_connectivity as old

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "ral_v2/two_release_recheck_20261123"
PREVIOUS = ROOT / "ral_v2/connectivity_supplement_20261123"
SOURCE_FILES = (
    "new_experiment/experiments/e08_downstream_robot/run.py",
    "new_experiment/core/release_planner.py",
    "new_experiment/core/cstar2_skeletons.py",
    "new_experiment/core/cstar1_skeletons.py",
    "new_experiment/core/repair_v2.py",
    "new_experiment/ral_v2/supplement_connectivity.py",
    "new_experiment/ral_v2/rerun_two_release.py",
)
POLICIES = {"fixed_mode": "Fix", "path_only": "ESDP-Stay", "hybrid": "ESDP-Both"}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_hashes():
    return {name: sha(ROOT / name) for name in SOURCE_FILES}


def load_manifest():
    m = json.loads((OUT / "manifest.json").read_text())
    expected = m["manifest_hash"]
    if old.digest({k: v for k, v in m.items() if k != "manifest_hash"}) != expected:
        raise RuntimeError("correction manifest changed")
    if source_hashes() != m["source_sha256"]:
        raise RuntimeError("source differs from frozen correction manifest")
    return m


def prepare():
    from new_experiment.ral_v2.campaign import opt_dir, policy_opt_dir
    from new_experiment.ral_v2.run_full_plan_paired import _load_tau_star

    if (OUT / "manifest.json").exists():
        m = load_manifest()
        print("Already frozen:", len(m["jobs"]), "jobs", flush=True)
        return
    baseline = json.loads((OUT / "source_before/downstream_summary.json").read_text())
    previous = json.loads((PREVIOUS / "manifest.json").read_text())
    jobs, policies, origins = [], {}, {}
    for oid in old.OBJECTS:
        camp = "paired_flat_v1_famgap" if oid in ("long_bench", "big_box") else "paired_flat_v1"
        source = ROOT / "ral_v2" / oid / "results" / baseline["panel_b"][oid]["source"] / "full_plan_policies.jsonl"
        rows = old.rows(source)
        assert len(rows) == len({r["key"] for r in rows}) == 120
        policies[oid] = rows
        origins[str(source.relative_to(ROOT))] = sha(source)
        for policy, label in POLICIES.items():
            rr = [r for r in rows if r["policy"] == policy]
            assert len(rr) == 40
            assert np.isclose(np.mean([bool(r["plan_ok"]) for r in rr]),
                              baseline["panel_b"][oid]["policies"][label]["full_plan_success"])
        for row in rows:
            if row.get("c_star") != 2:
                continue
            tid, policy, kind = row["task_id"], row["policy"], row["straight_type"]
            bank_path = ROOT / "ral_v2" / oid / "paired_straight_bank_v1" / f"{tid}.npz"
            with np.load(bank_path) as bank:
                if policy == "fixed_mode":
                    se2 = bank["se2"]
                else:
                    se2 = _load_tau_star(policy_opt_dir(oid, policy, camp), kind, tid)
                    if se2 is None:
                        se2 = _load_tau_star(opt_dir(oid, "G20", kind, camp), kind, tid)
                    if se2 is None:
                        raise FileNotFoundError(f"missing frozen policy trajectory: {oid}:{row['key']}")
                jid = old.digest(["policy_two_release", oid, row["key"]])[:24]
                inp = OUT / "inputs" / oid / f"{jid}.npz"
                inp.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(inp, se2=se2, pos0=bank["pos0"], rot0=bank["rot0"])
            jobs.append({"job_id": jid, "study": "policy", "object_id": oid,
                         "task_id": tid, "candidate_id": f"policy_{policy}", "policy": policy,
                         "row_key": row["key"], "input": str(inp.relative_to(OUT)),
                         "input_sha256": sha(inp), "expected_c_star": 2, "grasp_subset": "G20",
                         "sequence_budget": 50, "sequence_seed": 0})
    for job in previous["jobs"]:
        if job["study"] != "shortlist":
            continue
        prior_path = PREVIOUS / "planning" / f"{job['job_id']}.json"
        result = json.loads(prior_path.read_text())
        if result["graph_metrics"]["c_star"] == 2:
            jobs.append({**job, "input": f"../{PREVIOUS.name}/{job['input']}",
                         "previous_result_sha256": sha(prior_path)})
    old.save(OUT / "baseline_policies.json", policies)
    m = {
        "protocol": "two_release_segment_fix_v1", "source_sha256": source_hashes(),
        "previous_manifest_hash": previous["manifest_hash"], "previous_policy_sources": origins,
        "baseline_policies_sha256": sha(OUT / "baseline_policies.json"),
        "jobs": jobs, "counts": dict(Counter(j["study"] for j in jobs)),
        "notes": ["Only evaluations entering the two-release branch are rerun.",
                  "All task IDs, shortlisted candidates, random candidate choices and budgets stay fixed.",
                  "Fig.8(b) retains the original sequence permutation seed 0.",
                  "Fig.8(c) retains its original candidate and attempt seeds and permutations.",
                  "Unaffected zero-/one-release outcomes are reused without re-evaluation.",
                  "Timing is diagnostic, not a cross-host speed comparison."],
    }
    m["manifest_hash"] = old.digest(m)
    old.save(OUT / "manifest.json", m)
    print("Frozen", m["counts"], "hash", m["manifest_hash"], flush=True)


def worker(job):
    old.OUT = OUT
    return old.plan_job(job)


def run(args):
    m = load_manifest()
    jobs = [j for j in m["jobs"] if int(j["job_id"], 16) % args.shards == args.shard]
    if args.study:
        jobs = [j for j in jobs if j["study"] == args.study]
    todo = [j for j in jobs if not (OUT / "planning" / f"{j['job_id']}.json").exists()]
    todo.sort(key=lambda j: (j["object_id"], j["study"], j["task_id"]))
    if args.max_jobs:
        todo = todo[:args.max_jobs]
    print("Expected", len(jobs), "pending", len(todo), "workers", args.workers, flush=True)
    errors = 0
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as ex:
        futures = {ex.submit(worker, j): j for j in todo}
        for n, future in enumerate(as_completed(futures), 1):
            job = futures[future]
            try:
                result = future.result()
                result["manifest_hash"] = m["manifest_hash"]
                result["source_sha256"] = m["source_sha256"]
                old.save(OUT / "planning" / f"{job['job_id']}.json", result)
                print(n, "/", len(todo), job["study"], job["object_id"],
                      "success", result["plan_ok"], "rank", result["success_rank"],
                      "C*", result["graph_metrics"]["c_star"],
                      "s", round(result["runtime_s"], 2), flush=True)
            except Exception as exc:
                import traceback
                errors += 1
                old.save(OUT / "errors" / f"{job['job_id']}.json",
                         {"job": job, "error": repr(exc), "traceback": traceback.format_exc()})
                print("ERROR", job["job_id"], repr(exc), flush=True)
            old.save(OUT / f"progress_shard{args.shard}.json", {
                "host": socket.gethostname(), "expected": len(jobs), "errors": errors,
                "completed": sum((OUT / "planning" / f"{j['job_id']}.json").exists() for j in jobs),
                "last_update": time.time(),
            })
    if errors:
        raise SystemExit(1)


def summarize():
    m = load_manifest()
    results = {}
    for job in m["jobs"]:
        p = OUT / "planning" / f"{job['job_id']}.json"
        if not p.exists():
            raise RuntimeError(f"incomplete correction, missing {job['job_id']}")
        r = json.loads(p.read_text())
        if r["manifest_hash"] != m["manifest_hash"]:
            raise RuntimeError("mixed correction manifests")
        results[job["job_id"]] = r
    if sha(OUT / "baseline_policies.json") != m["baseline_policies_sha256"]:
        raise RuntimeError("policy baseline changed")
    policies = json.loads((OUT / "baseline_policies.json").read_text())
    blob = json.loads((OUT / "source_before/downstream_summary.json").read_text())
    replacements = {(j["object_id"], j["row_key"]): results[j["job_id"]]
                    for j in m["jobs"] if j["study"] == "policy"}
    for oid, rows in policies.items():
        for row in rows:
            r = replacements.get((oid, row["key"]))
            if r is None:
                continue
            cs = r["graph_metrics"]["c_star"]
            row.update(plan_ok=r["plan_ok"], full_plan_success=r["plan_ok"],
                       graph_pass=cs is not None, c_star=float("inf") if cs is None else cs,
                       status=r["status"], correction_job_id=r["job_id"],
                       correction_manifest_hash=m["manifest_hash"], n_attempts=len(r["attempts"]))
        for policy, label in POLICIES.items():
            rr = [r for r in rows if r["policy"] == policy]
            block = blob["panel_b"][oid]["policies"][label]
            block.update(n_plan_ok=sum(bool(r["plan_ok"]) for r in rr),
                         n_graph_pass=sum(bool(r["graph_pass"]) for r in rr))
            block.update(full_plan_success=block["n_plan_ok"] / 40,
                         graph_pass=block["n_graph_pass"] / 40)
        blob["panel_b"][oid]["correction_manifest_hash"] = m["manifest_hash"]
    old.save(OUT / "corrected_policies.json", policies)
    old.save(OUT / "downstream_summary_corrected.json", blob)

    # Use the same bootstrap implementation and random draws as the previous
    # complete supplement. The original task manifest denotes task identity,
    # while correction_manifest_hash records the changed planner provenance.
    effective = OUT / "effective_supplement"
    (effective / "planning").mkdir(parents=True, exist_ok=True)
    for name in ("manifest.json", "score_candidate_metrics.json", "hard_search_audit.json",
                 "hard_control_replay.json", "hard_lex_comparison.json"):
        shutil.copy2(PREVIOUS / name, effective / name)
    for source in (PREVIOUS / "planning").glob("*.json"):
        shutil.copy2(source, effective / "planning" / source.name)
    for job in m["jobs"]:
        if job["study"] != "shortlist":
            continue
        r = {**results[job["job_id"]], "manifest_hash": m["previous_manifest_hash"],
             "correction_manifest_hash": m["manifest_hash"]}
        old.save(effective / "planning" / f"{job['job_id']}.json", r)
    old.OUT = effective
    old.summarize()
    previous = json.loads((PREVIOUS / "summary.json").read_text())
    corrected = json.loads((effective / "summary.json").read_text())
    corrected["correction_manifest_hash"] = m["manifest_hash"]
    old.save(effective / "summary.json", corrected)
    macro = lambda s: {label: float(np.mean([b["policies"][label]["full_plan_success"]
                      for b in s["panel_b"].values()])) for label in POLICIES.values()}
    baseline = json.loads((OUT / "source_before/downstream_summary.json").read_text())
    report = {"complete": True, "manifest_hash": m["manifest_hash"],
              "rerun_jobs": len(results), "rerun_by_study": m["counts"],
              "rerun_success_by_study": {s: sum(results[j["job_id"]]["plan_ok"] for j in m["jobs"] if j["study"] == s)
                                         for s in m["counts"]},
              "failure_stages": dict(Counter(a.get("failure_stage") for r in results.values()
                                              for a in r["attempts"] if not a["success"])),
              "panel_b_before": macro(baseline), "panel_b_after": macro(blob),
              "panel_c_before": previous["shortlist"], "panel_c_after": corrected["shortlist"],
              "panel_c_consistent_graph_sensitivity": corrected["shortlist_consistent_graph_sensitivity"],
              "notes": m["notes"]}
    old.save(OUT / "comparison.json", report)
    print(json.dumps({k: report[k] for k in ("rerun_jobs", "rerun_success_by_study", "panel_b_before", "panel_b_after")}, indent=2))
    print("Corrected selection:", json.dumps(corrected["shortlist"]["paired_effects"], indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("prepare", "run", "summarize"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--study", choices=("policy", "shortlist"))
    ap.add_argument("--max-jobs", type=int)
    args = ap.parse_args()
    {"prepare": prepare, "run": lambda: run(args), "summarize": summarize}[args.mode]()


if __name__ == "__main__":
    main()
