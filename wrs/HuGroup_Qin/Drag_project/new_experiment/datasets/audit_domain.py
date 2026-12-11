"""Read-only domain audit: zero-OOB gate for pool / parents / cohorts / results.

Exit code 1 if any OOB waypoint or mixed bounds_hash is found.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from new_experiment.common.results_io import load_json
from new_experiment.common.workspace_bounds import (
    EBM_HARD_BOUNDS,
    bounds_hash,
    oob_summary,
    se2_in_bounds,
)
from new_experiment.paths import NEW_EXPERIMENT_ROOT, ensure_pythonpath


def _scan_se2(se2: Any, *, label: str) -> dict[str, Any]:
    arr = np.asarray(se2, dtype=np.float64)
    s = oob_summary(arr)
    s["label"] = label
    return s


def audit_common_pool(pool_dir: Path, *, expected_tasks: int = 30) -> dict[str, Any]:
    want = bounds_hash("ebm")
    oob_tasks, oob_cands = [], []
    hash_mismatch = []
    n_cand = 0
    xmin, xmax, ymin, ymax = [], [], [], []
    manifest_path = pool_dir / "task_ids.json"
    manifest = load_json(manifest_path) if manifest_path.is_file() else {}
    task_ids = list(manifest.get("task_ids") or [])
    if manifest.get("bounds_hash") != want:
        hash_mismatch.append({"path": str(manifest_path), "bounds_hash": manifest.get("bounds_hash")})
    manifest_config_hash = manifest.get("config_hash")
    duplicate_task_ids = len(task_ids) - len(set(task_ids))
    missing_task_files = [tid for tid in task_ids if not (pool_dir / f"{tid}.json").is_file()]
    known = {f"{tid}.json" for tid in task_ids}
    skip = {"summary.json", "task_ids.json", "pool_provenance.json"}
    extra_task_files = [
        p.name for p in pool_dir.glob("*.json")
        if p.name not in known and p.name not in skip and not p.name.endswith("_summary.json")
    ]
    empty_tasks = []
    for tid in task_ids:
        p = pool_dir / f"{tid}.json"
        if not p.is_file():
            continue
        blob = load_json(p)
        bh = blob.get("bounds_hash")
        if bh != want:
            hash_mismatch.append({"path": str(p), "bounds_hash": bh})
        if blob.get("task_id") != tid:
            hash_mismatch.append({"path": str(p), "task_id": blob.get("task_id")})
        if not manifest_config_hash or blob.get("config_hash") != manifest_config_hash:
            hash_mismatch.append({"path": str(p), "config_hash": blob.get("config_hash")})
        candidates = blob.get("candidates") or []
        if not candidates:
            empty_tasks.append(tid)
        for c in candidates:
            n_cand += 1
            if c.get("bounds_hash") != want:
                hash_mismatch.append({
                    "path": f"{p}:{c.get('candidate_id')}",
                    "bounds_hash": c.get("bounds_hash"),
                })
            s = _scan_se2(c["se2"], label=f"{blob.get('task_id')}:{c.get('candidate_id')}")
            xmin.append(s["x_min"]); xmax.append(s["x_max"])
            ymin.append(s["y_min"]); ymax.append(s["y_max"])
            if s["n_oob"] > 0:
                oob_cands.append(s)
                if blob.get("task_id") not in oob_tasks:
                    oob_tasks.append(blob.get("task_id"))
    return {
        "artifact": "common_pool",
        "n_candidates": n_cand,
        "n_tasks": len(task_ids),
        "expected_tasks": expected_tasks,
        "duplicate_task_ids": duplicate_task_ids,
        "missing_task_files": missing_task_files,
        "extra_task_files": sorted(extra_task_files),
        "empty_tasks": empty_tasks,
        "n_oob_candidates": len(oob_cands),
        "n_oob_tasks": len(oob_tasks),
        "oob_task_ids": oob_tasks[:20],
        "global_x": [min(xmin) if xmin else None, max(xmax) if xmax else None],
        "global_y": [min(ymin) if ymin else None, max(ymax) if ymax else None],
        "hash_mismatch": hash_mismatch,
        "bounds_hash_expected": want,
        "ok": (
            len(task_ids) == expected_tasks
            and duplicate_task_ids == 0
            and not missing_task_files
            and not extra_task_files
            and not empty_tasks
            and len(oob_cands) == 0
            and not hash_mismatch
        ),
    }


def audit_parents(path: Path, *, expected_parents: int = 260) -> dict[str, Any]:
    want = bounds_hash("ebm")
    blob = load_json(path)
    parents = blob.get("parents") or []
    oob, ep_oob = [], []
    hash_mismatch = []
    if blob.get("bounds_hash") != want:
        hash_mismatch.append({"path": str(path), "bounds_hash": blob.get("bounds_hash")})
    xmin, xmax, ymin, ymax = [], [], [], []
    for p in parents:
        s = _scan_se2(p["se2"], label=p.get("trajectory_id") or p.get("parent_id"))
        xmin.append(s["x_min"]); xmax.append(s["x_max"])
        ymin.append(s["y_min"]); ymax.append(s["y_max"])
        if s["n_oob"] > 0:
            oob.append(s)
        if s["endpoint_oob"]:
            ep_oob.append(s["label"])
        mbh = (p.get("meta") or {}).get("bounds_hash")
        if mbh != want:
            hash_mismatch.append({"parent": s["label"], "bounds_hash": mbh})
    parent_ids = [p.get("parent_id") or p.get("trajectory_id") for p in parents]
    duplicate_parent_ids = len(parent_ids) - len(set(parent_ids))
    return {
        "artifact": "opt_parents",
        "n_parents": len(parents),
        "expected_parents": expected_parents,
        "declared_n_parents": blob.get("n_parents"),
        "duplicate_parent_ids": duplicate_parent_ids,
        "n_oob": len(oob),
        "n_endpoint_oob": len(ep_oob),
        "endpoint_oob_ids": ep_oob[:20],
        "global_x": [min(xmin) if xmin else None, max(xmax) if xmax else None],
        "global_y": [min(ymin) if ymin else None, max(ymax) if ymax else None],
        "hash_mismatch": hash_mismatch,
        "bounds_hash_expected": want,
        "ok": (
            len(parents) == expected_parents
            and blob.get("n_parents") == len(parents)
            and duplicate_parent_ids == 0
            and len(oob) == 0
            and not hash_mismatch
        ),
    }


def audit_cohort(path: Path, *, kind: str) -> dict[str, Any]:
    want = bounds_hash("ebm")
    blob = load_json(path)
    hash_mismatch = []
    if blob.get("bounds_hash") != want:
        hash_mismatch.append({"path": str(path), "bounds_hash": blob.get("bounds_hash")})
    oob = []
    keys = ("se2",) if kind == "e04" else ("reference_se2", "known_feasible_se2")
    task_ids = []
    split_parents = {}
    for split in ("calibration", "test"):
        split_parents[split] = set()
        for t in blob.get(split) or []:
            task_ids.append(t.get("task_id"))
            split_parents[split].add(t.get("parent_id"))
            for k in keys:
                if t.get(k) is None:
                    continue
                s = _scan_se2(t[k], label=f"{t.get('task_id')}:{k}")
                if s["n_oob"] > 0:
                    oob.append(s)
    n_cal = len(blob.get("calibration") or [])
    n_test = len(blob.get("test") or [])
    expected_cal = blob.get("n_calibration")
    expected_test = blob.get("n_test")
    missing_provenance = [
        key for key in ("config_hash", "partition_hash", "cohort_hash")
        if not blob.get(key)
    ]
    duplicate_task_ids = len(task_ids) - len(set(task_ids))
    split_overlap = sorted(split_parents["calibration"] & split_parents["test"])
    return {
        "artifact": kind,
        "path": str(path),
        "n_calibration": n_cal,
        "n_test": n_test,
        "expected_calibration": expected_cal,
        "expected_test": expected_test,
        "duplicate_task_ids": duplicate_task_ids,
        "split_parent_overlap": split_overlap,
        "missing_provenance": missing_provenance,
        "n_oob": len(oob),
        "oob_labels": [x["label"] for x in oob[:20]],
        "hash_mismatch": hash_mismatch,
        "bounds_hash_expected": want,
        "ok": (
            isinstance(expected_cal, int)
            and isinstance(expected_test, int)
            and n_cal == expected_cal
            and n_test == expected_test
            and duplicate_task_ids == 0
            and not split_overlap
            and not missing_provenance
            and len(oob) == 0
            and not hash_mismatch
        ),
    }


def audit_cohort_pair(e04_path: Path, e05_path: Path) -> dict[str, Any]:
    e04 = load_json(e04_path)
    e05 = load_json(e05_path)
    slots = {
        "e04_calibration_parents": {t.get("parent_id") for t in e04.get("calibration") or []},
        "e04_test_parents": {t.get("parent_id") for t in e04.get("test") or []},
        "e05_calibration_parents": {t.get("parent_id") for t in e05.get("calibration") or []},
        "e05_test_parents": {t.get("parent_id") for t in e05.get("test") or []},
    }
    overlap = {}
    names = list(slots)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            common = sorted(slots[left] & slots[right])
            if common:
                overlap[f"{left}:{right}"] = common
    same_cohort_hash = bool(e04.get("cohort_hash")) and e04.get("cohort_hash") == e05.get("cohort_hash")
    same_partition_hash = (
        bool(e04.get("partition_hash"))
        and e04.get("partition_hash") == e05.get("partition_hash")
    )
    partition_path = Path(str(e04.get("parent_partition") or ""))
    partition_ok = partition_path.is_file() and str(e05.get("parent_partition")) == str(partition_path)
    partition_mismatch = []
    if partition_ok:
        partition = load_json(partition_path)
        partition_ok = (
            partition.get("bounds_hash") == bounds_hash("ebm")
            and partition.get("partition_hash") == e04.get("partition_hash")
        )
        if partition_ok:
            for key, used in slots.items():
                if used != set(partition.get(key) or []):
                    partition_mismatch.append(key)
    return {
        "artifact": "cohort_pair",
        "parent_overlap": overlap,
        "same_cohort_hash": same_cohort_hash,
        "same_partition_hash": same_partition_hash,
        "partition_ok": partition_ok,
        "partition_mismatch": partition_mismatch,
        "ok": (
            not overlap
            and same_cohort_hash
            and same_partition_hash
            and partition_ok
            and not partition_mismatch
        ),
    }


def audit_result_jsonl(path: Path, *, expected_rows: int | None = None) -> dict[str, Any]:
    want = bounds_hash("ebm")
    oob = []
    hash_mismatch = []
    missing_trajectories = []
    keys = []
    config_hashes, cohort_hashes = set(), set()
    scale_hashes, knob_hashes = set(), set()
    n = 0
    if not path.is_file():
        return {"artifact": str(path), "missing": True, "ok": False}
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            n += 1
            bh = row.get("bounds_hash")
            if bh != want:
                hash_mismatch.append(row.get("task_id"))
            config_hashes.add(row.get("config_hash"))
            cohort_hashes.add(row.get("cohort_hash"))
            scale_hashes.add(row.get("e02_scale_hash"))
            knob_hashes.add(row.get("cal_knobs_hash"))
            keys.append((
                row.get("task_id"), row.get("method"),
                row.get("seed"), row.get("split"),
            ))
            for key in ("initial_se2", "se2", "final_se2"):
                if key not in row or row[key] is None:
                    continue
                s = _scan_se2(row[key], label=f"{row.get('task_id')}:{key}")
                if s["n_oob"] > 0:
                    oob.append(s)
            trajectory_file = row.get("trajectory_file")
            if trajectory_file:
                trajectory_path = path.parent / trajectory_file
                if not trajectory_path.is_file():
                    missing_trajectories.append(str(trajectory_path))
                    continue
                with np.load(trajectory_path) as trajectory:
                    for key in ("initial_se2", "final_se2"):
                        if key not in trajectory:
                            missing_trajectories.append(f"{trajectory_path}:{key}")
                            continue
                        s = _scan_se2(
                            trajectory[key],
                            label=f"{row.get('task_id')}:{row.get('method')}:{key}",
                        )
                        if s["n_oob"] > 0:
                            oob.append(s)
            else:
                missing_trajectories.append(f"{path}:{n}:trajectory_file")
    mixed_or_missing = {
        "config_hash": sorted(str(x) for x in config_hashes) if len(config_hashes) != 1 or None in config_hashes else [],
        "cohort_hash": sorted(str(x) for x in cohort_hashes) if len(cohort_hashes) != 1 or None in cohort_hashes else [],
        "e02_scale_hash": sorted(str(x) for x in scale_hashes) if len(scale_hashes) != 1 or None in scale_hashes else [],
        "cal_knobs_hash": sorted(str(x) for x in knob_hashes) if len(knob_hashes) != 1 or None in knob_hashes else [],
    }
    mixed_or_missing = {k: v for k, v in mixed_or_missing.items() if v}
    duplicate_rows = len(keys) - len(set(keys))
    return {
        "artifact": str(path),
        "n_rows": n,
        "expected_rows": expected_rows,
        "duplicate_rows": duplicate_rows,
        "n_oob": len(oob),
        "oob_labels": [x["label"] for x in oob[:20]],
        "hash_mismatch": hash_mismatch[:20],
        "mixed_or_missing_provenance": mixed_or_missing,
        "missing_trajectories": missing_trajectories[:20],
        "ok": (
            n > 0
            and (expected_rows is None or n == expected_rows)
            and duplicate_rows == 0
            and len(oob) == 0
            and not hash_mismatch
            and not mixed_or_missing
            and not missing_trajectories
        ),
    }


def main() -> None:
    ensure_pythonpath()
    p = argparse.ArgumentParser(description="Zero-OOB domain audit")
    p.add_argument("--pool", default=None, help="common_pool dir (omit to skip)")
    p.add_argument("--parents", default=None, help="parents.json (omit to skip)")
    p.add_argument("--e04", default=None, help="feasible_costly.json (omit to skip)")
    p.add_argument("--e05", default=None, help="infeasible_repair.json (omit to skip)")
    p.add_argument("--all-default", action="store_true", help="audit default pool/parents/cohorts")
    p.add_argument("--expected-pool-tasks", type=int, default=30)
    p.add_argument("--expected-parents", type=int, default=260)
    p.add_argument(
        "--results", action="append", default=[],
        help="result JSONL, optionally PATH=EXPECTED_ROWS",
    )
    p.add_argument("--json-out", default=None)
    args = p.parse_args()

    if args.all_default:
        args.pool = args.pool or str(NEW_EXPERIMENT_ROOT / "datasets/cache/common_pool")
        args.parents = args.parents or str(NEW_EXPERIMENT_ROOT / "datasets/cache/opt_parents/parents.json")
        args.e04 = args.e04 or str(NEW_EXPERIMENT_ROOT / "datasets/cache/feasible_costly.json")
        args.e05 = args.e05 or str(NEW_EXPERIMENT_ROOT / "datasets/cache/infeasible_repair.json")

    reports = []
    if args.pool:
        pool = Path(args.pool)
        if pool.is_dir():
            reports.append(audit_common_pool(pool, expected_tasks=args.expected_pool_tasks))
        else:
            reports.append({"artifact": str(pool), "missing": True, "ok": False})
    if args.parents:
        parents = Path(args.parents)
        if parents.is_file():
            reports.append(audit_parents(parents, expected_parents=args.expected_parents))
        else:
            reports.append({"artifact": str(parents), "missing": True, "ok": False})
    if args.e04:
        e04 = Path(args.e04)
        if e04.is_file():
            reports.append(audit_cohort(e04, kind="e04"))
        else:
            reports.append({"artifact": str(e04), "missing": True, "ok": False})
    if args.e05:
        e05 = Path(args.e05)
        if e05.is_file():
            reports.append(audit_cohort(e05, kind="e05"))
        else:
            reports.append({"artifact": str(e05), "missing": True, "ok": False})
    if args.e04 and args.e05 and Path(args.e04).is_file() and Path(args.e05).is_file():
        reports.append(audit_cohort_pair(Path(args.e04), Path(args.e05)))
    for spec in args.results:
        if "=" in spec:
            result_path, expected = spec.rsplit("=", 1)
            reports.append(audit_result_jsonl(Path(result_path), expected_rows=int(expected)))
        else:
            reports.append(audit_result_jsonl(Path(spec)))

    ok = all(r.get("ok") for r in reports) if reports else False
    out = {
        "ok": ok,
        "bounds": EBM_HARD_BOUNDS,
        "bounds_hash": bounds_hash("ebm"),
        "reports": reports,
    }
    text = json.dumps(out, indent=2)
    print(text)
    if args.json_out:
        Path(args.json_out).write_text(text)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
