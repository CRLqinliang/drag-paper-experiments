"""Build parent-disjoint feasible-anchor candidate pool for gap validation.

Usage:
  cd Drag_project
  PYTHONPATH=. python -m new_experiment.experiments.e02_surrogate_gap_validation.build_pool --chunk 2
"""
from __future__ import annotations

import argparse
import gc
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from new_experiment.common.cal_hash import hard_config_hash, scores_config_hash, stable_hash
from new_experiment.common.config import load_config
from new_experiment.common.endpoint_identity import (
    assert_disjoint_parent_sets,
    endpoint_hash_from_traj,
)
from new_experiment.common.results_io import load_json, write_json, write_json_atomic
from new_experiment.common.workspace_bounds import bounds_hash, bounds_meta, se2_in_bounds
from new_experiment.common.wrs_env import load_wrs_env, task_payload
from new_experiment.datasets.build_common_pool import build_pool_for_task
from new_experiment.datasets.assert_pool_provenance import geometry_hash
from new_experiment.paths import NEW_EXPERIMENT_ROOT, ensure_pythonpath


DEFAULT_POOL = NEW_EXPERIMENT_ROOT / "datasets" / "cache" / "gap_validation_pool"


def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build SoftDP gap-validation pool")
    p.add_argument("--config", default=str(NEW_EXPERIMENT_ROOT / "configs" / "experiment_gap_validation.yaml"))
    p.add_argument("--output", default=str(DEFAULT_POOL))
    p.add_argument("--n-cal", type=int, default=5)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--chunk", type=int, default=2, help="max new tasks this process (0=all)")
    p.add_argument("--write-provenance", action=argparse.BooleanOptionalAction, default=True)
    return p.parse_args()


def select_feasible_anchors(env, *, n_cal: int = 5) -> dict:
    """One deterministic feasible trajectory per endpoint parent."""
    by_parent: dict[str, list[str]] = defaultdict(list)
    for tid in sorted(env.trs_by_id):
        tr = env.trs_by_id[tid]
        if str(tr.get("case_type", "")) != "feasible_trajectory":
            continue
        ph = endpoint_hash_from_traj(tr)
        by_parent[ph].append(tid)
    parents = sorted(by_parent)
    anchors = []
    for ph in parents:
        tid = sorted(by_parent[ph])[0]
        _, _, se2, _, _ = task_payload(env, tid)
        if not se2_in_bounds(np.asarray(se2, dtype=np.float64)):
            continue
        anchors.append({"parent_hash": ph, "task_id": tid, "n_siblings": len(by_parent[ph])})
    if len(anchors) < n_cal + 1:
        raise RuntimeError(f"need >= {n_cal + 1} in-domain parents, got {len(anchors)}")
    cal = anchors[:n_cal]
    test = anchors[n_cal:]
    assert_disjoint_parent_sets(
        ("cal", {a["parent_hash"] for a in cal}),
        ("test", {a["parent_hash"] for a in test}),
    )
    return {
        "n_cal": len(cal),
        "n_test": len(test),
        "calibration": cal,
        "test": test,
        "all_task_ids": [a["task_id"] for a in cal + test],
        "all_parent_hashes": [a["parent_hash"] for a in cal + test],
    }


def _release() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def write_gap_provenance(pool_dir: Path, cfg, split: dict) -> dict:
    tasks = []
    for tid in split["all_task_ids"]:
        p = pool_dir / f"{tid}.json"
        if p.is_file():
            tasks.append(load_json(p))
    sch = scores_config_hash(cfg)
    hch = hard_config_hash(cfg)
    for t in tasks:
        if t.get("scores_config_hash") != sch:
            raise RuntimeError(f"{t['task_id']}: scores_config_hash mismatch")
        if t.get("hard_config_hash") != hch:
            raise RuntimeError(f"{t['task_id']}: hard_config_hash mismatch")
    cal_p = {a["parent_hash"] for a in split["calibration"]}
    test_p = {a["parent_hash"] for a in split["test"]}
    assert_disjoint_parent_sets(("cal", cal_p), ("test", test_p))
    n_cand = sum(int(t["n_candidates"]) for t in tasks)
    n_hp = sum(int(t["n_hard_pass"]) for t in tasks)
    mixed = sum(1 for t in tasks if 0 < int(t["n_hard_pass"]) < int(t["n_candidates"]))
    prov = {
        "protocol": "gap_validation_v1",
        "n_tasks": len(tasks),
        "n_candidates": n_cand,
        "n_hard_pass": n_hp,
        "hard_pass_rate": float(n_hp) / max(n_cand, 1),
        "n_mixed_tasks": mixed,
        "geometry_hash": geometry_hash(tasks),
        "scores_config_hash": sch,
        "hard_config_hash": hch,
        "config_hash": cfg.config_hash,
        "split": {
            "n_cal": split["n_cal"],
            "n_test": split["n_test"],
            "calibration_task_ids": [a["task_id"] for a in split["calibration"]],
            "test_task_ids": [a["task_id"] for a in split["test"]],
            "calibration_parents": [a["parent_hash"] for a in split["calibration"]],
            "test_parents": [a["parent_hash"] for a in split["test"]],
        },
        "task_ids": [t["task_id"] for t in tasks],
        **bounds_meta(),
    }
    prov["pool_provenance_hash"] = stable_hash({
        "geometry_hash": prov["geometry_hash"],
        "scores_config_hash": sch,
        "hard_config_hash": hch,
        "split": prov["split"],
    })
    write_json_atomic(pool_dir / "pool_provenance.json", prov)
    return prov


def main() -> None:
    ensure_pythonpath()
    args = _parse()
    cfg = load_config(args.config)
    seed0 = int(cfg.seed if args.seed is None else args.seed)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    env = load_wrs_env(cfg, need_grasp_only=True)
    split_path = out_dir / "split_manifest.json"
    if args.resume and split_path.is_file():
        split = load_json(split_path)
    else:
        split = select_feasible_anchors(env, n_cal=int(args.n_cal))
        split.update({"seed": seed0, "config_hash": cfg.config_hash, **bounds_meta()})
        write_json(split_path, split)
    print(
        f"[split] cal={split['n_cal']} test={split['n_test']} "
        f"tasks={len(split['all_task_ids'])}",
        flush=True,
    )

    sch = scores_config_hash(cfg)
    hch = hard_config_hash(cfg)
    bh = bounds_hash("ebm")
    tids = list(split["all_task_ids"])
    pending = []
    for i, tid in enumerate(tids):
        p = out_dir / f"{tid}.json"
        if args.resume and p.is_file():
            old = load_json(p)
            # Resume on score/hard/bounds hashes only; full config_hash can
            # differ across Python envs without changing the protocol.
            if (
                old.get("bounds_hash") == bh
                and old.get("scores_config_hash") == sch
                and old.get("hard_config_hash") == hch
                and int(old.get("n_candidates", 0)) > 0
            ):
                continue
            print(f"[recompute] {tid}", flush=True)
        pending.append((i, tid))
    if args.chunk > 0:
        pending = pending[: int(args.chunk)]
    print(f"[plan] pending={len(pending)} chunk={args.chunk}", flush=True)

    max_r = int(cfg.e1.get("max_r", 10))
    max_s = int(cfg.e1.get("max_s", 10))
    for k, (idx, tid) in enumerate(pending):
        print(f"[pool] {tid} ({k+1}/{len(pending)} idx={idx})", flush=True)
        result = build_pool_for_task(
            cfg, env, tid, seed=seed0 + idx, max_r=max_r, max_s=max_s,
        )
        # Stamp score hashes into each candidate for rescore/parity checks.
        for c in result["candidates"]:
            scores = dict(c.get("scores") or {})
            scores["scores_config_hash"] = sch
            c["scores"] = scores
        write_json(out_dir / f"{tid}.json", {
            **result,
            "config_hash": cfg.config_hash,
            "protocol_version": cfg.protocol_version,
            "scores_config_hash": sch,
            "hard_config_hash": hch,
            "parent_hash": next(
                a["parent_hash"] for a in split["calibration"] + split["test"]
                if a["task_id"] == tid
            ),
            "split": (
                "calibration"
                if tid in {a["task_id"] for a in split["calibration"]}
                else "test"
            ),
        })
        _release()

    done = sum(1 for tid in tids if (out_dir / f"{tid}.json").is_file())
    write_json(out_dir / "task_ids.json", {
        "task_ids": tids,
        "n_done": done,
        "config_hash": cfg.config_hash,
        **bounds_meta(),
    })
    if done == len(tids) and args.write_provenance:
        prov = write_gap_provenance(out_dir, cfg, split)
        print(f"[prov] hash={prov['pool_provenance_hash']} n={prov['n_candidates']}", flush=True)
    print(f"[done] {done}/{len(tids)} -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
