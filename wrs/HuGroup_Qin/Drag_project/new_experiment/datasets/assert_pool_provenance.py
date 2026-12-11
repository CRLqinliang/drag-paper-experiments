"""Write/assert common-pool provenance after rescore."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from new_experiment.common.cal_hash import hard_config_hash, scores_config_hash, stable_hash
from new_experiment.common.config import load_config
from new_experiment.common.results_io import load_json, load_pool_tasks, write_json_atomic
from new_experiment.paths import NEW_EXPERIMENT_ROOT, ensure_pythonpath


def geometry_hash(tasks: list[dict]) -> str:
    payload = []
    for t in tasks:
        cands = []
        for c in t["candidates"]:
            cands.append({
                "candidate_id": c["candidate_id"],
                "se2": c["se2"],
                "ctrl0": c["ctrl0"],
                "delta": c["delta"],
                "meta": c.get("meta"),
                "mask_path": c.get("mask_path"),
            })
        payload.append({"task_id": t["task_id"], "candidates": cands})
    return stable_hash(payload)


def build_provenance(pool_dir: Path, cfg) -> dict:
    tasks = load_pool_tasks(pool_dir)
    scales = Counter()
    n_cand = 0
    for t in tasks:
        for c in t["candidates"]:
            n_cand += 1
            scales[str((c.get("meta") or {}).get("scale", "none"))] += 1
    sch = scores_config_hash(cfg)
    hch = hard_config_hash(cfg)
    for t in tasks:
        if t.get("scores_config_hash") != sch:
            raise RuntimeError(f"{t['task_id']}: scores_config_hash mismatch")
        if t.get("hard_config_hash") != hch:
            raise RuntimeError(f"{t['task_id']}: hard_config_hash mismatch")
    expected_scales = {"none": 30, "s002": 180, "s004": 180, "s007": 180, "s011": 180, "s016": 180}
    if len(tasks) != 30 or n_cand != 930:
        raise RuntimeError(f"pool size tasks={len(tasks)} cand={n_cand}, want 30/930")
    if dict(scales) != expected_scales:
        raise RuntimeError(f"scale counts {dict(scales)} != {expected_scales}")
    if float(cfg.graph.mu_regrasp) != 1.0 or float(cfg.graph.mu_switch) != 1.0:
        raise RuntimeError("mu must be 1/1")
    prov = {
        "n_tasks": len(tasks),
        "n_candidates": n_cand,
        "scale_counts": dict(scales),
        "geometry_hash": geometry_hash(tasks),
        "scores_config_hash": sch,
        "hard_config_hash": hch,
        "config_hash": cfg.config_hash,
        "mu_regrasp": cfg.graph.mu_regrasp,
        "mu_switch": cfg.graph.mu_switch,
        "task_ids": [t["task_id"] for t in tasks],
    }
    prov["pool_provenance_hash"] = stable_hash({
        "geometry_hash": prov["geometry_hash"],
        "scores_config_hash": sch,
        "hard_config_hash": hch,
    })
    return prov


def _parse():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(NEW_EXPERIMENT_ROOT / "configs" / "experiment_e01_e03.yaml"))
    p.add_argument("--pool-dir", default=None)
    p.add_argument("--write", action="store_true")
    return p.parse_args()


def main():
    ensure_pythonpath()
    args = _parse()
    cfg = load_config(args.config)
    pool_dir = Path(args.pool_dir) if args.pool_dir else NEW_EXPERIMENT_ROOT / "datasets" / "cache" / "common_pool"
    prov = build_provenance(pool_dir, cfg)
    if args.write:
        write_json_atomic(pool_dir / "pool_provenance.json", prov)
    else:
        cur = load_json(pool_dir / "pool_provenance.json") if (pool_dir / "pool_provenance.json").is_file() else None
        if cur != prov:
            raise RuntimeError("pool_provenance.json mismatch or missing")
    print(f"[pool-prov] ok hash={prov['pool_provenance_hash']} n={prov['n_candidates']}", flush=True)


if __name__ == "__main__":
    main()
