"""Build nested FPS160: keep existing FPS120 prefix, FPS-fill +40 from leftover pool."""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np

from new_experiment.paths import DRAG_PROJECT_ROOT
from new_experiment.ral_v2.build_nested_fps120 import SOURCES as SOURCES120, _feat_row, _fps_feats, _load
from wrs.grasping.grasp import GraspCollection

_HU = DRAG_PROJECT_ROOT.parent
_GRASP = _HU / "Shared_grasp_project" / "grasps"

SOURCES = {
    "bottle": {
        "fps120": _GRASP / "Bottle" / "bottle_grasp_fps_120.pickle",
        "pool": _GRASP / "Bottle" / "bottle_grasp_352.pickle",
        "out": _GRASP / "Bottle" / "bottle_grasp_fps_160.pickle",
    },
    "bunny": {
        "fps120": _GRASP / "Bunny" / "bunny_grasp_fps_120.pickle",
        "pool": _GRASP / "Bunny" / "bunny_grasp_252.pickle",
        "out": _GRASP / "Bunny" / "bunny_grasp_fps_160.pickle",
    },
    "big_screwer": {
        "fps120": _GRASP / "Big_screwer" / "big_screwer_grasp_fps_120.pickle",
        "pool": _GRASP / "Big_screwer" / "big_screwer_grasp_236.pickle",
        "out": _GRASP / "Big_screwer" / "big_screwer_grasp_fps_160.pickle",
    },
    "mug": {
        "fps120": _GRASP / "Mug" / "mug_grasp_fps_120.pickle",
        "pool": _GRASP / "Mug" / "mug_grasp_195.pickle",
        "out": _GRASP / "Mug" / "mug_grasp_fps_160.pickle",
    },
    "pitcher": {
        "fps120": _GRASP / "Pitcher" / "pitcher_grasp_fps_120.pickle",
        "pool": _GRASP / "Pitcher" / "pitcher_grasp_188.pickle",
        "out": _GRASP / "Pitcher" / "pitcher_grasp_fps_160.pickle",
    },
}


def build_one(object_id: str, *, seed: int = 0, k_total: int = 160) -> dict:
    cfg = SOURCES[object_id]
    fps120_gc = _load(cfg["fps120"])
    pool_gc = _load(cfg["pool"])
    keep = list(fps120_gc._grasp_list)
    if len(keep) != 120:
        raise ValueError(f"{object_id}: fps120 has {len(keep)} grasps")
    pool = list(pool_gc._grasp_list)
    keep_feat = np.stack([_feat_row(g) for g in keep])
    pool_feat = np.stack([_feat_row(g) for g in pool])

    keep_pool_idx = []
    for row in keep_feat:
        d = np.linalg.norm(pool_feat - row[None], axis=1)
        j = int(np.argmin(d))
        if d[j] > 1e-12:
            raise ValueError(f"{object_id}: fps120 grasp not found in pool (dist={d[j]})")
        keep_pool_idx.append(j)
    if len(set(keep_pool_idx)) != 120:
        raise ValueError(f"{object_id}: duplicate fps120 matches in pool")

    leftover_idx = [i for i in range(len(pool)) if i not in set(keep_pool_idx)]
    need = int(k_total) - 120
    if need > len(leftover_idx):
        raise ValueError(f"{object_id}: need {need} more, only {len(leftover_idx)} leftover")
    leftover = [pool[i] for i in leftover_idx]
    extra_local = _fps_feats(leftover, k=need, seed=seed)
    extra = [leftover[int(i)] for i in extra_local]
    master = keep + extra

    master_feat = np.stack([_feat_row(g) for g in master])
    if not np.array_equal(master_feat[:120], keep_feat):
        raise AssertionError(f"{object_id}: prefix != existing fps120")
    # also keep fps40 nesting via SOURCES120
    fps40 = list(_load(SOURCES120[object_id]["fps40"])._grasp_list)
    fps40_feat = np.stack([_feat_row(g) for g in fps40])
    if not np.array_equal(master_feat[:40], fps40_feat):
        raise AssertionError(f"{object_id}: G160[:40] != fps40")

    out_gc = GraspCollection(
        end_effector=getattr(fps120_gc, "end_effector", None) or getattr(pool_gc, "end_effector", None),
        grasp_list=master,
    )
    cfg["out"].parent.mkdir(parents=True, exist_ok=True)
    out_gc.save_to_disk(str(cfg["out"]))
    return {
        "object_id": object_id,
        "pool_n": len(pool),
        "out": str(cfg["out"]),
        "prefix_equals_fps120": True,
        "prefix_equals_fps40": True,
        "extra_pool_indices": [int(leftover_idx[int(i)]) for i in extra_local],
    }


def main() -> None:
    reports = {}
    for oid in SOURCES:
        r = build_one(oid)
        reports[oid] = r
        print(f"[ok] {oid}: nested FPS160 -> {r['out']} (pool={r['pool_n']})")
    meta = DRAG_PROJECT_ROOT / "ral_v2" / "fps160_nested_manifest.json"
    meta.write_text(json.dumps(reports, indent=2, sort_keys=True) + "\n")
    print("wrote", meta)


if __name__ == "__main__":
    main()
