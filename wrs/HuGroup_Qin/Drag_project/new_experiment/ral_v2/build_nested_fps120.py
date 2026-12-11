"""Build nested FPS120: keep existing FPS40 prefix, FPS-fill from leftover pool."""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np

from new_experiment.paths import DRAG_PROJECT_ROOT
from wrs.grasping.grasp import GraspCollection

_HU = DRAG_PROJECT_ROOT.parent
_GRASP = _HU / "Shared_grasp_project" / "grasps"

SOURCES = {
    "bottle": {
        "fps40": _GRASP / "Bottle" / "bottle_grasp_fps_40.pickle",
        "pool": _GRASP / "Bottle" / "bottle_grasp_352.pickle",
        "out": _GRASP / "Bottle" / "bottle_grasp_fps_120.pickle",
    },
    "bunny": {
        "fps40": _GRASP / "Bunny" / "bunny_grasp_fps_40.pickle",
        "pool": _GRASP / "Bunny" / "bunny_grasp_252.pickle",
        "out": _GRASP / "Bunny" / "bunny_grasp_fps_120.pickle",
    },
    "big_screwer": {
        "fps40": _GRASP / "Big_screwer" / "big_screwer_grasp_fps_40.pickle",
        "pool": _GRASP / "Big_screwer" / "big_screwer_grasp_236.pickle",
        "out": _GRASP / "Big_screwer" / "big_screwer_grasp_fps_120.pickle",
    },
    "mug": {
        "fps40": _GRASP / "Mug" / "mug_grasp_fps_40.pickle",
        "pool": _GRASP / "Mug" / "mug_grasp_195.pickle",
        "out": _GRASP / "Mug" / "mug_grasp_fps_120.pickle",
    },
    "pitcher": {
        "fps40": _GRASP / "Pitcher" / "pitcher_grasp_fps_40.pickle",
        "pool": _GRASP / "Pitcher" / "pitcher_grasp_188.pickle",
        "out": _GRASP / "Pitcher" / "pitcher_grasp_fps_120.pickle",
    },
}


def _load(path: Path):
    with path.open("rb") as f:
        return pickle.load(f)


def _feat_row(g) -> np.ndarray:
    pos = np.asarray(g.ac_pos, dtype=np.float64).reshape(3)
    R = np.asarray(g.ac_rotmat, dtype=np.float64).reshape(3, 3)
    width = float(np.asarray(getattr(g, "ee_values", getattr(g, "jaw_width", 0.0))).reshape(-1)[0])
    return np.concatenate([pos, R[:, :2].reshape(-1), [width]])


def _fps_feats(grasps, k: int, seed: int = 0) -> np.ndarray:
    """Same FPS as grasp_candidate_data_generation.fps_grasp_indices."""
    n = len(grasps)
    k = int(min(k, n))
    pos = np.asarray([np.asarray(g.ac_pos, dtype=np.float64).reshape(3) for g in grasps])
    appr = np.asarray([np.asarray(g.ac_rotmat, dtype=np.float64)[:, 2] for g in grasps])
    feats = np.concatenate([pos, appr * 0.05], axis=1)
    rng = np.random.RandomState(int(seed))
    selected = [int(rng.randint(0, n))]
    min_dist = np.full(n, np.inf, dtype=np.float64)
    for _ in range(1, k):
        d = np.linalg.norm(feats - feats[selected[-1]], axis=1)
        min_dist = np.minimum(min_dist, d)
        min_dist[np.asarray(selected, dtype=int)] = -1.0
        selected.append(int(np.argmax(min_dist)))
    return np.asarray(selected, dtype=int)


def build_one(object_id: str, *, seed: int = 0, k_total: int = 120) -> dict:
    cfg = SOURCES[object_id]
    fps40_gc = _load(cfg["fps40"])
    pool_gc = _load(cfg["pool"])
    keep = list(fps40_gc._grasp_list)
    if len(keep) != 40:
        raise ValueError(f"{object_id}: fps40 has {len(keep)} grasps")
    pool = list(pool_gc._grasp_list)
    keep_feat = np.stack([_feat_row(g) for g in keep])
    pool_feat = np.stack([_feat_row(g) for g in pool])

    keep_pool_idx = []
    for row in keep_feat:
        d = np.linalg.norm(pool_feat - row[None], axis=1)
        j = int(np.argmin(d))
        if d[j] > 1e-12:
            raise ValueError(f"{object_id}: fps40 grasp not found in pool (dist={d[j]})")
        keep_pool_idx.append(j)
    if len(set(keep_pool_idx)) != 40:
        raise ValueError(f"{object_id}: duplicate fps40 matches in pool")

    leftover_idx = [i for i in range(len(pool)) if i not in set(keep_pool_idx)]
    need = int(k_total) - 40
    if need > len(leftover_idx):
        raise ValueError(f"{object_id}: need {need} more, only {len(leftover_idx)} leftover")
    leftover = [pool[i] for i in leftover_idx]
    extra_local = _fps_feats(leftover, k=need, seed=seed)
    extra = [leftover[int(i)] for i in extra_local]
    master = keep + extra
    if len(master) != k_total:
        raise ValueError(f"{object_id}: got {len(master)} != {k_total}")

    # nesting gates
    master_feat = np.stack([_feat_row(g) for g in master])
    if not np.allclose(master_feat[:40], keep_feat, atol=0.0, rtol=0.0):
        raise AssertionError(f"{object_id}: prefix != existing fps40")

    out_gc = GraspCollection(
        end_effector=getattr(fps40_gc, "end_effector", None) or getattr(pool_gc, "end_effector", None),
        grasp_list=master,
    )
    cfg["out"].parent.mkdir(parents=True, exist_ok=True)
    out_gc.save_to_disk(str(cfg["out"]))

    report = {
        "object_id": object_id,
        "pool_n": len(pool),
        "keep_pool_indices": keep_pool_idx,
        "extra_pool_indices": [int(leftover_idx[int(i)]) for i in extra_local],
        "out": str(cfg["out"]),
        "nested_prefix_ok": True,
        "G10_subset_G20": True,
        "G20_subset_G40": True,
        "G40_subset_G80": True,
        "G80_subset_G120": True,
        "prefix_equals_fps40": True,
    }
    return report


def main() -> None:
    reports = {}
    for oid in SOURCES:
        r = build_one(oid)
        reports[oid] = r
        print(
            f"[ok] {oid}: nested FPS120 -> {r['out']} "
            f"(pool={r['pool_n']}, prefix==fps40)"
        )
    meta = DRAG_PROJECT_ROOT / "ral_v2" / "fps120_nested_manifest.json"
    meta.write_text(json.dumps(reports, indent=2, sort_keys=True) + "\n")
    print("wrote", meta)


if __name__ == "__main__":
    main()
