"""Build nested FPS40 -> FPS120 -> FPS160 from a raw grasp pool (mug/pitcher)."""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

from new_experiment.ral_v2.build_nested_fps120 import SOURCES as S120, _feat_row, _fps_feats, _load, build_one as build120
from new_experiment.ral_v2.build_nested_fps160 import SOURCES as S160, build_one as build160
from wrs.grasping.grasp import GraspCollection


def build_fps40(object_id: str, *, seed: int = 0) -> Path:
    cfg = S120[object_id]
    out = Path(cfg["fps40"])
    if out.is_file() and len(_load(out)._grasp_list) == 40:
        print(f"[skip] {object_id} fps40 exists: {out}")
        return out
    pool_gc = _load(cfg["pool"])
    pool = list(pool_gc._grasp_list)
    idx = _fps_feats(pool, k=40, seed=seed)
    grasps = [pool[int(i)] for i in idx]
    gc = GraspCollection(
        end_effector=getattr(pool_gc, "end_effector", None),
        grasp_list=grasps,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    gc.save_to_disk(str(out))
    print(f"[ok] {object_id} fps40 -> {out} (from pool={len(pool)})")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--objects", nargs="+", default=["mug", "pitcher"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    for oid in args.objects:
        build_fps40(oid, seed=args.seed)
        r120 = build120(oid, seed=args.seed)
        print(f"[ok] {oid} fps120 -> {r120['out']}")
        r160 = build160(oid, seed=args.seed)
        print(f"[ok] {oid} fps160 -> {r160['out']} (pool={r160['pool_n']})")
        # sanity: prefixes nest
        f40 = [ _feat_row(g) for g in _load(S120[oid]["fps40"])._grasp_list ]
        f160 = [ _feat_row(g) for g in _load(S160[oid]["out"])._grasp_list ]
        import numpy as np
        assert np.array_equal(np.stack(f160[:40]), np.stack(f40))
        print(f"[ok] {oid} nesting G40 subset G160")


if __name__ == "__main__":
    main()
