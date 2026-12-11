"""Wall-boundary poses for long_bench, same design as the big_box sharp set.

60k poses in [-20, +20] mm (half in [-5, +5] mm) plus 5k matched groups.
Does not train. Writes the labeled pickle and the npz splits.
"""
import pickle
import sys
from multiprocessing import get_context

import numpy as np

from new_experiment.ral_v2 import collect_bx_wall_band as band
from new_experiment.ral_v2 import collect_bx_wall_sharp as sharp

ROOT = band.ROOT.parent / "long_bench"
SRC = ROOT / "ebm_100k_g20_dense"
OUT = ROOT / "ebm_wallsharp_v1"
PKL = ROOT / "collection_wall_sharp" / "sharp.pkl"
MESH = "/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/objects/meshes/long_bench.stl"
GRASP = "/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Shared_grasp_project/grasps/Long_bench/long_bench_grasp_fps_20.pickle"
SEED = 707
N_CORE = 30000
N_BAND = 30000
N_GROUPS = 5000
OFFSETS = sharp.OFFSETS
WORKERS = 8
Z_MASS = {0.0: 48, 0.1: 60, 0.45: 32}


def _stable_p():
    band._init(MESH, GRASP)
    zs = [round(float(p[2]), 3) for p, _ in band._W["fs"]]
    print("stable z", zs, flush=True)
    groups = {}
    for i, z in enumerate(zs):
        groups.setdefault(z, []).append(i)
    w = np.zeros(len(zs))
    for z, idxs in groups.items():
        mass = Z_MASS.get(z, 1.0)
        for i in idxs:
            w[i] = mass / len(idxs)
    return w / w.sum()


def _jobs(stable_p):
    rng = np.random.default_rng(SEED)
    out = []

    def one(d):
        return (int(rng.choice(len(stable_p), p=stable_p)),
                float(rng.uniform(*band.X_RANGE)),
                float(rng.uniform(0.0, 2.0 * np.pi)), float(d))

    for _ in range(N_CORE):
        out.append(one(rng.uniform(-0.005, 0.005)))
    for _ in range(N_BAND // 2):
        out.append(one(rng.uniform(-0.020, -0.005)))
        out.append(one(rng.uniform(0.005, 0.020)))
    for _ in range(N_GROUPS):
        base = one(0.0)[:3]
        for d in OFFSETS:
            out.append((*base, float(d)))
    return out


def collect():
    rows = []
    jobs = _jobs(_stable_p())
    with get_context("spawn").Pool(WORKERS, initializer=band._init, initargs=(MESH, GRASP)) as pool:
        for i, r in enumerate(pool.imap(band._work, jobs, chunksize=64)):
            if r is not None:
                rows.append(r)
            if (i + 1) % 5000 == 0:
                print(f"done {i + 1} kept {len(rows)}", flush=True)
    PKL.parent.mkdir(parents=True, exist_ok=True)
    with PKL.open("wb") as f:
        pickle.dump(rows, f)
    print(f"wrote {PKL} n={len(rows)}", flush=True)
    return rows


def write_splits(rows):
    sharp.SRC = SRC
    sharp.OUT = OUT
    sharp.SEED = SEED
    sharp.write_splits(rows, init=lambda: band._init(MESH, GRASP))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "rebuild":
        with PKL.open("rb") as f:
            write_splits(pickle.load(f))
    else:
        write_splits(collect())
