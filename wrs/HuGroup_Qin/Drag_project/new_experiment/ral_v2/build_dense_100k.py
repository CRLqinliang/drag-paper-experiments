"""Build a 100k pose set with denser grasp-family positives.

Keeps 80k of the richest positive poses from the original and extra
collections, plus 20k negative poses. Does not replace the old EBM files.
"""
import heapq
import pickle
from pathlib import Path

import numpy as np

from data_collection.d_path_pickle import iter_d_path_records
from new_experiment.ral_v2.export_chunks import gated_chunks

ROOT = Path("/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project/ral_v2")
GRASP = Path("/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Shared_grasp_project/grasps")
N = 100_000
N_POS = 80_000
N_NEG_POOL = 40_000

JOBS = {
    "big_box": {
        "seed": 606,
        "grasp": GRASP / "Big_box" / "big_box_grasp_fps_20.pickle",
        "roots": [
            ROOT / "big_box" / "collection_100k_g20",
            ROOT / "big_box" / "collection_g20_pos_extra",
        ],
    },
    "long_bench": {
        "seed": 707,
        "grasp": GRASP / "Long_bench" / "long_bench_grasp_fps_20.pickle",
        "roots": [
            ROOT / "long_bench" / "collection_100k_g20",
            ROOT / "long_bench" / "collection_g20_pos_extra",
        ],
    },
}


def _n_labels(record) -> int:
    total = 0
    for entry in record["grasps"].values():
        fam = entry.get("Q0_family")
        if fam is not None:
            total += len(fam)
    return total


def _select(roots, seed: int):
    rng = np.random.default_rng(seed)
    heap = []
    seq = 0
    neg = []
    n_neg = 0
    n_seen = 0
    for root in roots:
        for pkl in gated_chunks(root):
            for record in iter_d_path_records(pkl):
                n_seen += 1
                n_pos = _n_labels(record)
                if n_pos > 0:
                    seq += 1
                    item = (n_pos, seq, record)
                    if len(heap) < N_POS:
                        heapq.heappush(heap, item)
                    elif n_pos > heap[0][0]:
                        heapq.heapreplace(heap, item)
                else:
                    n_neg += 1
                    if len(neg) < N_NEG_POOL:
                        neg.append(record)
                    else:
                        j = int(rng.integers(0, n_neg))
                        if j < N_NEG_POOL:
                            neg[j] = record
    n_pos_keep = min(N_POS, len(heap))
    n_neg_keep = N - n_pos_keep
    if len(heap) < n_pos_keep or len(neg) < n_neg_keep:
        raise RuntimeError(f"short select pos={len(heap)} neg={len(neg)} seen={n_seen}")
    pos = heapq.nlargest(n_pos_keep, heap)
    chosen = [rec for _, _, rec in pos] + neg[:n_neg_keep]
    rng.shuffle(chosen)
    labels = sum(n for n, _, _ in pos)
    return chosen, labels, n_seen, n_pos_keep, n_neg_keep


def build(object_id: str) -> Path:
    job = JOBS[object_id]
    chosen, labels, n_seen, n_pos_keep, n_neg_keep = _select(job["roots"], job["seed"])
    out = ROOT / object_id / "ebm_100k_g20_dense"
    out.mkdir(parents=True, exist_ok=True)
    dpath = out / "selected_dpath.pkl"
    with dpath.open("wb") as f:
        pickle.dump(chosen, f)
    mode_rate = labels / (N * 20 * 8)
    print(
        f"{object_id} seen={n_seen} kept={len(chosen)} "
        f"pos_poses={n_pos_keep} neg_poses={n_neg_keep} "
        f"pos_labels={labels} mode_rate={mode_rate:.4%}",
        flush=True,
    )
    return dpath


if __name__ == "__main__":
    import sys
    build(sys.argv[1])
