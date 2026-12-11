"""Boundary-focused big_box poses on top of the dense set.

60k poses with signed wall distance in [-20, +20] mm (half of them in
[-5, +5] mm, inside and outside balanced) plus 5k matched groups at
d = -10, -5, -2, +2, +5, +10, +20 mm. Labels come from the original
collector. Original negatives embedded more than 20 mm into the wall are
subsampled so they stay under 20% of the new training set. Test split is
the original dense test, copied unchanged.
"""
import pickle
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from new_experiment.ral_v2 import collect_bx_wall_band as band

ROOT = band.ROOT
SRC = ROOT / "ebm_hardneg_t02"
OUT = ROOT / "ebm_wallsharp_v1"
PKL = ROOT / "collection_wall_sharp" / "sharp.pkl"
SEED = 911
N_CORE = 30000
N_BAND = 30000
N_GROUPS = 5000
OFFSETS = (-0.010, -0.005, -0.002, 0.002, 0.005, 0.010, 0.020)
STABLE_P = np.array([0.10, 0.10, 0.15, 0.15, 0.25, 0.25])
DEEP_M = 0.02
DEEP_SHARE = 0.10
WORKERS = 4


def _jobs():
    rng = np.random.default_rng(SEED)
    out = []

    def one(d):
        return (int(rng.choice(len(STABLE_P), p=STABLE_P)),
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
    with get_context("spawn").Pool(WORKERS, initializer=band._init) as pool:
        for i, r in enumerate(pool.imap(band._work, _jobs(), chunksize=64)):
            if r is not None:
                rows.append(r)
            if (i + 1) % 5000 == 0:
                print(f"done {i + 1} kept {len(rows)}", flush=True)
    PKL.parent.mkdir(parents=True, exist_ok=True)
    with PKL.open("wb") as f:
        pickle.dump(rows, f)
    print(f"wrote {PKL} n={len(rows)}", flush=True)
    return rows


def _deep_mask(p_norm, has_pos, mean, std):
    """Negatives whose object is still inside the wall 20 mm back from the pose."""
    hits = band._hits
    raw = np.asarray(p_norm, dtype=np.float64) * std + mean
    deep = np.zeros(len(raw), dtype=bool)
    for i in range(len(raw)):
        if has_pos[i]:
            continue
        pos = raw[i, :3].copy()
        cols = raw[i, 3:].reshape(3, 2)
        normal = np.cross(cols[:, 0], cols[:, 1])
        n = np.linalg.norm(normal)
        if n < 1e-6:
            continue
        rot = np.column_stack([cols, normal / n])
        if not hits(pos, rot):
            continue
        pos[1] -= DEEP_M
        deep[i] = hits(pos, rot)
        if (i + 1) % 20000 == 0:
            print(f"scanned {i + 1}/{len(raw)}", flush=True)
    return deep


def _keep_deep(n_deep, n_other):
    cap = int(DEEP_SHARE / (1.0 - DEEP_SHARE) * n_other)
    return min(n_deep, cap)


def write_splits(rows, init=None):
    src = np.load(SRC / "train.npz")
    mean = np.asarray(src["p_mean"], dtype=np.float32)
    std = np.asarray(src["p_std"], dtype=np.float32)
    p_new = np.stack([
        np.concatenate([np.asarray(pos, dtype=np.float32), np.asarray(rot, dtype=np.float32)[:, :2].flatten()])
        for pos, rot, *_ in rows
    ])
    p_new = (p_new - mean) / std
    labels_new = np.stack([r[4] for r in rows])
    has_new = labels_new.reshape(len(rows), -1).any(1)
    d_new = np.array([r[3] for r in rows])
    band._init() if init is None else init()
    for lo, hi in ((-0.020, -0.005), (-0.005, 0.0), (0.0, 0.005), (0.005, 0.020)):
        m = (d_new >= lo) & (d_new < hi)
        print(f"d [{lo * 1000:+.0f},{hi * 1000:+.0f}) n {m.sum()} pos {has_new[m].mean():.3f}", flush=True)

    order = np.random.default_rng(SEED).permutation(len(rows))
    n10 = len(rows) // 10
    parts = {"val": order[:n10], "cal": order[n10:2 * n10], "train": order[2 * n10:]}
    OUT.mkdir(parents=True, exist_ok=True)
    for name, idx in parts.items():
        old = np.load(SRC / f"{name}.npz")
        deep = _deep_mask(old["p"], old["has_positive"], mean, std)
        n_other = int((~deep).sum()) + len(idx)
        keep_n = _keep_deep(int(deep.sum()), n_other)
        choose = np.flatnonzero(deep)
        rng = np.random.default_rng(SEED)
        drop = set(rng.choice(choose, size=len(choose) - keep_n, replace=False).tolist()) if len(choose) > keep_n else set()
        stay = np.array([i for i in range(len(old["p"])) if i not in drop])
        np.savez(
            OUT / f"{name}.npz",
            p=np.concatenate([old["p"][stay], p_new[idx]]),
            labels=np.concatenate([old["labels"][stay], labels_new[idx]]),
            has_positive=np.concatenate([old["has_positive"][stay], has_new[idx]]),
            grasps=old["grasps"], p_mean=old["p_mean"], p_std=old["p_std"],
            grasp_mean=old["grasp_mean"], grasp_std=old["grasp_std"],
            inputs_normalized=np.asarray(True),
        )
        total = len(stay) + len(idx)
        print(f"{name} old {len(old['p'])} deep {int(deep.sum())} kept {keep_n} plus {len(idx)} -> {total} deep_share {keep_n / total:.3f}", flush=True)
    (OUT / "test.npz").write_bytes((SRC / "test.npz").read_bytes())
    manifest = SRC / "split_manifest.json"
    if manifest.is_file():
        (OUT / "split_manifest.json").write_bytes(manifest.read_bytes())
    (OUT / "train.yaml").write_text(f"""seed: 606

runtime:
  device: "cuda"
  require_gpu: true

wandb:
  enabled: false

data:
  train_path: "{OUT}/train.npz"
  val_path: "{OUT}/val.npz"
  format: "dense"
  batch_size: 256
  num_workers: 0

model:
  variant: "family_aware"
  pose_dim: 9
  grasp_dim: 10
  num_families: 8
  beta_embed_dim: 8
  hidden_dim: 512
  num_layers: 3
  activation: "selu"
  dropout: 0.0

loss:
  h_E: 0.0
  temperature: 0.2
  margin: 1.0
  lambda_rank: 0.1
  lambda_reg: 1.0e-4
  num_pairs_per_pose: 16

optim:
  lr: 1.0e-3
  weight_decay: 0.0
  epochs: 80
  grad_clip_norm: 5.0
  use_cosine_scheduler: true
  use_amp: true

eval:
  topk: [1, 5, 10, 20]

checkpoint:
  save_dir: "{OUT}/checkpoints"
  monitor: "val_auprc"
  mode: "max"
""")
    (OUT / "checkpoints").mkdir(exist_ok=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "rebuild":
        with PKL.open("rb") as f:
            write_splits(pickle.load(f))
    else:
        write_splits(collect())
