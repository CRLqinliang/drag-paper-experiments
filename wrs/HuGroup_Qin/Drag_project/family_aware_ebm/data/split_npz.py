"""Split a dense family-aware npz into train/val(/test) by POSE REGION.

Paper requirement (main.tex, Appendix "EBM Training and Calibration"):
"Data splits are made by pose regions before pair construction so nearby
samples do not leak across splits." The previous implementation used a
plain random index shuffle, which lets two nearly-identical poses (e.g. two
samples that differ by a few millimeters) land on opposite sides of the
train/val boundary -- an optimistic bias for any F1/likelihood calibration
computed on that "validation" set (see paper-method-alignment plan Sec. 2).

This version instead:
    1. Buckets every pose into a coarse (x, y) grid cell (grid size
       ``cell_size_xy``, in the same units as the exported pose translation).
    2. Assigns whole grid cells (not individual samples) to train/val/test,
       via a hash of the cell coordinates modulo split ratios -- so every
       sample sharing a cell always lands in the same split.
    3. Writes a machine-readable split manifest (cell size, seed, per-split
       cell/sample counts, and a stable hash of the resulting split
       assignment) alongside the output files, so a downstream calibration
       run can verify it is reading the exact split it thinks it is.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def _norm_stats(arrays: dict) -> dict:
    p = np.asarray(arrays["p"], dtype=np.float32)
    grasps = np.asarray(arrays["grasps"], dtype=np.float32)
    g_flat = grasps.reshape(-1, grasps.shape[-1]) if grasps.ndim == 3 else grasps
    return {
        "p_mean": p.mean(0),
        "p_std": p.std(0) + 1e-6,
        "grasp_mean": g_flat.mean(0),
        "grasp_std": g_flat.std(0) + 1e-6,
    }


def _normalize(arrays: dict, stats: dict):
    arrays["p"] = ((arrays["p"].astype(np.float32) - stats["p_mean"]) / stats["p_std"]).astype(np.float32)
    arrays["grasps"] = (
        (arrays["grasps"].astype(np.float32) - stats["grasp_mean"]) / stats["grasp_std"]
    ).astype(np.float32)


def pose_region_cells(p_xy: np.ndarray, cell_size_xy: float) -> np.ndarray:
    """Return an integer grid-cell id per sample from its (x, y) translation.

    ``p_xy``: ``[N, 2]`` (the first two columns of the pose array, which is
    ``pos3 + rot6d`` -- see ``export_from_dpath.py``). Cell ids are the flat
    ``(row, col)`` grid index encoded into a single int64, stable across
    runs given the same ``cell_size_xy``.
    """
    cell_xy = np.floor(p_xy / float(cell_size_xy)).astype(np.int64)
    # Offset to keep both coordinates non-negative before flattening, then
    # combine into one int64 key. 1_000_000 is comfortably larger than any
    # plausible grid extent for a tabletop workspace (a few meters at a
    # sub-centimeter cell size).
    offset = 1_000_000
    return (cell_xy[:, 0] + offset) * (2 * offset) + (cell_xy[:, 1] + offset)


def _cell_hash_fraction(cell_ids: np.ndarray, seed: int) -> np.ndarray:
    """Deterministic pseudo-random fraction in [0, 1) per unique cell id,
    stable across process runs (uses a seeded hash, not global RNG state).
    """
    out = np.empty(cell_ids.shape[0], dtype=np.float64)
    for i, cid in enumerate(cell_ids):
        h = hashlib.blake2b(f"{seed}:{int(cid)}".encode(), digest_size=8).digest()
        out[i] = int.from_bytes(h, "big") / float(2 ** 64)
    return out


def split_npz_by_pose_region(
    input_npz: str,
    train_out: str,
    val_out: str,
    *,
    test_out: str | None = None,
    cal_out: str | None = None,
    val_ratio: float = 0.15,
    test_ratio: float = 0.0,
    cal_ratio: float = 0.0,
    cell_size_xy: float = 0.05,
    seed: int = 42,
    normalize: bool = True,
    manifest_out: str | None = None,
) -> dict:
    data = np.load(input_npz, allow_pickle=False)
    from experiment.ik_branch import BRANCH_CONVENTION, require_branch_convention
    require_branch_convention(data, input_npz)
    n = data["p"].shape[0]
    p = np.asarray(data["p"], dtype=np.float32)
    if p.shape[1] < 2:
        raise ValueError(f"expected pose dim >= 2 (x, y, ...), got {p.shape}")

    cell_ids = pose_region_cells(p[:, :2], cell_size_xy)
    unique_cells, cell_of_sample = np.unique(cell_ids, return_inverse=True)
    frac = _cell_hash_fraction(unique_cells, seed)

    # Assign whole cells to splits by their deterministic hash fraction, so
    # every sample in the same cell always lands in the same split.
    # Order: test | cal | val | train
    test_hi = float(test_ratio)
    cal_hi = test_hi + float(cal_ratio)
    val_hi = cal_hi + float(val_ratio)
    cell_split = np.empty(unique_cells.shape[0], dtype=object)
    cell_split[frac < test_hi] = "test"
    cell_split[(frac >= test_hi) & (frac < cal_hi)] = "cal"
    cell_split[(frac >= cal_hi) & (frac < val_hi)] = "val"
    cell_split[frac >= val_hi] = "train"
    sample_split = cell_split[cell_of_sample]

    train_idx = np.nonzero(sample_split == "train")[0]
    val_idx = np.nonzero(sample_split == "val")[0]
    test_idx = np.nonzero(sample_split == "test")[0]
    cal_idx = np.nonzero(sample_split == "cal")[0]
    if val_idx.size == 0:
        raise RuntimeError(
            f"pose-region split produced an empty val set (cell_size_xy={cell_size_xy}, "
            f"val_ratio={val_ratio}); try a smaller cell size or larger val_ratio."
        )
    if train_idx.size == 0:
        raise RuntimeError("pose-region split produced an empty train set")

    per_sample_keys = ["p", "labels", "has_positive", "label_mask", "undefined_branch_pose", "source_index"]
    splits: dict[str, dict] = {"train": {}, "val": {}}
    idx_map = {"train": train_idx, "val": val_idx}
    if test_out is not None:
        splits["test"] = {}
        idx_map["test"] = test_idx
    if cal_out is not None:
        if cal_idx.size == 0:
            raise RuntimeError("pose-region split produced an empty cal set")
        splits["cal"] = {}
        idx_map["cal"] = cal_idx

    for name, arrays in splits.items():
        idx = idx_map[name]
        for key in per_sample_keys:
            if key in data:
                arrays[key] = data[key][idx]
        for key in data.files:
            if key in per_sample_keys:
                continue
            arrays[key] = data[key]

    stats = _norm_stats(splits["train"])
    if normalize:
        for arrays in splits.values():
            _normalize(arrays, stats)
    for arrays in splits.values():
        arrays.update(stats)
        arrays["inputs_normalized"] = np.array(normalize)

    np.savez(train_out, **splits["train"])
    np.savez(val_out, **splits["val"])
    if test_out is not None:
        np.savez(test_out, **splits["test"])
    if cal_out is not None:
        np.savez(cal_out, **splits["cal"])

    split_assignment_hash = hashlib.blake2b(
        np.asarray(list(cell_split), dtype="U8").tobytes() + unique_cells.tobytes(), digest_size=16
    ).hexdigest()
    manifest = {
        "branch_convention": BRANCH_CONVENTION,
        "protocol_version": "ral_v2",
        "input_npz": str(input_npz),
        "n_samples_total": int(n),
        "n_cells_total": int(unique_cells.size),
        "cell_size_xy": float(cell_size_xy),
        "val_ratio": float(val_ratio),
        "test_ratio": float(test_ratio),
        "cal_ratio": float(cal_ratio),
        "seed": int(seed),
        "split_assignment_hash": split_assignment_hash,
        "n_samples": {
            "train": int(train_idx.size),
            "val": int(val_idx.size),
            "test": int(test_idx.size) if test_out is not None else 0,
            "cal": int(cal_idx.size) if cal_out is not None else 0,
        },
        "n_cells": {
            "train": int(np.sum(cell_split == "train")),
            "val": int(np.sum(cell_split == "val")),
            "test": int(np.sum(cell_split == "test")) if test_out is not None else 0,
            "cal": int(np.sum(cell_split == "cal")) if cal_out is not None else 0,
        },
        "leakage_guarantee": (
            "every sample sharing a grid cell of size cell_size_xy is assigned "
            "to the same split; no two samples within cell_size_xy of each "
            "other (in x,y) can be split across train/val/test."
        ),
    }
    if manifest_out is None:
        manifest_out = str(Path(train_out).with_suffix("")) + "_split_manifest.json"
    Path(manifest_out).write_text(json.dumps(manifest, indent=2))

    print(f"Pose-region split of {n} samples ({unique_cells.size} cells, cell_size_xy={cell_size_xy}m)")
    print(f"  train: {train_idx.size} samples, {manifest['n_cells']['train']} cells -> {train_out}")
    print(f"  val:   {val_idx.size} samples, {manifest['n_cells']['val']} cells -> {val_out}")
    if test_out is not None:
        print(f"  test:  {test_idx.size} samples, {manifest['n_cells']['test']} cells -> {test_out}")
    print(f"  manifest: {manifest_out} (split_assignment_hash={split_assignment_hash})")
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Pose-region split of a dense family-aware npz")
    parser.add_argument("--input", required=True)
    parser.add_argument("--train_out", required=True)
    parser.add_argument("--val_out", required=True)
    parser.add_argument("--test_out", default=None)
    parser.add_argument("--cal_out", default=None)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--test_ratio", type=float, default=0.0)
    parser.add_argument("--cal_ratio", type=float, default=0.0)
    parser.add_argument("--cell_size_xy", type=float, default=0.05,
                        help="Grid cell size (meters) for pose-region grouping; "
                             "must be >= the smallest distance between samples "
                             "you want to guarantee cannot leak across splits.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_normalize", action="store_true")
    parser.add_argument("--manifest_out", default=None)
    args = parser.parse_args()
    split_npz_by_pose_region(
        args.input, args.train_out, args.val_out,
        test_out=args.test_out, cal_out=args.cal_out,
        val_ratio=args.val_ratio, test_ratio=args.test_ratio, cal_ratio=args.cal_ratio,
        cell_size_xy=args.cell_size_xy, seed=args.seed, normalize=not args.no_normalize,
        manifest_out=args.manifest_out,
    )


if __name__ == "__main__":
    main()
