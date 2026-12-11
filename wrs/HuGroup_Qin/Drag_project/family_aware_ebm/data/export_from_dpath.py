"""Export D_path records to dense pose-domain npz for family-aware EBM training.

Design (matches the paper's mode-wise feasible-domain EBM):
- No IK is solved here; all IK/family data are read from precomputed D_path.
- Granularity: one sample per object pose (one D_path record = one pose p).
- Labels: labels[pose_idx, grasp_idx, beta]
  = 1 if grasp `grasp_idx` admits a collision-free IK solution whose IK-family
    equals `beta` at pose p (i.e. beta in Q0_family of that grasp).
  = 0 otherwise (no IK in that family, including grasps with empty Q0).
- Output: dense npz with keys p, grasps, labels, has_positive.
- p is SE(3): pos3 + rot6d (9-D), to distinguish different stable placements.
- The label is a single-pose mode feasibility; fixed-grasp joint continuity,
  regrasp compatibility, and full-path feasibility remain in Full-DP.

Usage:
    python export_from_dpath.py --dpath bottle_dpath.pkl \\
        --grasp_pkl bottle_grasp.pickle \\
        --out all_family_aware.npz \\
        [--data_range 0]
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

_REPO_ROOT = Path(__file__).resolve().parents[5]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
_DRAG_ROOT = Path(__file__).resolve().parents[2]
if str(_DRAG_ROOT) not in sys.path:
    sys.path.insert(0, str(_DRAG_ROOT))

from data_collection.d_path_pickle import iter_d_path_records
from experiment.ik_branch import BRANCH_CONVENTION, BRANCH_POLICY, require_branch_convention

from experiment.branch_supervision import SUPERVISION_POLICY, regular_root_supervision

N_FAMILY = 8


# ---------------------------------------------------------------------------
# Grasp / pose feature extraction
# ---------------------------------------------------------------------------

def _rotmat_to_6d(rotmat: np.ndarray) -> np.ndarray:
    """First two columns of rotation matrix -> 6D."""
    return rotmat[:, :2].flatten().astype(np.float32)


def _object_pose_se3(record: dict) -> np.ndarray:
    """Object pose as SE(3): pos3 + rot6d -> (9,)."""
    pos = np.asarray(record["p0_pos"], dtype=np.float32).flatten()[:3]
    rotmat = np.asarray(record["p0_rotmat"], dtype=np.float32).reshape(3, 3)
    return np.concatenate([pos, _rotmat_to_6d(rotmat)]).astype(np.float32)


def _load_grasp_features(grasp_pkl_path: str) -> np.ndarray:
    """Return (num_grasps, G) feature array: pos3 + rot6d + ee1."""
    with open(grasp_pkl_path, "rb") as f:
        candidates = pickle.load(f)
    if hasattr(candidates, "_grasp_list"):
        candidates = candidates._grasp_list
    feats = []
    for g in candidates:
        pos = np.array(g.ac_pos, dtype=np.float32).flatten()
        rot6d = _rotmat_to_6d(np.array(g.ac_rotmat, dtype=np.float32))
        ee = np.array([float(g.ee_values)], dtype=np.float32)
        feats.append(np.concatenate([pos, rot6d, ee]))
    return np.stack(feats, axis=0).astype(np.float32)  # (K, G=10)


# ---------------------------------------------------------------------------
# Pose-domain label extraction
# ---------------------------------------------------------------------------

def _record_pose_labels(record: dict, K: int) -> np.ndarray:
    """Build labels of shape (K, N_FAMILY) for one pose record.

    labels[k, beta] = 1 iff grasp k has an IK solution in family beta at this pose.
    """
    require_branch_convention(record.get("meta", {}), "D_path record")
    if record.get("meta", {}).get("diagnostic_only", False):
        raise ValueError("Diagnostic relabel output is not an approved training-label collection")
    labels, known = _record_supervision(record, K)
    if not known.all():
        raise ValueError("Undefined branch labels require masked supervision via _record_supervision/export")
    return labels


def _record_supervision(record: dict, K: int):
    require_branch_convention(record.get("meta", {}), "D_path record")
    if record.get("meta", {}).get("diagnostic_only", False):
        raise ValueError("Diagnostic relabel output cannot be used for training")
    labels = np.zeros((K, N_FAMILY), dtype=bool)
    known = np.ones_like(labels)
    for gid, gentry in record.get("grasps", {}).items():
        gid_int = int(gid)
        if not 0 <= gid_int < K:
            continue
        if "Q0" in gentry:
            labels[gid_int], known[gid_int], _ = regular_root_supervision(gentry["Q0"])
        else:
            fam = np.asarray(gentry.get("Q0_family", []), dtype=np.int64).flatten()
            labels[gid_int, fam[(fam >= 0) & (fam < N_FAMILY)]] = True
        if gentry.get("Q0_branch_unknown", False):
            known[gid_int] = labels[gid_int]
    return labels, known



# ---------------------------------------------------------------------------
# Main export logic
# ---------------------------------------------------------------------------

def export(
    dpath_pkl: str,
    grasp_pkl: str,
    out_npz: str,
    data_range: int = 0,
    drop_all_negative: bool = False,
):
    grasp_feats = _load_grasp_features(grasp_pkl)
    K = len(grasp_feats)

    all_p, all_labels, all_has_positive, all_known = [], [], [], []
    n_records = 0
    n_pos_poses = 0
    n_degenerate = 0

    records = iter_d_path_records(dpath_pkl)
    total = data_range if data_range > 0 else None
    for record in tqdm(records, total=total, desc="export pose-domain", unit="pose"):
        if data_range > 0 and n_records >= data_range:
            break
        n_records += 1

        require_branch_convention(record.get("meta", {}), dpath_pkl)
        pose = _object_pose_se3(record)
        labels, known = _record_supervision(record, K)
        n_degenerate += int(not known.all())
        has_positive = bool(labels.any())
        if drop_all_negative and not has_positive and known.all():
            continue

        all_p.append(pose)
        all_labels.append(labels)
        all_known.append(known)
        all_has_positive.append(has_positive)
        n_pos_poses += int(has_positive)

    if len(all_p) == 0:
        raise RuntimeError("No pose samples exported. Check D_path format and filters.")

    p_arr = np.stack(all_p, axis=0).astype(np.float32)             # (N,9)
    labels_arr = np.stack(all_labels, axis=0).astype(bool)         # (N,K,B)
    has_positive_arr = np.asarray(all_has_positive, dtype=bool)

    np.savez(
        out_npz,
        p=p_arr,
        grasps=grasp_feats,
        labels=labels_arr,
        has_positive=has_positive_arr,
        label_mask=np.stack(all_known),
        supervision_policy=np.array(SUPERVISION_POLICY),
        branch_convention=np.array(BRANCH_CONVENTION),
        branch_policy=np.array(BRANCH_POLICY),
    )
    n_pos_modes = int(labels_arr.sum())
    n_valid = int(labels_arr.size)
    print(
        f"Exported {p_arr.shape[0]} poses, {K} grasps, {N_FAMILY} families -> {out_npz}\n"
        f"  retained poses with masked branch negatives: {n_degenerate}\n"
        f"  positive poses: {int(has_positive_arr.sum())}/{p_arr.shape[0]}\n"
        f"  positive modes: {n_pos_modes}/{n_valid} ({100.0 * n_pos_modes / max(n_valid, 1):.2f}%)"
    )


def main():
    parser = argparse.ArgumentParser(description="Export D_path to dense pose-domain npz")
    parser.add_argument("--dpath", required=True, help="D_path pickle path")
    parser.add_argument("--grasp_pkl", required=True, help="Grasp pickle path")
    parser.add_argument("--out", required=True, help="Output npz path")
    parser.add_argument("--data_range", type=int, default=0, help="Max records (0=all)")
    parser.add_argument("--drop_all_negative", action="store_true",
                        help="Drop poses where no grasp-family mode is feasible")
    args = parser.parse_args()

    export(
        dpath_pkl=args.dpath,
        grasp_pkl=args.grasp_pkl,
        out_npz=args.out,
        data_range=args.data_range,
        drop_all_negative=args.drop_all_negative,
    )


if __name__ == "__main__":
    main()
