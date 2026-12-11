"""Export+split+train+calibrate one object EBM from chunked collection (wrs/CUDA)."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from new_experiment.paths import DRAG_PROJECT_ROOT, ensure_pythonpath
from new_experiment.ral_v2.export_chunks import merge_chunks
from new_experiment.ral_v2.objects import get_object

ensure_pythonpath()


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=str(DRAG_PROJECT_ROOT))
    if r.returncode != 0:
        raise RuntimeError(f"command failed ({r.returncode}): {' '.join(cmd)}")


def train_object(object_id: str, collection_root: Path, ebm_root: Path) -> Path:
    spec = get_object(object_id)
    ebm_root = Path(ebm_root)
    ebm_root.mkdir(parents=True, exist_ok=True)
    merged = ebm_root / "merged_dpath.pkl"
    all_npz = ebm_root / "all.npz"
    splits = all((ebm_root / n).is_file() for n in ("train.npz", "val.npz", "cal.npz", "test.npz", "split_manifest.json"))
    if all_npz.is_file() and splits:
        import numpy as np
        from experiment.ik_branch import require_branch_convention
        for name in ("all.npz", "train.npz", "val.npz", "cal.npz", "test.npz"):
            with np.load(ebm_root / name, allow_pickle=False) as data:
                require_branch_convention(data, str(ebm_root / name))
    if not (all_npz.is_file() and splits):
        n = merge_chunks(Path(collection_root), merged)
        print(f"merged {n} records")
        run([
            sys.executable, str(DRAG_PROJECT_ROOT / "family_aware_ebm/data/export_from_dpath.py"),
            "--dpath", str(merged),
            "--grasp_pkl", str(spec.grasp_fps40_path),
            "--out", str(all_npz),
        ])
        run([
            sys.executable, str(DRAG_PROJECT_ROOT / "family_aware_ebm/data/split_npz.py"),
            "--input", str(all_npz),
            "--train_out", str(ebm_root / "train.npz"),
            "--val_out", str(ebm_root / "val.npz"),
            "--cal_out", str(ebm_root / "cal.npz"),
            "--test_out", str(ebm_root / "test.npz"),
            "--val_ratio", "0.10", "--cal_ratio", "0.10", "--test_ratio", "0.10",
            "--cell_size_xy", "0.05", "--seed", str(spec.seed),
            "--manifest_out", str(ebm_root / "split_manifest.json"),
        ])
    else:
        print("reuse exported splits", ebm_root)
    train_yaml = ebm_root / "train.yaml"
    if not train_yaml.is_file():
        raise FileNotFoundError(train_yaml)
    run([
        sys.executable, str(DRAG_PROJECT_ROOT / "family_aware_ebm/train.py"),
        "--config", str(train_yaml), "--no_wandb",
    ])
    ckpt = ebm_root / "checkpoints" / "best.pt"
    run([
        sys.executable, str(DRAG_PROJECT_ROOT / "family_aware_ebm/calibrate.py"),
        "--checkpoint", str(ckpt),
        "--val", str(ebm_root / "cal.npz"),
        "--split_manifest", str(ebm_root / "split_manifest.json"),
        "--out_report", str(ebm_root / "calibration_report.json"),
        "--attach_to_checkpoint", "--device", "cuda",
    ])
    return ckpt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--object-id", required=True)
    ap.add_argument("--collection-root", required=True)
    ap.add_argument("--ebm-root", required=True)
    args = ap.parse_args()
    print("wrote", train_object(args.object_id, Path(args.collection_root), Path(args.ebm_root)))


if __name__ == "__main__":
    main()
