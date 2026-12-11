"""Export/split/train/calibrate FA and GO EBMs into paired_v1 dirs."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from new_experiment.paths import DRAG_PROJECT_ROOT
from new_experiment.ral_v2.atomic_io import write_json_atomic
from new_experiment.ral_v2.gate_ebm_collection import gate_one
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT
from new_experiment.ral_v2.hash_utils import file_sha1
from new_experiment.ral_v2.train_object_ebm import run, train_object
from new_experiment.ral_v2.write_ebm_train_yaml import write_yaml


def _done(root: Path) -> bool:
    done = (root / "checkpoints" / "best.pt").is_file() and (root / "calibration_report.json").is_file()
    if done:
        import torch
        from experiment.ik_branch import require_branch_convention
        ckpt = torch.load(root / "checkpoints/best.pt", map_location="cpu", weights_only=False)
        require_branch_convention(ckpt, str(root))
    return done


def _gate_npz(root: Path) -> dict:
    z = np.load(root / "all.npz")
    from experiment.ik_branch import require_branch_convention
    require_branch_convention(z, str(root))
    lab = z["labels"]
    if lab.shape[1:] != (40, 8):
        raise ValueError(f"{root}: labels {lab.shape} != [N,40,8]")
    return {"n": int(lab.shape[0]), "labels": list(lab.shape)}


def train_one(object_id: str, collection_root: Path | None = None) -> dict:
    col = Path(collection_root) if collection_root else RAL_V2_ROOT / object_id / "collection_100k"
    g = gate_one(object_id)
    if not g["ok"]:
        raise RuntimeError(f"{object_id} collection gate failed: {g['reason']}")
    fa = RAL_V2_ROOT / object_id / "ebm_100k_paired_v1"
    go = RAL_V2_ROOT / object_id / "ebm_100k_paired_v1_grasp_only"
    write_yaml(object_id, fa, f"paired_v1_{object_id}_fa")
    write_yaml(object_id, go, f"paired_v1_{object_id}_go", grasp_only=True)
    if not _done(fa):
        print("fa", train_object(object_id, col, fa))
    else:
        print("fa skip", fa)
    _gate_npz(fa)
    go.mkdir(parents=True, exist_ok=True)
    for name in ("train.npz", "val.npz", "cal.npz", "test.npz", "split_manifest.json"):
        src, dst = fa / name, go / name
        if src.is_file() and not dst.exists():
            dst.symlink_to(src.resolve())
    if not _done(go):
        run([
            sys.executable, str(DRAG_PROJECT_ROOT / "family_aware_ebm/train.py"),
            "--config", str(go / "train.yaml"), "--no_wandb",
        ])
        run([
            sys.executable, str(DRAG_PROJECT_ROOT / "family_aware_ebm/calibrate.py"),
            "--checkpoint", str(go / "checkpoints" / "best.pt"),
            "--val", str(go / "cal.npz"),
            "--split_manifest", str(go / "split_manifest.json"),
            "--out_report", str(go / "calibration_report.json"),
            "--attach_to_checkpoint", "--device", "cuda",
        ])
    report = {
        "object_id": object_id,
        "collection_ok": True,
        "fa": str(fa / "checkpoints" / "best.pt"),
        "go": str(go / "checkpoints" / "best.pt"),
        "fa_sha1": file_sha1(fa / "checkpoints" / "best.pt"),
        "go_sha1": file_sha1(go / "checkpoints" / "best.pt"),
        "labels": _gate_npz(fa),
        "split_hash": file_sha1(fa / "split_manifest.json"),
    }
    write_json_atomic(fa / "ebm_100k_gate.json", report)
    yml = DRAG_PROJECT_ROOT / "new_experiment" / "configs" / f"experiment_ral_v2_{object_id}.yaml"
    text = yml.read_text()
    text = text.replace(f"ral_v2/{object_id}/ebm_100k/", f"ral_v2/{object_id}/ebm_100k_paired_v1/")
    text = text.replace(
        f"ral_v2/{object_id}/ebm_100k_grasp_only/",
        f"ral_v2/{object_id}/ebm_100k_paired_v1_grasp_only/",
    )
    yml.write_text(text)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--object-id", required=True)
    ap.add_argument("--collection-root", default="")
    args = ap.parse_args()
    print(train_one(args.object_id, Path(args.collection_root) if args.collection_root else None))


if __name__ == "__main__":
    main()
