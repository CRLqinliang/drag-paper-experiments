#!/usr/bin/env bash
# Extra positive poses for the new big_box. Appended to train.npz only; val/cal/test stay.
set -euo pipefail
export PYTHONPATH="/home/lqin/Desktop/wrs:/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export MKL_THREADING_LAYER=GNU
export CUDA_VISIBLE_DEVICES=0
ROOT=/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
PY=/home/lqin/miniconda3/envs/wrs/bin/python
EBM="$ROOT/ral_v2/big_box/ebm_100k_g20"
GO="$ROOT/ral_v2/big_box/ebm_100k_g20_grasp_only"
EXTRA="$ROOT/ral_v2/big_box/collection_extra_pos"
GRASP=/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Shared_grasp_project/grasps/Big_box/big_box_grasp_first20.pickle
MESH=/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/objects/meshes/big_box.stl
mkdir -p "$EXTRA"
cd "$ROOT"

echo "======== extra positives $(date -Is) ========"
"$PY" "$ROOT/data_collection/feasiblegrasp4drag_family_aware.py" \
  --total_iterations 400000 \
  --pose_id_offset 1000000 \
  --seed 8606 \
  --grasp_data_path "$GRASP" \
  --save_path "$EXTRA/positives.pkl" \
  --object_mesh_path "$MESH" \
  --lhs_x_min -0.7 --lhs_x_max 0.7 \
  --lhs_y_min 0.1 --lhs_y_max 1.0 \
  --lhs_theta_min 0.0 --lhs_theta_max 6.283185307179586 \
  --family_joints 0,2,4 \
  --gravity_ray_mode ray_start_to_com \
  --max_grasps 20 \
  --positive_only \
  --target_positives 20000 \
  --save_batch 500

echo "======== merge into train $(date -Is) ========"
"$PY" "$ROOT/family_aware_ebm/data/export_from_dpath.py" \
  --dpath "$EXTRA/positives.pkl" --grasp_pkl "$GRASP" --out "$EXTRA/positives.npz"
"$PY" - << 'PY'
import shutil
from pathlib import Path
import numpy as np
ebm = Path("/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project/ral_v2/big_box/ebm_100k_g20")
extra = Path("/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project/ral_v2/big_box/collection_extra_pos/positives.npz")
backup = ebm / "train_uniform.npz"
if not backup.is_file():
    shutil.copy2(ebm / "train.npz", backup)
base = np.load(backup)
add = np.load(extra)
p = ((add["p"].astype(np.float32) - base["p_mean"]) / base["p_std"]).astype(np.float32)
labels = np.concatenate([base["labels"], add["labels"]], axis=0)
has_positive = np.concatenate([base["has_positive"], add["has_positive"]], axis=0)
print("train", base["p"].shape[0], "+", add["p"].shape[0], "->", base["p"].shape[0] + p.shape[0])
print("added positive poses", int(add["has_positive"].sum()), "mode rate", float(add["labels"].mean()))
np.savez(
    ebm / "train.npz",
    p=np.concatenate([base["p"], p], axis=0),
    labels=labels,
    has_positive=has_positive,
    grasps=base["grasps"],
    p_mean=base["p_mean"], p_std=base["p_std"],
    grasp_mean=base["grasp_mean"], grasp_std=base["grasp_std"],
    inputs_normalized=base["inputs_normalized"],
)
PY

echo "======== retrain family-aware $(date -Is) ========"
"$PY" "$ROOT/family_aware_ebm/train.py" --config "$EBM/train.yaml" --no_wandb
"$PY" "$ROOT/family_aware_ebm/calibrate.py" \
  --checkpoint "$EBM/checkpoints/best.pt" \
  --val "$EBM/cal.npz" \
  --split_manifest "$EBM/split_manifest.json" \
  --out_report "$EBM/calibration_report.json" \
  --attach_to_checkpoint --device cuda

echo "======== retrain grasp-only $(date -Is) ========"
"$PY" "$ROOT/family_aware_ebm/train.py" --config "$GO/train.yaml" --no_wandb
"$PY" "$ROOT/family_aware_ebm/calibrate.py" \
  --checkpoint "$GO/checkpoints/best.pt" \
  --val "$GO/cal.npz" \
  --split_manifest "$GO/split_manifest.json" \
  --out_report "$GO/calibration_report.json" \
  --attach_to_checkpoint --device cuda
echo "======== extra positives done $(date -Is) ========"
