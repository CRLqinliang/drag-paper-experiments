#!/usr/bin/env bash
# Sequential family-aware EBM for 3 objects + Bottle grasp-only (wrs/CUDA).
set -euo pipefail
source /home/lqin/miniconda3/etc/profile.d/conda.sh
conda activate wrs
export PYTHONPATH="/home/lqin/Desktop/wrs:/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project${PYTHONPATH:+:$PYTHONPATH}"
ROOT=/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
cd "$ROOT"
PY="$CONDA_PREFIX/bin/python"

train_one() {
  local oid="$1"
  echo "======== family-aware $oid $(date -Is) ========"
  "$PY" -m new_experiment.ral_v2.train_object_ebm \
    --object-id "$oid" \
    --collection-root "$ROOT/ral_v2/$oid/collection_100k" \
    --ebm-root "$ROOT/ral_v2/$oid/ebm_100k"
}

train_one bottle
train_one bunny
train_one big_screwer

echo "======== bottle grasp-only $(date -Is) ========"
"$PY" "$ROOT/family_aware_ebm/train.py" \
  --config "$ROOT/ral_v2/bottle/ebm_100k_grasp_only/train.yaml" --no_wandb
"$PY" "$ROOT/family_aware_ebm/calibrate.py" \
  --checkpoint "$ROOT/ral_v2/bottle/ebm_100k_grasp_only/checkpoints/best.pt" \
  --val "$ROOT/ral_v2/bottle/ebm_100k/cal.npz" \
  --split_manifest "$ROOT/ral_v2/bottle/ebm_100k/split_manifest.json" \
  --out_report "$ROOT/ral_v2/bottle/ebm_100k_grasp_only/calibration_report.json" \
  --attach_to_checkpoint --device cuda

echo "======== ALL DONE $(date -Is) ========"
