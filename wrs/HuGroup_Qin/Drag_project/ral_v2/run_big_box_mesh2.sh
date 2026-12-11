#!/usr/bin/env bash
# Rebuild big_box on the new mesh and the first 20 grasps of big_box_grasp_94.pickle.
set -euo pipefail
export PYTHONPATH="/home/lqin/Desktop/wrs:/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export MKL_THREADING_LAYER=GNU
export CUDA_VISIBLE_DEVICES=0
ROOT=/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
PY=/home/lqin/miniconda3/envs/wrs/bin/python
OID=big_box
SEED=606
GRASP=/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Shared_grasp_project/grasps/Big_box/big_box_grasp_first20.pickle
EBM="$ROOT/ral_v2/$OID/ebm_100k_g20"
COL="$ROOT/ral_v2/$OID/collection_100k_g20"
GO="$ROOT/ral_v2/$OID/ebm_100k_g20_grasp_only"
cd "$ROOT"

echo "======== collect $OID $(date -Is) ========"
"$PY" "$ROOT/data_collection/run_feasiblegrasp4drag_family_aware_chunked.py" \
  --config "$ROOT/data_collection/data_collection_bigbox_longbench_g20.json" \
  --job 0 --resume

echo "======== export $OID $(date -Is) ========"
mkdir -p "$EBM/checkpoints"
"$PY" -m new_experiment.ral_v2.export_chunks --output-root "$COL" --out-pkl "$EBM/merged_dpath.pkl"
"$PY" "$ROOT/family_aware_ebm/data/export_from_dpath.py" \
  --dpath "$EBM/merged_dpath.pkl" --grasp_pkl "$GRASP" --out "$EBM/all.npz"
"$PY" "$ROOT/family_aware_ebm/data/split_npz.py" \
  --input "$EBM/all.npz" \
  --train_out "$EBM/train.npz" --val_out "$EBM/val.npz" \
  --cal_out "$EBM/cal.npz" --test_out "$EBM/test.npz" \
  --val_ratio 0.10 --cal_ratio 0.10 --test_ratio 0.10 \
  --cell_size_xy 0.05 --seed "$SEED" \
  --manifest_out "$EBM/split_manifest.json"
cat > "$EBM/train.yaml" << EOF
seed: ${SEED}

runtime:
  device: "cuda"
  require_gpu: true

wandb:
  enabled: false
  project: "Drag_EBM"
  name: "ral_v2_${OID}_g20_100k"
  entity: null
  tags: ["ral_v2", "${OID}", "g20", "100k"]
  log_model: false

data:
  train_path: "${EBM}/train.npz"
  val_path: "${EBM}/val.npz"
  format: "dense"
  batch_size: 1024
  num_workers: 8

model:
  pose_dim: 9
  grasp_dim: 10
  num_families: 8
  beta_embed_dim: 8
  hidden_dim: 512
  num_layers: 3
  activation: "selu"
  dropout: 0.2

loss:
  h_E: 0.0
  temperature: 0.5
  margin: 1.0
  lambda_rank: 0.1
  lambda_reg: 1.0e-4
  num_pairs_per_pose: 16

optim:
  lr: 1.0e-3
  weight_decay: 1.0e-4
  epochs: 40
  grad_clip_norm: 5.0
  use_cosine_scheduler: true
  use_amp: true

eval:
  topk: [1, 5, 10, 20]

checkpoint:
  save_dir: "${EBM}/checkpoints"
  monitor: "val_auprc"
  mode: "max"
EOF

echo "======== train family-aware $OID $(date -Is) ========"
"$PY" "$ROOT/family_aware_ebm/train.py" --config "$EBM/train.yaml" --no_wandb
"$PY" "$ROOT/family_aware_ebm/calibrate.py" \
  --checkpoint "$EBM/checkpoints/best.pt" \
  --val "$EBM/cal.npz" \
  --split_manifest "$EBM/split_manifest.json" \
  --out_report "$EBM/calibration_report.json" \
  --attach_to_checkpoint --device cuda

echo "======== train grasp-only $OID $(date -Is) ========"
"$PY" -m new_experiment.ral_v2.write_ebm_train_yaml \
  --object-id "$OID" --ebm-root "$GO" --name "ral_v2_${OID}_g20_go" --grasp-only
for f in all.npz train.npz val.npz cal.npz test.npz split_manifest.json; do
  ln -sfn "$EBM/$f" "$GO/$f"
done
"$PY" "$ROOT/family_aware_ebm/train.py" --config "$GO/train.yaml" --no_wandb
"$PY" "$ROOT/family_aware_ebm/calibrate.py" \
  --checkpoint "$GO/checkpoints/best.pt" \
  --val "$GO/cal.npz" \
  --split_manifest "$GO/split_manifest.json" \
  --out_report "$GO/calibration_report.json" \
  --attach_to_checkpoint --device cuda

echo "======== paired endpoints $OID $(date -Is) ========"
while true; do
  set +e
  "$PY" -m new_experiment.ral_v2.generate_paired_endpoints \
    --object-id "$OID" --max-new-attempts 300
  rc=$?
  set -e
  if [[ $rc -eq 0 ]]; then
    break
  fi
  if [[ $rc -ne 75 ]]; then
    exit "$rc"
  fi
done
"$PY" -m new_experiment.ral_v2.export_paired_straight_bank --object-id "$OID"
"$PY" -m new_experiment.ral_v2.build_paired_cohorts --object-id "$OID"
echo "======== big_box mesh2 through cohorts $(date -Is) ========"
