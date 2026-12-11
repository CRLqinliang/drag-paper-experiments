#!/usr/bin/env bash
# big_box / long_bench: 100k pose collection (first 20 grasps, ray_start_to_com) then family-aware EBM.
set -euo pipefail
source /home/lqin/miniconda3/etc/profile.d/conda.sh
conda activate wrs
export PYTHONPATH="/home/lqin/Desktop/wrs:/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project${PYTHONPATH:+:$PYTHONPATH}"
ROOT=/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
PY="$CONDA_PREFIX/bin/python"
CFG="$ROOT/data_collection/data_collection_bigbox_longbench_g20.json"
COLLECT="$ROOT/data_collection/run_feasiblegrasp4drag_family_aware_chunked.py"
LOGDIR="$ROOT/ral_v2/logs"
mkdir -p "$LOGDIR"

collect_one() {
  local job="$1"
  local name="$2"
  echo "======== collect $name $(date -Is) ========"
  "$PY" "$COLLECT" --config "$CFG" --job "$job" --resume
}

train_one() {
  local oid="$1"
  local seed="$2"
  local grasp="$3"
  local ebm="$ROOT/ral_v2/$oid/ebm_100k_g20"
  local col="$ROOT/ral_v2/$oid/collection_100k_g20"
  mkdir -p "$ebm/checkpoints"
  echo "======== export $oid $(date -Is) ========"
  if ! [[ -f "$ebm/train.npz" && -f "$ebm/val.npz" && -f "$ebm/cal.npz" && -f "$ebm/test.npz" && -f "$ebm/split_manifest.json" ]]; then
    "$PY" -m new_experiment.ral_v2.export_chunks --output-root "$col" --out-pkl "$ebm/merged_dpath.pkl"
    "$PY" "$ROOT/family_aware_ebm/data/export_from_dpath.py" \
      --dpath "$ebm/merged_dpath.pkl" \
      --grasp_pkl "$grasp" \
      --out "$ebm/all.npz"
    "$PY" "$ROOT/family_aware_ebm/data/split_npz.py" \
      --input "$ebm/all.npz" \
      --train_out "$ebm/train.npz" \
      --val_out "$ebm/val.npz" \
      --cal_out "$ebm/cal.npz" \
      --test_out "$ebm/test.npz" \
      --val_ratio 0.10 --cal_ratio 0.10 --test_ratio 0.10 \
      --cell_size_xy 0.05 --seed "$seed" \
      --manifest_out "$ebm/split_manifest.json"
  fi
  if [[ ! -f "$ebm/train.yaml" ]]; then
    cat > "$ebm/train.yaml" << EOF
seed: ${seed}

runtime:
  device: "cuda"
  require_gpu: true

wandb:
  enabled: false
  project: "Drag_EBM"
  name: "ral_v2_${oid}_g20_100k"
  entity: null
  tags: ["ral_v2", "${oid}", "g20", "100k"]
  log_model: false

data:
  train_path: "${ebm}/train.npz"
  val_path: "${ebm}/val.npz"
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
  save_dir: "${ebm}/checkpoints"
  monitor: "val_auprc"
  mode: "max"
EOF
  fi
  echo "======== train $oid $(date -Is) ========"
  "$PY" "$ROOT/family_aware_ebm/train.py" --config "$ebm/train.yaml" --no_wandb
  echo "======== calibrate $oid $(date -Is) ========"
  "$PY" "$ROOT/family_aware_ebm/calibrate.py" \
    --checkpoint "$ebm/checkpoints/best.pt" \
    --val "$ebm/cal.npz" \
    --split_manifest "$ebm/split_manifest.json" \
    --out_report "$ebm/calibration_report.json" \
    --attach_to_checkpoint --device cuda
}

cd "$ROOT"
collect_one 0 big_box > "$LOGDIR/big_box_g20_collect.log" 2>&1 &
pid_box=$!
collect_one 1 long_bench > "$LOGDIR/long_bench_g20_collect.log" 2>&1 &
pid_bench=$!
wait "$pid_box"
wait "$pid_bench"
train_one big_box 606 \
  /home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Shared_grasp_project/grasps/Big_box/big_box_grasp_fps_20.pickle \
  > "$LOGDIR/big_box_g20_train.log" 2>&1
train_one long_bench 707 \
  /home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Shared_grasp_project/grasps/Long_bench/long_bench_grasp_fps_20.pickle \
  > "$LOGDIR/long_bench_g20_train.log" 2>&1
echo "======== ALL DONE $(date -Is) ========"
