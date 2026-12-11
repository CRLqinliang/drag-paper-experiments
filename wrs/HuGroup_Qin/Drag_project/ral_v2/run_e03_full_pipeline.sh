#!/usr/bin/env bash
# Full matched RAL-E03: soft then hard, calibration then test, all objects.
set -euo pipefail
ROOT=/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
LOG="$ROOT/ral_v2/logs/e03_full_pipeline.log"
mkdir -p "$ROOT/ral_v2/logs"
exec > >(tee -a "$LOG") 2>&1
echo "=== START $(date -Is) ==="
for OBJ in bottle bunny big_screwer; do
  for SPLIT in calibration test; do
    echo "=== $OBJ soft $SPLIT $(date -Is) ==="
    bash "$ROOT/ral_v2/run_e03_matched.sh" "$OBJ" "$SPLIT" soft
    echo "=== $OBJ hard $SPLIT $(date -Is) ==="
    bash "$ROOT/ral_v2/run_e03_matched.sh" "$OBJ" "$SPLIT" hard
  done
done
echo "=== DONE $(date -Is) ==="
