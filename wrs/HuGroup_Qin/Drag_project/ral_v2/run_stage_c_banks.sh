#!/usr/bin/env bash
# Stage C: straight banks -> full40 annotate -> cohorts -> E01 (then continue if pools OK).
set -euo pipefail
source /home/lqin/miniconda3/etc/profile.d/conda.sh
conda activate wrs
export PYTHONPATH="/home/lqin/Desktop/wrs:/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project${PYTHONPATH:+:$PYTHONPATH}"
ROOT=/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
cd "$ROOT"
PY="$CONDA_PREFIX/bin/python"

# Bottle needs large pool (high endpoint_invalid rate in pilot); lighter objects smaller.
declare -A N_EP=([bottle]=800 [bunny]=400 [big_screwer]=400)

build_and_annotate() {
  local oid="$1"
  local n="${N_EP[$oid]}"
  local bank="$ROOT/ral_v2/$oid/straight_bank"
  echo "======== build bank $oid n=$n $(date -Is) ========"
  if [[ ! -f "$bank/endpoints.json" ]]; then
    "$PY" -m new_experiment.ral_v2.build_straight_bank \
      --object-id "$oid" --n-endpoints "$n" --out-dir "$bank"
  else
    echo "bank exists, skip build: $bank"
  fi
  echo "======== annotate $oid $(date -Is) ========"
  "$PY" -m new_experiment.ral_v2.attach_full40_masks \
    --object-id "$oid" --bank-dir "$bank"
  echo "======== cohorts+E01 $oid $(date -Is) ========"
  "$PY" -m new_experiment.ral_v2.build_cohorts \
    --object-id "$oid" --bank-dir "$bank" \
    --out "$ROOT/ral_v2/$oid/cohorts.json"
  "$PY" -m new_experiment.ral_v2.run_e01_connectivity \
    --object-id "$oid" --bank-dir "$bank" \
    --out-dir "$ROOT/ral_v2/$oid/results/RAL_E01"
  echo "======== done $oid $(date -Is) ========"
}

# Sequential: each annotate loads heavy robot sim (~1GB+).
for oid in bottle bunny big_screwer; do
  build_and_annotate "$oid"
done

echo "======== STAGE C ALL DONE $(date -Is) ========"
