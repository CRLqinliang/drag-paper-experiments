#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY=/home/lqin/miniconda3/envs/wrs/bin/python
LOGDIR="$ROOT/ral_v2/logs"
mkdir -p "$LOGDIR"
cd "$ROOT"
export PYTHONPATH=.

run_one() {
  local exp="$1" oid="$2"
  local mod="new_experiment.ral_v2.run_${exp}"
  local log="$LOGDIR/${exp}_${oid}.log"
  echo "=== $(date -Is) START $exp $oid ===" | tee -a "$log"
  "$PY" -m "$mod" --object-id "$oid" 2>&1 | tee -a "$log"
  echo "=== $(date -Is) DONE $exp $oid ===" | tee -a "$log"
}

if [[ ! -f "$ROOT/ral_v2/bottle/results/RAL_E03/e03_results.json" ]]; then
  if pgrep -f "run_e03_refinement --object-id bottle" >/dev/null; then
    echo "waiting for live bottle E03..."
    while [[ ! -f "$ROOT/ral_v2/bottle/results/RAL_E03/e03_results.json" ]]; do
      sleep 60
    done
  else
    run_one e03_refinement bottle
  fi
fi

# Bottle E02 re-run with J_esdp^{-beta} under n_ctrl=5 protocol
if [[ ! -f "$ROOT/ral_v2/bottle/results/RAL_E02/e02_results.json" ]]; then
  run_one e02_surrogate bottle
fi

for oid in bunny big_screwer; do
  if [[ ! -f "$ROOT/ral_v2/${oid}/results/RAL_E03/e03_results.json" ]]; then
    run_one e03_refinement "$oid"
  fi
done

for oid in bottle bunny big_screwer; do
  if [[ ! -f "$ROOT/ral_v2/${oid}/results/RAL_E04/e04_results.json" ]]; then
    run_one e04_repair "$oid"
  fi
done

echo "=== $(date -Is) ALL E03/E04 DONE ===" | tee -a "$LOGDIR/e03_e04_chain.log"
