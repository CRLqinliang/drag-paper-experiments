#!/bin/bash
# Collect E01 unconditional pool and E02 diagnostic bank. Does not run E02 ranking.
set -euo pipefail
ROOT="/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project"
PY="/home/lqin/miniconda3/envs/wrs/bin/python"
export PYTHONPATH="/home/lqin/Desktop/wrs:${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
cd "$ROOT"
LOG="$ROOT/ral_v2/logs/paired_v1"
mkdir -p "$LOG"
OBJECTS=(bottle bunny big_screwer mug pitcher)

run_e01() {
  local oid="$1"
  local name="e01_$oid"
  local hb="$ROOT/ral_v2/$oid/e01_paired_v1_n100/heartbeat.json"
  echo "[$(date -Iseconds)] start $name" | tee -a "$LOG/e01_e02.log"
  local rc=75
  while [[ "$rc" -eq 75 ]]; do
    set +e
    "$PY" -m new_experiment.ral_v2.watchdog \
      --rss-mb 20000 --mem-floor-mb 1500 --gpu-mb 0 --timeout 86400 --retries 2 \
      --heartbeat "$hb" --heartbeat-max-age 1800 \
      --fail-log "$LOG/${name}.fail.json" --cwd "$ROOT" -- \
      "$PY" -m new_experiment.ral_v2.run_e01_resample --object-id "$oid" --max-new 10 \
      >>"$LOG/${name}.log" 2>&1
    rc=$?
    set -e
    if [[ "$rc" -eq 75 ]]; then
      echo "[$(date -Iseconds)] checkpoint $name; continuing" | tee -a "$LOG/e01_e02.log"
    fi
  done
  echo "$rc" > "$LOG/${name}.rc"
  echo "[$(date -Iseconds)] done $name rc=$rc" | tee -a "$LOG/e01_e02.log"
  return "$rc"
}

pids=()
for oid in "${OBJECTS[@]}"; do
  run_e01 "$oid" &
  pids+=($!)
done
set +e
for pid in "${pids[@]}"; do
  wait "$pid"
done
set -e

fail=0
for oid in "${OBJECTS[@]}"; do
  rc=$(cat "$LOG/e01_${oid}.rc" 2>/dev/null || echo 1)
  if [[ "$rc" -ne 0 ]]; then
    echo "e01_$oid failed rc=$rc" | tee -a "$LOG/e01_e02.log"
    fail=1
  fi
done
if [[ "$fail" -ne 0 ]]; then
  exit 1
fi

for oid in "${OBJECTS[@]}"; do
  echo "[$(date -Iseconds)] start e02_bank_$oid" | tee -a "$LOG/e01_e02.log"
  "$PY" -m new_experiment.ral_v2.build_e02_diagnostic --object-id "$oid"
  echo "[$(date -Iseconds)] done e02_bank_$oid" | tee -a "$LOG/e01_e02.log"
done
echo ALL_E01_E02_DATA_DONE "$(date -Iseconds)" | tee -a "$LOG/e01_e02.log"
