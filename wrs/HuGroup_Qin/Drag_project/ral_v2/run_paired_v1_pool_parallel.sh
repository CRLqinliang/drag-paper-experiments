#!/bin/bash
# Parallel per-object paired pools with watchdog + resume, then rest.
set -euo pipefail
ROOT="/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project"
PY="/home/lqin/miniconda3/envs/wrs/bin/python"
export PYTHONPATH="/home/lqin/Desktop/wrs:${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
cd "$ROOT"
LOG="$ROOT/ral_v2/logs/paired_v1"
mkdir -p "$LOG"
OBJECTS=(bottle bunny big_screwer mug pitcher)

run_pool() {
  local oid="$1"
  local name="pool_$oid"
  local hb="$ROOT/ral_v2/$oid/paired_audit_v1/heartbeat.json"
  if pgrep -f "new_experiment.ral_v2.generate_paired_endpoints --object-id ${oid}( |$)" >/dev/null; then
    echo "[$(date -Iseconds)] skip $name already running" | tee -a "$LOG/pool_parallel.log"
    echo 0 > "$LOG/${name}.rc"
    return 0
  fi
  echo "[$(date -Iseconds)] start $name" | tee -a "$LOG/pool_parallel.log"
  local rc=75
  while [[ "$rc" -eq 75 ]]; do
    set +e
    "$PY" -m new_experiment.ral_v2.watchdog \
      --rss-mb 20000 --mem-floor-mb 1500 --gpu-mb 0 --timeout 86400 --retries 2 \
      --heartbeat "$hb" --heartbeat-max-age 300 \
      --fail-log "$LOG/${name}.fail.json" --cwd "$ROOT" -- \
      "$PY" -m new_experiment.ral_v2.generate_paired_endpoints --object-id "$oid" \
      --max-new-attempts 2000 >>"$LOG/${name}.log" 2>&1
    rc=$?
    set -e
    if [[ "$rc" -eq 75 ]]; then
      echo "[$(date -Iseconds)] checkpoint $name; continuing" | tee -a "$LOG/pool_parallel.log"
    fi
  done
  echo "$rc" > "$LOG/${name}.rc"
  echo "[$(date -Iseconds)] done $name rc=$rc" | tee -a "$LOG/pool_parallel.log"
  return "$rc"
}

"$PY" -m new_experiment.ral_v2.write_ebm_gate

pids=()
for oid in "${OBJECTS[@]}"; do
  run_pool "$oid" &
  pids+=($!)
done

set +e
for pid in "${pids[@]}"; do
  wait "$pid"
done
set -e

fail=0
for oid in "${OBJECTS[@]}"; do
  rc=$(cat "$LOG/pool_${oid}.rc" 2>/dev/null || echo 1)
  if [[ "$rc" -ne 0 ]]; then
    echo "pool_$oid failed rc=$rc" | tee -a "$LOG/pool_parallel.log"
    fail=1
  fi
done
if [[ "$fail" -ne 0 ]]; then
  exit 1
fi

for oid in "${OBJECTS[@]}"; do
  "$PY" -m new_experiment.ral_v2.verify_paired_pool --object-id "$oid"
  "$PY" -m new_experiment.ral_v2.export_paired_straight_bank --object-id "$oid"
  "$PY" -m new_experiment.ral_v2.build_paired_cohorts --object-id "$oid"
done

if [[ "${PAIRED_SKIP_REST:-0}" != 1 ]]; then
  bash "$ROOT/ral_v2/run_paired_v1_rest.sh"
fi
echo ALL_POOL_PARALLEL_DONE "$(date -Iseconds)" | tee -a "$LOG/pool_parallel.log"
