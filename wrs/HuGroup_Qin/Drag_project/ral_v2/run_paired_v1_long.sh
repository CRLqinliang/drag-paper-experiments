#!/bin/bash
# Serial long pipeline: remaining EBM collection/train, then paired pool, then E01.
set -euo pipefail
ROOT="/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project"
PY="/home/lqin/miniconda3/envs/wrs/bin/python"
export PYTHONPATH="/home/lqin/Desktop/wrs:${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
cd "$ROOT"
LOG="$ROOT/ral_v2/logs/paired_v1"
mkdir -p "$LOG"

wd() {
  local name="$1"; shift
  local rc=0
  echo "[$(date -Iseconds)] start $name" | tee -a "$LOG/long.log"
  set +e
  "$PY" -m new_experiment.ral_v2.watchdog \
    --rss-mb 20000 --mem-floor-mb 1500 --gpu-mb 0 --timeout 43200 --retries 2 \
    --fail-log "$LOG/${name}.fail.json" --cwd "$ROOT" -- "$@" >>"$LOG/${name}.log" 2>&1
  rc=$?
  set -e
  echo "[$(date -Iseconds)] done $name rc=$rc" | tee -a "$LOG/long.log"
  if [[ $rc -ne 0 && $rc -ne 75 ]]; then
    exit $rc
  fi
}

wd mug_100k "$PY" -m data_collection.run_feasiblegrasp4drag_family_aware_chunked \
  --config data_collection/data_collection_paired_v1.json --job 2 --resume
wd pitcher_100k "$PY" -m data_collection.run_feasiblegrasp4drag_family_aware_chunked \
  --config data_collection/data_collection_paired_v1.json --job 3 --resume

for oid in bottle bunny big_screwer mug pitcher; do
  wd "train_$oid" "$PY" -m new_experiment.ral_v2.train_paired_ebm --object-id "$oid"
done

for oid in bottle bunny big_screwer mug pitcher; do
  wd "pool_$oid" "$PY" -m new_experiment.ral_v2.generate_paired_endpoints --object-id "$oid"
  "$PY" -m new_experiment.ral_v2.verify_paired_pool --object-id "$oid"
  "$PY" -m new_experiment.ral_v2.export_paired_straight_bank --object-id "$oid"
  "$PY" -m new_experiment.ral_v2.build_paired_cohorts --object-id "$oid"
done

for oid in bottle bunny big_screwer mug pitcher; do
  wd "e01_$oid" "$PY" -m new_experiment.ral_v2.run_e01_resample --object-id "$oid" --max-new 0
done

"$PY" -m new_experiment.ral_v2.prepare_nova2_protocol
bash "$ROOT/ral_v2/run_paired_v1_rest.sh"
echo ALL_LONG_DONE "$(date -Iseconds)" | tee -a "$LOG/long.log"
