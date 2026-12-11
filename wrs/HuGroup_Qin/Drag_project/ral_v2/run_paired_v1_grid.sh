#!/bin/bash
# Resume+watchdog launcher for paired_v1 long jobs.
set -euo pipefail
ROOT="/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project"
PY="/home/lqin/miniconda3/envs/wrs/bin/python"
export PYTHONPATH="/home/lqin/Desktop/wrs:${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
cd "$ROOT"
LOG="$ROOT/ral_v2/logs/paired_v1"
mkdir -p "$LOG"

watch() {
  local name="$1"; shift
  "$PY" -m new_experiment.ral_v2.watchdog \
    --rss-mb 20000 --mem-floor-mb 2000 --gpu-mb 10000 --timeout 14400 \
    --retries 2 --heartbeat "$LOG/${name}.heartbeat" \
    --fail-log "$LOG/${name}.fail.json" \
    --cwd "$ROOT" -- "$@" >>"$LOG/${name}.log" 2>&1
}

stage="${1:-help}"
case "$stage" in
  freeze)
    "$PY" -m new_experiment.ral_v2.protocol_freeze
    "$PY" -m new_experiment.ral_v2.gate_ebm_collection
    ;;
  ebm-preflight)
    watch mug_preflight "$PY" -m data_collection.run_feasiblegrasp4drag_family_aware_chunked \
      --config data_collection/data_collection_paired_v1.json --job 0 --resume
    watch pitcher_preflight "$PY" -m data_collection.run_feasiblegrasp4drag_family_aware_chunked \
      --config data_collection/data_collection_paired_v1.json --job 1 --resume
    ;;
  ebm-100k)
    watch mug_100k "$PY" -m data_collection.run_feasiblegrasp4drag_family_aware_chunked \
      --config data_collection/data_collection_paired_v1.json --job 2 --resume
    watch pitcher_100k "$PY" -m data_collection.run_feasiblegrasp4drag_family_aware_chunked \
      --config data_collection/data_collection_paired_v1.json --job 3 --resume
    ;;
  paired-pool)
    for oid in bottle bunny big_screwer mug pitcher; do
      watch "pool_$oid" "$PY" -m new_experiment.ral_v2.generate_paired_endpoints --object-id "$oid"
    done
    ;;
  e01)
    for oid in bottle bunny big_screwer mug pitcher; do
      watch "e01_$oid" "$PY" -m new_experiment.ral_v2.run_e01_resample --object-id "$oid" --max-new 0
    done
    ;;
  opt)
    for oid in bottle bunny big_screwer mug pitcher; do
      for sub in G10 G20 G40; do
        for kind in refinement repair; do
          watch "opt_${oid}_${sub}_${kind}" "$PY" -m new_experiment.ral_v2.run_paired_optimization \
            --object-id "$oid" --subset "$sub" --cohort-kind "$kind" --max-new-trials 2
        done
      done
    done
    ;;
  *)
    echo "usage: $0 freeze|ebm-preflight|ebm-100k|paired-pool|e01|opt"
    exit 1
    ;;
esac
echo "done $stage"
