#!/usr/bin/env bash
# Polls Wave 1 (feasible_preserve + feasible_connectivity) for completion,
# then automatically launches Wave 2 (infeasible_preserve +
# infeasible_connectivity) via run_exp.sh's bo-v3-wave2 command. Meant to be
# started once, in the background, right after Wave 1 launches, so Wave 2
# does not require a human to notice Wave 1 finished (plan Sec. 6: sequential
# waves, 2 cases at a time within each wave).
set -uo pipefail
cd "$(dirname "$0")/../../../../.."
ROOT="$(pwd)"
OUT="experiment/results/paper/bo_v3_normalized"
LOG="$OUT/auto_wave2.log"

log() { echo "[auto_wave2 $(date +%Y-%m-%dT%H:%M:%S)] $*" | tee -a "$LOG"; }

log "monitor started; watching for $OUT/{feasible_preserve,feasible_connectivity}/*_best.json"
while true; do
  if [[ -f "$OUT/feasible_preserve/feasible_preserve_best.json" && -f "$OUT/feasible_connectivity/feasible_connectivity_best.json" ]]; then
    log "Wave 1 complete (both best.json present); stopping Wave 1 watchdogs and launching Wave 2"
    pkill -f "run_bo_watchdog --cli v2 .*--case feasible_preserve" 2>/dev/null
    pkill -f "run_bo_watchdog --cli v2 .*--case feasible_connectivity" 2>/dev/null
    sleep 5
    bash experiment/pipelines/experiments/run_exp.sh bo-v3-wave2 >> "$LOG" 2>&1
    log "Wave 2 launch command issued; monitor exiting"
    exit 0
  fi
  sleep 300
done
