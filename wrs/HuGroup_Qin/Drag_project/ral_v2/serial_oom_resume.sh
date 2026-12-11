#!/usr/bin/env bash
# Serial post-OOM recovery: E04 -> Lambda soft-CMA -> E08 quality (one at a time).
set -uo pipefail

ROOT=/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
cd "$ROOT"
mkdir -p ral_v2/logs
LOG_DIR="ral_v2/logs/serial_oom_resume_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR"
echo "$LOG_DIR" > ral_v2/logs/serial_oom_resume_latest.txt

log() { echo "[$(date -Is)] $*" | tee -a "$LOG_DIR/orchestrator.log"; }

# Drop stale locks if holders are dead
for lock in \
  ral_v2/logs/e04_repair_watchdog.lock \
  ral_v2/logs/lambda_soft_cma_watchdog.lock \
  ral_v2/logs/e08_quality_watchdog.lock \
  ral_v2/logs/post_lexmin_watchdog.lock
do
  [[ -e "$lock" ]] || continue
  # flock -n probe
  exec 8>"$lock"
  if flock -n 8; then
    log "cleared stale lock $lock"
    flock -u 8
  else
    log "lock busy $lock (holder alive)"
  fi
  exec 8>&-
done

# Stop any leftover workers (do not kill this orchestrator)
pkill -f 'new_experiment.ral_v2.refinement_run' 2>/dev/null || true
pkill -f 'e08_downstream_robot.run_fixed_m' 2>/dev/null || true
pkill -f 'watchdog_e04_repair_only' 2>/dev/null || true
pkill -f 'watchdog_e08_quality' 2>/dev/null || true
pkill -f 'watchdog_lambda_soft_cma' 2>/dev/null || true
pkill -f 'run_quality_b50.sh' 2>/dev/null || true
sleep 3

chmod +x \
  ral_v2/watchdog_e04_repair_only.sh \
  ral_v2/watchdog_lambda_soft_cma.sh \
  ral_v2/watchdog_e08_quality.sh

log "=== 1/3 E04 repair ==="
MEM_MIN_GB=8 MAX_NEW_REPAIR=3 LOG_DIR="$LOG_DIR/e04" \
  bash ral_v2/watchdog_e04_repair_only.sh >>"$LOG_DIR/e04_wrap.log" 2>&1
log "E04 exit=$?"

log "=== 2/3 Lambda soft-CMA ==="
MEM_MIN_GB=8 TARGET_ROWS=60 MAX_NEW_TRIALS=4 \
LOG_DIR="$LOG_DIR/lambda" \
  bash ral_v2/watchdog_lambda_soft_cma.sh >>"$LOG_DIR/lambda_wrap.log" 2>&1
log "Lambda exit=$?"

log "=== 3/3 E08 quality ==="
# max-new=1 reduces RSS growth between recycles; mem kill at 10G available
MEM_MIN_GB=10 MAX_NEW_TASKS=1 QUALITY_TARGET_TASKS=33 \
LOG_DIR="$LOG_DIR/e08" \
  bash ral_v2/watchdog_e08_quality.sh >>"$LOG_DIR/e08_wrap.log" 2>&1
log "E08 exit=$?"

log "=== SERIAL OOM RESUME ALL DONE ==="
