#!/usr/bin/env bash
# Serial chain: E03 -> E04 -> GD(E03+E04) -> E08 for bunny + big_screwer.
# One GPU worker at a time. Watchdogs use avail < 2GB + resume.
set -uo pipefail

ROOT=/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
cd "$ROOT"
LOG_DIR="$ROOT/ral_v2/logs/bunny_pentagon_chain_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR"
echo "$LOG_DIR" > "$ROOT/ral_v2/logs/bunny_pentagon_chain_latest.txt"
PIDF="$ROOT/ral_v2/logs/bunny_pentagon_chain.pid"

exec 9>"$ROOT/ral_v2/logs/bunny_pentagon_chain.lock"
if ! flock -n 9; then
  echo "[$(date -Is)] another bunny/pentagon chain holds lock; exit"
  exit 0
fi
echo $$ >"$PIDF"
trap 'rm -f "$PIDF"' EXIT

export OBJECTS_OVERRIDE="bunny big_screwer"
export AVAIL_MIN_MB=2048
export QUALITY_TARGET_TASKS=33

log() { echo "[$(date -Is)] $*" | tee -a "$LOG_DIR/chain.log"; }

log "=== CHAIN START objects=$OBJECTS_OVERRIDE ==="
log "log_dir=$LOG_DIR"

log ">>> STAGE 1/4 E03 refinement (soft+hard)"
OBJECTS_OVERRIDE="$OBJECTS_OVERRIDE" AVAIL_MIN_MB="$AVAIL_MIN_MB" \
  bash "$ROOT/ral_v2/watchdog_e03.sh" >>"$LOG_DIR/e03.log" 2>&1
ec=$?
log "<<< E03 done ec=$ec"
(( ec != 0 )) && log "WARN E03 nonzero ec (watchdog may still have completed phases)"

log ">>> STAGE 2/4 E04 repair"
OBJECTS_OVERRIDE="$OBJECTS_OVERRIDE" AVAIL_MIN_MB="$AVAIL_MIN_MB" \
  bash "$ROOT/ral_v2/watchdog_e04_objects.sh" >>"$LOG_DIR/e04.log" 2>&1
ec=$?
log "<<< E04 done ec=$ec"

log ">>> STAGE 3/4 GD (E03 test + E04 test)"
OBJECTS_OVERRIDE="$OBJECTS_OVERRIDE" AVAIL_MIN_MB="$AVAIL_MIN_MB" \
  bash "$ROOT/ral_v2/watchdog_gd_objects.sh" >>"$LOG_DIR/gd.log" 2>&1
ec=$?
log "<<< GD done ec=$ec"

log ">>> STAGE 4/4 E08 downstream quality G10 C*=1 (Bottle setup: 20+40, n_curves=10, N=33)"
OBJECTS_OVERRIDE="$OBJECTS_OVERRIDE" AVAIL_MIN_MB="$AVAIL_MIN_MB" \
  QUALITY_TARGET_TASKS="$QUALITY_TARGET_TASKS" \
  bash "$ROOT/ral_v2/watchdog_e08_objects.sh" >>"$LOG_DIR/e08.log" 2>&1
ec=$?
log "<<< E08 done ec=$ec"

log "=== CHAIN ALL DONE ==="
