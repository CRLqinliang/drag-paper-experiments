#!/usr/bin/env bash
# Launch a single detached E03 watchdog (no pkill).
set -euo pipefail
ROOT=/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
LOG="$ROOT/ral_v2/logs/e03_watchdog.log"
PIDF="$ROOT/ral_v2/logs/e03_watchdog.pid"
mkdir -p "$ROOT/ral_v2/logs"
# Optional knobs (defaults match watchdog_e03.sh)
export MAX_NEW_TRIALS="${MAX_NEW_TRIALS:-60}"
export MAX_NEW_HARD_TRIALS="${MAX_NEW_HARD_TRIALS:-10}"
export AVAIL_MIN_MB="${AVAIL_MIN_MB:-2048}"
if [[ -f "$PIDF" ]]; then
  old=$(cat "$PIDF" || true)
  if [[ -n "${old:-}" ]] && kill -0 "$old" 2>/dev/null; then
    echo "already running pid=$old (stop first to apply new knobs)"
    exit 0
  fi
fi
printf '\n[%s] start_e03_watchdog max_new=%s hard_max_new=%s avail_min=%sMB\n' \
  "$(date -Is)" "$MAX_NEW_TRIALS" "$MAX_NEW_HARD_TRIALS" "$AVAIL_MIN_MB" >>"$LOG"
setsid bash "$ROOT/ral_v2/watchdog_e03.sh" >>"$LOG" 2>&1 < /dev/null &
echo $! >"$PIDF"
echo "started pid=$(cat "$PIDF") max_new=$MAX_NEW_TRIALS hard_max_new=$MAX_NEW_HARD_TRIALS avail_min=${AVAIL_MIN_MB}MB"
