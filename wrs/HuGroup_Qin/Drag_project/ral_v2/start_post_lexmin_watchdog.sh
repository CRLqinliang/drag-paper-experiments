#!/usr/bin/env bash
# Launch detached post-lexmin watchdog (single instance).
set -euo pipefail
ROOT=/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
PIDF="$ROOT/ral_v2/logs/post_lexmin_watchdog.pid"
mkdir -p "$ROOT/ral_v2/logs"

export MEM_MIN_GB="${MEM_MIN_GB:-6}"
export MAX_NEW_HARD="${MAX_NEW_HARD:-3}"
export MAX_NEW_REPAIR="${MAX_NEW_REPAIR:-3}"
export MAX_NEW_QUALITY="${MAX_NEW_QUALITY:-3}"

if [[ -f "$PIDF" ]]; then
  old=$(cat "$PIDF" || true)
  if [[ -n "${old:-}" ]] && kill -0 "$old" 2>/dev/null; then
    echo "already running pid=$old"
    exit 0
  fi
fi

# Stop leftover bare workers (not this watchdog).
# Only match our experiment python entrypoints.
pkill -f 'new_experiment.ral_v2.refinement_run --object-id bottle' 2>/dev/null || true
pkill -f 'new_experiment.experiments.e08_downstream_robot.run_fixed_m' 2>/dev/null || true
sleep 2

setsid bash "$ROOT/ral_v2/watchdog_post_lexmin.sh" </dev/null >/dev/null 2>&1 &
echo $! >"$PIDF"
echo "started post_lexmin watchdog pid=$(cat "$PIDF")"
echo "MEM_MIN_GB=$MEM_MIN_GB MAX_NEW_HARD=$MAX_NEW_HARD MAX_NEW_REPAIR=$MAX_NEW_REPAIR MAX_NEW_QUALITY=$MAX_NEW_QUALITY"
