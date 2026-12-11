#!/usr/bin/env bash
# Stop watchdog + workers by PID files / exact argv match (safe).
set -euo pipefail
ROOT=/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
LOG_DIR="$ROOT/ral_v2/logs"

kill_pid() {
  local p="$1"
  [[ -n "$p" && "$p" =~ ^[0-9]+$ ]] || return 0
  kill -TERM "$p" 2>/dev/null || true
  sleep 2
  kill -KILL "$p" 2>/dev/null || true
}

if [[ -f "$LOG_DIR/e03_watchdog.pid" ]]; then
  kill_pid "$(cat "$LOG_DIR/e03_watchdog.pid")"
  rm -f "$LOG_DIR/e03_watchdog.pid"
fi
if [[ -f "$LOG_DIR/e03_worker.pid" ]]; then
  kill_pid "$(cat "$LOG_DIR/e03_worker.pid")"
  rm -f "$LOG_DIR/e03_worker.pid"
fi

# orphans: exact module argv
while read -r p; do
  [[ -n "$p" ]] || continue
  kill_pid "$p"
done < <(pgrep -f 'new_experiment.ral_v2.refinement_run' || true)

while read -r p; do
  [[ -n "$p" ]] || continue
  kill_pid "$p"
done < <(pgrep -f 'ral_v2/watchdog_e03.sh' || true)

echo stopped
ps -ef | grep -E 'watchdog_e03|refinement_run' | grep -v grep || echo none
