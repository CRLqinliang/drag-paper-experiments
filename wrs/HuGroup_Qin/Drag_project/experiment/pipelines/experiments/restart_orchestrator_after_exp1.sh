#!/usr/bin/env bash
# Temporary one-shot: wait for Exp1 to finish, then kill the OLD orchestrator
# (started before the Exp1->BO->four-case reorder) and start the NEW one.
#
# IMPORTANT: launch this from a REAL terminal (same user session as the old
# orchestrator), NOT from a Cursor Agent sandbox — otherwise kill() gets
# Permission denied and a second orchestrator would race the first.
#
# Safe to leave running while Exp1 is in progress. Does NOT touch the Exp1
# consistency worker/watchdog (they exit once the summary is written).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$PROJECT_ROOT"

EXP1_SUMMARY="experiment/results/paper/exp1_consistency/consistency_summary.json"
ORCH_SCRIPT="experiment/pipelines/experiments/pipeline_orchestrator.sh"
ORCH_LOG="experiment/results/paper/pipeline_orchestrator.log"
RESTART_LOG="experiment/results/paper/restart_orchestrator_after_exp1.log"
POLL_SEC="${POLL_SEC:-60}"
OLD_ORCH_PID="${OLD_ORCH_PID:-137456}"

log() { echo "[restart-orch $(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$RESTART_LOG"; }
die() { log "FATAL: $*"; exit 1; }

# ---- signal a PID; return 0 on success, 1 on failure (incl. Permission denied) ----
can_signal() {
  local pid="$1"
  kill -0 "$pid" 2>/dev/null
}

kill_pid() {
  # $1=pid  $2=signal_name (TERM|KILL)
  local pid="$1" sig="${2:-TERM}"
  if ! kill -s "$sig" "$pid" 2>"${RESTART_LOG}.killerr"; then
    local err
    err=$(cat "${RESTART_LOG}.killerr" 2>/dev/null || true)
    rm -f "${RESTART_LOG}.killerr"
    log "kill -s ${sig} ${pid} FAILED: ${err:-unknown}"
    return 1
  fi
  rm -f "${RESTART_LOG}.killerr"
  return 0
}

wait_until_dead() {
  local pid="$1" timeout_sec="${2:-10}"
  local i=0
  while can_signal "$pid"; do
    sleep 1
    i=$((i + 1))
    if (( i >= timeout_sec )); then
      return 1
    fi
  done
  return 0
}

# ---- preflight: must be able to signal the old orchestrator NOW ----
log "preflight: self=$$ user=$(id -un) uid=$(id -u) OLD_ORCH_PID=${OLD_ORCH_PID}"

if ! can_signal "$OLD_ORCH_PID"; then
  # Distinguish "already dead" vs "Permission denied"
  if ps -p "$OLD_ORCH_PID" >/dev/null 2>&1; then
    die "cannot signal old orchestrator pid=${OLD_ORCH_PID} (Permission denied?). \
Relaunch this script from a REAL terminal in the same session that started the old orch, e.g.:
  cd ${PROJECT_ROOT}
  nohup bash ${SCRIPT_DIR}/restart_orchestrator_after_exp1.sh >> ${RESTART_LOG} 2>&1 &
Do NOT start a second orchestrator from a Cursor sandbox."
  else
    log "old orchestrator pid=${OLD_ORCH_PID} already gone (ok)"
  fi
else
  log "preflight OK: can signal old orchestrator pid=${OLD_ORCH_PID}"
fi

log "watching for Exp1 done (${EXP1_SUMMARY})"

while [[ ! -f "$EXP1_SUMMARY" ]]; do
  prog="experiment/results/paper/exp1_consistency/consistency_progress.json"
  if [[ -f "$prog" ]]; then
    n=$(python3 -c "import json; d=json.load(open('$prog')); print(len(d.get('done_tids',[])))" 2>/dev/null || echo "?")
    log "Exp1 not done yet (done_tids=${n}/100); sleeping ${POLL_SEC}s"
  else
    log "Exp1 not done yet (no progress file); sleeping ${POLL_SEC}s"
  fi
  # Re-check signal permission each poll (session may change)
  if ps -p "$OLD_ORCH_PID" >/dev/null 2>&1 && ! can_signal "$OLD_ORCH_PID"; then
    die "lost ability to signal old orch pid=${OLD_ORCH_PID} while waiting; aborting to avoid dual-orch"
  fi
  sleep "$POLL_SEC"
done

log "Exp1 summary present -> restarting orchestrator"

# ---- kill old orchestrator (hard fail if we cannot) ----
if ps -p "$OLD_ORCH_PID" >/dev/null 2>&1; then
  if ! can_signal "$OLD_ORCH_PID"; then
    die "Exp1 done but cannot kill old orch pid=${OLD_ORCH_PID} (Permission denied). \
Kill it manually from the original terminal, then start the new orch:
  kill ${OLD_ORCH_PID}
  nohup bash ${ORCH_SCRIPT} >> ${ORCH_LOG} 2>&1 &"
  fi
  log "sending TERM to old orchestrator pid=${OLD_ORCH_PID}"
  kill_pid "$OLD_ORCH_PID" TERM || die "TERM failed for pid=${OLD_ORCH_PID}"
  if ! wait_until_dead "$OLD_ORCH_PID" 8; then
    log "still alive after TERM; sending KILL"
    kill_pid "$OLD_ORCH_PID" KILL || die "KILL failed for pid=${OLD_ORCH_PID}"
    wait_until_dead "$OLD_ORCH_PID" 5 || die "pid=${OLD_ORCH_PID} still alive after KILL"
  fi
  log "old orchestrator pid=${OLD_ORCH_PID} is dead"
else
  log "old orchestrator pid=${OLD_ORCH_PID} already gone"
fi

# ---- clear any other bash still running the orchestrator script ----
# Match only real bash invocations of the script (not cursorsandbox wrappers).
mapfile -t leftover < <(
  pgrep -af "bash ${ORCH_SCRIPT}" 2>/dev/null \
    | grep -v cursorsandbox \
    | grep -v "builtin eval" \
    | grep -v "restart_orchestrator" \
    | awk '{print $1}' \
    || true
)
for pid in "${leftover[@]:-}"; do
  [[ -n "${pid:-}" ]] || continue
  [[ "$pid" == "$$" ]] && continue
  if ! can_signal "$pid"; then
    die "leftover orchestrator pid=${pid} exists but cannot be signaled; aborting to avoid dual-orch"
  fi
  log "killing leftover orchestrator bash pid=${pid}"
  kill_pid "$pid" TERM || die "failed to TERM leftover pid=${pid}"
  wait_until_dead "$pid" 5 || {
    kill_pid "$pid" KILL || true
    wait_until_dead "$pid" 3 || die "leftover pid=${pid} still alive"
  }
done

# Final guard: no orchestrator bash should remain
if pgrep -af "bash ${ORCH_SCRIPT}" 2>/dev/null \
    | grep -v cursorsandbox \
    | grep -v "builtin eval" \
    | grep -v "restart_orchestrator" \
    | grep -q .; then
  die "orchestrator bash still present after kill pass; refusing to start a second one. \
Remaining: $(pgrep -af "bash ${ORCH_SCRIPT}" | grep -v cursorsandbox | grep -v builtin || true)"
fi

log "starting NEW orchestrator -> ${ORCH_LOG}"
# setsid: detach from this shell's process group so a later kill of the
# restart script cannot take the new orch with it.
nohup setsid bash "$ORCH_SCRIPT" >> "$ORCH_LOG" 2>&1 < /dev/null &
NEW_PID=$!
disown "$NEW_PID" 2>/dev/null || true
sleep 2

if ! can_signal "$NEW_PID"; then
  # Child may have re-exec'd / exited into background; check by cmdline.
  if ! pgrep -af "bash ${ORCH_SCRIPT}" 2>/dev/null \
      | grep -v cursorsandbox \
      | grep -v "builtin eval" \
      | grep -v "restart_orchestrator" \
      | grep -q .; then
    die "NEW orchestrator failed to stay up (pid=${NEW_PID}). Check ${ORCH_LOG}"
  fi
fi

log "NEW orchestrator started (spawn_pid=${NEW_PID}; Exp1 already done -> skips to BO x4 with max_traj=30)"
log "verify with: pgrep -af 'bash ${ORCH_SCRIPT}' | grep -v cursorsandbox"
log "done"
