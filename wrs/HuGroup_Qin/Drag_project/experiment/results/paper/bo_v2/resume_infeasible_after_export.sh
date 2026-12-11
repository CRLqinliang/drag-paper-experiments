#!/usr/bin/env bash
# Resume paused infeasible BO studies after Exp.1 width export + postprocess finish.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
cd "$ROOT"

BASE_CONFIG=experiment/pipelines/pipeline_configs/core_exp.example.json
CKPT=family_aware_ebm/checkpoints/family_aware_ebm/best.pt
LOG_ROOT=experiment/results/paper/bo_v2
EXPORT_LOG="$LOG_ROOT/../exp1_v2/export_width.log"
MIN_AVAIL_GB="${MIN_AVAIL_GB:-8}"

log() { echo "[bo_resume] $(date +%H:%M:%S) $*"; }

log "waiting for export_exp1_hgdp_counts to exit..."
while true; do
  if grep -q '\[export_exp1_hgdp_counts\] done' "$EXPORT_LOG" 2>/dev/null; then
    break
  fi
  if pgrep -af '^python.*export_exp1_hgdp_counts.*experiment/results/paper/exp1_v2([^_]|$)' >/dev/null 2>&1; then
    sleep 120
    tail -1 "$EXPORT_LOG" 2>/dev/null || true
    continue
  fi
  sleep 30
done

if ! grep -q '\[export_exp1_hgdp_counts\] done' "$EXPORT_LOG" 2>/dev/null; then
  log "export did not report done; see $EXPORT_LOG" >&2
  exit 1
fi
log "export done; waiting for postprocess_width.sh to exit..."
while pgrep -f 'postprocess_width.sh' >/dev/null 2>&1; do
  sleep 60
done
log "postprocess finished (or not running)"

log "waiting for >= ${MIN_AVAIL_GB}G available memory before starting BO..."
while true; do
  avail_gb=$(awk '/MemAvailable:/ {printf "%.1f", $2/1024/1024}' /proc/meminfo)
  log "MemAvailable=${avail_gb}G"
  if awk -v a="$avail_gb" -v m="$MIN_AVAIL_GB" 'BEGIN{exit !(a>=m)}'; then
    break
  fi
  sleep 60
done

run_bo() {
  local case="$1"
  mkdir -p "$LOG_ROOT/$case"
  log "resuming $case (sqlite checkpoint)"
  echo "[bo_resume] $(date -Iseconds) resuming after export/postprocess" >> "$LOG_ROOT/$case/run.log"
  PYTHONPATH=. nohup /home/lqin/miniconda3/envs/wrs/bin/python3 -m experiment.pipelines.cli.run_bo_v2 \
    --base_config "$BASE_CONFIG" \
    --family_aware_checkpoint "$CKPT" \
    --case "$case" \
    --n_cal 20 \
    --n_trials 30 \
    --out_dir "$LOG_ROOT/$case" \
    >> "$LOG_ROOT/$case/run.log" 2>&1 &
  echo $!
}

PID_IP=$(run_bo infeasible_preserve)
PID_IC=$(run_bo infeasible_connectivity)
log "started infeasible_preserve pid=$PID_IP infeasible_connectivity pid=$PID_IC"
wait "$PID_IP"; EC_IP=$?
wait "$PID_IC"; EC_IC=$?
log "done: IP=$EC_IP IC=$EC_IC"
if [ "$EC_IP" -eq 0 ] && [ "$EC_IC" -eq 0 ]; then
  log "INFEASIBLE_BO_RESUME_ALL_DONE"
else
  log "INFEASIBLE_BO_RESUME_PARTIAL_FAILURE"
  exit 1
fi
