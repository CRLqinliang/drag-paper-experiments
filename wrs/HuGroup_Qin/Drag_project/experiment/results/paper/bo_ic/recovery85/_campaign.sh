#!/usr/bin/env bash
# Wait for GPU headroom, then run recovery85 stages with hard gates.
# Resumes safely: completed stage artifacts are skipped.
set -euo pipefail
cd /home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
export PYTHONPATH=.
PY=/home/lqin/miniconda3/envs/wrs/bin/python
OUT=experiment/results/paper/bo_ic/recovery85
LOG=$OUT/campaign.log
RUNNER=experiment/results/paper/bo_ic/_run_ic_recovery85.sh
mkdir -p "$OUT"
ts(){ date +%Y-%m-%dT%H:%M:%S; }
log(){ echo "[$(ts)] $*" | tee -a "$LOG"; }

wait_gpu() {
  local need_mb="${1:-4000}"
  while true; do
    local free others
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
    others=$(pgrep -af 'miniconda3/envs/wrs/bin/python -m experiment' | grep -v recovery85 | grep -v cursorsandbox | grep -v '_campaign.sh' | wc -l || true)
    log "GPU free=${free}MiB other_expts=${others}"
    if [[ "$free" -ge "$need_mb" ]]; then
      return 0
    fi
    sleep 120
  done
}

log "CAMPAIGN RESUME/START"
wait_gpu 4000

if [[ ! -f "$OUT/holdout_task_ids.json" ]]; then
  log "STAGE freeze-holdout"
  bash "$RUNNER" freeze-holdout
else
  log "SKIP freeze-holdout (exists)"
fi

if [[ ! -f "$OUT/control_resolution/positive_controls.json" ]]; then
  log "STAGE controls"
  bash "$RUNNER" controls
else
  log "SKIP controls (exists)"
fi

if [[ ! -f "$OUT/control_resolution/summary_control_resolution.json" ]]; then
  log "STAGE control-resolution"
  bash "$RUNNER" control-resolution
else
  log "SKIP control-resolution (summary exists)"
fi

NCTRL=$("$PY" - <<'PY'
import json
from pathlib import Path
p=Path("experiment/results/paper/bo_ic/recovery85/control_resolution/summary_control_resolution.json")
s=json.loads(p.read_text())
print(13 if s.get("gate",{}).get("passed") else 8)
PY
)
log "control-resolution chose n_ctrl=${NCTRL}"

if [[ ! -f "$OUT/progressive/summary_progressive.json" ]]; then
  log "STAGE progressive"
  bash "$RUNNER" progressive
else
  log "SKIP progressive (summary exists)"
fi

if [[ ! -f "$OUT/progressive/failure_audit.json" ]]; then
  log "STAGE failure-audit"
  bash "$RUNNER" failure-audit
else
  log "SKIP failure-audit (exists)"
fi

PROG_PASS=$("$PY" - <<'PY'
import json
from pathlib import Path
p=Path("experiment/results/paper/bo_ic/recovery85/progressive/summary_progressive.json")
print("1" if p.exists() and json.loads(p.read_text()).get("gate",{}).get("passed") else "0")
PY
)
BRANCH_DIR="$OUT/progressive/failure_branch"
if [[ "$PROG_PASS" != "1" ]]; then
  if [[ ! -f "$BRANCH_DIR/progressive_r2.json" ]]; then
    log "progressive gate FAIL -> failure-branch"
    bash "$RUNNER" failure-branch
  else
    log "SKIP failure-branch (cells exist)"
  fi
fi

log "STAGE freeze-manifest"
bash "$RUNNER" freeze-manifest

if [[ ! -f "$OUT/full_protocol/summary_development.json" ]]; then
  log "STAGE full-development"
  bash "$RUNNER" full-development
else
  log "SKIP full-development (summary exists)"
fi

DEV_PASS=$("$PY" - <<'PY'
import json
from pathlib import Path
p=Path("experiment/results/paper/bo_ic/recovery85/full_protocol/summary_development.json")
print("1" if p.exists() and json.loads(p.read_text()).get("pass_26_of_30_each_seed") else "0")
PY
)
if [[ "$DEV_PASS" != "1" ]]; then
  log "DEVELOPMENT 26/30 FAIL — stop before confirmation"
  echo '{"status":"development_fail","stop":true}' > "$OUT/closure.json"
  exit 0
fi

if [[ ! -f "$OUT/full_protocol/summary_confirmation.json" ]]; then
  log "STAGE confirmation"
  bash "$RUNNER" confirmation
else
  log "SKIP confirmation (summary exists)"
fi

CONF_PASS=$("$PY" - <<'PY'
import json
from pathlib import Path
p=Path("experiment/results/paper/bo_ic/recovery85/full_protocol/summary_confirmation.json")
print("1" if p.exists() and json.loads(p.read_text()).get("pass_26_of_30_each_seed") else "0")
PY
)
if [[ "$CONF_PASS" != "1" ]]; then
  log "CONFIRMATION FAIL — do not claim 85%"
  echo '{"status":"confirmation_fail","stop":true}' > "$OUT/closure.json"
  exit 0
fi

if [[ ! -f "$OUT/holdout_eval/holdout_r2.json" ]]; then
  log "STAGE holdout-eval"
  bash "$RUNNER" holdout-eval
else
  log "SKIP holdout-eval"
fi
log "CAMPAIGN COMPLETE"
echo '{"status":"complete"}' > "$OUT/closure.json"
