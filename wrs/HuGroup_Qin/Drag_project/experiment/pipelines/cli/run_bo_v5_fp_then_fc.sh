#!/usr/bin/env bash
# Sequential FP then FC two-stage BO with auto-resume on crash.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
export PYTHONPATH=.
PY=/home/lqin/miniconda3/envs/wrs/bin/python
CFG=experiment/pipelines/pipeline_configs/core_exp.example.json
BO_ROOT=experiment/results/paper/bo_v5_cmp
mkdir -p "$BO_ROOT"
LOCK="$BO_ROOT/bo_seq.lock"
exec 9>"$LOCK"
if ! flock -n 9; then
  echo "[bo_seq] another orchestrator holds $LOCK; exiting"
  exit 0
fi
echo "[bo_seq] acquired lock pid=$$ $(date -Is)"

run_case() {
  local case="$1"
  local out="$BO_ROOT/$case"
  mkdir -p "$out"
  if [[ -f "$out/${case}_best.json" ]]; then
    echo "[bo_seq] $case already has best.json; skipping"
    return 0
  fi
  local attempt=0
  while [[ ! -f "$out/${case}_best.json" ]]; do
    attempt=$((attempt + 1))
    echo "[bo_seq] starting $case attempt=$attempt $(date -Is)"
    set +e
    "$PY" -m experiment.pipelines.cli.run_bo_v5 \
      --base_config "$CFG" \
      --case "$case" \
      --n_cal 30 --n_trials 60 --stage2_top 8 --seed 0 \
      --S 10 --K 5 --opt_steps 10 \
      --out_dir "$out" \
      --device cuda \
      >> "$out/run.log" 2>&1
    local rc=$?
    set -e
    if [[ -f "$out/${case}_best.json" ]]; then
      echo "[bo_seq] finished $case $(date -Is)"
      return 0
    fi
    echo "[bo_seq] $case exited rc=$rc without best.json; sleep 30 and resume" >&2
    sleep 30
  done
}

run_case feasible_preserve
run_case feasible_connectivity
echo "[bo_seq] both cases done"
