#!/bin/bash
# Cross-object parallel rest. Same object never concurrent. Watchdog + resume.
set -euo pipefail
ROOT="/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project"
PY="/home/lqin/miniconda3/envs/wrs/bin/python"
export PYTHONPATH="/home/lqin/Desktop/wrs:${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
cd "$ROOT"
LOG="$ROOT/ral_v2/logs/paired_v1"
mkdir -p "$LOG"
OBJECTS=(bottle bunny big_screwer mug pitcher)
MASTER="$LOG/rest_parallel.log"

wd() {
  local name="$1"
  local timeout="$2"
  shift 2
  local rc=0
  echo "[$(date -Iseconds)] start $name" | tee -a "$MASTER"
  set +e
  "$PY" -m new_experiment.ral_v2.watchdog \
    --rss-mb 20000 --mem-floor-mb 1500 --gpu-mb 0 --timeout "$timeout" --retries 2 \
    --fail-log "$LOG/${name}.fail.json" --cwd "$ROOT" -- "$@" >>"$LOG/${name}.log" 2>&1
  rc=$?
  set -e
  echo "[$(date -Iseconds)] done $name rc=$rc" | tee -a "$MASTER"
  if [[ $rc -ne 0 && $rc -ne 75 ]]; then
    return "$rc"
  fi
  return "$rc"
}

loop_until_zero() {
  local name="$1"
  local timeout="$2"
  shift 2
  local rc=75
  while [[ $rc -eq 75 ]]; do
    set +e
    wd "$name" "$timeout" "$@"
    rc=$?
    set -e
    if [[ $rc -eq 75 ]]; then
      echo "[$(date -Iseconds)] checkpoint $name; continuing" | tee -a "$MASTER"
    fi
  done
  return "$rc"
}

wait_objects() {
  local pids=("$@")
  local fail=0
  set +e
  for pid in "${pids[@]}"; do
    wait "$pid"
  done
  set -e
  for oid in "${OBJECTS[@]}"; do
    local rc
    rc=$(cat "$LOG/obj_${oid}.rc" 2>/dev/null || echo 1)
    if [[ "$rc" -ne 0 ]]; then
      echo "object $oid failed rc=$rc" | tee -a "$MASTER"
      fail=1
    fi
  done
  if [[ "$fail" -ne 0 ]]; then
    exit 1
  fi
}

echo "[$(date -Iseconds)] REST_PARALLEL_START" | tee -a "$MASTER"
if ! pgrep -f "new_experiment.ral_v2.pipeline_status --loop" >/dev/null; then
  "$PY" -m new_experiment.ral_v2.pipeline_status --loop 20 \
    >>"$LOG/pipeline_status_loop.log" 2>&1 &
fi
"$PY" -m new_experiment.ral_v2.write_ebm_gate

run_e02_object() {
  local oid="$1"
  local rc=0
  for sub in G10 G20 G40; do
    set +e
    wd "e02_${oid}_${sub}" 86400 "$PY" -m new_experiment.ral_v2.run_e02_paired \
      --object-id "$oid" --subset "$sub"
    rc=$?
    set -e
    if [[ $rc -ne 0 && $rc -ne 75 ]]; then
      echo "$rc" > "$LOG/obj_${oid}.rc"
      return "$rc"
    fi
  done
  echo 0 > "$LOG/obj_${oid}.rc"
}

pids=()
for oid in "${OBJECTS[@]}"; do
  run_e02_object "$oid" &
  pids+=($!)
  sleep 8
done
wait_objects "${pids[@]}"

"$PY" -m new_experiment.ral_v2.freeze_jsum_scales
"$PY" -m new_experiment.ral_v2.summarize_e02_paired
set +e
wd rank_sens_alpha_all 43200 "$PY" -m new_experiment.ral_v2.run_alpha_e_sensitivity
rc=$?
set -e
if [[ $rc -ne 0 && $rc -ne 75 ]]; then
  exit "$rc"
fi

run_opt_object() {
  local oid="$1"
  local rc=0
  for sub in G10 G20 G40; do
    for kind in refinement repair; do
      set +e
      loop_until_zero "opt_${oid}_${sub}_${kind}" 21600 \
        "$PY" -m new_experiment.ral_v2.run_paired_optimization \
        --object-id "$oid" --subset "$sub" --cohort-kind "$kind" --max-new-trials 2
      rc=$?
      set -e
      if [[ $rc -ne 0 ]]; then
        echo "$rc" > "$LOG/obj_${oid}.rc"
        return "$rc"
      fi
    done
  done
  set +e
  loop_until_zero "${oid}_baselines" 21600 \
    "$PY" -m new_experiment.ral_v2.run_paired_optimization \
    --object-id "$oid" --subset G20 --cohort-kind refinement \
    --methods cma_j_pos cma_j_esdp_without_beta cma_j_best cma_j_sum cma_j_esdp --max-new-trials 2
  rc=$?
  set -e
  if [[ $rc -ne 0 ]]; then
    echo "$rc" > "$LOG/obj_${oid}.rc"
    return "$rc"
  fi
  if [[ "$oid" == "bottle" ]]; then
    set +e
    loop_until_zero bottle_opt_compare 21600 \
      "$PY" -m new_experiment.ral_v2.run_paired_optimization \
      --object-id bottle --subset G20 --cohort-kind refinement \
      --methods cma_j_esdp gd_j_esdp langevin_j_esdp random_j_esdp --max-new-trials 2
    rc=$?
    set -e
    if [[ $rc -ne 0 ]]; then
      echo "$rc" > "$LOG/obj_${oid}.rc"
      return "$rc"
    fi
    set +e
    loop_until_zero bottle_hard_cma 21600 \
      "$PY" -m new_experiment.ral_v2.run_paired_optimization \
      --object-id bottle --subset G20 --cohort-kind refinement \
      --methods cma_hard --max-new-trials 2
    rc=$?
    set -e
    if [[ $rc -ne 0 ]]; then
      echo "$rc" > "$LOG/obj_${oid}.rc"
      return "$rc"
    fi
  fi
  echo 0 > "$LOG/obj_${oid}.rc"
}

pids=()
for oid in "${OBJECTS[@]}"; do
  run_opt_object "$oid" &
  pids+=($!)
  sleep 8
done
wait_objects "${pids[@]}"

"$PY" -m new_experiment.ral_v2.run_grasp_size_paired

run_post_object() {
  local oid="$1"
  local rc=0
  set +e
  loop_until_zero "down_$oid" 21600 \
    "$PY" -m new_experiment.ral_v2.run_downstream_paired --object-id "$oid" --max-new-tasks 1
  rc=$?
  set -e
  if [[ $rc -ne 0 ]]; then
    echo "$rc" > "$LOG/obj_${oid}.rc"
    return "$rc"
  fi
  set +e
  loop_until_zero "fullplan_$oid" 21600 \
    "$PY" -m new_experiment.ral_v2.run_full_plan_paired --object-id "$oid" --max-new 4
  rc=$?
  set -e
  if [[ $rc -ne 0 ]]; then
    echo "$rc" > "$LOG/obj_${oid}.rc"
    return "$rc"
  fi
  "$PY" -m new_experiment.ral_v2.audit_full_plan_cells --object-id "$oid" --freeze
  set +e
  loop_until_zero "fullplan_pol_$oid" 21600 \
    "$PY" -m new_experiment.ral_v2.run_full_plan_paired --object-id "$oid" --policy all --max-new 2
  rc=$?
  set -e
  if [[ $rc -ne 0 ]]; then
    echo "$rc" > "$LOG/obj_${oid}.rc"
    return "$rc"
  fi
  set +e
  loop_until_zero "rank_sens_$oid" 43200 \
    "$PY" -m new_experiment.ral_v2.run_sensitivity_paired --object-id "$oid"
  rc=$?
  set -e
  if [[ $rc -ne 0 ]]; then
    echo "$rc" > "$LOG/obj_${oid}.rc"
    return "$rc"
  fi
  for alpha in 16 32 64 128; do
    for kind in refinement repair; do
      set +e
      loop_until_zero "opt_sens_${oid}_alpha_${alpha}_${kind}" 21600 \
        "$PY" -m new_experiment.ral_v2.run_optimization_sensitivity \
        --object-id "$oid" --parameter alpha_e --value "$alpha" \
        --cohort-kind "$kind" --max-new-trials 2
      rc=$?
      set -e
      if [[ $rc -ne 0 ]]; then
        echo "$rc" > "$LOG/obj_${oid}.rc"
        return "$rc"
      fi
    done
  done
  for lambda in 0.1 0.25 0.5 1.0; do
    for kind in refinement repair; do
      set +e
      loop_until_zero "opt_sens_${oid}_lambda_${lambda}_${kind}" 21600 \
        "$PY" -m new_experiment.ral_v2.run_optimization_sensitivity \
        --object-id "$oid" --parameter lambda --value "$lambda" \
        --cohort-kind "$kind" --max-new-trials 2
      rc=$?
      set -e
      if [[ $rc -ne 0 ]]; then
        echo "$rc" > "$LOG/obj_${oid}.rc"
        return "$rc"
      fi
    done
  done
  "$PY" -m new_experiment.ral_v2.summarize_optimization_sensitivity --object-id "$oid"
  echo 0 > "$LOG/obj_${oid}.rc"
}

pids=()
for oid in "${OBJECTS[@]}"; do
  run_post_object "$oid" &
  pids+=($!)
  sleep 8
done
wait_objects "${pids[@]}"

"$PY" -m new_experiment.ral_v2.prepare_nova2_protocol
"$PY" -m new_experiment.ral_v2.summarize_paired
"$PY" -m new_experiment.ral_v2.summarize_full_plan_policies
"$PY" -m new_experiment.ral_v2.plot_paired
"$PY" -m new_experiment.ral_v2.completeness_report
"$PY" -m new_experiment.ral_v2.fill_paper_paired
echo ALL_REST_PARALLEL_DONE "$(date -Iseconds)" | tee -a "$MASTER"
