#!/usr/bin/env bash
# Formal Table III/IV test after recalibration + sanity pilot.
# Dual exclusive task shards per method; shared flock JSONL; finalize once.
# Uses frozen experiment_calibrated.yaml; never touches calibration cohorts for tuning.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NEW_EXP="$(cd "${SCRIPT_DIR}/.." && pwd)"
DRAG_ROOT="$(cd "${NEW_EXP}/.." && pwd)"
cd "${DRAG_ROOT}"
export PYTHONPATH="${DRAG_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1

if [[ "${CONDA_DEFAULT_ENV:-}" != "wrs" ]] && [[ -f "${HOME}/miniconda3/etc/profile.d/conda.sh" ]]; then
  # shellcheck source=/dev/null
  source "${HOME}/miniconda3/etc/profile.d/conda.sh"
  conda activate wrs
fi

CONFIG="${CONFIG:-${NEW_EXP}/configs/experiment_calibrated_e04_pareto.yaml}"
MANIFEST="${MANIFEST:-${NEW_EXP}/experiments/cal_joint/results_e04_pareto_cal/calibration_manifest.json}"
E04_OUT="${E04_OUT:-${NEW_EXP}/experiments/e04_feasible_refinement/results_test_pareto_50_k10}"
E05_OUT="${E05_OUT:-${NEW_EXP}/experiments/e05_infeasible_repair/results_test_pareto_config}"
LOG_DIR="${LOG_DIR:-${NEW_EXP}/logs/e04_e05_test_recal_$(date +%Y%m%d_%H%M%S)}"
MAX_RETRIES="${MAX_RETRIES:-20}"
SLEEP_SEC="${SLEEP_SEC:-15}"
MEM_MIN_GB="${MEM_MIN_GB:-8}"
RSS_MAX_GB="${RSS_MAX_GB:-24}"
MEM_POLL_SEC="${MEM_POLL_SEC:-3}"
STAGGER_SEC="${STAGGER_SEC:-15}"
E04_SHARD_A0="${E04_SHARD_A0:-0}"
E04_SHARD_A1="${E04_SHARD_A1:-25}"
E04_SHARD_B0="${E04_SHARD_B0:-25}"
E04_SHARD_B1="${E04_SHARD_B1:-50}"
E05_SHARD_A0="${E05_SHARD_A0:-0}"
E05_SHARD_A1="${E05_SHARD_A1:-50}"
E05_SHARD_B0="${E05_SHARD_B0:-50}"
E05_SHARD_B1="${E05_SHARD_B1:-100}"

mkdir -p "${LOG_DIR}" "${E04_OUT}" "${E05_OUT}"
[[ -f "${CONFIG}" && -f "${MANIFEST}" ]] || { echo "need calibrated config + manifest"; exit 1; }

mem_avail_gb() { awk '/MemAvailable:/ { printf "%.3f", $2 / 1024 / 1024; exit }' /proc/meminfo; }
rss_gb() {
  local pid="$1" kb
  kb="$(awk '/^VmRSS:/ { print $2; exit }' "/proc/${pid}/status" 2>/dev/null || echo 0)"
  awk -v kb="${kb:-0}" 'BEGIN { printf "%.3f", kb / 1024 / 1024 }'
}
log() { echo "[$(date '+%F %T')] $*" | tee -a "${LOG_DIR}/orchestrator.log"; }
kill_tree() {
  local pid="$1" c
  for c in $(pgrep -P "${pid}" 2>/dev/null || true); do kill_tree "${c}"; done
  kill -TERM "${pid}" 2>/dev/null || true
  sleep 3
  for c in $(pgrep -P "${pid}" 2>/dev/null || true); do kill -KILL "${c}" 2>/dev/null || true; done
  if kill -0 "${pid}" 2>/dev/null; then kill -KILL "${pid}" 2>/dev/null || true; fi
}

# Refuse unclean formal dirs: leftover initial rows or mismatched hashes.
preflight_out() {
  local exp="$1" out="$2" jsonl="$3"
  python - "${CONFIG}" "${exp}" "${out}" "${jsonl}" <<'PY'
import json, sys
from pathlib import Path
cfg_path, exp, out, jsonl = sys.argv[1:5]
from new_experiment.common.config import load_config
from new_experiment.common.cal_knobs import load_cal_knobs, load_shared_cal, e02_scale_hash
from new_experiment.common.cal_hash import cal_knobs_hash
from new_experiment.common.workspace_bounds import bounds_hash
from new_experiment.common.results_io import load_json
from new_experiment.paths import NEW_EXPERIMENT_ROOT

cfg = load_config(cfg_path)
shared = load_shared_cal(cfg)
ckh = cal_knobs_hash(load_cal_knobs(cfg, experiment=exp))
scale_h = shared.scale_hash or e02_scale_hash(shared.scale_file)
bh = bounds_hash("ebm")
cohort_name = "feasible_costly.json" if exp == "e04" else "infeasible_repair.json"
cohort = load_json(NEW_EXPERIMENT_ROOT / "datasets" / "cache" / cohort_name)
cohort_hash = cohort.get("cohort_hash")
path = Path(jsonl)
if not path.is_file() or path.stat().st_size == 0:
    sys.exit(0)
bad = []
for i, line in enumerate(path.open(), 1):
    line = line.strip()
    if not line:
        continue
    r = json.loads(line)
    if exp == "e04" and r.get("method") == "initial":
        bad.append(f"line {i}: method=initial")
    if r.get("config_hash") not in (None, cfg.config_hash):
        bad.append(f"line {i}: config_hash={r.get('config_hash')} != {cfg.config_hash}")
    if r.get("cohort_hash") not in (None, cohort_hash):
        bad.append(f"line {i}: cohort_hash mismatch")
    if r.get("cal_knobs_hash") not in (None, ckh):
        bad.append(f"line {i}: cal_knobs_hash mismatch")
    if r.get("e02_scale_hash") not in (None, scale_h):
        bad.append(f"line {i}: e02_scale_hash mismatch")
    if r.get("bounds_hash") not in (None, bh):
        bad.append(f"line {i}: bounds_hash mismatch")
    if len(bad) >= 5:
        break
if bad:
    print(f"REFUSE unclean {out}:", file=sys.stderr)
    for b in bad:
        print(f"  {b}", file=sys.stderr)
    sys.exit(2)
print(f"preflight ok {exp} {path}")
PY
}

run_shard_with_retry() {
  local name="$1"; shift
  local start="$1"; shift
  local end="$1"; shift
  local logf="${LOG_DIR}/${name}.log" attempt=1
  while (( attempt <= MAX_RETRIES )); do
    local avail
    avail="$(mem_avail_gb)"
    log "${name} [${start}:${end}] attempt ${attempt}/${MAX_RETRIES} MemAvailable=${avail}G"
    local wait_i=0
    while awk -v a="${avail}" -v m="${MEM_MIN_GB}" 'BEGIN { exit !(a + 0 < m + 0) }'; do
      wait_i=$((wait_i + 1))
      if (( wait_i > 60 )); then
        log "${name} still low mem; abort attempt"
        break
      fi
      log "${name} MemAvailable=${avail}G < ${MEM_MIN_GB}G; wait ${SLEEP_SEC}s"
      sleep "${SLEEP_SEC}"
      avail="$(mem_avail_gb)"
    done

    set +e
    "$@" --task-start "${start}" --task-end "${end}" >>"${logf}" 2>&1 &
    local pid=$! rc=0 reason=""
    while kill -0 "${pid}" 2>/dev/null; do
      local rss
      avail="$(mem_avail_gb)"; rss="$(rss_gb "${pid}")"
      if awk -v a="${avail}" -v m="${MEM_MIN_GB}" 'BEGIN { exit !(a + 0 < m + 0) }'; then
        kill_tree "${pid}"; wait "${pid}" 2>/dev/null; rc=137; reason="low_mem"; break
      fi
      if awk -v r="${rss}" -v m="${RSS_MAX_GB}" 'BEGIN { exit !(r + 0 > m + 0) }'; then
        kill_tree "${pid}"; wait "${pid}" 2>/dev/null; rc=137; reason="high_rss"; break
      fi
      sleep "${MEM_POLL_SEC}"
    done
    if [[ -z "${reason}" ]]; then wait "${pid}"; rc=$?; fi
    set -e
    if (( rc == 0 )); then log "${name} OK"; return 0; fi
    log "${name} FAILED rc=${rc} reason=${reason:-none}"
    sleep "${SLEEP_SEC}"
    attempt=$((attempt + 1))
  done
  return 1
}

run_method_dual() {
  local exp="$1" method="$2" out="$3"
  local mod a0 a1 b0 b1
  if [[ "${exp}" == "e04" ]]; then
    mod="new_experiment.experiments.e04_feasible_refinement.run"
    a0="${E04_SHARD_A0}"; a1="${E04_SHARD_A1}"
    b0="${E04_SHARD_B0}"; b1="${E04_SHARD_B1}"
  else
    mod="new_experiment.experiments.e05_infeasible_repair.run"
    a0="${E05_SHARD_A0}"; a1="${E05_SHARD_A1}"
    b0="${E05_SHARD_B0}"; b1="${E05_SHARD_B1}"
  fi
  local base=(
    python -m "${mod}"
    --config "${CONFIG}" --split test --methods "${method}"
    --output "${out}" --n-seeds 3 --resume --worker-only --reuse-task-context
  )
  run_shard_with_retry "${exp}_${method}_w0" "${a0}" "${a1}" "${base[@]}" &
  local s0=$!
  sleep "${STAGGER_SEC}"
  run_shard_with_retry "${exp}_${method}_w1" "${b0}" "${b1}" "${base[@]}" &
  local s1=$!
  local rc0=0 rc1=0
  wait "${s0}" || rc0=$?
  wait "${s1}" || rc1=$?
  if (( rc0 != 0 || rc1 != 0 )); then
    log "${exp}_${method} dual FAILED rc0=${rc0} rc1=${rc1}"
    return 1
  fi
  log "${exp}_${method} dual OK"
}

# E04 Pareto formal: 7 methods (5 Langevin objectives + CMA-surrogate + Random-110).
E04_METHODS=(random_bspline j_pos j_esdp_only j_esdp_without_beta j_best j_esdp cma_es_surrogate)
E05_METHODS=(random_union_mask j_pos_union_mask j_esdp_only_union_mask j_esdp_without_beta_union_mask j_best_union_mask j_esdp_union_mask)

log "formal test start config=${CONFIG} E04=[${E04_SHARD_A0},${E04_SHARD_A1})+[${E04_SHARD_B0},${E04_SHARD_B1}) E05=[${E05_SHARD_A0},${E05_SHARD_A1})+[${E05_SHARD_B0},${E05_SHARD_B1}) RSS_MAX=${RSS_MAX_GB}G MEM_MIN=${MEM_MIN_GB}G"
preflight_out e04 "${E04_OUT}" "${E04_OUT}/e04_rows.jsonl"
preflight_out e05 "${E05_OUT}" "${E05_OUT}/e05_rows.jsonl"

for M in "${E04_METHODS[@]}"; do
  run_method_dual e04 "${M}" "${E04_OUT}"
done
python -m new_experiment.experiments.e04_feasible_refinement.run \
  --config "${CONFIG}" --split test --methods "${E04_METHODS[@]}" \
  --output "${E04_OUT}" --n-seeds 3 --finalize-only

for M in "${E05_METHODS[@]}"; do
  run_method_dual e05 "${M}" "${E05_OUT}"
done
python -m new_experiment.experiments.e05_infeasible_repair.run \
  --config "${CONFIG}" --split test --methods "${E05_METHODS[@]}" \
  --output "${E05_OUT}" --n-seeds 3 --finalize-only

python -m new_experiment.datasets.audit_domain \
  --results "${E04_OUT}/e04_rows.jsonl=1050" \
  --results "${E05_OUT}/e05_rows.jsonl=1800" \
  --json-out "${LOG_DIR}/audit_results.json"
log "DONE e04=${E04_OUT} e05=${E05_OUT}"
