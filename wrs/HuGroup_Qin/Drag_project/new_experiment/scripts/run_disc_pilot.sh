#!/usr/bin/env bash
# Random sanity pilot on validate tasks only. Does not gate on learned > random.
# Never resumes old results_disc_pilot_opt.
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

CONFIG="${CONFIG:-${NEW_EXP}/configs/experiment_calibrated.yaml}"
CAL_OUT="${CAL_OUT:-${NEW_EXP}/experiments/cal_joint/results_recalibration}"
MANIFEST="${MANIFEST:-${CAL_OUT}/cal_task_split.json}"
N_SEEDS="${N_SEEDS:-3}"
LOG_DIR="${LOG_DIR:-${NEW_EXP}/logs/disc_pilot_recal_$(date +%Y%m%d_%H%M%S)}"
E04_OUT="${E04_OUT:-${NEW_EXP}/experiments/e04_feasible_refinement/results_disc_pilot_recal}"
E05_OUT="${E05_OUT:-${NEW_EXP}/experiments/e05_infeasible_repair/results_disc_pilot_recal}"
MAX_RETRIES="${MAX_RETRIES:-20}"
SLEEP_SEC="${SLEEP_SEC:-15}"
MEM_MIN_GB="${MEM_MIN_GB:-4}"
RSS_MAX_GB="${RSS_MAX_GB:-28}"
MEM_POLL_SEC="${MEM_POLL_SEC:-3}"

mkdir -p "${LOG_DIR}" "${E04_OUT}" "${E05_OUT}"

[[ -f "${MANIFEST}" ]] || { echo "missing ${MANIFEST}"; exit 1; }
[[ -f "${CONFIG}" ]] || { echo "missing ${CONFIG}"; exit 1; }

mem_avail_gb() {
  awk '/MemAvailable:/ { printf "%.3f", $2 / 1024 / 1024; exit }' /proc/meminfo
}
rss_gb() {
  local pid="$1"
  local kb
  kb="$(awk '/^VmRSS:/ { print $2; exit }' "/proc/${pid}/status" 2>/dev/null || echo 0)"
  awk -v kb="${kb:-0}" 'BEGIN { printf "%.3f", kb / 1024 / 1024 }'
}
log() { echo "[$(date '+%F %T')] $*" | tee -a "${LOG_DIR}/orchestrator.log"; }
kill_tree() {
  local pid="$1" c
  for c in $(pgrep -P "${pid}" 2>/dev/null || true); do kill -TERM "${c}" 2>/dev/null || true; done
  kill -TERM "${pid}" 2>/dev/null || true
  sleep 3
  for c in $(pgrep -P "${pid}" 2>/dev/null || true); do kill -KILL "${c}" 2>/dev/null || true; done
  if kill -0 "${pid}" 2>/dev/null; then kill -KILL "${pid}" 2>/dev/null || true; fi
}

run_with_retry() {
  local name="$1"; shift
  local logf="${LOG_DIR}/${name}.log"
  local attempt=1
  while (( attempt <= MAX_RETRIES )); do
    local avail; avail="$(mem_avail_gb)"
    log "${name} attempt ${attempt}/${MAX_RETRIES} MemAvailable=${avail}G"
    set +e
    "$@" >>"${logf}" 2>&1 &
    local pid=$! rc=0 reason=""
    while kill -0 "${pid}" 2>/dev/null; do
      avail="$(mem_avail_gb)"
      local rss; rss="$(rss_gb "${pid}")"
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
    log "${name} FAILED rc=${rc} reason=${reason:-none}; retry"
    sleep "${SLEEP_SEC}"
    attempt=$((attempt + 1))
  done
  log "${name} gave up"
  return 1
}

log "sanity pilot start config=${CONFIG} manifest=${MANIFEST}"

for M in random_bspline j_esdp; do
  run_with_retry "e04_${M}" python -m new_experiment.experiments.e04_feasible_refinement.run \
    --config "${CONFIG}" --split calibration \
    --task-manifest "${MANIFEST}" --manifest-stage validate \
    --methods "${M}" --n-seeds "${N_SEEDS}" \
    --output "${E04_OUT}" --resume --reuse-task-context
done

for M in random_union_mask j_esdp_union_mask; do
  run_with_retry "e05_${M}" python -m new_experiment.experiments.e05_infeasible_repair.run \
    --config "${CONFIG}" --split calibration \
    --task-manifest "${MANIFEST}" --manifest-stage validate \
    --methods "${M}" --n-seeds "${N_SEEDS}" \
    --output "${E05_OUT}" --resume --reuse-task-context
done

E04_OUT="${E04_OUT}" E05_OUT="${E05_OUT}" MANIFEST="${MANIFEST}" N_SEEDS="${N_SEEDS}" python - <<'PY' | tee -a "${LOG_DIR}/summary.txt"
import json, math, os, sys
from collections import defaultdict
from pathlib import Path

def rows(p):
    p = Path(p)
    if not p.is_file():
        return []
    return [json.loads(l) for l in p.open() if l.strip()]

man = json.loads(Path(os.environ["MANIFEST"]).read_text())
e04_ids = set(man["e04"]["validate_task_ids"])
e05_ids = set(man["e05"]["validate_task_ids"])
ns = int(os.environ["N_SEEDS"])
want_e04 = len(e04_ids) * ns
want_e05 = len(e05_ids) * ns
assert e04_ids and e05_ids

e04 = rows(Path(os.environ["E04_OUT"]) / "e04_rows.jsonl")
e05 = rows(Path(os.environ["E05_OUT"]) / "e05_rows.jsonl")

def check(sub, name, want_n, want_ids):
    errs = []
    if len(sub) != want_n:
        errs.append(f"{name}: n_rows={len(sub)} want {want_n}")
    got = {r["task_id"] for r in sub}
    if got != want_ids:
        errs.append(f"{name}: task_ids mismatch")
    seeds = sorted({int(r["seed"]) for r in sub})
    if seeds != list(range(ns)):
        errs.append(f"{name}: seeds={seeds} want {list(range(ns))}")
    keys = {(r["task_id"], r["seed"]) for r in sub}
    if len(keys) != len(sub):
        errs.append(f"{name}: duplicate task-seed rows")
    hashes = {r.get("e02_scale_hash") for r in sub}
    if len(hashes) != 1 or None in hashes:
        errs.append(f"{name}: mixed/missing e02_scale_hash {hashes}")
    for r in sub:
        for k in ("final_hard_pass", "runtime_proposal", "num_hgdp_calls"):
            v = r.get(k)
            if v is None or (isinstance(v, float) and not math.isfinite(v)):
                errs.append(f"{name}: non-finite {k}")
                break
    return errs

errs = []
for m in ("random_bspline", "j_esdp"):
    sub = [r for r in e04 if r.get("method") == m]
    errs += check(sub, f"e04/{m}", want_e04, e04_ids)
for m in ("random_union_mask", "j_esdp_union_mask"):
    sub = [r for r in e05 if r.get("method") == m]
    errs += check(sub, f"e05/{m}", want_e05, e05_ids)

if errs:
    print("SANITY FAIL")
    for e in errs:
        print(" -", e)
    sys.exit(1)

def mean_flag(rs, key):
    return sum(1.0 if r.get(key) else 0.0 for r in rs) / len(rs)

def parent_boot_ci(rs, key, n_boot=2000, seed=0):
    import numpy as np
    by = defaultdict(list)
    for r in rs:
        by[str(r.get("parent_id") or r["task_id"])].append(1.0 if r.get(key) else 0.0)
    parents = list(by)
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n_boot):
        sample = []
        for p in rng.choice(parents, size=len(parents), replace=True):
            sample.extend(by[p])
        means.append(sum(sample) / len(sample))
    lo, hi = float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))
    return lo, hi

print("=== E04 validate sanity (task-seed equal weight) ===")
for m in ("random_bspline", "j_esdp"):
    sub = [r for r in e04 if r["method"] == m]
    r0 = mean_flag(sub, "zero_release")
    print(f"{m:16s} R0_trial={r0:.3f} n={len(sub)}")

e04r = [r for r in e04 if r["method"] == "random_bspline"]
e04l = [r for r in e04 if r["method"] == "j_esdp"]
d04 = mean_flag(e04l, "zero_release") - mean_flag(e04r, "zero_release")
# paired-ish parent boot on learned-random per parent mean
by_p = defaultdict(lambda: {"l": [], "r": []})
for r in e04l:
    by_p[str(r.get("parent_id") or r["task_id"])]["l"].append(1.0 if r.get("zero_release") else 0.0)
for r in e04r:
    by_p[str(r.get("parent_id") or r["task_id"])]["r"].append(1.0 if r.get("zero_release") else 0.0)
import numpy as np
parents = list(by_p)
rng = np.random.default_rng(0)
diffs = []
for _ in range(2000):
    ds = []
    for p in rng.choice(parents, size=len(parents), replace=True):
        l = sum(by_p[p]["l"]) / len(by_p[p]["l"])
        r = sum(by_p[p]["r"]) / len(by_p[p]["r"])
        ds.append(l - r)
    diffs.append(sum(ds) / len(ds))
print(f"e04 learned-random R0={d04:+.3f} parent-boot95=[{np.quantile(diffs,0.025):+.3f},{np.quantile(diffs,0.975):+.3f}]")

print("\n=== E05 validate sanity ===")
for m in ("random_union_mask", "j_esdp_union_mask"):
    sub = [r for r in e05 if r["method"] == m]
    rt = mean_flag(sub, "final_hard_pass")
    tids = sorted({r["task_id"] for r in sub})
    r_task = sum(any(r.get("final_hard_pass") for r in sub if r["task_id"]==tid) for tid in tids)/len(tids)
    print(f"{m:22s} R_trial={rt:.3f} R_task={r_task:.3f} n={len(sub)}")
e05r = [r for r in e05 if r["method"] == "random_union_mask"]
e05l = [r for r in e05 if r["method"] == "j_esdp_union_mask"]
d05 = mean_flag(e05l, "final_hard_pass") - mean_flag(e05r, "final_hard_pass")
print(f"e05 learned-random R_trial={d05:+.3f}")
print(f"e05 random saturated? {mean_flag(e05r,'final_hard_pass') >= 0.9}")
print("NOTE: difference direction does NOT gate test reporting.")
print("SANITY OK")
PY

python -m new_experiment.datasets.audit_domain \
  --results "${E04_OUT}/e04_rows.jsonl" \
  --results "${E05_OUT}/e05_rows.jsonl" \
  --json-out "${LOG_DIR}/audit_results.json"
log "DONE"
