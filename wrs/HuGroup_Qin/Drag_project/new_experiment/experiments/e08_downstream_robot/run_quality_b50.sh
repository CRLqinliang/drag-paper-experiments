#!/usr/bin/env bash
# Equal-C* quality: heuristic-ordered full skeleton scan + Success@P (MC).
set -euo pipefail

ROOT="/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project"
PY="/home/lqin/miniconda3/envs/wrs/bin/python"
cd "$ROOT"
export PYTHONUNBUFFERED=1
export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

OBJECT_ID="${OBJECT_ID:-bottle}"
CSTAR="${CSTAR:-1}"
SEED="${SEED:-101}"
MAX_NEW_TASKS="${MAX_NEW_TASKS:-8}"
N_REPLICATES="${N_REPLICATES:-1}"
LOG_DIR="${LOG_DIR:-${ROOT}/ral_v2/logs/e08_quality_full_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$LOG_DIR"

cfg="${ROOT}/new_experiment/configs/experiment_ral_v2_${OBJECT_ID}.yaml"
if [[ "$CSTAR" == "1" ]]; then
  pool="${ROOT}/ral_v2/${OBJECT_ID}/e08_pool_fixed_m"
  groups="Min-J-C1,Max-J-C1,Random-C1,Max-W1"
  out="${ROOT}/ral_v2/${OBJECT_ID}/results/e08_downstream_quality_full"
elif [[ "$CSTAR" == "2" ]]; then
  pool="${ROOT}/ral_v2/${OBJECT_ID}/e08_pool_cstar2_m"
  if [[ ! -f "${pool}/tasks.json" ]]; then
    pool="${ROOT}/ral_v2/${OBJECT_ID}/e08_pool_cstar2"
  fi
  groups="Min-J-C2,Max-J-C2,Random-C2,Max-W2"
  out="${ROOT}/ral_v2/${OBJECT_ID}/results/e08_downstream_quality_full_c2"
else
  echo "CSTAR must be 1 or 2" >&2
  exit 2
fi

echo "[$(date '+%F %T')] plan C*=${CSTAR} pool=${pool} out=${out} max_new=${MAX_NEW_TASKS} n_rep=${N_REPLICATES} order=heuristic full-scan" | tee -a "${LOG_DIR}/run.log"

attempt=0
max_attempts="${MAX_ATTEMPTS:-200}"
rc=1
while (( attempt < max_attempts )); do
  attempt=$((attempt + 1))
  set +e
  "$PY" -m new_experiment.experiments.e08_downstream_robot.run_fixed_m \
    --config "$cfg" --pool "$pool" --output "$out" --object-id "$OBJECT_ID" \
    --grasp-subsets G10 --action-types release \
    --groups "$groups" \
    --c-star "$CSTAR" --evaluation-objective quality \
    --skeleton-budget 0 --scan-cap 0 --skel-order heuristic \
    --n-replicates "$N_REPLICATES" \
    --rrt-max-time 12 --seed "$SEED" --resume --max-new-tasks "$MAX_NEW_TASKS" \
    2>&1 | tee -a "${LOG_DIR}/run.log"
  rc=${PIPESTATUS[0]}
  set -e
  if (( rc == 0 )); then
    break
  fi
  # 75 = soft recycle after --max-new-tasks; 137/9 = OOM / SIGKILL — resume
  if (( rc == 75 || rc == 137 || rc == 9 )); then
    echo "[$(date '+%F %T')] recycle rc=${rc} attempt=${attempt}" | tee -a "${LOG_DIR}/run.log"
    sleep 15
    continue
  fi
  echo "[$(date '+%F %T')] fail rc=${rc} attempt=${attempt}; sleep 10" | tee -a "${LOG_DIR}/run.log"
  sleep 10
done
if (( rc != 0 )); then
  echo "[$(date '+%F %T')] gave up rc=${rc}" | tee -a "${LOG_DIR}/run.log"
  exit "$rc"
fi

"$PY" -m new_experiment.experiments.e08_downstream_robot.analyze_quality \
  --rows "${out}/e08_fixed_m_trials.jsonl" --output "${out}/analysis" \
  --bootstrap 2000 --seed "$SEED" --p-sweep 1,10,50 \
  2>&1 | tee -a "${LOG_DIR}/analyze.log"
