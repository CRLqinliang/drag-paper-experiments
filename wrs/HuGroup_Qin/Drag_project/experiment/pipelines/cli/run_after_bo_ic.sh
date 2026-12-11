#!/usr/bin/env bash
# Wait for IC Stage-2 knee, then run diagnostic → reverify → plots → publish.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"

BO_DIR="${BO_DIR:-experiment/results/paper/bo_ic}"
BASE_CONFIG="${BASE_CONFIG:-experiment/pipelines/pipeline_configs/core_exp.example.json}"
POLL_SEC="${POLL_SEC:-120}"

echo "[run_after_bo_ic] waiting for ${BO_DIR}/knee.json"
while [[ ! -f "${BO_DIR}/knee.json" ]]; do
  sleep "$POLL_SEC"
  if ! pgrep -f 'experiment.pipelines.cli.run_bo_ic' >/dev/null 2>&1; then
    if [[ ! -f "${BO_DIR}/knee.json" ]]; then
      echo "[run_after_bo_ic] BO process ended without knee.json" >&2
      exit 1
    fi
  fi
done

echo "[run_after_bo_ic] knee found; plotting pareto"
python -m experiment.pipelines.cli.plot_ic_pareto --bo_dir "$BO_DIR"

echo "[run_after_bo_ic] cmp diagnostic"
python -m experiment.pipelines.cli.run_ic_cmp_diagnostic \
  --base_config "$BASE_CONFIG" \
  --bo_dir "$BO_DIR"

echo "[run_after_bo_ic] plot diagnostic"
python -m experiment.pipelines.cli.plot_ic_diagnostic \
  --diagnostic_dir "$BO_DIR/diagnostic"

echo "[run_after_bo_ic] reverify / final manifest"
python -m experiment.pipelines.cli.run_ic_reverify \
  --base_config "$BASE_CONFIG" \
  --bo_dir "$BO_DIR"

echo "[run_after_bo_ic] publish"
python -m experiment.pipelines.cli.publish_ic_results --bo_dir "$BO_DIR"

echo "[run_after_bo_ic] done"
