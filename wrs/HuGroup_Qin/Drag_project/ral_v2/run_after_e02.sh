#!/usr/bin/env bash
# After E02 finishes: freeze s_max on repair_calibration, then E04/E03.
set -euo pipefail
source /home/lqin/miniconda3/etc/profile.d/conda.sh
conda activate wrs
export PYTHONPATH=/home/lqin/Desktop/wrs:/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
cd /home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project

echo "=== wait for E02 parent PID=${E02_PID:-none} ==="
if [[ -n "${E02_PID:-}" ]]; then
  while kill -0 "$E02_PID" 2>/dev/null; do sleep 30; done
fi
echo "=== E02 parent finished $(date -Is); resume incomplete E02 if needed ==="
for oid in bottle bunny big_screwer; do
  echo "=== E02 resume $oid $(date -Is) ==="
  python -m new_experiment.ral_v2.run_e02_surrogate --object-id "$oid" --grasp-subset G20
done

for oid in bottle bunny big_screwer; do
  echo "=== s_max cal $oid $(date -Is) ==="
  python -m new_experiment.ral_v2.calibrate_smax --object-id "$oid" --n-seeds 1
done

for oid in bottle bunny big_screwer; do
  echo "=== E04 repair $oid $(date -Is) ==="
  python -m new_experiment.ral_v2.run_e04_repair --object-id "$oid" --methods proposed random initial
  echo "=== E03 refinement $oid $(date -Is) ==="
  python -m new_experiment.ral_v2.run_e03_refinement --object-id "$oid" --methods proposed random initial
done

# Bottle E02 ablations (gamma + grasp-only later if needed)
echo "=== Bottle gamma sensitivity $(date -Is) ==="
for g in 1 8 32 128; do
  python -m new_experiment.ral_v2.run_e02_surrogate \
    --object-id bottle --grasp-subset G20 --gamma-e "$g" \
    --out-dir "ral_v2/bottle/results/RAL_E02_gamma_${g}" \
    --max-tasks 20
done

echo "ALL POST-E02 DONE $(date -Is)"
