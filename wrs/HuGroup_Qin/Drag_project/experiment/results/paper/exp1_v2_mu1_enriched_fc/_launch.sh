#!/usr/bin/env bash
set -uo pipefail
cd /home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
OUT=experiment/results/paper/exp1_v2_mu1_enriched_fc
LOG=$OUT/run.log
echo "[enriched_fc:launch] $(date -Is) waiting for GPU / recovery85 ..." | tee -a "$LOG"

while true; do
  free_mb=0
  if free_line=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1); then
    free_mb=$(echo "$free_line" | tr -d ' ')
  fi
  if ! pgrep -f 'run_ic_recovery85' >/dev/null 2>&1; then
    echo "[enriched_fc:launch] recovery85 not running; free=${free_mb}MiB" | tee -a "$LOG"
    break
  fi
  if [[ "${free_mb:-0}" -ge 5000 ]]; then
    echo "[enriched_fc:launch] GPU free=${free_mb}MiB (recovery still up)" | tee -a "$LOG"
    break
  fi
  echo "[enriched_fc:launch] waiting... free=${free_mb}MiB recovery85=yes" | tee -a "$LOG"
  sleep 120
done

echo "[enriched_fc:launch] $(date -Is) starting enriched pool" | tee -a "$LOG"
export PYTHONPATH=.
/home/lqin/miniconda3/envs/wrs/bin/python -m experiment.pipelines.cli.run_exp1_enriched_pool \
  --base_config experiment/pipelines/pipeline_configs/core_exp.example.json \
  --cache experiment/trajectory_cache/data/bspline_near_infeasible_full_bottle_57.pkl \
  --family_aware_checkpoint family_aware_ebm/checkpoints/family_aware_ebm/best.pt \
  --grasp_only_checkpoint family_aware_ebm/checkpoints/grasp_only_ebm/best.pt \
  --tasks_from_summary experiment/results/paper/exp1_v2_mu1/exp1_v2_summary.json \
  --extra_tasks_from_csv experiment/results/paper/exp1_beta_counterfactual/beta_counterfactual_raw.csv \
  --out_dir "$OUT" \
  --S 30 --opt_steps 10 \
  --n_critical_target 5 --max_extra_verify 40 \
  --extra_perturb_std 0.05 --extra_batch_size 8 \
  --tasks_per_worker 1 --max_rss_mb 10000 \
  --device cuda \
  2>&1 | tee -a "$LOG"
echo "[enriched_fc:launch] $(date -Is) exit=$?" | tee -a "$LOG"
