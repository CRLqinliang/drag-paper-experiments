#!/bin/bash
set -u
source /home/lqin/miniconda3/etc/profile.d/conda.sh
conda activate wrs
cd /home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
export PYTHONPATH=.
OUTDIR=experiment/results/paper/exp1_beta_ablation_fresh
echo "START $(date) pid=$$" >> "$OUTDIR/full_run.log"
python -u -m experiment.pipelines.cli.run_exp1_beta_ablation_fresh \
  --base_config experiment/pipelines/pipeline_configs/core_exp.example.json \
  --cache experiment/trajectory_cache/data/bspline_near_infeasible_smoke_bottle_57.pkl \
  --family_aware_checkpoint family_aware_ebm/checkpoints/family_aware_ebm/best.pt \
  --grasp_only_checkpoint family_aware_ebm/checkpoints/grasp_only_ebm/best.pt \
  --tasks_from_summary experiment/results/paper/exp1_v2/exp1_v2_summary.json \
  --out_dir experiment/results/paper/exp1_beta_ablation_fresh \
  --tasks_per_worker 1 --max_rss_mb 9000 \
  >> "$OUTDIR/full_run.log" 2>&1
ec=$?
echo "EXIT:$ec $(date)" >> "$OUTDIR/full_run.log"
exit $ec
