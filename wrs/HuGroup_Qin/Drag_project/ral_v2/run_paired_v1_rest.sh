#!/bin/bash
# Remaining paired_v1 stages via artifact-driven scheduler.
set -euo pipefail
ROOT="/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project"
export PYTHONPATH="/home/lqin/Desktop/wrs:${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
cd "$ROOT"
exec /home/lqin/miniconda3/envs/wrs/bin/python -m new_experiment.ral_v2.experiment_scheduler
