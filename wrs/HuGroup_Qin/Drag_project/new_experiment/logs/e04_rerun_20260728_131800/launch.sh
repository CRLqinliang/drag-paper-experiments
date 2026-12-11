#!/usr/bin/env bash
set -u
export ONLY=e04
export RSS_MAX_GB=70
export MEM_MIN_GB=3
export MAX_RETRIES=30
export LOG_DIR=/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project/new_experiment/logs/e04_rerun_20260728_131800
cd /home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
exec bash new_experiment/scripts/run_e01_e07_full.sh
