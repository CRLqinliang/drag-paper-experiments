#!/usr/bin/env bash
# Always run RAL v2 jobs under conda env `wrs` (CUDA-capable torch).
set -euo pipefail
source /home/lqin/miniconda3/etc/profile.d/conda.sh
conda activate wrs
export PYTHONPATH="/home/lqin/Desktop/wrs:/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project${PYTHONPATH:+:$PYTHONPATH}"
cd /home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
exec "$@"
