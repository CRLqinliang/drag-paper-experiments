#!/bin/bash
# Resume after EBM gate. Pool collection is parallel per object.
set -euo pipefail
ROOT="/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project"
exec bash "$ROOT/ral_v2/run_paired_v1_pool_parallel.sh"
