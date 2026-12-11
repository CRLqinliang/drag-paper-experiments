#!/usr/bin/env bash
set -euo pipefail
ROOT=/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
source /home/lqin/miniconda3/etc/profile.d/conda.sh
conda activate wrs
export PYTHONPATH="/home/lqin/Desktop/wrs:${ROOT}${PYTHONPATH:+:$PYTHONPATH}"
cd "$ROOT"
FIGDIR="$ROOT/paper/figs/e03"
mkdir -p "$FIGDIR"
for OBJ in bottle bunny big_screwer; do
  RES="$ROOT/ral_v2/${OBJ}/results/RAL_E03_matched_v3"
  [[ -f "$RES/trials.jsonl" ]] || continue
  python -m new_experiment.ral_v2.plot_e03_refinement --object-id "$OBJ" --results "$RES" --split refinement_test
  mkdir -p "$FIGDIR/$OBJ"
  cp -f "$RES/plots"/fig*.png "$RES/plots"/fig*.pdf "$RES/plots"/*summary*.json "$FIGDIR/$OBJ/" 2>/dev/null || true
done
# default paper figs: bottle
cp -f "$FIGDIR/bottle"/fig*.png "$FIGDIR/" 2>/dev/null || true
echo "plots -> $FIGDIR"
