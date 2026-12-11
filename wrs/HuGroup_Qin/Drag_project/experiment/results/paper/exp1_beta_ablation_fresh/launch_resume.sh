#!/bin/bash
# Resume-friendly per-task Exp1 β ablation (fresh). Survives Cursor disconnects via systemd-run.
set -u
source /home/lqin/miniconda3/etc/profile.d/conda.sh
conda activate wrs
cd /home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
export PYTHONPATH=.
OUTDIR=experiment/results/paper/exp1_beta_ablation_fresh
LOG=$OUTDIR/resume_run.log
SUMMARY=experiment/results/paper/exp1_v2/exp1_v2_summary.json

echo "RESUME_START $(date)" | tee -a "$LOG"

mapfile -t TASKS < <(python -c "import json; print('\n'.join(json.load(open('$SUMMARY'))['task_ids']))")
echo "n_tasks=${#TASKS[@]}" | tee -a "$LOG"

for i in "${!TASKS[@]}"; do
  idx=$((i+1))
  tid="${TASKS[$i]}"
  out="$OUTDIR/_batch${idx}.json"
  if [ -f "$out" ]; then
    # validate non-empty
    ok=$(python -c "import json; d=json.load(open('$out')); print(1 if d and d[0].get('entries') else 0)" 2>/dev/null || echo 0)
    if [ "$ok" = "1" ]; then
      echo "$(date +%H:%M:%S) SKIP batch $idx $tid" | tee -a "$LOG"
      continue
    fi
    echo "$(date +%H:%M:%S) REWRITE incomplete $out" | tee -a "$LOG"
    rm -f "$out"
  fi
  echo "$(date +%H:%M:%S) RUN batch $idx $tid seed_offset=$i" | tee -a "$LOG"
  # Run worker in foreground under this script (script itself launched via systemd)
  python -u -m experiment.pipelines.cli.run_exp1_beta_ablation_fresh \
    --base_config experiment/pipelines/pipeline_configs/core_exp.example.json \
    --cache experiment/trajectory_cache/data/bspline_near_infeasible_smoke_bottle_57.pkl \
    --family_aware_checkpoint family_aware_ebm/checkpoints/family_aware_ebm/best.pt \
    --grasp_only_checkpoint family_aware_ebm/checkpoints/grasp_only_ebm/best.pt \
    --out_dir "$OUTDIR" \
    --tasks_per_worker 1 --max_rss_mb 9000 \
    --_worker_task_ids "[\"$tid\"]" \
    --_worker_out_file "$out" \
    --_worker_seed_offset "$i" \
    >> "$LOG" 2>&1
  ec=$?
  if [ $ec -ne 0 ] || [ ! -f "$out" ]; then
    echo "FAIL batch $idx ec=$ec $(date)" | tee -a "$LOG"
    echo "EXIT:$ec" | tee -a "$LOG"
    exit $ec
  fi
  echo "$(date +%H:%M:%S) DONE batch $idx" | tee -a "$LOG"
done

echo "AGGREGATE $(date)" | tee -a "$LOG"
python -u - <<'PY' >> "$LOG" 2>&1
import json, time
from pathlib import Path
from experiment.protocol_v2.exp1_beta_ablation import (
    AblationEntry, aggregate_ablation, dump_task_entries, write_ablation_tex,
)
out_dir = Path("experiment/results/paper/exp1_beta_ablation_fresh")
summary_src = json.loads(Path("experiment/results/paper/exp1_v2/exp1_v2_summary.json").read_text())
task_ids = list(summary_src["task_ids"])
task_entries = {}
for i, tid in enumerate(task_ids, 1):
    rows = json.loads((out_dir / f"_batch{i}.json").read_text())
    assert rows and rows[0]["task_id"] == tid, (i, tid, rows[0].get("task_id") if rows else None)
    task_entries[tid] = [AblationEntry(**e) for e in rows[0]["entries"]]
t0 = time.perf_counter()  # wall already spent; keep field for schema
summary = aggregate_ablation(task_entries)
summary["elapsed_sec"] = None
summary["task_ids"] = list(task_entries.keys())
summary["mode"] = "fresh_common_pool_with_hgdp"
(out_dir / "exp1_beta_ablation_summary.json").write_text(json.dumps(summary, indent=2))
dump_task_entries(out_dir / "exp1_beta_ablation_entries.json", task_entries)
write_ablation_tex(summary, out_dir / "exp1_beta_ablation.tex")
print(json.dumps(summary["methods"], indent=2))
print(f"[beta_fresh] done -> {out_dir}")
PY
echo "EXIT:0 $(date)" | tee -a "$LOG"
