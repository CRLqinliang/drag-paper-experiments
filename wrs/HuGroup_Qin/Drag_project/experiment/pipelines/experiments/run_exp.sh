#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
CONFIG_DIR="$PROJECT_ROOT/experiment/pipelines/pipeline_configs"
CONFIG="$CONFIG_DIR/core_exp.example.json"
GEN_SETTINGS="$CONFIG_DIR/generalization"
DATASET_SMOKE="$PROJECT_ROOT/experiment/results/paper/dataset_smoke"
DATASET_FULL="$PROJECT_ROOT/experiment/results/paper/dataset"
FULL_CACHE="$PROJECT_ROOT/experiment/trajectory_cache/data/bspline_near_infeasible_full_bottle_57.pkl"
CKPT="$PROJECT_ROOT/family_aware_ebm/checkpoints/family_aware_ebm/best.pt"

cd "$PROJECT_ROOT"
export PYTHONPATH=.

usage() {
  echo "Usage: $0 <command> [extra args]"
  echo
  echo "Commands (full runs use watchdog by default for OOM recovery):"
  echo "  build-dataset-smoke   Build index + 2+2 eval_set (smoke cache)"
  echo "  build-dataset-full    Build index + 100+100 eval_set (full cache; abort if missing)"
  echo "  exp1-smoke            Exp1 smoke via watchdog (2 feasible trajs)"
  echo "  exp1-full             Exp1 full via watchdog (100 feasible)"
  echo "  exp1-watchdog         Exp1 watchdog (pass extra args)"
  echo "  paper-smoke           Exp2/Exp3 smoke via watchdog (2 trajs/group)"
  echo "  paper-full            Exp2/Exp3 full via watchdog"
  echo "  paper-watchdog        Paper tables watchdog (pass extra args)"
  echo "  bo-smoke              BO smoke via watchdog (all4, 2 trials, 2 trajs)"
  echo "  bo-infeasible         BO infeasible_ctrl via watchdog (30 trials)"
  echo "  bo-feasible-conn      BO feasible_connectivity via watchdog (30 trials)"
  echo "  bo-infeasible-preserve BO infeasible_preserve via watchdog (30 trials)"
  echo "  bo-feasible-preserve  BO feasible_preserve via watchdog (30 trials)"
  echo "  bo-watchdog           BO watchdog (pass --study ... --sweep_out ...)"
  echo "  bo-v4-smoke           D_BS/lex BO smoke (all4, 1 traj, 1 trial)"
  echo "  bo-v4-wave1           D_BS/lex BO wave 1: FP + FC in parallel"
  echo "  bo-v4-wave2           D_BS/lex BO wave 2: IP + IC in parallel"
  echo "  bo-v4-watchdog        D_BS/lex BO watchdog for one case"
  echo "  apply-presets         Wire 4 BO bests -> preset_weights.json"
  echo "  qualitative           Fixed 5+5 preserve vs connectivity figure (Exp2c)"
  echo "  appendix-ablation     Appendix objective ablation table (fixed weights)"
  echo "  viz-infeasible        Visualize infeasible repair (proposed)"
  echo "  exp3-objects          Exp3 cross-object (dry-run scaffold; pass --dry_run)"
  echo "  exp4-unseen-grasps    Exp4 unseen grasp poses (dry-run scaffold)"
  echo "  exp5-grasp-counts     Exp5 grasp count scaling (dry-run scaffold)"
  echo "  core-smoke            Legacy core_exp smoke (3 trajs, 2 methods)"
}

cmd="${1:-}"
if [[ -z "$cmd" ]]; then
  usage
  exit 1
fi
shift

case "$cmd" in
  build-dataset-smoke)
    python3 -m experiment.pipelines.cli.build_dataset \
      --base_config "$CONFIG" \
      --smoke \
      --dataset_dir "$DATASET_SMOKE" "$@"
    ;;

  build-dataset-full)
    python3 -m experiment.pipelines.cli.build_dataset \
      --base_config "$CONFIG" \
      --full \
      --precomputed "$FULL_CACHE" \
      --dataset_dir "$DATASET_FULL" "$@"
    ;;

  exp1-smoke)
    nohup python3 -m experiment.pipelines.cli.run_consistency_watchdog \
      --base_config "$CONFIG" \
      --dataset_dir "$DATASET_SMOKE" \
      --max_traj 2 \
      --n_perturb 2 \
      --sweep_out experiment/results/paper/exp1_smoke "$@" \
      > experiment/results/paper/exp1_smoke/watchdog_stdout.log 2>&1 &
    echo "exp1-smoke watchdog started (pid $!)"
    ;;

  exp1-full|exp1-watchdog)
    mkdir -p experiment/results/paper/exp1_consistency
    nohup python3 -m experiment.pipelines.cli.run_consistency_watchdog \
      --base_config "$CONFIG" \
      --dataset_dir "$DATASET_FULL" \
      --precomputed "$FULL_CACHE" \
      --sweep_out experiment/results/paper/exp1_consistency "$@" \
      > experiment/results/paper/exp1_consistency/watchdog_stdout.log 2>&1 &
    echo "exp1 watchdog started (pid $!)"
    ;;

  paper-smoke)
    mkdir -p experiment/results/paper/smoke_v2
    nohup python3 -m experiment.pipelines.cli.run_paper_tables_watchdog \
      --base_config "$CONFIG" \
      --dataset_dir "$DATASET_SMOKE" \
      --table main \
      --max_traj 2 \
      --sweep_out experiment/results/paper/smoke_v2 "$@" \
      > experiment/results/paper/smoke_v2/watchdog_stdout.log 2>&1 &
    echo "paper-smoke watchdog started (pid $!)"
    ;;

  paper-full|paper-watchdog)
    mkdir -p experiment/results/paper/full_run1
    nohup python3 -m experiment.pipelines.cli.run_paper_tables_watchdog \
      --base_config "$CONFIG" \
      --dataset_dir "$DATASET_FULL" \
      --precomputed "$FULL_CACHE" \
      --table main \
      --sweep_out experiment/results/paper/full_run1 "$@" \
      > experiment/results/paper/full_run1/watchdog_stdout.log 2>&1 &
    echo "paper-full watchdog started (pid $!)"
    ;;

  bo-smoke)
    mkdir -p experiment/results/paper/bo_smoke_v2
    nohup python3 -m experiment.pipelines.cli.run_bo_watchdog \
      --base_config "$CONFIG" \
      --dataset_dir "$DATASET_SMOKE" \
      --study all4 \
      --n_trials 2 \
      --max_traj 2 \
      --apply_presets \
      --sweep_out experiment/results/paper/bo_smoke_v2 "$@" \
      > experiment/results/paper/bo_smoke_v2/watchdog_stdout.log 2>&1 &
    echo "bo-smoke watchdog started (pid $!)"
    ;;

  bo-infeasible)
    mkdir -p experiment/results/paper/bo_infeasible
    nohup python3 -m experiment.pipelines.cli.run_bo_watchdog \
      --base_config "$CONFIG" \
      --dataset_dir "$DATASET_FULL" \
      --precomputed "$FULL_CACHE" \
      --study infeasible_ctrl \
      --n_trials 30 \
      --max_traj 30 \
      --sweep_out experiment/results/paper/bo_infeasible "$@" \
      > experiment/results/paper/bo_infeasible/watchdog_stdout.log 2>&1 &
    echo "bo-infeasible watchdog started (pid $!)"
    ;;

  bo-feasible-conn)
    mkdir -p experiment/results/paper/bo_feasible_conn
    nohup python3 -m experiment.pipelines.cli.run_bo_watchdog \
      --base_config "$CONFIG" \
      --dataset_dir "$DATASET_FULL" \
      --precomputed "$FULL_CACHE" \
      --study feasible_connectivity \
      --n_trials 30 \
      --max_traj 30 \
      --sweep_out experiment/results/paper/bo_feasible_conn "$@" \
      > experiment/results/paper/bo_feasible_conn/watchdog_stdout.log 2>&1 &
    echo "bo-feasible-conn watchdog started (pid $!)"
    ;;

  bo-infeasible-preserve)
    mkdir -p experiment/results/paper/bo_infeasible_preserve
    nohup python3 -m experiment.pipelines.cli.run_bo_watchdog \
      --base_config "$CONFIG" \
      --dataset_dir "$DATASET_FULL" \
      --precomputed "$FULL_CACHE" \
      --study infeasible_preserve \
      --n_trials 30 \
      --max_traj 30 \
      --sweep_out experiment/results/paper/bo_infeasible_preserve "$@" \
      > experiment/results/paper/bo_infeasible_preserve/watchdog_stdout.log 2>&1 &
    echo "bo-infeasible-preserve watchdog started (pid $!)"
    ;;

  bo-feasible-preserve)
    mkdir -p experiment/results/paper/bo_feasible_preserve
    nohup python3 -m experiment.pipelines.cli.run_bo_watchdog \
      --base_config "$CONFIG" \
      --dataset_dir "$DATASET_FULL" \
      --precomputed "$FULL_CACHE" \
      --study feasible_preserve \
      --n_trials 30 \
      --max_traj 30 \
      --sweep_out experiment/results/paper/bo_feasible_preserve "$@" \
      > experiment/results/paper/bo_feasible_preserve/watchdog_stdout.log 2>&1 &
    echo "bo-feasible-preserve watchdog started (pid $!)"
    ;;

  bo-watchdog)
    python3 -m experiment.pipelines.cli.run_bo_watchdog \
      --base_config "$CONFIG" \
      --dataset_dir "$DATASET_FULL" \
      --precomputed "$FULL_CACHE" "$@"
    ;;

  bo-v4-smoke|bo-v3-smoke)
    # Wiring/GPU-only check (plan Sec. 5): 1 trajectory, 1 trial, tiny S/K,
    # run directly (no watchdog) since it finishes in well under a minute
    # per case.
    OUT="experiment/results/paper/bo_v4_dbs_smoke"
    mkdir -p "$OUT"
    for case in feasible_preserve feasible_connectivity infeasible_preserve infeasible_connectivity; do
      echo "[bo-v4-smoke] case=$case"
      python3 -m experiment.pipelines.cli.run_bo_v2 \
        --base_config "$CONFIG" \
        --cache "$FULL_CACHE" \
        --family_aware_checkpoint "$CKPT" \
        --case "$case" --n_cal 1 --n_trials 1 --S 2 --K 1 --opt_steps 2 \
        --trials_per_worker 1 \
        --out_dir "$OUT/$case" "$@"
    done
    ;;

  bo-v4-wave1|bo-v3-wave1)
    # Wave 1: feasible_preserve + feasible_connectivity, 2 GPU-resident
    # watchdogs at once (plan "2 cases at a time"). Each has its own
    # --out_dir/SQLite study, so they never collide.
    OUT="experiment/results/paper/bo_v4_dbs"
    mkdir -p "$OUT/feasible_preserve" "$OUT/feasible_connectivity"
    nohup python3 -m experiment.pipelines.cli.run_bo_watchdog --cli v2 \
      --base_config "$CONFIG" --precomputed "$FULL_CACHE" \
      --family_aware_checkpoint "$CKPT" \
      --case feasible_preserve --out_dir "$OUT/feasible_preserve" \
      --n_trials 30 --n_cal 30 --S 10 --K 5 --opt_steps 10 "$@" \
      > "$OUT/feasible_preserve/watchdog_stdout.log" 2>&1 &
    echo "bo-v4-wave1 feasible_preserve watchdog started (pid $!)"
    nohup python3 -m experiment.pipelines.cli.run_bo_watchdog --cli v2 \
      --base_config "$CONFIG" --precomputed "$FULL_CACHE" \
      --family_aware_checkpoint "$CKPT" \
      --case feasible_connectivity --out_dir "$OUT/feasible_connectivity" \
      --n_trials 30 --n_cal 30 --S 10 --K 5 --opt_steps 10 "$@" \
      > "$OUT/feasible_connectivity/watchdog_stdout.log" 2>&1 &
    echo "bo-v4-wave1 feasible_connectivity watchdog started (pid $!)"
    ;;

  bo-v4-wave2|bo-v3-wave2)
    # Wave 2: infeasible_preserve + infeasible_connectivity, same pattern.
    OUT="experiment/results/paper/bo_v4_dbs"
    mkdir -p "$OUT/infeasible_preserve" "$OUT/infeasible_connectivity"
    nohup python3 -m experiment.pipelines.cli.run_bo_watchdog --cli v2 \
      --base_config "$CONFIG" --precomputed "$FULL_CACHE" \
      --family_aware_checkpoint "$CKPT" \
      --case infeasible_preserve --out_dir "$OUT/infeasible_preserve" \
      --n_trials 30 --n_cal 30 --S 10 --K 5 --opt_steps 10 "$@" \
      > "$OUT/infeasible_preserve/watchdog_stdout.log" 2>&1 &
    echo "bo-v4-wave2 infeasible_preserve watchdog started (pid $!)"
    nohup python3 -m experiment.pipelines.cli.run_bo_watchdog --cli v2 \
      --base_config "$CONFIG" --precomputed "$FULL_CACHE" \
      --family_aware_checkpoint "$CKPT" \
      --case infeasible_connectivity --out_dir "$OUT/infeasible_connectivity" \
      --n_trials 30 --n_cal 30 --S 10 --K 5 --opt_steps 10 "$@" \
      > "$OUT/infeasible_connectivity/watchdog_stdout.log" 2>&1 &
    echo "bo-v4-wave2 infeasible_connectivity watchdog started (pid $!)"
    ;;

  bo-v4-watchdog|bo-v3-watchdog)
    python3 -m experiment.pipelines.cli.run_bo_watchdog --cli v2 \
      --base_config "$CONFIG" --precomputed "$FULL_CACHE" \
      --family_aware_checkpoint "$CKPT" "$@"
    ;;

  apply-presets)
    python3 -c "
from experiment.pipelines.experiments.bo_common import apply_bo_to_presets
from pathlib import Path
import sys
feas_pres = Path('experiment/results/paper/bo_feasible_preserve/feasible_preserve_best.json')
feas_conn = Path('experiment/results/paper/bo_feasible_conn/feasible_connectivity_best.json')
inf_pres = Path('experiment/results/paper/bo_infeasible_preserve/infeasible_preserve_best.json')
inf_conn = Path('experiment/results/paper/bo_infeasible/infeasible_ctrl_best.json')
out = Path('$DATASET_FULL/preset_weights.json')
missing = [p for p in (feas_pres, feas_conn, inf_pres, inf_conn) if not p.exists()]
if missing:
    sys.exit(f'BO best JSONs missing: {missing}; run all 4 bo-* commands first')
apply_bo_to_presets(feas_pres, feas_conn, inf_pres, inf_conn, out)
print(f'wrote {out}')
"
    ;;

  viz-infeasible)
    python3 -m experiment.pipelines.cli.visualize_infeasible_repair \
      --base_config "$CONFIG" "$@"
    ;;

  qualitative)
    python3 -m experiment.pipelines.cli.run_qualitative_cases \
      --base_config "$CONFIG" \
      --dataset_dir "$DATASET_FULL" \
      --precomputed "$FULL_CACHE" \
      --preset_weights_path "$DATASET_FULL/preset_weights.json" \
      --out_dir experiment/results/paper/figures/qualitative_cases "$@"
    ;;

  appendix-ablation)
    mkdir -p experiment/results/paper/appendix_ablation
    nohup python3 -m experiment.pipelines.cli.run_paper_tables_watchdog \
      --base_config "$CONFIG" \
      --dataset_dir "$DATASET_FULL" \
      --precomputed "$FULL_CACHE" \
      --table table_c_ablation \
      --sweep_out experiment/results/paper/appendix_ablation "$@" \
      > experiment/results/paper/appendix_ablation/watchdog_stdout.log 2>&1 &
    echo "appendix-ablation watchdog started (pid $!)"
    ;;

  exp3-objects)
    python3 -m experiment.pipelines.cli.run_generalization \
      --settings "$GEN_SETTINGS/exp3_objects.json" \
      --sweep_out experiment/results/paper/gen_exp3 \
      --weights_mode per_setting \
      --dry_run "$@"
    ;;

  exp4-unseen-grasps)
    python3 -m experiment.pipelines.cli.run_generalization \
      --settings "$GEN_SETTINGS/exp4_unseen_grasps.json" \
      --sweep_out experiment/results/paper/gen_exp4 \
      --weights_mode zeroshot_bottle \
      --bottle_preset_weights "$DATASET_FULL/preset_weights.json" \
      --dry_run "$@"
    ;;

  exp5-grasp-counts)
    python3 -m experiment.pipelines.cli.run_generalization \
      --settings "$GEN_SETTINGS/exp5_grasp_counts.json" \
      --sweep_out experiment/results/paper/gen_exp5 \
      --weights_mode zeroshot_bottle \
      --bottle_preset_weights "$DATASET_FULL/preset_weights.json" \
      --dry_run "$@"
    ;;

  core-smoke)
    python3 -m experiment.pipelines.cli.run_core_experiment \
      --base_config "$CONFIG" \
      --methods initial,proposed \
      --max_traj 3 \
      --sweep_out experiment/results/paper/core_smoke "$@"
    ;;

  *)
    usage
    exit 1
    ;;
esac
