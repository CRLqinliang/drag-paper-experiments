set -e
PY=/home/lqin/miniconda3/envs/wrs/bin/python
ROOT=/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
export MKL_THREADING_LAYER=GNU PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=/home/lqin/Desktop/wrs:$ROOT
cd $ROOT
for oid in big_box long_bench; do echo "== e02 $oid $(date -Is)"; $PY /tmp/e02_famgap_rescore.py $oid; done
export ANYTIME_WORKERS=10
loop(){ while true; do "$@" && rc=0 || rc=$?; echo "rc=$rc $(date -Is)"; [ "$rc" -eq 75 ] || return "$rc"; done; }
echo "== bx repair $(date -Is)"
loop $PY -m new_experiment.ral_v2.run_paired_optimization --object-id big_box --subset G20 --cohort-kind repair \
  --methods cma_j_pos cma_j_esdp_without_beta cma_j_best cma_j_esdp --max-new-trials 1 --campaign paired_flat_v1_famgap
echo "== done $(date -Is)"
