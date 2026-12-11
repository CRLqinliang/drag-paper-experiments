set -e
PY=/home/lqin/miniconda3/envs/wrs/bin/python
ROOT=/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
YAML=$ROOT/new_experiment/configs/experiment_ral_v2_big_box.yaml
DENSE=$ROOT/ral_v2/big_box/ebm_100k_g20_dense/checkpoints/best.pt
FAMGAP=$ROOT/ral_v2/big_box/ebm_famgap_v1/checkpoints/best.pt
export MKL_THREADING_LAYER=GNU PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=/home/lqin/Desktop/wrs:$ROOT
export ANYTIME_WORKERS=10
cd $ROOT
restore() {
  $PY - "$YAML" "$FAMGAP" << 'PY'
import sys
from pathlib import Path
p, ckpt = Path(sys.argv[1]), sys.argv[2]
lines = p.read_text().splitlines(True)
out = []
for line in lines:
    if line.startswith("  family_aware_checkpoint:"):
        line = f"  family_aware_checkpoint: {ckpt}\n"
    out.append(line)
p.write_text("".join(out))
print("restored", ckpt)
PY
}
trap restore EXIT
$PY - "$YAML" "$DENSE" << 'PY'
import sys
from pathlib import Path
p, ckpt = Path(sys.argv[1]), sys.argv[2]
lines = p.read_text().splitlines(True)
out = []
for line in lines:
    if line.startswith("  family_aware_checkpoint:"):
        line = f"  family_aware_checkpoint: {ckpt}\n"
    out.append(line)
p.write_text("".join(out))
print("using", ckpt)
PY
loop(){ while true; do "$@" && rc=0 || rc=$?; echo "rc=$rc $(date -Is)"; [ "$rc" -eq 75 ] || return "$rc"; done; }
echo "== bx hgdp repair $(date -Is)"
loop $PY -m new_experiment.ral_v2.run_paired_optimization --object-id big_box --subset G20 --cohort-kind repair \
  --methods cma_hard --max-new-trials 1 --campaign paired_flat_v1
echo "== done $(date -Is)"
