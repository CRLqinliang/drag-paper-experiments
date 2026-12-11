#!/bin/bash
set -u
ROOT=/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project
PY=/home/lqin/miniconda3/envs/wrs/bin/python
export MKL_THREADING_LAYER=GNU PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=
export PYTHONPATH=/home/lqin/Desktop/wrs:$ROOT
cd "$ROOT"
loop(){
  while true; do
    "$@" && rc=0 || rc=$?
    echo "rc=$rc $(date -Is)"
    [ "$rc" -eq 75 ] || return "$rc"
  done
}
scan(){
  local oid=$1 seed=$2
  echo "== scan $oid $(date -Is)"
  loop $PY -m new_experiment.experiments.e08_downstream_robot.run_fixed_m \
    --config "$ROOT/new_experiment/configs/experiment_ral_v2_${oid}.yaml" \
    --pool "$ROOT/ral_v2/${oid}/e08_s10_continue" \
    --output "$ROOT/ral_v2/${oid}/results/RAL_E08_paired_flat_v1_G10" \
    --object-id "$oid" \
    --seed "$seed" \
    --grasp-subsets G10 \
    --action-types release \
    --groups Min-J-C1,Random-C1,Max-J-C1 \
    --c-star 1 \
    --evaluation-objective quality \
    --skeleton-budget 0 \
    --scan-cap 0 \
    --rrt-max-time 30 \
    --lin-distance 0.07 \
    --n-replicates 1 \
    --max-skeletons 4096 \
    --max-new-tasks 1
}
scan big_screwer 303
echo "== sample big_screwer extra $(date -Is)"
$PY - << 'PY'
import importlib.util
from pathlib import Path
p = Path("/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project/ral_v2/fill_s10.py")
spec = importlib.util.spec_from_file_location("fill_s10", p)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
oid = "big_screwer"
have = len(m._planned(oid))
need = 30 - have
print(f"{oid} planned {have} need {need}", flush=True)
if need <= 0:
    raise SystemExit(0)
n = need + 2
m._collect(oid, n + m.BUFFER)
usable = m._build_and_verify(oid, n + m.BUFFER)
take = usable[:n]
print(f"{oid} usable {len(usable)} taking {len(take)}", flush=True)
if len(take) < need:
    raise SystemExit(f"only {len(take)} usable, need {need}")
m._append(oid, take)
ids = [t["task_id"] for t in take]
out = Path(f"/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project/ral_v2/{oid}/e08_s10_continue")
blob = {"tasks": take}
(out / "tasks.json").write_text(__import__("json").dumps(blob))
print("wrote", len(ids), "new tasks", flush=True)
PY
echo "== plan big_screwer new $(date -Is)"
scan big_screwer 303
scan pitcher 505
scan bunny 202
scan mug 404
echo "== s10 continue done $(date -Is)"
