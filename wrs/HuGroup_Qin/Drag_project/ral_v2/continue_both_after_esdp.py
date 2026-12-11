"""After big_box repair ESDP exits, run the remaining extra-object jobs.

long_bench grasp-only stays unwired until j_pos and j_best are finished,
so those rows keep the current protocol hash.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path("/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project")
PY = "/home/lqin/miniconda3/envs/wrs/bin/python"
REPAIR = ROOT / "ral_v2/big_box/results/RAL_paired_paired_flat_v1_G20_repair/trials.jsonl"
LB_REF = ROOT / "ral_v2/long_bench/results/RAL_paired_paired_flat_v1_G20_refinement/trials.jsonl"
LB_REP = ROOT / "ral_v2/long_bench/results/RAL_paired_paired_flat_v1_G20_repair/trials.jsonl"
YAML = ROOT / "new_experiment/configs/experiment_ral_v2_long_bench.yaml"
CKPT = ROOT / "ral_v2/long_bench/ebm_100k_g20_grasp_only/checkpoints/best.pt"
LOG = ROOT / "ral_v2/logs/paired_flat_v1/scheduler_extra.out"


def _rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _n(path: Path, method: str) -> int:
    return sum(
        1 for row in _rows(path)
        if row.get("method") == method and row.get("campaign") == "paired_flat_v1"
    )


def _ps() -> str:
    return subprocess.check_output(["ps", "-eo", "pid,cmd"], text=True)


def _scheduler_pids() -> list[int]:
    pids = []
    for line in _ps().splitlines():
        if "experiment_scheduler_extra" not in line or "continue_both" in line:
            continue
        pids.append(int(line.split(None, 1)[0]))
    return pids


def _repair_alive() -> bool:
    text = _ps()
    return "main_esdp_big_box_repair" in text


def _both_running() -> bool:
    return any("long_bench" in line and "experiment_scheduler_extra" in line for line in _ps().splitlines())


def _start_both() -> None:
    for pid in _scheduler_pids():
        print(f"stop scheduler {pid}", flush=True)
        os.kill(pid, 15)
    time.sleep(2)
    env = os.environ.copy()
    env["PYTHONPATH"] = f"/home/lqin/Desktop/wrs:{ROOT}"
    env["PYTHONUNBUFFERED"] = "1"
    env["MKL_THREADING_LAYER"] = "GNU"
    env["CUDA_VISIBLE_DEVICES"] = "0"
    LOG.parent.mkdir(parents=True, exist_ok=True)
    log = LOG.open("a")
    subprocess.Popen(
        [PY, "-u", "-m", "new_experiment.ral_v2.experiment_scheduler_extra",
         "--objects", "big_box", "long_bench"],
        cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    print("started both objects", flush=True)


def _ablation_done() -> bool:
    for path in (LB_REF, LB_REP):
        for method in ("cma_j_pos", "cma_j_best"):
            if _n(path, method) < 180:
                return False
    return True


def _write_yaml() -> None:
    if not CKPT.is_file():
        raise SystemExit(f"missing {CKPT}")
    text = YAML.read_text()
    old = "grasp_only_checkpoint: ''"
    if old not in text:
        print("long_bench grasp_only already set", flush=True)
        return
    YAML.write_text(text.replace(old, f"grasp_only_checkpoint: {CKPT}", 1))
    print("wrote long_bench grasp_only", flush=True)


def main() -> None:
    while _n(REPAIR, "cma_j_esdp") < 180 or _repair_alive():
        print(f"wait repair esdp {_n(REPAIR, 'cma_j_esdp')}/180", flush=True)
        time.sleep(30)
    if not _both_running():
        _start_both()
    while not _ablation_done():
        print(
            f"wait long_bench ablation repair pos={_n(LB_REP, 'cma_j_pos')} "
            f"best={_n(LB_REP, 'cma_j_best')}",
            flush=True,
        )
        time.sleep(60)
    _write_yaml()
    print("continue_both done", flush=True)


if __name__ == "__main__":
    main()
