"""Train grasp-only EBMs for big_box and long_bench, then point the experiment yaml at them.

The yaml is updated only after cma_j_pos and cma_j_best have finished in the
existing paired_flat_v1 trials, so those rows keep their protocol hash.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

from new_experiment.paths import DRAG_PROJECT_ROOT
from new_experiment.ral_v2.experiment_scheduler_extra import YAML_READY
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT
from new_experiment.ral_v2.write_ebm_train_yaml import write_yaml

OBJECTS = ("big_box", "long_bench")
PY = sys.executable
NEED = ("cma_j_pos", "cma_j_best")
N_NEED = 180


def _root(oid: str) -> Path:
    return RAL_V2_ROOT / oid / "ebm_100k_g20_grasp_only"


def prepare(oid: str) -> Path:
    src = RAL_V2_ROOT / oid / "ebm_100k_g20"
    dst = _root(oid)
    write_yaml(oid, dst, f"ral_v2_{oid}_g20_go", grasp_only=True)
    for name in ("all.npz", "train.npz", "val.npz", "cal.npz", "test.npz", "split_manifest.json"):
        link = dst / name
        if not link.exists():
            link.symlink_to(src / name)
    return dst


def train(oid: str) -> None:
    dst = prepare(oid)
    if not (dst / "checkpoints" / "best.pt").is_file():
        subprocess.check_call([
            PY, str(DRAG_PROJECT_ROOT / "family_aware_ebm" / "train.py"),
            "--config", str(dst / "train.yaml"), "--no_wandb",
        ])
    if not (dst / "calibration_report.json").is_file():
        subprocess.check_call([
            PY, str(DRAG_PROJECT_ROOT / "family_aware_ebm" / "calibrate.py"),
            "--checkpoint", str(dst / "checkpoints" / "best.pt"),
            "--val", str(dst / "cal.npz"),
            "--split_manifest", str(dst / "split_manifest.json"),
            "--out_report", str(dst / "calibration_report.json"),
            "--attach_to_checkpoint", "--device", "cuda",
        ])


def _n(oid: str, kind: str, method: str) -> int:
    path = (
        RAL_V2_ROOT / oid / "results"
        / f"RAL_paired_paired_flat_v1_G20_{kind}" / "trials.jsonl"
    )
    n = 0
    if not path.is_file():
        return 0
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("method") == method and row.get("campaign") == "paired_flat_v1":
            n += 1
    return n


def ablation_done() -> bool:
    for oid in OBJECTS:
        for kind in ("refinement", "repair"):
            for method in NEED:
                n = _n(oid, kind, method)
                print(f"[go] {oid} {kind} {method} {n}/{N_NEED}", flush=True)
                if n < N_NEED:
                    return False
    return True


def wire_yaml() -> None:
    cfg_dir = DRAG_PROJECT_ROOT / "new_experiment" / "configs"
    for oid in OBJECTS:
        ckpt = _root(oid) / "checkpoints" / "best.pt"
        path = cfg_dir / f"experiment_ral_v2_{oid}.yaml"
        text = path.read_text()
        old = "  grasp_only_checkpoint: ''\n"
        new = f"  grasp_only_checkpoint: {ckpt}\n"
        if old not in text:
            if str(ckpt) not in text:
                raise SystemExit(f"{path}: grasp_only_checkpoint line missing")
        else:
            path.write_text(text.replace(old, new, 1))
        print("wired", path, flush=True)
    YAML_READY.parent.mkdir(parents=True, exist_ok=True)
    YAML_READY.write_text("ok\n")
    print("wrote", YAML_READY, flush=True)


def main() -> None:
    for oid in OBJECTS:
        print("train", oid, flush=True)
        train(oid)
    while not ablation_done():
        time.sleep(60)
    wire_yaml()


if __name__ == "__main__":
    main()
