"""Wait until both FPS-20 endpoint audits are full, then continue the pipeline."""
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path("/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project")
RAL = ROOT / "ral_v2"
PY = "/home/lqin/miniconda3/envs/wrs/bin/python"
LOG = RAL / "logs/paired_flat_v1/fps20_chain.out"
RELS = [
    "paired_straight_bank_v1",
    "paired_cohorts.json",
    "g10gate_bank_v1",
    "e02_g10gate_s2_cohorts.json",
    "e08_g10gate_pool_v1",
    "e08_g10gate_pool_paired_flat_v1",
    "full_plan_policy_manifest.json",
    "results/RAL_paired_paired_flat_v1_G20_refinement",
    "results/RAL_paired_paired_flat_v1_G20_repair",
    "results/RAL_paired_paired_flat_v1_gobeta_G20_refinement",
    "results/RAL_paired_paired_flat_v1_gobeta_G20_repair",
    "results/RAL_random_hgdp_paired_flat_v1",
    "results/RAL_E02_g10gate_s2_paired_flat_v1_G20",
    "results/RAL_E08_paired_flat_v1_G10",
    "results/RAL_E08_paired_flat_v1_G10_d10home",
    "results/RAL_full_plan_policies_paired_flat_v1",
    "results/RAL_full_plan_policies_paired_flat_v1_d10home",
]


def log(msg):
    line = msg + "\n"
    print(line, end="", flush=True)
    with LOG.open("a") as f:
        f.write(line)


def status(oid):
    path = RAL / oid / "paired_audit_v1" / "summary.json"
    if not path.is_file():
        return False, f"{oid} no summary"
    summary = json.loads(path.read_text())
    shortfall = summary.get("shortfall")
    if not isinstance(shortfall, dict) or not shortfall:
        counts = summary.get("counts") or {}
        targets = summary.get("targets") or {}
        left = 0
        for kind, need in targets.items():
            for stratum, n in need.items():
                left += max(0, n - counts.get(kind, {}).get(stratum, 0))
        return False, (
            f"{oid} n={summary.get('n')} left={left} attempts={summary.get('attempts')}"
        )
    left = sum(v for kind in shortfall.values() for v in kind.values())
    return left == 0, (
        f"{oid} n={summary.get('n')} shortfall={left} attempts={summary.get('attempts')}"
    )


def archive(oid):
    for rel in RELS:
        src = RAL / oid / rel
        dst = RAL / f"_archive_{oid}_pre_fps20_{Path(rel).name}"
        if src.exists() and not dst.exists():
            shutil.move(str(src), str(dst))
            log(f"archived {oid} {rel}")


def run(args):
    env = os.environ.copy()
    env["PYTHONPATH"] = "/home/lqin/Desktop/wrs:" + str(ROOT)
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("MKL_THREADING_LAYER", "GNU")
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    subprocess.run(args, cwd="/home/lqin/Desktop/wrs", env=env, check=True)


def main():
    log(f"watch-correct {time.strftime('%Y-%m-%dT%H:%M:%S%z')}")
    while True:
        ready = []
        for oid in ("big_box", "long_bench"):
            ok, msg = status(oid)
            log(msg)
            ready.append(ok)
        if all(ready):
            break
        time.sleep(120)
    log(f"endpoints ready {time.strftime('%Y-%m-%dT%H:%M:%S%z')}")
    for oid in ("big_box", "long_bench"):
        archive(oid)
        run([PY, "-m", "new_experiment.ral_v2.export_paired_straight_bank", "--object-id", oid])
        run([PY, "-m", "new_experiment.ral_v2.build_paired_cohorts", "--object-id", oid])
    log(f"scheduler {time.strftime('%Y-%m-%dT%H:%M:%S%z')}")
    run([
        PY, "-m", "new_experiment.ral_v2.experiment_scheduler_extra",
        "--objects", "big_box", "long_bench",
    ])
    log(f"scheduler done {time.strftime('%Y-%m-%dT%H:%M:%S%z')}")


if __name__ == "__main__":
    main()
