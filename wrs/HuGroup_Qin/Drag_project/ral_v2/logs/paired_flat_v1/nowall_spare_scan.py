"""Graph-check spare Rf tasks on the no-wall robot used by Table II."""
import json
from pathlib import Path

import numpy as np
import torch

from new_experiment.common.config import load_config
from new_experiment.common.pool_utils import make_repair_config
from new_experiment.core.mode_index import ModeIndex
from new_experiment.core.repair_v2 import verify_se2_with_inputs
from new_experiment.experiments.e08_downstream_robot.run import _load_robot_env
from new_experiment.paths import NEW_EXPERIMENT_ROOT
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT, load_grasp_manifest, subset_indices
from new_experiment.ral_v2.paired_schema import STRAIGHT_BANK_DIRNAME

OUT = Path(__file__).with_name("nowall_spare_scan.jsonl")
OBJECTS = ("bunny", "big_screwer", "pitcher")


def cell_of(row):
    kind = row.get("g20_input_kind")
    cw = (row.get("witness_scores") or {}).get("G20", {}).get("c_star")
    shared = (row.get("shared_endpoint_modes_by_subset") or {}).get("G20")
    if cw == 0.0:
        lab = "P0"
    elif shared == 0:
        lab = "P1_exact"
    else:
        return None
    if kind == "refinement" and lab == "P0":
        return "Rf-P0"
    if kind == "refinement" and lab == "P1_exact":
        return "Rf-P1"
    return None


def targets(oid):
    audit = {}
    path = RAL_V2_ROOT / oid / "paired_audit_v1" / "tasks.jsonl"
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            audit[row["task_id"]] = row
    man = json.loads((RAL_V2_ROOT / oid / "full_plan_policy_manifest.json").read_text())
    selected = {t["task_id"] for t in man["tasks"]}
    cohorts = json.loads((RAL_V2_ROOT / oid / "paired_cohorts.json").read_text())
    blocked = set(cohorts.get("refinement_calibration") or []) | set(cohorts.get("repair_calibration") or [])
    rows = []
    for tid, row in audit.items():
        cell = cell_of(row)
        if cell and tid not in selected and tid not in blocked:
            rows.append((cell, tid))
    rows.sort()
    return rows


def main():
    done = set()
    if OUT.is_file():
        for line in OUT.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                done.add((row["object_id"], row["task_id"]))
    with OUT.open("a") as fh:
        for oid in OBJECTS:
            cfg = load_config(
                NEW_EXPERIMENT_ROOT / "configs" / f"experiment_ral_v2_{oid}.yaml",
                data_mode="full",
            )
            rcfg = make_repair_config(cfg)
            ids = subset_indices(load_grasp_manifest(oid), "G20")
            robot, _, obj, grasp_all, _ = _load_robot_env(oid)
            gmap = {i: grasp_all[g] for i, g in enumerate(ids)}
            gids = list(range(len(ids)))
            mi = ModeIndex(len(ids), 8)
            bank = RAL_V2_ROOT / oid / STRAIGHT_BANK_DIRNAME
            jobs = targets(oid)
            print(f"{oid} spare {len(jobs)}", flush=True)
            for cell, tid in jobs:
                if (oid, tid) in done:
                    continue
                z = np.load(bank / f"{tid}.npz")
                h, _ = verify_se2_with_inputs(
                    robot, obj, gmap, gids, np.asarray(z["se2"]),
                    torch.as_tensor(z["pos0"], dtype=torch.float32),
                    torch.as_tensor(z["rot0"], dtype=torch.float32),
                    mi, rcfg,
                )
                row = {
                    "object_id": oid,
                    "task_id": tid,
                    "cell": cell,
                    "hard_pass": bool(h.hard_pass),
                    "c_star": float(h.c_star),
                }
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                print(oid, cell, tid, row["hard_pass"], row["c_star"], flush=True)


if __name__ == "__main__":
    main()
