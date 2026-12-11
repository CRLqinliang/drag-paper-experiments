"""Zero-release dense validation under denser SE(2) interpolation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from new_experiment.common.config import load_config
from new_experiment.common.pool_utils import make_repair_config
from new_experiment.core.mode_index import ModeIndex
from new_experiment.core.repair_v2 import _verify_se2
from new_experiment.paths import ensure_pythonpath
from new_experiment.ral_v2.attach_full40_masks import _load_robot_and_object
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT, load_grasp_manifest

ensure_pythonpath()


def _interp_se2(se2: np.ndarray, factor: int) -> np.ndarray:
    se2 = np.asarray(se2, dtype=np.float64)
    if factor <= 1:
        return se2
    out = [se2[0]]
    for i in range(len(se2) - 1):
        a, b = se2[i], se2[i + 1]
        for k in range(1, factor + 1):
            t = k / float(factor)
            xy = (1.0 - t) * a[:2] + t * b[:2]
            da = ((b[2] - a[2] + np.pi) % (2 * np.pi)) - np.pi
            out.append(np.array([xy[0], xy[1], a[2] + t * da], dtype=np.float64))
    return np.asarray(out, dtype=np.float64)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--object-id", default="bottle")
    ap.add_argument("--factor", type=int, default=4)
    ap.add_argument("--max-tasks", type=int, default=20)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    object_id = args.object_id
    cohorts = json.loads((RAL_V2_ROOT / object_id / "cohorts.json").read_text())
    bank = RAL_V2_ROOT / object_id / "straight_bank"
    task_ids = list(cohorts.get("diagnostic_test") or [])
    cfg = load_config(
        str(Path(__file__).resolve().parents[1] / "configs" / f"experiment_ral_v2_{object_id}.yaml"),
        data_mode="full",
    )
    rcfg = make_repair_config(cfg)
    manifest = load_grasp_manifest(object_id)
    subset = list(manifest[f"{cfg.grasp_subset}_indices"])
    robot, obj_cmodel, grasp_by_id_all, _, _, _ = _load_robot_and_object(object_id)
    grasp_by_id = {i: grasp_by_id_all[g] for i, g in enumerate(subset)}
    grasp_ids = list(range(len(subset)))
    mode_index = ModeIndex(num_grasps=len(grasp_ids), num_families=8)

    rows = []
    for eid in task_ids:
        npz = bank / f"{eid}.npz"
        if not npz.is_file():
            continue
        z = np.load(npz)
        se2 = np.asarray(z["se2"], dtype=np.float64)
        pos0 = torch.as_tensor(z["pos0"], dtype=torch.float32)
        rot0 = torch.as_tensor(z["rot0"], dtype=torch.float32)
        h0 = _verify_se2(
            robot, obj_cmodel, grasp_by_id, grasp_ids, se2, pos0, rot0, mode_index, rcfg,
            check_mode="full_diagnostic",
        )
        if not (h0.hard_pass and float(h0.c_star) == 0.0):
            continue
        dense = _interp_se2(se2, int(args.factor))
        h = _verify_se2(
            robot, obj_cmodel, grasp_by_id, grasp_ids, dense, pos0, rot0, mode_index, rcfg,
            check_mode="full_diagnostic",
        )
        row = {
            "endpoint_id": eid,
            "n_waypoints_nom": int(se2.shape[0]),
            "n_waypoints_dense": int(dense.shape[0]),
            "hard_pass": bool(h.hard_pass),
            "c_star": float(h.c_star) if h.c_star is not None else float("inf"),
            "zero_release": bool(h.hard_pass and float(h.c_star) == 0.0),
            "unexpected_release": bool(h.hard_pass and float(h.c_star) > 0.0),
        }
        rows.append(row)
        print(f"{eid[:8]} zero={row['zero_release']} C*={row['c_star']}", flush=True)
        if len(rows) >= int(args.max_tasks):
            break

    out = Path(args.out) if args.out else (RAL_V2_ROOT / object_id / "results" / "dense_zero_release")
    out.mkdir(parents=True, exist_ok=True)
    (out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    n = len(rows)
    summary = {
        "n": n,
        "factor": int(args.factor),
        "dense_ik_success": float(np.mean([r["hard_pass"] for r in rows])) if n else None,
        "zero_release_rate": float(np.mean([r["zero_release"] for r in rows])) if n else None,
        "unexpected_release_rate": float(np.mean([r["unexpected_release"] for r in rows])) if n else None,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
