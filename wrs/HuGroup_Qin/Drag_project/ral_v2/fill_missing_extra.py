"""Fill the two gaps left for big_box and long_bench.

Diagnostic tasks: extra G10-gated straight lines that can fill the stretch-2.0
candidate bins, then score them. P1 cells: straight lines whose endpoints share
no G20 mode, then full-plan only those new tasks.
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from new_experiment.common.config import load_config
from new_experiment.ral_v2.atomic_io import write_json_atomic, write_npz_atomic
from new_experiment.ral_v2.attach_full40_masks import _pos0_rot0_for_start
from new_experiment.ral_v2.audit_full_plan_cells import freeze_object
from new_experiment.ral_v2.connectivity_policies import cell_of
from new_experiment.ral_v2.e02_candidates import generate_compact_candidates
from new_experiment.ral_v2.generate_paired_endpoints import (
    _g10_gate,
    _load_env,
    _score,
    _shared_endpoint_mode_counts,
)
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT, load_grasp_manifest, subset_indices
from new_experiment.ral_v2.hash_utils import stable_hash
from new_experiment.ral_v2.objects import get_object
from new_experiment.ral_v2.paired_schema import (
    AUDIT_DIRNAME,
    STRAIGHT_BANK_DIRNAME,
    input_kind,
)
from new_experiment.ral_v2.run_e02_surrogate import run_e02
from new_experiment.ral_v2.run_full_plan_paired import run_policies
from new_experiment.ral_v2.straight_bank import (
    build_straight_trajectory,
    pair_key,
    sample_endpoints,
)
from new_experiment.common.pool_utils import make_repair_config

NEED_TEST = 40
DIAG_CAP = 40000
P1_CAP = 30000


def _cfg(oid: str, stretch_max: float | None = None):
    cfg = load_config(
        f"new_experiment/configs/experiment_ral_v2_{oid}.yaml", data_mode="full",
    )
    if stretch_max is not None:
        cfg = replace(cfg, stretch_max=float(stretch_max))
    return cfg


def _scored_test(oid: str) -> set[str]:
    path = (
        RAL_V2_ROOT / oid / "results"
        / "RAL_E02_g10gate_s2_paired_flat_v1_G20" / "e02_candidates.jsonl"
    )
    if not path.is_file():
        return set()
    return {
        json.loads(line)["endpoint_id"]
        for line in path.read_text().splitlines() if line.strip()
    }


def _test_ids(oid: str) -> list[str]:
    cohorts = json.loads((RAL_V2_ROOT / oid / "e02_g10gate_s2_cohorts.json").read_text())
    return list(cohorts.get("diagnostic_test") or [])[:NEED_TEST]


def diag_need(oid: str) -> int:
    have = _scored_test(oid)
    return sum(1 for eid in _test_ids(oid) if eid not in have)


def collect_diag(oid: str, n_need: int) -> Path:
    spec = get_object(oid)
    cfg = _cfg(oid, 2.0)
    robot, obj, grasps, stables, rm = _load_env(oid)
    g10 = subset_indices(load_grasp_manifest(oid), "G10")
    bank = RAL_V2_ROOT / oid / "g10gate_bank_v1"
    blocked = set()
    ep_path = bank / "endpoints.json"
    if ep_path.is_file():
        for row in json.loads(ep_path.read_text()):
            blocked.add(pair_key(row["start"], row["goal"], row["stable_idx"]))
    kept = []
    seed0 = spec.seed + 77000
    attempts = 0
    while len(kept) < n_need and attempts < DIAG_CAP:
        ep = sample_endpoints(oid, 1, seed=seed0 + attempts)[0]
        attempts += 1
        key = pair_key(ep["start"], ep["goal"], ep["stable_idx"])
        if key in blocked:
            continue
        start = np.asarray(ep["start"], dtype=np.float64)
        goal = np.asarray(ep["goal"], dtype=np.float64)
        pos0, rot0 = _pos0_rot0_for_start(
            start, stables[int(ep["stable_idx"])][0], stables[int(ep["stable_idx"])][1], rm,
        )
        pos0_t = torch.as_tensor(pos0, dtype=torch.float32)
        rot0_t = torch.as_tensor(rot0, dtype=torch.float32)
        gate, n_shared = _g10_gate(
            robot, obj, grasps, g10, start, goal, pos0_t, rot0_t, (0, 2, 4),
        )
        if gate == "env" or n_shared == 0:
            continue
        straight = build_straight_trajectory(
            start, goal, object_radius=spec.object_radius,
        )["se2"]
        if generate_compact_candidates(
            straight, cfg, object_radius=spec.object_radius,
            seed=int(cfg.seed) + 1000 * len(kept), strict=False,
        ) is None:
            continue
        eid = ep["endpoint_id"]
        write_npz_atomic(
            bank / f"{eid}.npz",
            se2=straight,
            pos0=np.asarray(pos0),
            rot0=np.asarray(rot0),
            start=start,
            goal=goal,
            stable_idx=np.asarray(ep["stable_idx"]),
        )
        blocked.add(key)
        kept.append(eid)
        print(f"{oid} diag {len(kept)}/{n_need} {eid[:8]} a={attempts}", flush=True)
    out = RAL_V2_ROOT / oid / "e02_fill_cohorts.json"
    write_json_atomic(out, {"diagnostic_test": kept, "object_id": oid})
    print(f"{oid} diag kept {len(kept)}/{n_need} attempts={attempts}", flush=True)
    return out


def _p1_need(oid: str) -> dict[str, int]:
    man = json.loads((RAL_V2_ROOT / oid / "full_plan_policy_manifest.json").read_text())
    short = man["shortfall"]
    return {"refinement": int(short["Rf-P1"]), "repair": int(short["Rp-P1"])}


def collect_p1(oid: str) -> int:
    need = _p1_need(oid)
    if need["refinement"] == 0 and need["repair"] == 0:
        return 0
    spec = get_object(oid)
    cfg = _cfg(oid)
    rcfg = make_repair_config(cfg)
    robot, obj, grasps, stables, rm = _load_env(oid)
    g20 = subset_indices(load_grasp_manifest(oid), "G20")
    subsets = {"G20": g20}
    bank = RAL_V2_ROOT / oid / STRAIGHT_BANK_DIRNAME
    audit = RAL_V2_ROOT / oid / AUDIT_DIRNAME / "tasks.jsonl"
    seen = {
        json.loads(line)["task_id"]
        for line in audit.read_text().splitlines() if line.strip()
    }
    seed0 = spec.seed + 88000
    attempts = 0
    got = 0
    while (need["refinement"] or need["repair"]) and attempts < P1_CAP:
        ep = sample_endpoints(oid, 1, seed=seed0 + attempts)[0]
        attempts += 1
        start = np.asarray(ep["start"], dtype=np.float64)
        goal = np.asarray(ep["goal"], dtype=np.float64)
        pos0, rot0 = _pos0_rot0_for_start(
            start, stables[int(ep["stable_idx"])][0], stables[int(ep["stable_idx"])][1], rm,
        )
        pos0_t = torch.as_tensor(pos0, dtype=torch.float32)
        rot0_t = torch.as_tensor(rot0, dtype=torch.float32)
        gate, _n = _g10_gate(
            robot, obj, grasps, g20, start, goal, pos0_t, rot0_t, rcfg.family_joints,
        )
        if gate == "env":
            continue
        shared = _shared_endpoint_mode_counts(
            robot, obj, grasps, subsets, start, goal, pos0_t, rot0_t, rcfg.family_joints,
        )["G20"]
        if shared != 0:
            continue
        straight = build_straight_trajectory(
            start, goal, object_radius=spec.object_radius,
        )["se2"]
        h20 = _score(robot, obj, grasps, g20, straight, pos0_t, rot0_t, rcfg)
        kind = input_kind(h20.c_star)
        if kind not in need or need[kind] == 0:
            continue
        tid = stable_hash({
            "protocol": "p1_fill_v1",
            "object_id": oid,
            "stable_idx": int(ep["stable_idx"]),
            "start": np.round(start, 6).tolist(),
            "goal": np.round(goal, 6).tolist(),
        })
        if tid in seen:
            continue
        write_npz_atomic(
            bank / f"{tid}.npz",
            se2=straight,
            pos0=np.asarray(pos0),
            rot0=np.asarray(rot0),
            start=start,
            goal=goal,
            stable_idx=np.asarray(ep["stable_idx"]),
        )
        row = {
            "task_id": tid,
            "object_id": oid,
            "protocol": "p1_fill_v1",
            "g20_input_kind": kind,
            "stable_idx": int(ep["stable_idx"]),
            "start": start.tolist(),
            "goal": goal.tolist(),
            "shared_endpoint_modes_by_subset": {"G20": 0},
            "witness_scores": {"G20": {"c_star": float(h20.c_star)}},
        }
        if cell_of(row) not in ("Rf-P1", "Rp-P1"):
            raise RuntimeError(f"{tid} landed in {cell_of(row)}")
        with audit.open("a") as f:
            f.write(json.dumps(row, sort_keys=True) + "\n")
        seen.add(tid)
        need[kind] -= 1
        got += 1
        print(f"{oid} p1 {kind} left={need} {tid[:8]} a={attempts}", flush=True)
    print(f"{oid} p1 got {got} left={need} attempts={attempts}", flush=True)
    if got:
        freeze_object(oid)
    return got


def score_diag(oid: str) -> None:
    cohorts = RAL_V2_ROOT / oid / "e02_fill_cohorts.json"
    ids = json.loads(cohorts.read_text()).get("diagnostic_test") or []
    if not ids:
        print(f"{oid} diag nothing to score", flush=True)
        return
    out = RAL_V2_ROOT / oid / "results" / "RAL_E02_g10gate_s2_paired_flat_v1_G20_fill"
    print("wrote", run_e02(
        oid,
        config_path=Path(f"new_experiment/configs/experiment_ral_v2_{oid}.yaml"),
        out_dir=out,
        grasp_subset="G20",
        bank_dir=RAL_V2_ROOT / oid / "g10gate_bank_v1",
        cohorts_path=cohorts,
        stretch_max=2.0,
        cohort_keys=("diagnostic_test",),
        campaign="paired_flat_v1",
    ), flush=True)


def main() -> None:
    for oid in ("big_box", "long_bench"):
        n = diag_need(oid)
        print(f"{oid} diag short {n}", flush=True)
        if n:
            collect_diag(oid, n)
            score_diag(oid)
        if collect_p1(oid):
            run_policies(oid, ("fixed_mode", "path_only", "hybrid"), max_new=0)


if __name__ == "__main__":
    main()
