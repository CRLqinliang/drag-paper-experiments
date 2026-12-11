"""Re-run E01/E02 with G10-solvable endpoints. E02 uses old stretch_max=2.0."""
from __future__ import annotations

import argparse
import gc
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from new_experiment.core.mode_index import ModeIndex
from new_experiment.core.proposal import ProposalWeights
from new_experiment.core.repair_v2 import RepairConfig, verify_se2_with_inputs
from new_experiment.core.transition_prior import prior_lambdas
from new_experiment.paths import NEW_EXPERIMENT_ROOT, ensure_pythonpath
from new_experiment.ral_v2 import CONNECTIVITY_SUBSETS, PAIRED_PROTOCOL
from new_experiment.ral_v2.atomic_io import write_json_atomic, write_npz_atomic
from new_experiment.ral_v2.attach_full40_masks import _load_robot_and_object, _pos0_rot0_for_start
from new_experiment.ral_v2.generate_known_feasible_rrt import _modes_at
from new_experiment.ral_v2.generate_known_feasible_tasks import _real_pose
from new_experiment.ral_v2.grasp_io import grasp_by_id, load_master_grasps
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT, load_grasp_manifest, subset_indices
from new_experiment.ral_v2.hash_utils import stable_hash
from new_experiment.ral_v2.objects import get_object
from new_experiment.ral_v2.paired_schema import AUDIT_DIRNAME
from new_experiment.ral_v2.run_e01_resample import _score_subsets
from new_experiment.ral_v2.run_e02_surrogate import run_e02
from new_experiment.ral_v2.straight_bank import (
    build_straight_trajectory,
    natural_cstar_bucket,
    pair_key,
    sample_endpoints,
    slice_mode_masks,
)

ensure_pythonpath()

BANK_NAME = "g10gate_bank_v1"
E01_N = 100
E02_N = 80
E02_STRETCH = 2.0
FAMILY_JOINTS = (0, 2, 4)


def _hb(path: Path, payload: dict) -> None:
    write_json_atomic(path, {"ts": time.time(), **payload})


def _write_e02_cohorts(object_id: str, e02_ids: list[str]) -> None:
    write_json_atomic(RAL_V2_ROOT / object_id / "e02_g10gate_s2_cohorts.json", {
        "protocol": PAIRED_PROTOCOL,
        "object_id": object_id,
        "gate": "G10",
        "stretch_max": E02_STRETCH,
        "diagnostic_calibration": e02_ids[:20],
        "diagnostic_test": e02_ids[20:80],
        "split_hash": stable_hash({"ids": e02_ids[:80]}),
    })


def _forbidden(object_id: str) -> set:
    keys = set()
    paired = RAL_V2_ROOT / object_id / AUDIT_DIRNAME / "tasks.jsonl"
    if paired.is_file():
        for line in paired.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                keys.add(pair_key(r["start"], r["goal"], r["stable_idx"]))
    for name in ("e01_paired_v1_n100", "e01_paired_v1", "e02_diagnostic_bank_v1"):
        p = RAL_V2_ROOT / object_id / name / "endpoints.json"
        if p.is_file():
            for r in json.loads(p.read_text()):
                keys.add(pair_key(r["start"], r["goal"], r["stable_idx"]))
    return keys


def _g10_ok(robot, obj, grasps, g10, start, goal, pos0, rot0) -> bool:
    p0, r0 = np.asarray(pos0), np.asarray(rot0)
    p1, r1 = _real_pose(start, goal, torch.as_tensor(p0, dtype=torch.float32),
                        torch.as_tensor(r0, dtype=torch.float32))
    return bool(_modes_at(robot, obj, grasps, g10, p0, r0, FAMILY_JOINTS)
                and _modes_at(robot, obj, grasps, g10, p1, r1, FAMILY_JOINTS))


def collect(object_id: str) -> Path:
    spec = get_object(object_id)
    bank = RAL_V2_ROOT / object_id / BANK_NAME
    bank.mkdir(parents=True, exist_ok=True)
    split_p = bank / "split.json"
    ep_p = bank / "endpoints.json"
    if split_p.is_file() and ep_p.is_file():
        split = json.loads(split_p.read_text())
        if len(split.get("e01", [])) >= E01_N and len(split.get("e02", [])) >= E02_N:
            _write_e02_cohorts(object_id, split["e02"])
            return bank

    robot, obj, _, _, fs, rm = _load_robot_and_object(object_id)
    grasps = grasp_by_id(load_master_grasps(object_id, 160))
    g10 = subset_indices(load_grasp_manifest(object_id), "G10")
    blocked = _forbidden(object_id)
    endpoints = json.loads(ep_p.read_text()) if ep_p.is_file() else []
    split = json.loads(split_p.read_text()) if split_p.is_file() else {"e01": [], "e02": []}
    for r in endpoints:
        blocked.add(pair_key(r["start"], r["goal"], r["stable_idx"]))
    hb = bank / "heartbeat.json"
    seed0 = spec.seed + 19000
    batch = 0
    tried = 0
    _hb(hb, {"stage": "collect", "e01": len(split["e01"]), "e02": len(split["e02"])})
    while len(split["e01"]) < E01_N or len(split["e02"]) < E02_N:
        _hb(hb, {"stage": "collect", "tried": tried,
                 "e01": len(split["e01"]), "e02": len(split["e02"])})
        ep = sample_endpoints(object_id, 1, seed=seed0 + batch)[0]
        batch += 1
        tried += 1
        key = pair_key(ep["start"], ep["goal"], ep["stable_idx"])
        if key in blocked:
            continue
        traj = build_straight_trajectory(ep["start"], ep["goal"], object_radius=spec.object_radius)
        pos0, rot0 = _pos0_rot0_for_start(
            ep["start"], fs[int(ep["stable_idx"])][0], fs[int(ep["stable_idx"])][1], rm,
        )
        if not _g10_ok(robot, obj, grasps, g10, ep["start"], ep["goal"], pos0, rot0):
            if tried % 20 == 0:
                _hb(hb, {"stage": "collect", "tried": tried,
                         "e01": len(split["e01"]), "e02": len(split["e02"])})
                print(f"{object_id} gate tried={tried} e01={len(split['e01'])} e02={len(split['e02'])}",
                      flush=True)
            continue
        blocked.add(key)
        ep["index"] = len(endpoints)
        write_npz_atomic(
            bank / f"{ep['endpoint_id']}.npz",
            se2=traj["se2"],
            pos0=np.asarray(pos0),
            rot0=np.asarray(rot0),
            start=np.asarray(ep["start"]),
            goal=np.asarray(ep["goal"]),
            stable_idx=np.asarray(ep["stable_idx"]),
            straight_length=traj["straight_length"],
            n_waypoints=traj["n_waypoints"],
        )
        endpoints.append(ep)
        if len(split["e01"]) < E01_N:
            split["e01"].append(ep["endpoint_id"])
        else:
            split["e02"].append(ep["endpoint_id"])
        write_json_atomic(ep_p, endpoints)
        write_json_atomic(split_p, {
            **split, "protocol": PAIRED_PROTOCOL, "gate": "G10", "object_id": object_id,
        })
        _hb(hb, {"stage": "collect", "e01": len(split["e01"]), "e02": len(split["e02"])})
        print(f"{object_id} keep {ep['endpoint_id'][:8]} e01={len(split['e01'])} e02={len(split['e02'])}",
              flush=True)
    _write_e02_cohorts(object_id, split["e02"])
    return bank


def score_e01(object_id: str) -> Path:
    bank = collect(object_id)
    split = json.loads((bank / "split.json").read_text())
    scored_p = bank / "e01_scored.json"
    all_eps = {r["endpoint_id"]: r for r in json.loads((bank / "endpoints.json").read_text())}
    if scored_p.is_file():
        for r in json.loads(scored_p.read_text()):
            all_eps[r["endpoint_id"]] = r
    endpoints = [all_eps[i] for i in split["e01"]]
    _hb(bank / "heartbeat.json", {
        "stage": "e01",
        "done": sum(1 for ep in endpoints if ep.get("subset_scores")),
        "n": len(endpoints),
    })
    need = any(not ep.get("subset_scores") for ep in endpoints)
    if need:
        robot, obj, _, _, _, _ = _load_robot_and_object(object_id)
        grasps = grasp_by_id(load_master_grasps(object_id, 160))
        ids = list(range(160))
        mi = ModeIndex(160, 8)
        lam_rg, lam_sw = prior_lambdas(0.25)
        cfg = RepairConfig(
            weights=ProposalWeights(lambda_sdp=1.0, lambda_pos=0.0, lambda_btl=0.0, lambda_dev=0.0),
            mu_rg=1.0, mu_sw=1.0, lambda_rg=lam_rg, lambda_sw=lam_sw,
            tau_joint=float(np.deg2rad(17.2)), family_joints=FAMILY_JOINTS,
        )
        g10 = subset_indices(load_grasp_manifest(object_id), "G10")
    for i, ep in enumerate(endpoints, 1):
        if ep.get("subset_scores"):
            continue
        _hb(bank / "heartbeat.json", {"stage": "e01", "i": i, "n": len(endpoints)})
        blob = dict(np.load(bank / f"{ep['endpoint_id']}.npz"))
        se2 = np.asarray(blob["se2"])
        pos0 = torch.as_tensor(blob["pos0"], dtype=torch.float32)
        rot0 = torch.as_tensor(blob["rot0"], dtype=torch.float32)
        t0 = time.perf_counter()
        hres, inputs = verify_se2_with_inputs(robot, obj, grasps, ids, se2, pos0, rot0, mi, cfg)
        valid = inputs.valid.detach().cpu().numpy().astype(bool)
        drag = inputs.drag_valid.detach().cpu().numpy().astype(bool)
        scores = _score_subsets(valid, drag, lam_rg, lam_sw)
        v10, _ = slice_mode_masks(valid, drag, ids, g10)
        g10_ev = bool(np.any(v10[0]) and np.any(v10[-1]))
        ep.update({
            "protocol": PAIRED_PROTOCOL,
            "gate": "G10",
            "endpoint_valid": g10_ev,
            "subset_scores": scores,
            "runtime_s": time.perf_counter() - t0,
            "natural_cstar_bucket": natural_cstar_bucket(float(scores["G10"]["c_star"]), g10_ev),
        })
        write_json_atomic(bank / "e01_scored.json", endpoints)
        _hb(bank / "heartbeat.json", {"stage": "e01", "i": i, "n": len(endpoints)})
        print(f"{object_id} e01 {i}/{len(endpoints)} G10={scores['G10']['c_star']} G20={scores['G20']['c_star']}",
              flush=True)
        del hres, inputs
        gc.collect()
    by = {}
    for name in CONNECTIVITY_SUBSETS:
        c = Counter()
        for ep in endpoints:
            v = float(ep["subset_scores"][name]["c_star"])
            if not np.isfinite(v) and not ep.get("endpoint_valid", True):
                c["endpoint_invalid"] += 1
            elif not np.isfinite(v):
                c["fail"] += 1
            elif v == 0.0:
                c["zero"] += 1
            else:
                c["mid"] += 1
        by[name] = dict(c)
    out = RAL_V2_ROOT / object_id / "results" / "RAL_E01_g10gate_v1"
    out.mkdir(parents=True, exist_ok=True)
    write_json_atomic(out / "e01_summary.json", {
        "protocol": PAIRED_PROTOCOL, "gate": "G10", "object_id": object_id,
        "n": len(endpoints), "by_subset": by,
    })
    write_json_atomic(out / "e01_endpoints.json", endpoints)
    print(json.dumps({"object_id": object_id, "e01": by}, indent=2), flush=True)
    return out


def score_e02(object_id: str, subset: str = "G20") -> Path:
    collect(object_id)
    cfg = NEW_EXPERIMENT_ROOT / "configs" / f"experiment_ral_v2_{object_id}.yaml"
    out = RAL_V2_ROOT / object_id / "results" / f"RAL_E02_g10gate_s2_{subset}"
    out.mkdir(parents=True, exist_ok=True)
    return run_e02(
        object_id, config_path=cfg, out_dir=out, grasp_subset=subset,
        bank_dir=RAL_V2_ROOT / object_id / BANK_NAME,
        cohorts_path=RAL_V2_ROOT / object_id / "e02_g10gate_s2_cohorts.json",
        stretch_max=E02_STRETCH,
        heartbeat_path=out / "heartbeat.json",
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--object-id", required=True)
    ap.add_argument("--stage", choices=("collect", "e01", "e02", "all"), default="all")
    ap.add_argument("--subset", default="G20")
    args = ap.parse_args()
    if args.stage in ("collect", "all"):
        print("bank", collect(args.object_id), flush=True)
    if args.stage in ("e01", "all"):
        print("e01", score_e01(args.object_id), flush=True)
    if args.stage in ("e02", "all"):
        print("e02", score_e02(args.object_id, args.subset), flush=True)


if __name__ == "__main__":
    main()
