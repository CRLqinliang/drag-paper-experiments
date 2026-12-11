"""Add C*=1 tasks so Success@10 reaches 30 for big_box and long_bench."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from new_experiment.core.mode_index import ModeIndex, action_matrix
from new_experiment.core.repair_v2 import RepairConfig, verify_se2_with_inputs
from new_experiment.core.transition_prior import prior_lambdas
from new_experiment.paths import DRAG_PROJECT_ROOT, NEW_EXPERIMENT_ROOT
from new_experiment.ral_v2.atomic_io import write_json_atomic, write_npz_atomic
from new_experiment.ral_v2.attach_full40_masks import _load_robot_and_object, _pos0_rot0_for_start
from new_experiment.ral_v2.campaign import CAMPAIGN, downstream_dir, e08_paper_pool
from new_experiment.ral_v2.grasp_io import grasp_by_id, load_master_grasps
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT, load_grasp_manifest, subset_indices
from new_experiment.ral_v2.objects import get_object
from new_experiment.ral_v2.rescore_e08_g10gate_pool import _mask_path, _score_masks
from new_experiment.ral_v2.run_g10gate_rerun import _g10_ok
from new_experiment.ral_v2.straight_bank import (
    build_straight_trajectory,
    natural_cstar_bucket,
    pair_key,
    sample_endpoints,
)

TARGET = 30
BUFFER = 4
CAP = 40000
PY = sys.executable


def _usable(tasks: list[dict]) -> list[dict]:
    keep = []
    for task in tasks:
        js = []
        for cand in task.get("candidates") or []:
            ss = (cand.get("subset_scores") or {}).get("G10") or {}
            if float(ss.get("c_star", "inf")) != 1.0:
                continue
            sk = (cand.get("skeleton_stats") or {}).get("G10") or {}
            if int(sk.get("n_skel_total") or 0) <= 0:
                continue
            js.append(float(ss["j_shgdp"]))
        if len(js) >= 2 and (max(js) - min(js)) > 1e-6:
            keep.append(task)
    return keep


def _planned(oid: str) -> set[str]:
    path = downstream_dir(oid, CAMPAIGN) / "e08_fixed_m_trials.jsonl"
    if not path.is_file():
        return set()
    return {
        json.loads(line)["task_id"]
        for line in path.read_text().splitlines() if line.strip()
    }


def _collect(oid: str, n_keep: int) -> list[str]:
    spec = get_object(oid)
    bank = RAL_V2_ROOT / oid / "e08_g10gate_bank_v1"
    eps = json.loads((bank / "endpoints.json").read_text())
    blocked = {pair_key(r["start"], r["goal"], r["stable_idx"]) for r in eps}
    robot, obj, _, _, fs, rm = _load_robot_and_object(oid)
    grasps = grasp_by_id(load_master_grasps(oid, 160))
    manifest = load_grasp_manifest(oid)
    g10 = subset_indices(manifest, "G10")
    grasp_ids = list(range(len(grasps)))
    mode_index = ModeIndex(num_grasps=len(grasp_ids), num_families=8)
    lam_rg, lam_sw = prior_lambdas(0.25)
    cfg = RepairConfig(
        weights=__import__("new_experiment.core.proposal", fromlist=["ProposalWeights"]).ProposalWeights(
            lambda_sdp=1.0, lambda_pos=0.0, lambda_btl=0.0, lambda_dev=0.0,
        ),
        mu_rg=1.0, mu_sw=1.0, lambda_rg=lam_rg, lambda_sw=lam_sw,
        tau_joint=float(np.deg2rad(17.2)), family_joints=(0, 2, 4),
    )
    kept = []
    attempts = 0
    seed0 = spec.seed + 99000
    while len(kept) < n_keep and attempts < CAP:
        ep = sample_endpoints(oid, 1, seed=seed0 + attempts)[0]
        attempts += 1
        key = pair_key(ep["start"], ep["goal"], ep["stable_idx"])
        if key in blocked:
            continue
        start = np.asarray(ep["start"], dtype=np.float64)
        goal = np.asarray(ep["goal"], dtype=np.float64)
        pos0, rot0 = _pos0_rot0_for_start(
            start, fs[int(ep["stable_idx"])][0], fs[int(ep["stable_idx"])][1], rm,
        )
        if not _g10_ok(robot, obj, grasps, g10, start, goal, pos0, rot0):
            if attempts % 200 == 0:
                print(f"{oid} s10 tried={attempts} kept={len(kept)}", flush=True)
            continue
        straight = build_straight_trajectory(start, goal, object_radius=spec.object_radius)["se2"]
        hres, inputs = verify_se2_with_inputs(
            robot, obj, grasps, grasp_ids, straight,
            torch.as_tensor(pos0, dtype=torch.float32),
            torch.as_tensor(rot0, dtype=torch.float32),
            mode_index, cfg,
        )
        valid = inputs.valid.detach().cpu().numpy().astype(bool)
        drag = inputs.drag_valid.detach().cpu().numpy().astype(bool)
        scores = _score_masks(valid, drag, manifest["master_indices"], {"G10": g10}, lam_rg, lam_sw)
        c_star = scores["G10"]["c_star"]
        if c_star != 1.0:
            continue
        eid = ep["endpoint_id"]
        write_npz_atomic(
            bank / f"{eid}.npz",
            se2=straight, start=start, goal=goal,
            pos0=np.asarray(pos0), rot0=np.asarray(rot0),
            stable_idx=np.asarray(ep["stable_idx"]),
            valid=valid, drag_valid=drag,
            c_star=np.asarray(c_star),
            j_shgdp=np.asarray(scores["G10"]["j_shgdp"]),
            hard_pass=np.asarray(True),
            endpoint_valid=np.asarray(True),
        )
        ep.update({
            "masks_attached": True,
            "endpoint_valid": True,
            "c_star": c_star,
            "j_shgdp": scores["G10"]["j_shgdp"],
            "hard_pass": True,
            "natural_cstar_bucket": natural_cstar_bucket(c_star, True),
            "subset_scores": scores,
        })
        eps.append(ep)
        blocked.add(key)
        kept.append(eid)
        write_json_atomic(bank / "endpoints.json", eps)
        print(f"{oid} s10 keep {len(kept)}/{n_keep} {eid[:8]} a={attempts}", flush=True)
    print(f"{oid} s10 collected {len(kept)}/{n_keep} attempts={attempts}", flush=True)
    return kept


def _build_and_verify(oid: str, n_new: int) -> list[dict]:
    bank = RAL_V2_ROOT / oid / "e08_g10gate_bank_v1"
    src = RAL_V2_ROOT / oid / "e08_g10gate_pool_v1"
    fill = RAL_V2_ROOT / oid / "e08_g10gate_pool_s10fill"
    cfg = NEW_EXPERIMENT_ROOT / "configs" / f"experiment_ral_v2_{oid}.yaml"
    subprocess.check_call([
        PY, "-m", "new_experiment.experiments.e08_downstream_robot.build_pool",
        "--object-id", oid, "--config", str(cfg), "--output", str(fill),
        "--bank-dir", str(bank), "--cohorts-path", str(bank / "empty_cohorts.json"),
        "--exclude-pool", str(src / "tasks.json"),
        "--n-cal", "1", "--n-test", str(max(1, n_new - 1)),
        "--n-curves", "8", "--seed", str(get_object(oid).seed + 99000),
        "--c-star", "1.0",
    ], cwd=str(DRAG_PROJECT_ROOT))
    subprocess.check_call([
        PY, "-m", "new_experiment.experiments.e08_downstream_robot.verify_curves",
        "--pool", str(fill), "--object-id", oid, "--max-curves", "8", "--max-new-tasks", "0",
    ], cwd=str(DRAG_PROJECT_ROOT))
    tasks = json.loads((fill / "tasks.json").read_text())["tasks"]
    return _usable(tasks)


def _append(oid: str, tasks: list[dict]) -> None:
    src = RAL_V2_ROOT / oid / "e08_g10gate_pool_v1"
    fill = RAL_V2_ROOT / oid / "e08_g10gate_pool_s10fill"
    dst = e08_paper_pool(oid, CAMPAIGN)
    for pool in (src, dst):
        blob = json.loads((pool / "tasks.json").read_text())
        have = {t["task_id"] for t in blob["tasks"]}
        for task in tasks:
            if task["task_id"] in have:
                continue
            blob["tasks"].append(task)
            write_json_atomic(pool / "candidates" / f"{task['task_id']}.json", task)
        write_json_atomic(pool / "tasks.json", blob)
    manifest = load_grasp_manifest(oid)
    master = list(manifest["master_indices"])
    subsets = {n: subset_indices(manifest, n) for n in ("G10", "G20", "G40")}
    lam_rg, lam_sw = prior_lambdas(0.25)
    for task in tasks:
        ck = dst / "candidates" / f"{task['task_id']}.json"
        task = json.loads(ck.read_text())
        for cand in task["candidates"]:
            z = np.load(_mask_path(task, cand, fill))
            cand["subset_scores"] = _score_masks(
                np.asarray(z["valid"]), np.asarray(z["drag_valid"]), master, subsets, lam_rg, lam_sw,
            )
        write_json_atomic(ck, task)
    blob = json.loads((dst / "tasks.json").read_text())
    by_id = {t["task_id"]: t for t in blob["tasks"]}
    for task_id in [t["task_id"] for t in tasks]:
        by_id[task_id] = json.loads((dst / "candidates" / f"{task_id}.json").read_text())
    blob["tasks"] = [by_id[t["task_id"]] for t in blob["tasks"]]
    write_json_atomic(dst / "tasks.json", blob)


def _plan(oid: str, n_new: int) -> None:
    spec = get_object(oid)
    out = downstream_dir(oid, CAMPAIGN)
    cfg = NEW_EXPERIMENT_ROOT / "configs" / f"experiment_ral_v2_{oid}.yaml"
    rc = subprocess.run([
        PY, "-m", "new_experiment.experiments.e08_downstream_robot.run_fixed_m",
        "--config", str(cfg),
        "--pool", str(e08_paper_pool(oid, CAMPAIGN)),
        "--output", str(out),
        "--object-id", oid,
        "--seed", str(spec.seed),
        "--grasp-subsets", "G10",
        "--groups", "Min-J-C1,Random-C1,Max-J-C1",
        "--evaluation-objective", "quality",
        "--rrt-max-time", "30",
        "--skeleton-budget", "0",
        "--scan-cap", "256",
        "--n-replicates", "1",
        "--max-new-tasks", str(n_new),
    ], cwd=str(DRAG_PROJECT_ROOT))
    if rc.returncode not in (0, 75):
        raise SystemExit(rc.returncode)


def main() -> None:
    for oid, have in (("big_box", 27), ("long_bench", 28)):
        need = TARGET - len(_planned(oid))
        print(f"{oid} s10 need {need}", flush=True)
        if need <= 0:
            continue
        fill = RAL_V2_ROOT / oid / "e08_g10gate_pool_s10fill" / "tasks.json"
        if fill.is_file():
            usable = _usable(json.loads(fill.read_text())["tasks"])
            print(f"{oid} reuse fill usable {len(usable)}", flush=True)
        else:
            _collect(oid, need + BUFFER)
            usable = _build_and_verify(oid, need + BUFFER)
        take = usable[:need]
        print(f"{oid} usable {len(usable)} taking {len(take)}", flush=True)
        if len(take) < need:
            raise SystemExit(f"{oid}: only {len(take)} usable, need {need}")
        _append(oid, take)
        _plan(oid, need)
        print(f"{oid} s10 planned {len(_planned(oid))}", flush=True)


if __name__ == "__main__":
    main()
