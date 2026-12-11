"""Table II / E08: equal-C*=1 downstream on a new G10-gated pool."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from new_experiment.paths import DRAG_PROJECT_ROOT, NEW_EXPERIMENT_ROOT, ensure_pythonpath
from new_experiment.ral_v2.atomic_io import write_json_atomic, write_npz_atomic
from new_experiment.ral_v2.attach_full40_masks import (
    _load_robot_and_object,
    _pos0_rot0_for_start,
    annotate_bank,
)
from new_experiment.ral_v2.cohorts import COHORT_NAMES
from new_experiment.ral_v2.generate_known_feasible_rrt import _modes_at
from new_experiment.ral_v2.generate_known_feasible_tasks import _real_pose
from new_experiment.ral_v2.grasp_io import grasp_by_id, load_master_grasps
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT, load_grasp_manifest, subset_indices
from new_experiment.ral_v2.objects import get_object
from new_experiment.ral_v2.paired_schema import AUDIT_DIRNAME
from new_experiment.ral_v2.run_g10gate_rerun import FAMILY_JOINTS, _g10_ok
from new_experiment.ral_v2.straight_bank import build_straight_trajectory, pair_key, sample_endpoints

ensure_pythonpath()

PY = sys.executable
BANK_NAME = "e08_g10gate_bank_v1"
POOL_NAME = "e08_g10gate_pool_v1"
OUT_NAME = "RAL_E08_g10gate_v1"
MID_TARGET = 40
N_CAL = 8
N_TEST = 24
N_CURVES = 8
CSTAR1_TARGET = 30
MAX_NEW_MID = 6
MAX_NEW_VERIFY = 2
MAX_NEW_PLAN = 1


def _hb(path: Path, payload: dict) -> None:
    write_json_atomic(path, {"ts": time.time(), **payload})


def _forbidden(object_id: str) -> set:
    keys = set()
    paired = RAL_V2_ROOT / object_id / AUDIT_DIRNAME / "tasks.jsonl"
    if paired.is_file():
        for line in paired.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                keys.add(pair_key(r["start"], r["goal"], r["stable_idx"]))
    for name in (
        "e01_paired_v1_n100", "e01_paired_v1", "e02_diagnostic_bank_v1",
        "g10gate_bank_v1", "e08_paired_bank_v1",
    ):
        p = RAL_V2_ROOT / object_id / name / "endpoints.json"
        if p.is_file():
            for r in json.loads(p.read_text()):
                keys.add(pair_key(r["start"], r["goal"], r["stable_idx"]))
    return keys


def _g10_cstar(ep: dict) -> float:
    v = ((ep.get("subset_scores") or {}).get("G10") or {}).get("c_star")
    return float(v) if v is not None else float("inf")


def _is_mid(ep: dict) -> bool:
    c = _g10_cstar(ep)
    return 0.0 < c < float("inf")


def _paths(object_id: str) -> dict[str, Path]:
    root = RAL_V2_ROOT / object_id
    bank = root / BANK_NAME
    return {
        "bank": bank,
        "pool": root / POOL_NAME,
        "out": root / "results" / OUT_NAME,
        "hb": bank / "heartbeat.json",
        "all_eps": bank / "endpoints_all.json",
        "eps": bank / "endpoints.json",
    }


def _mid_ids(eps: list[dict]) -> list[str]:
    return [e["endpoint_id"] for e in eps if e.get("masks_attached") and _is_mid(e)]


def collect(object_id: str) -> Path:
    spec = get_object(object_id)
    p = _paths(object_id)
    bank = p["bank"]
    bank.mkdir(parents=True, exist_ok=True)
    hb = p["hb"]
    eps = json.loads(p["all_eps"].read_text()) if p["all_eps"].is_file() else []
    if not eps and p["eps"].is_file():
        eps = json.loads(p["eps"].read_text())
    blocked = _forbidden(object_id)
    for r in eps:
        blocked.add(pair_key(r["start"], r["goal"], r["stable_idx"]))
    n_mid0 = len(_mid_ids(eps))
    if n_mid0 >= MID_TARGET:
        _freeze_mid(p, eps)
        return bank

    robot, obj, _, _, fs, rm = _load_robot_and_object(object_id)
    grasps = grasp_by_id(load_master_grasps(object_id, 160))
    g10 = subset_indices(load_grasp_manifest(object_id), "G10")
    seed0 = spec.seed + 21000
    batch = len(eps)
    tried = 0
    n_new_g10 = 0
    _hb(hb, {"stage": "collect", "mid": n_mid0, "n": len(eps)})
    while len(_mid_ids(eps)) < MID_TARGET and n_new_g10 < 20:
        _hb(hb, {"stage": "collect", "tried": tried, "mid": len(_mid_ids(eps)), "n": len(eps)})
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
            if tried % 25 == 0:
                print(f"{object_id} gate tried={tried} n={len(eps)} mid={len(_mid_ids(eps))}", flush=True)
            continue
        blocked.add(key)
        ep["index"] = len(eps)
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
        eps.append(ep)
        n_new_g10 += 1
        write_json_atomic(p["all_eps"], eps)
        write_json_atomic(p["eps"], eps)
        print(f"{object_id} g10 {ep['endpoint_id'][:8]} n={len(eps)}", flush=True)
    robot = obj = grasps = None
    annotate_bank(bank, object_id)
    eps = json.loads(p["eps"].read_text())
    write_json_atomic(p["all_eps"], eps)
    n_mid = len(_mid_ids(eps))
    _hb(hb, {"stage": "collect", "mid": n_mid, "n": len(eps)})
    print(f"{object_id} after attach n={len(eps)} mid={n_mid}", flush=True)
    if n_mid >= MID_TARGET:
        _freeze_mid(p, eps)
        return bank
    if n_mid - n_mid0 >= MAX_NEW_MID or n_new_g10 >= 20:
        raise SystemExit(75)
    raise SystemExit(75)


def _freeze_mid(p: dict[str, Path], eps: list[dict]) -> None:
    mid = [e for e in eps if e.get("masks_attached") and _is_mid(e)]
    write_json_atomic(p["all_eps"], eps)
    write_json_atomic(p["eps"], mid)
    write_json_atomic(p["bank"] / "empty_cohorts.json", {k: [] for k in COHORT_NAMES})
    write_json_atomic(p["bank"] / "split.json", {
        "object_id": mid[0]["object_id"] if mid else "",
        "gate": "G10",
        "protocol": "e08_g10gate_v1",
        "n_mid": len(mid),
        "mid_ids": [e["endpoint_id"] for e in mid],
    })


def _collect_done(object_id: str) -> bool:
    p = _paths(object_id)
    if not p["eps"].is_file():
        return False
    eps = json.loads(p["eps"].read_text())
    return len(_mid_ids(eps)) >= MID_TARGET


def build_e08_pool(object_id: str) -> Path:
    p = _paths(object_id)
    collect(object_id)
    pool = p["pool"]
    if (pool / "tasks.json").is_file():
        return pool
    spec = get_object(object_id)
    n_mid = len(json.loads(p["eps"].read_text()))
    n_cal = min(N_CAL, max(4, n_mid // 5))
    n_test = min(N_TEST, n_mid - n_cal)
    cfg = NEW_EXPERIMENT_ROOT / "configs" / f"experiment_ral_v2_{object_id}.yaml"
    subprocess.check_call([
        PY, "-m", "new_experiment.experiments.e08_downstream_robot.build_pool",
        "--object-id", object_id,
        "--config", str(cfg),
        "--output", str(pool),
        "--bank-dir", str(p["bank"]),
        "--cohorts-path", str(p["bank"] / "empty_cohorts.json"),
        "--n-cal", str(n_cal), "--n-test", str(n_test),
        "--n-curves", str(N_CURVES),
        "--seed", str(spec.seed + 21000),
        "--c-star", "1.0", "--live-curves",
    ], cwd=str(DRAG_PROJECT_ROOT))
    return pool


def _curves_pending(object_id: str) -> int:
    tasks = json.loads((_paths(object_id)["pool"] / "tasks.json").read_text())["tasks"]
    n = 0
    for t in tasks:
        for c in t.get("candidates") or []:
            if c.get("traj_type") == "curve" and not c.get("live_verified"):
                n += 1
    return n


def verify(object_id: str) -> None:
    p = _paths(object_id)
    build_e08_pool(object_id)
    _hb(p["hb"], {"stage": "verify", "pending": _curves_pending(object_id)})
    rc = subprocess.run([
        PY, "-m", "new_experiment.experiments.e08_downstream_robot.verify_curves",
        "--pool", str(p["pool"]),
        "--object-id", object_id,
        "--max-curves", str(N_CURVES),
        "--max-new-tasks", str(MAX_NEW_VERIFY),
    ], cwd=str(DRAG_PROJECT_ROOT))
    if rc.returncode not in (0, 75):
        raise SystemExit(rc.returncode)
    _hb(p["hb"], {"stage": "verify", "pending": _curves_pending(object_id)})
    if _curves_pending(object_id) > 0:
        raise SystemExit(75)


def _usable_tasks(object_id: str) -> list[dict]:
    tasks = json.loads((_paths(object_id)["pool"] / "tasks.json").read_text())["tasks"]
    keep = []
    for t in tasks:
        js = []
        for c in t.get("candidates") or []:
            ss = (c.get("subset_scores") or {}).get("G10") or {}
            if float(ss.get("c_star", "inf")) != 1.0:
                continue
            sk = (c.get("skeleton_stats") or {}).get("G10") or {}
            if int(sk.get("n_skel_total") or 0) <= 0:
                continue
            js.append(float(ss["j_shgdp"]))
        if len(js) >= 2 and (max(js) - min(js)) > 1e-6:
            keep.append(t)
    return keep


def plan(object_id: str) -> None:
    p = _paths(object_id)
    verify(object_id)
    spec = get_object(object_id)
    out = p["out"]
    out.mkdir(parents=True, exist_ok=True)
    cfg = NEW_EXPERIMENT_ROOT / "configs" / f"experiment_ral_v2_{object_id}.yaml"
    _hb(p["hb"], {"stage": "plan", "usable": len(_usable_tasks(object_id))})
    rc = subprocess.run([
        PY, "-m", "new_experiment.experiments.e08_downstream_robot.run_fixed_m",
        "--config", str(cfg),
        "--pool", str(p["pool"]),
        "--output", str(out),
        "--object-id", object_id,
        "--seed", str(spec.seed),
        "--grasp-subsets", "G10",
        "--groups", "Min-J-C1,Random-C1,Max-J-C1",
        "--evaluation-objective", "quality",
        "--rrt-max-time", "30",
        "--skeleton-budget", "0",
        "--scan-cap", "100",
        "--n-replicates", "1",
        "--max-new-tasks", str(MAX_NEW_PLAN),
    ], cwd=str(DRAG_PROJECT_ROOT))
    if rc.returncode not in (0, 75):
        raise SystemExit(rc.returncode)
    _hb(p["hb"], {"stage": "plan", "rows": _n_rows(object_id)})
    if rc.returncode == 75:
        raise SystemExit(75)


def _n_rows(object_id: str) -> int:
    p = _paths(object_id)["out"] / "e08_fixed_m_trials.jsonl"
    if not p.is_file():
        return 0
    return sum(1 for line in p.read_text().splitlines() if line.strip())


def _planned_tasks(object_id: str) -> set[str]:
    p = _paths(object_id)["out"] / "e08_fixed_m_trials.jsonl"
    ids = set()
    if not p.is_file():
        return ids
    for line in p.read_text().splitlines():
        if line.strip():
            ids.add(json.loads(line)["task_id"])
    return ids


def plan_done(object_id: str) -> bool:
    usable = {t["task_id"] for t in _usable_tasks(object_id)} if (_paths(object_id)["pool"] / "tasks.json").is_file() else set()
    if len(usable) < 12:
        return False
    return usable <= _planned_tasks(object_id)


def _n_cstar1(eps: list[dict]) -> int:
    n = 0
    for ep in eps:
        v = ((ep.get("subset_scores") or {}).get("G10") or {}).get("c_star")
        if v is not None and float(v) == 1.0:
            n += 1
    return n


def collect_cstar1(object_id: str, target: int = 30) -> None:
    """Keep straight G10-gated endpoints until target have G10 C*=1."""
    spec = get_object(object_id)
    p = _paths(object_id)
    eps = json.loads(p["eps"].read_text()) if p["eps"].is_file() else []
    if _n_cstar1(eps) >= target:
        print(f"{object_id} cstar1 {_n_cstar1(eps)}", flush=True)
        return
    robot, obj, _, _, fs, rm = _load_robot_and_object(object_id)
    grasps = grasp_by_id(load_master_grasps(object_id, 160))
    g10 = subset_indices(load_grasp_manifest(object_id), "G10")
    blocked = _forbidden(object_id)
    for ep in eps:
        blocked.add(pair_key(ep["start"], ep["goal"], ep["stable_idx"]))
    seed0 = spec.seed + 31000
    batch = 0
    while _n_cstar1(eps) < target:
        fresh = []
        while len(fresh) < 8 and _n_cstar1(eps) < target:
            ep = sample_endpoints(object_id, 1, seed=seed0 + batch)[0]
            batch += 1
            key = pair_key(ep["start"], ep["goal"], ep["stable_idx"])
            if key in blocked:
                continue
            traj = build_straight_trajectory(ep["start"], ep["goal"], object_radius=spec.object_radius)
            pos0, rot0 = _pos0_rot0_for_start(
                ep["start"], fs[int(ep["stable_idx"])][0], fs[int(ep["stable_idx"])][1], rm,
            )
            if not _g10_ok(robot, obj, grasps, g10, ep["start"], ep["goal"], pos0, rot0):
                if batch % 25 == 0:
                    print(f"{object_id} cstar1 tried={batch} have={_n_cstar1(eps)}", flush=True)
                continue
            blocked.add(key)
            ep["index"] = len(eps)
            write_npz_atomic(
                p["bank"] / f"{ep['endpoint_id']}.npz",
                se2=traj["se2"],
                pos0=np.asarray(pos0),
                rot0=np.asarray(rot0),
                start=np.asarray(ep["start"]),
                goal=np.asarray(ep["goal"]),
                stable_idx=np.asarray(ep["stable_idx"]),
                straight_length=traj["straight_length"],
                n_waypoints=traj["n_waypoints"],
            )
            eps.append(ep)
            fresh.append(ep)
            write_json_atomic(p["eps"], eps)
        annotate_bank(p["bank"], object_id)
        eps = json.loads(p["eps"].read_text())
        print(f"{object_id} cstar1 {_n_cstar1(eps)}/{target}", flush=True)


def _usable_of(tasks: list[dict]) -> list[dict]:
    keep = []
    for t in tasks:
        js = []
        for c in t.get("candidates") or []:
            ss = (c.get("subset_scores") or {}).get("G10") or {}
            if float(ss.get("c_star", "inf")) != 1.0:
                continue
            sk = (c.get("skeleton_stats") or {}).get("G10") or {}
            if int(sk.get("n_skel_total") or 0) <= 0:
                continue
            js.append(float(ss["j_shgdp"]))
        if len(js) >= 2 and (max(js) - min(js)) > 1e-6:
            keep.append(t)
    return keep


def _pending_curves(tasks: list[dict]) -> int:
    n = 0
    for t in tasks:
        for c in t.get("candidates") or []:
            if c.get("traj_type") == "curve" and not c.get("live_verified"):
                n += 1
    return n


def cstar1_setup(object_id: str) -> None:
    """Collect until 30 Success@10 tasks are usable, then plan the missing ones."""
    spec = get_object(object_id)
    root = RAL_V2_ROOT / object_id
    pool = root / "e08_g10gate_pool_paired_flat_v1_famgap"
    out = root / "results" / "RAL_E08_paired_flat_v1_famgap_G10"
    bank = root / BANK_NAME
    tasks = json.loads((pool / "tasks.json").read_text())["tasks"]
    pending = _pending_curves(tasks)
    if pending:
        print(f"{object_id} cstar1 verify curves={pending}", flush=True)
        rc = subprocess.run([
            PY, "-m", "new_experiment.experiments.e08_downstream_robot.verify_curves",
            "--pool", str(pool),
            "--object-id", object_id,
            "--max-curves", str(N_CURVES),
            "--max-new-tasks", "1",
        ], cwd=str(DRAG_PROJECT_ROOT))
        if rc.returncode not in (0, 75):
            raise SystemExit(rc.returncode)
        raise SystemExit(75)

    usable = _usable_of(tasks)
    planned = _planned_tasks_at(out)
    n_ok = sum(t["task_id"] in planned for t in usable)
    print(f"{object_id} cstar1 usable={len(usable)}/{CSTAR1_TARGET} planned={n_ok}", flush=True)
    if n_ok >= CSTAR1_TARGET:
        return
    if len(usable) < CSTAR1_TARGET:
        eps = json.loads((bank / "endpoints.json").read_text())
        have = {t["task_id"] for t in tasks}
        missing = [
            e["endpoint_id"] for e in eps
            if _g10_cstar(e) == 1.0 and e["endpoint_id"] not in have
        ]
        if not missing:
            print(f"{object_id} cstar1 collect +8", flush=True)
            collect_cstar1(object_id, target=_n_cstar1(eps) + 8)
            raise SystemExit(75)
        extra = root / "e08_cstar1_extra_pool"
        extra.mkdir(parents=True, exist_ok=True)
        id_file = extra / "only_ids.txt"
        id_file.write_text("\n".join(missing) + "\n")
        cohorts = root / "e08_cstar1_extra_bank" / "empty_cohorts.json"
        cohorts.parent.mkdir(parents=True, exist_ok=True)
        if not cohorts.is_file():
            write_json_atomic(cohorts, {})
        cfg = NEW_EXPERIMENT_ROOT / "configs" / f"experiment_ral_v2_{object_id}.yaml"
        rc = subprocess.run([
            PY, "-m", "new_experiment.experiments.e08_downstream_robot.build_pool",
            "--object-id", object_id,
            "--config", str(cfg),
            "--output", str(extra),
            "--bank-dir", str(bank),
            "--cohorts-path", str(cohorts),
            "--n-cal", "0", "--n-test", str(len(missing)),
            "--n-curves", str(N_CURVES), "--seed", str(spec.seed + 31000),
            "--c-star", "1.0",
            "--only-ids", str(id_file),
        ], cwd=str(DRAG_PROJECT_ROOT))
        if rc.returncode != 0:
            raise SystemExit(rc.returncode)
        want = set(missing)
        added = [
            t for t in json.loads((extra / "tasks.json").read_text())["tasks"]
            if t["task_id"] in want and t["task_id"] not in have
        ]
        write_json_atomic(pool / "tasks.json", {"tasks": tasks + added})
        print(f"{object_id} cstar1 merged {len(added)}", flush=True)
        raise SystemExit(75)

    cfg = NEW_EXPERIMENT_ROOT / "configs" / f"experiment_ral_v2_{object_id}.yaml"
    rc = subprocess.run([
        PY, "-m", "new_experiment.experiments.e08_downstream_robot.run_fixed_m",
        "--config", str(cfg),
        "--pool", str(pool),
        "--output", str(out),
        "--object-id", object_id,
        "--seed", str(spec.seed),
        "--grasp-subsets", "G10",
        "--groups", "Min-J-C1,Random-C1,Max-J-C1",
        "--evaluation-objective", "existence",
        "--rrt-max-time", "30",
        "--lin-distance", "0.1",
        "--with-home",
        "--skeleton-budget", "10",
        "--scan-cap", "256",
        "--n-replicates", "1",
        "--max-new-tasks", "1",
    ], cwd=str(DRAG_PROJECT_ROOT))
    if rc.returncode not in (0, 75):
        raise SystemExit(rc.returncode)
    if rc.returncode == 0:
        raise SystemExit("cstar1 planner stopped before 30 usable tasks")
    raise SystemExit(75)


def _planned_tasks_at(out: Path) -> set[str]:
    path = out / "e08_fixed_m_trials.jsonl"
    ids = set()
    if not path.is_file():
        return ids
    for line in path.read_text().splitlines():
        if line.strip():
            ids.add(json.loads(line)["task_id"])
    return ids


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--object-id", required=True)
    ap.add_argument("--stage", required=True, choices=(
        "collect", "pool", "verify", "plan", "cstar1", "cstar1_setup",
    ))
    args = ap.parse_args()
    oid = args.object_id
    if args.stage == "cstar1_setup":
        cstar1_setup(oid)
    elif args.stage == "cstar1":
        collect_cstar1(oid)
    elif args.stage == "collect":
        collect(oid)
    elif args.stage == "pool":
        build_e08_pool(oid)
    elif args.stage == "verify":
        verify(oid)
    else:
        plan(oid)
    print("ok", args.stage, oid)


if __name__ == "__main__":
    main()
