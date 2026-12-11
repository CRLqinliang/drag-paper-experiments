"""Plan min/random/max J_shgdp on the same ESDP-CMA min-C* shortlist."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from new_experiment.common.config import load_config
from new_experiment.common.pool_utils import make_repair_config
from new_experiment.core.bspline import resample_once
from new_experiment.core.mode_index import ModeIndex
from new_experiment.experiments.e08_downstream_robot.run import _load_robot_env
from new_experiment.ral_v2.atomic_io import write_json_atomic
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT, load_grasp_manifest, subset_indices
from new_experiment.ral_v2.paired_schema import STRAIGHT_BANK_DIRNAME
from new_experiment.ral_v2.run_full_plan_paired import _plan


def _cand(oid, kind, tid):
    base = RAL_V2_ROOT / oid / "results" / f"RAL_paired_G20_{kind}" / "candidates"
    for rel in (base / f"{kind}_test" / tid / "cma_j_esdp_seed0", base / kind / tid / "cma_j_esdp_seed0"):
        if rel.with_suffix(".json").is_file():
            return json.loads(rel.with_suffix(".json").read_text()), np.load(rel.with_suffix(".npz"))
    return None, None


def _pool(verified):
    vs = [x for x in verified if x.get("hard_pass") and (x.get("shortlist") or x.get("candidate_id") == "tau0")]
    if not vs:
        return []
    cmin = min(float(x["c_star"]) for x in vs)
    return [x for x in vs if float(x["c_star"]) == cmin]


def _picks(pool, rng):
    if not pool:
        return {}
    lo = min(pool, key=lambda x: (float(x["j_shgdp"]), str(x["candidate_id"])))
    hi = max(pool, key=lambda x: (float(x["j_shgdp"]), str(x["candidate_id"])))
    rnd = pool[int(rng.integers(0, len(pool)))]
    return {"min_j": lo, "random": rnd, "max_j": hi}


def _se2(cid, tau0, soft, ctrl, rcfg):
    if cid == "tau0":
        return np.asarray(tau0)
    idx = next(i for i, s in enumerate(soft) if s.get("candidate_id") == cid)
    rs = resample_once(np.asarray(ctrl[idx]), **rcfg.resample_kwargs, degree=rcfg.degree)
    return np.asarray(rs.se2, dtype=np.float64)


def run(object_id: str, cstar_max: float = 8.0):
    man = json.loads((RAL_V2_ROOT / object_id / "full_plan_policy_manifest.json").read_text())
    out = RAL_V2_ROOT / object_id / "results" / "RAL_shortlist_tiebreak_v1"
    out.mkdir(parents=True, exist_ok=True)
    rows_p = out / "tiebreak.jsonl"
    done = {json.loads(l)["key"] for l in rows_p.read_text().splitlines() if l.strip()} if rows_p.is_file() else set()
    hybrid = {}
    hp = RAL_V2_ROOT / object_id / "results" / "RAL_full_plan_policies_v1" / "full_plan_policies.jsonl"
    if hp.is_file():
        for line in hp.read_text().splitlines():
            r = json.loads(line)
            if r.get("policy") == "hybrid":
                hybrid[r["task_id"]] = r
    cfg = load_config(f"new_experiment/configs/experiment_ral_v2_{object_id}.yaml", data_mode="full")
    rcfg = make_repair_config(cfg)
    bank = RAL_V2_ROOT / object_id / STRAIGHT_BANK_DIRNAME
    ids = subset_indices(load_grasp_manifest(object_id), "G20")
    robot, planner, obj, grasp_all, _ = _load_robot_env(object_id)
    gmap = {i: grasp_all[g] for i, g in enumerate(ids)}
    gids = list(range(len(ids)))
    mi = ModeIndex(len(ids), 8)
    rng = np.random.default_rng(20260916)
    n_new = 0
    for cell, tids in man["selected"].items():
        kind = "refinement" if cell.startswith("Rf") else "repair"
        for tid in tids:
            blob, zc = _cand(object_id, kind, tid)
            if blob is None:
                continue
            pool = _pool(blob["verified"])
            if not pool:
                continue
            cmin = float(pool[0]["c_star"])
            if cmin > cstar_max:
                continue
            picks = _picks(pool, rng)
            if not picks:
                continue
            if float(picks["min_j"]["j_shgdp"]) == float(picks["max_j"]["j_shgdp"]):
                continue
            z = np.load(bank / f"{tid}.npz")
            tau0 = np.asarray(z["se2"])
            ctrl = zc["soft_ctrl"]
            for name, cand in picks.items():
                key = f"{cell}:{tid}:{name}"
                if key in done:
                    continue
                se2 = _se2(cand["candidate_id"], tau0, blob["soft"], ctrl, rcfg)
                href = hybrid.get(tid) if name == "min_j" else None
                if (
                    href is not None
                    and href.get("plan_ok") is not None
                    and abs(float(href.get("j_shgdp", 1e9)) - float(cand["j_shgdp"])) < 1e-5
                    and abs(float(href.get("c_star", 1e9)) - cmin) < 1e-9
                ):
                    planned = {
                        "graph_pass": href.get("graph_pass"),
                        "c_star": href.get("c_star"),
                        "j_shgdp": href.get("j_shgdp"),
                        "plan_ok": href.get("plan_ok"),
                        "realized_releases": href.get("realized_releases"),
                        "ik_switch_count": href.get("ik_switch_count"),
                        "regrasp_count": href.get("regrasp_count"),
                        "joint_length": href.get("joint_length"),
                        "planning_time_s": href.get("planning_time_s"),
                        "n_attempts": href.get("n_attempts"),
                        "status": href.get("status"),
                        "failure_stage": href.get("failure_stage"),
                        "reused_hybrid": True,
                    }
                else:
                    planned = _plan(robot, planner, obj, gmap, gids, se2, z["pos0"], z["rot0"], mi, rcfg)
                    planned["reused_hybrid"] = False
                row = {
                    "key": key, "object_id": object_id, "task_id": tid, "cell": cell,
                    "kind": kind, "choice": name, "candidate_id": cand["candidate_id"],
                    "n_pool": len(pool), "c_star": cmin, "j_shgdp": float(cand["j_shgdp"]),
                    **planned,
                }
                print(key, row.get("status"), flush=True)
                with rows_p.open("a") as f:
                    f.write(json.dumps(row, sort_keys=True) + "\n")
                done.add(key)
                n_new += 1
    print(json.dumps({"object_id": object_id, "n_new": n_new, "n_done": len(done)}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--object-id", default="", help="one object, or empty for all five")
    ap.add_argument("--cstar-max", type=float, default=8.0)
    args = ap.parse_args()
    oids = [args.object_id] if args.object_id else ["bottle", "bunny", "big_screwer", "mug", "pitcher"]
    for oid in oids:
        run(oid, args.cstar_max)


if __name__ == "__main__":
    main()
