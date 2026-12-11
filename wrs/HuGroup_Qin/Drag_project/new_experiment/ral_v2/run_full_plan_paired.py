"""Full-plan: legacy tau0/tau* plus three connectivity policies."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from experiment.pipelines.core.shared import real_pose_seq_from_se2_torch
from new_experiment.common.config import load_config
from new_experiment.common.pool_utils import make_repair_config
from new_experiment.core.cstar1_skeletons import enumerate_cstar1_skeletons
from new_experiment.core.cstar2_skeletons import enumerate_cstar2_skeletons
from new_experiment.core.mode_index import ModeIndex
from new_experiment.core.release_planner import (
    arm_time,
    check_dense_drag_segment,
    plan_home_bracket,
    resolve_mode_joint,
)

_COST_KEYS = (
    "L_drag", "L_rel", "L_rel_lb", "L_depart", "L_approach", "L_rrt",
    "rrt_direct", "t_drag", "t_rel", "t_rel_lb", "t_arm", "t_arm_lb", "n_grip",
)
from new_experiment.core.hgdp import hgdp_verify
from new_experiment.core.hgdp_from_qlists import QlistHgdpInputs
from new_experiment.core.repair_v2 import _action_matrix_fn, verify_se2_with_inputs
from new_experiment.experiments.e08_downstream_robot.run import (
    _load_robot_env,
    plan_cstar2_skeleton,
    plan_release_skeleton,
)
from new_experiment.paths import NEW_EXPERIMENT_ROOT
from new_experiment.ral_v2 import PAIRED_PROTOCOL
from new_experiment.ral_v2.atomic_io import write_json_atomic
from new_experiment.ral_v2.campaign import (
    CAMPAIGN,
    downstream_policy_dir,
    opt_dir,
    policy_opt_dir,
    with_prior,
    write_job_done,
)
from new_experiment.ral_v2.connectivity_policies import MANIFEST_NAME, POLICIES
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT, load_grasp_manifest, subset_indices
from new_experiment.ral_v2.objects import get_object
from new_experiment.ral_v2.paired_schema import STRAIGHT_BANK_DIRNAME
from new_experiment.ral_v2.stretch import se2_path_length, stretch_ratio


def _load_tau_star(opt_dir: Path, kind: str, task_id: str, method: str = "cma_j_esdp"):
    for rel in (
        Path("trajectories") / f"{kind}_test" / task_id / f"{method}_seed0.npz",
        Path("trajectories") / kind / task_id / f"{method}_seed0.npz",
        Path("candidates") / f"{kind}_test" / task_id / f"{method}_seed0.npz",
        Path("candidates") / kind / task_id / f"{method}_seed0.npz",
    ):
        p = opt_dir / rel
        if p.is_file():
            z = np.load(p)
            for k in ("final_se2", "se2", "selected_se2"):
                if k in z.files:
                    return np.asarray(z[k])
    return None


def _pose(se2, pos0, rot0):
    pos, rot = real_pose_seq_from_se2_torch(
        torch.as_tensor(se2, dtype=torch.float32),
        torch.as_tensor(pos0, dtype=torch.float32),
        torch.as_tensor(rot0, dtype=torch.float32),
    )
    return pos.detach().cpu().numpy().astype(np.float64), rot.detach().cpu().numpy().astype(np.float64)


def _load_tau_star_inputs(opt_dir: Path, kind: str, task_id: str, method: str, mi: ModeIndex):
    for split in (f"{kind}_test", kind):
        p = opt_dir / "trajectories" / split / task_id / f"{method}_seed0.npz"
        if p.is_file():
            z = np.load(p)
            if "final_valid" not in z.files:
                return None
            from experiment.ik_branch import BRANCH_CONVENTION
            if "branch_convention" not in z.files or str(z["branch_convention"].item()) != BRANCH_CONVENTION:
                return None  # Geometry can be reused, old sign-bin masks must be rebuilt.
            return QlistHgdpInputs(mi, torch.as_tensor(z["final_valid"]), torch.as_tensor(z["final_drag_valid"]))
    return None


def _plan(robot, planner, obj, gmap, gids, se2, pos0, rot0, mi, rcfg, lin_distance=0.07, with_home=False,
          inputs=None):
    t0 = time.perf_counter()
    if inputs is None:
        h, inputs = verify_se2_with_inputs(
            robot, obj, gmap, gids, se2,
            torch.as_tensor(pos0, dtype=torch.float32),
            torch.as_tensor(rot0, dtype=torch.float32),
            mi, rcfg,
        )
    else:
        h = hgdp_verify(
            inputs.valid, inputs.drag_valid, mi, _action_matrix_fn(mi),
            mu_rg=rcfg.mu_rg, mu_sw=rcfg.mu_sw,
            lambda_rg=rcfg.lambda_rg, lambda_sw=rcfg.lambda_sw,
            stay_only=bool(getattr(rcfg, "stay_only", False)), compute_path_width=False,
        )
    c_star = float(h.c_star)
    base = {
        "graph_pass": bool(h.hard_pass),
        "c_star": c_star,
        "j_shgdp": float(h.j_shgdp),
        "plan_ok": False,
        "realized_releases": None,
        "ik_switch_count": None if h.n_sw_star is None else int(h.n_sw_star),
        "regrasp_count": None if h.n_rg_star is None else int(h.n_rg_star),
        "joint_length": None,
        "planning_time_s": 0.0,
        "n_attempts": 0,
        "status": "graph_fail",
        "failure_stage": "graph",
    }
    if not h.hard_pass:
        base["planning_time_s"] = time.perf_counter() - t0
        return base
    pos, rot = _pose(se2, pos0, rot0)
    tau = float(rcfg.tau_joint)
    if c_star == 0.0:
        valid = inputs.valid.detach().cpu().numpy()
        for u in np.flatnonzero(valid[0]):
            g, fam = mi.grasp_of(int(u)), mi.family_of(int(u))
            j0 = resolve_mode_joint(robot, obj, gmap[g], pos[0], rot[0], fam)
            if j0 is None:
                continue
            drag = check_dense_drag_segment(robot, obj, gmap[g], pos, rot, j0, tau_joint=tau)
            if drag.get("success"):
                t_drag = arm_time(drag.get("jv_list"))
                if with_home:
                    home = plan_home_bracket(
                        planner, robot, obj, j0, drag["end_jnv"],
                        pos[0], rot[0], pos[-1], rot[-1],
                        distance=lin_distance, max_time=30.0,
                    )
                    if not home["success"]:
                        continue
                base.update({
                    "plan_ok": True,
                    "realized_releases": 0,
                    "joint_length": float(drag.get("L_drag") or 0.0),
                    "L_drag": float(drag.get("L_drag") or 0.0),
                    "L_rel": 0.0,
                    "L_rel_lb": 0.0,
                    "rrt_direct": 0.0,
                    "t_drag": t_drag,
                    "t_rel": 0.0,
                    "t_rel_lb": 0.0,
                    "t_arm": t_drag,
                    "t_arm_lb": t_drag,
                    "n_grip": 0,
                    "n_attempts": 1,
                    "status": "full_plan_ok",
                    "failure_stage": "none",
                    "planning_time_s": time.perf_counter() - t0,
                })
                return base
        base.update({
            "status": "graph_pass_but_plan_fail",
            "failure_stage": "downstream_planner",
            "planning_time_s": time.perf_counter() - t0,
        })
        return base
    valid = inputs.valid.detach().cpu().numpy()
    drag = inputs.drag_valid.detach().cpu().numpy()
    if c_star == 1.0:
        skels = enumerate_cstar1_skeletons(valid, drag, mi)
        plan_fn = plan_release_skeleton
    else:
        skels = enumerate_cstar2_skeletons(valid, drag, mi, kinds=("regrasp", "ik_switch"))
        plan_fn = plan_cstar2_skeleton
    rng = np.random.default_rng(0)
    order = rng.permutation(len(skels))[:50]
    for i, idx in enumerate(order, 1):
        out = plan_fn(
            robot=robot, planner=planner, obj_cmodel=obj,
            grasp_by_id=gmap, grasp_ids=gids,
            pos_seq=pos, rot_seq=rot, skeleton=skels[int(idx)],
            mode_index=mi, rrt_max_time=30.0, tau_joint=tau,
            lin_distance=lin_distance, with_home=with_home,
        )
        if out.get("success"):
            base.update({
                "plan_ok": True,
                "realized_releases": int(c_star) if np.isfinite(c_star) else None,
                "joint_length": None if out.get("L_full") is None else float(out["L_full"]),
                "n_attempts": i,
                "status": "full_plan_ok",
                "failure_stage": "none",
                "planning_time_s": time.perf_counter() - t0,
                **{k: out.get(k) for k in _COST_KEYS},
            })
            return base
    base.update({
        "n_attempts": int(len(order)),
        "status": "graph_pass_but_plan_fail",
        "failure_stage": "downstream_planner",
        "planning_time_s": time.perf_counter() - t0,
    })
    return base


def run(object_id: str, max_new: int = 0) -> Path:
    cohorts = json.loads((RAL_V2_ROOT / object_id / "paired_cohorts.json").read_text())
    bank = RAL_V2_ROOT / object_id / STRAIGHT_BANK_DIRNAME
    out = RAL_V2_ROOT / object_id / "results" / "RAL_full_plan_paired_v1"
    out.mkdir(parents=True, exist_ok=True)
    tasks = {
        "protocol": PAIRED_PROTOCOL,
        "object_id": object_id,
        "subset": "G20",
        "optimizer_seed": 0,
        "refinement": cohorts["full_plan_refinement"],
        "repair": cohorts["full_plan_repair"],
        "forbid_witness_warmstart": True,
    }
    write_json_atomic(out / "full_plan_tasks.json", tasks)
    cfg = load_config(NEW_EXPERIMENT_ROOT / "configs" / f"experiment_ral_v2_{object_id}.yaml", data_mode="full")
    rcfg = make_repair_config(cfg)
    man = load_grasp_manifest(object_id)
    ids = subset_indices(man, "G20")
    robot, planner, obj, grasp_all, _ = _load_robot_env(object_id)
    gmap = {i: grasp_all[g] for i, g in enumerate(ids)}
    gids = list(range(len(ids)))
    mi = ModeIndex(len(ids), 8)
    rows_path = out / "full_plan.jsonl"
    done = {json.loads(l)["key"] for l in rows_path.read_text().splitlines() if l.strip()} if rows_path.is_file() else set()
    n_new = 0
    hb = out / "heartbeat.json"
    for kind, eids in (("refinement", tasks["refinement"]), ("repair", tasks["repair"])):
        opt_dir = RAL_V2_ROOT / object_id / "results" / f"RAL_paired_G20_{kind}"
        for eid in eids:
            z = np.load(bank / f"{eid}.npz")
            for name, se2 in (
                ("tau0", np.asarray(z["se2"])),
                ("tau_star", _load_tau_star(opt_dir, kind, eid)),
            ):
                key = f"{kind}:{eid}:{name}"
                if key in done:
                    continue
                write_json_atomic(hb, {"key": key})
                if name == "tau_star" and se2 is None:
                    row = {"key": key, "task_id": eid, "kind": kind, "traj": name, "status": "missing_tau_star"}
                else:
                    planned = _plan(
                        robot, planner, obj, gmap, gids, se2, z["pos0"], z["rot0"], mi, rcfg,
                    )
                    row = {
                        "key": key, "protocol": PAIRED_PROTOCOL, "task_id": eid,
                        "kind": kind, "traj": name, **planned,
                    }
                with rows_path.open("a") as f:
                    f.write(json.dumps(row, sort_keys=True) + "\n")
                done.add(key)
                n_new += 1
                if max_new > 0 and n_new >= max_new:
                    raise SystemExit(75)
    rows = [json.loads(l) for l in rows_path.read_text().splitlines() if l.strip()]
    write_json_atomic(out / "full_plan_summary.json", {
        "protocol": PAIRED_PROTOCOL, "object_id": object_id, "n": len(rows),
        "graph_pass": sum(r.get("graph_pass") is True for r in rows),
        "full_plan_ok": sum(r.get("plan_ok") is True for r in rows),
        "graph_pass_but_plan_fail": sum(r.get("status") == "graph_pass_but_plan_fail" for r in rows),
        "missing_tau_star": sum(r.get("status") == "missing_tau_star" for r in rows),
    })
    return out


def _ensure_opt(
    object_id: str,
    task_id: str,
    kind: str,
    policy: str,
    campaign: str,
) -> tuple[np.ndarray | None, float]:
    method = "cma_j_esdp_stay" if policy == "path_only" else "cma_j_esdp"
    policy_dir = policy_opt_dir(object_id, policy, campaign)
    se2 = _load_tau_star(policy_dir, kind, task_id, method)
    if se2 is None and policy == "hybrid":
        se2 = _load_tau_star(opt_dir(object_id, "G20", kind, campaign), kind, task_id)
    if se2 is not None:
        return se2, 0.0
    from new_experiment.ral_v2.refinement_run import run_object
    t0 = time.perf_counter()
    run_object(
        object_id, split="test", cohort_kind=kind, methods=[method],
        n_seeds=1, out_dir=policy_dir,
        bank_dir=RAL_V2_ROOT / object_id / STRAIGHT_BANK_DIRNAME,
        cohorts_path=RAL_V2_ROOT / object_id / "paired_cohorts.json",
        grasp_subset="G20", task_ids=[task_id], task_cohort_key=kind,
        campaign=campaign,
    )
    return _load_tau_star(policy_dir, kind, task_id, method), time.perf_counter() - t0


def run_policies(
    object_id: str,
    policies: tuple[str, ...],
    max_new: int = 0,
    campaign: str = CAMPAIGN,
    lin_distance: float = 0.07,
    with_home: bool = False,
    tag: str = "",
    task_ids: set[str] | None = None,
) -> Path:
    if campaign not in (CAMPAIGN, "paired_flat_v1_wallsharp", "paired_flat_v1_famgap"):
        raise ValueError(f"unsupported campaign {campaign}")
    man_path = RAL_V2_ROOT / object_id / MANIFEST_NAME
    if not man_path.is_file():
        raise FileNotFoundError(f"freeze {man_path} first: audit_full_plan_cells --freeze")
    manifest = json.loads(man_path.read_text())
    bank = RAL_V2_ROOT / object_id / STRAIGHT_BANK_DIRNAME
    out = downstream_policy_dir(object_id, campaign)
    if tag:
        out = out.with_name(f"{out.name}_{tag}")
    out.mkdir(parents=True, exist_ok=True)
    write_json_atomic(out / "full_plan_policy_tasks.json", with_prior(manifest))
    cfg = load_config(NEW_EXPERIMENT_ROOT / "configs" / f"experiment_ral_v2_{object_id}.yaml", data_mode="full")
    rcfg = make_repair_config(cfg)
    radius = float(get_object(object_id).object_radius)
    man = load_grasp_manifest(object_id)
    ids = subset_indices(man, "G20")
    robot, planner, obj, grasp_all, _ = _load_robot_env(object_id)
    gmap = {i: grasp_all[g] for i, g in enumerate(ids)}
    gids = list(range(len(ids)))
    mi = ModeIndex(len(ids), 8)
    rows_path = out / "full_plan_policies.jsonl"
    done = {json.loads(l)["key"] for l in rows_path.read_text().splitlines() if l.strip()} if rows_path.is_file() else set()
    n_new = 0
    hb = out / "heartbeat.json"
    for task in manifest["tasks"]:
        eid = task["task_id"]
        if task_ids is not None and eid not in task_ids:
            continue
        kind = task["straight_type"]
        z = np.load(bank / f"{eid}.npz")
        tau0 = np.asarray(z["se2"])
        if "witness_se2" in z.files or "witness_ctrl" in z.files:
            raise RuntimeError(f"{eid}: witness leaked into planner bank")
        for policy in policies:
            key = f"{task['cell']}:{eid}:{policy}"
            if key in done:
                continue
            write_json_atomic(hb, {"key": key})
            opt_s = 0.0
            if policy == "fixed_mode":
                se2 = tau0
            else:
                se2, opt_s = _ensure_opt(object_id, eid, kind, policy, campaign)
            if se2 is None:
                row = {
                    "key": key, "protocol": PAIRED_PROTOCOL, "task_id": eid,
                    "object_id": object_id, "cell": task["cell"],
                    "straight_type": kind, "policy": policy,
                    "status": "missing_tau_star", "graph_pass": False,
                    "plan_ok": False, "failure_stage": "graph",
                }
            else:
                if policy == "fixed_mode" and not np.array_equal(np.asarray(se2), tau0):
                    raise RuntimeError(f"{eid}: fixed_mode changed tau0")
                use_cfg = rcfg
                inputs = None
                if policy == "path_only":
                    from dataclasses import replace
                    use_cfg = replace(rcfg, stay_only=True)
                    inputs = _load_tau_star_inputs(
                        policy_opt_dir(object_id, policy, campaign), kind, eid, "cma_j_esdp_stay", mi,
                    )
                planned = _plan(
                    robot, planner, obj, gmap, gids, se2, z["pos0"], z["rot0"], mi, use_cfg,
                    lin_distance=lin_distance, with_home=with_home, inputs=inputs,
                )
                if policy == "path_only" and (
                    planned.get("realized_releases") not in (None, 0)
                    or (planned.get("graph_pass") and float(planned.get("c_star", 1)) != 0.0)
                ):
                    planned.update({
                        "graph_pass": False, "plan_ok": False,
                        "status": "graph_fail", "failure_stage": "graph",
                    })
                stretch = float(stretch_ratio(se2, tau0, radius))
                row = {
                    "key": key, "protocol": PAIRED_PROTOCOL, "task_id": eid,
                    "object_id": object_id, "cell": task["cell"],
                    "straight_type": kind, "p_label": task["p_label"],
                    "endpoint_mode_overlap": task["endpoint_mode_overlap"],
                    "witness_release_cost": task["witness_release_cost"],
                    "policy": policy, "optimizer_seed": 0,
                    "hard_release_cost": planned.get("c_star"),
                    "realized_release_count": planned.get("realized_releases"),
                    "path_deviation": stretch - 1.0,
                    "path_length": float(se2_path_length(se2, radius)),
                    "stretch_ratio": stretch,
                    "joint_path_length": planned.get("joint_length"),
                    "optimization_time": opt_s,
                    "downstream_planning_time": planned.get("planning_time_s"),
                    "total_planning_time": opt_s + float(planned.get("planning_time_s") or 0.0),
                    "full_plan_success": planned.get("plan_ok"),
                    **planned,
                }
            row = with_prior(row)
            with rows_path.open("a") as f:
                f.write(json.dumps(row, sort_keys=True) + "\n")
            done.add(key)
            n_new += 1
            if max_new > 0 and n_new >= max_new:
                raise SystemExit(75)
    rows = [json.loads(l) for l in rows_path.read_text().splitlines() if l.strip()]
    summary_path = out / "full_plan_policy_summary.json"
    write_json_atomic(summary_path, with_prior({
        "protocol": PAIRED_PROTOCOL, "object_id": object_id, "n": len(rows),
        "graph_pass": sum(r.get("graph_pass") is True for r in rows),
        "full_plan_ok": sum(r.get("plan_ok") is True for r in rows),
        "graph_pass_but_plan_fail": sum(r.get("status") == "graph_pass_but_plan_fail" for r in rows),
        "by_policy": {
            p: sum(r.get("policy") == p for r in rows) for p in POLICIES
        },
    }))
    write_job_done(
        out / "full_plan_policy.done.json",
        job=f"downstream_policy_{object_id}",
        artifact=summary_path,
        n=len(rows),
        extra={
            "object_id": object_id,
            "n_tasks": len(manifest["tasks"]),
            "n_policies": len(policies),
        },
    )
    return out


def both_success_task_ids(object_id: str, campaign: str = CAMPAIGN) -> list[str]:
    path = downstream_policy_dir(object_id, campaign) / "full_plan_policies.jsonl"
    if not path.is_file():
        return []
    by: dict[str, dict] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        by.setdefault(row["task_id"], {})[row["policy"]] = row
    return sorted(
        tid for tid, v in by.items()
        if v.get("fixed_mode", {}).get("plan_ok") and v.get("path_only", {}).get("plan_ok")
    )


def _already_running(object_id: str) -> bool:
    me = os.getpid()
    needle = object_id.encode()
    for name in os.listdir("/proc"):
        if not name.isdigit() or int(name) == me:
            continue
        comm_p = Path("/proc") / name / "comm"
        cmd_p = Path("/proc") / name / "cmdline"
        if not comm_p.is_file() or not cmd_p.is_file():
            continue
        if not comm_p.read_text().startswith("python"):
            continue
        cmd = cmd_p.read_bytes()
        if b"spawn_main" in cmd or b"resource_tracker" in cmd or b"ral_v2.watchdog" in cmd:
            continue
        if b"-m new_experiment.ral_v2.run_full_plan_paired" in cmd and needle in cmd:
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--object-id", required=True)
    ap.add_argument("--max-new", type=int, default=0)
    ap.add_argument("--policy", choices=(*POLICIES, "all", "legacy"), default="legacy")
    ap.add_argument("--campaign", default=CAMPAIGN)
    ap.add_argument("--lin-distance", type=float, default=0.07)
    ap.add_argument("--with-home", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--both-success", action="store_true")
    args = ap.parse_args()
    if _already_running(args.object_id):
        print(args.object_id, "full plan already running", flush=True)
        return
    if args.policy == "legacy" and not args.both_success:
        print("wrote", run(args.object_id, args.max_new))
        return
    policies = ("fixed_mode", "path_only") if args.both_success else (
        POLICIES if args.policy == "all" else (args.policy,)
    )
    ids = set(both_success_task_ids(args.object_id, args.campaign)) if args.both_success else None
    if args.both_success:
        print(args.object_id, "pairs", len(ids), flush=True)
        if not ids:
            return
    print("wrote", run_policies(
        args.object_id, policies, args.max_new, args.campaign,
        lin_distance=args.lin_distance, with_home=args.with_home,
        tag=args.tag or ("exec_cost" if args.both_success else ""),
        task_ids=ids,
    ))


if __name__ == "__main__":
    main()
