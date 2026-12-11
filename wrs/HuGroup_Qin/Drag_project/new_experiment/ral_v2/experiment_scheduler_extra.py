"""Scheduler for big_box and long_bench only.

Does not touch OBJECT_IDS or the five-object queue file.
Pass --objects to run a subset. Default is both.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from new_experiment.common.config import load_config
from new_experiment.common.workspace_bounds import bounds_hash as workspace_bounds_hash
from new_experiment.core.transition_prior import prior_spec
from new_experiment.ral_v2.campaign import (
    CAMPAIGN,
    HARD_METHOD,
    MAIN_METHOD,
    downstream_dir,
    downstream_policy_dir,
    e02_paper_dir,
    log_dir,
    opt_dir,
)
from new_experiment.ral_v2.connectivity_policies import MANIFEST_NAME
from new_experiment.ral_v2.experiment_scheduler import (
    MAX_GPU_RESERVE,
    MAX_NEW_TRIALS,
    MIN_MEM_MB,
    PY,
    ROOT,
    Job,
    _can_launch,
    _down_ok,
    _e02_paper_ok,
    _gpu,
    _launch,
    _mem_avail,
    _opt_artifact_ok,
    _opt_expected,
    _orphan_alive,
    _policy_ok,
    _ready,
    _reap,
)
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT
from new_experiment.ral_v2.hash_utils import stable_hash
from new_experiment.ral_v2.refinement_run import (
    CMA_POPSIZE,
    CMA_UPDATES,
    PROTOCOL_VERSION,
    SHORTLIST_K,
    SOFT_EVALS,
    _load_s_max,
    load_e02_sum_scales,
)
from new_experiment.ral_v2.run_e08_g10gate import _curves_pending

OBJECTS = ("big_box", "long_bench")
EXPECTED_HASH = {
    "big_box": "6f86e990fe7768f7",
    "long_bench": "cc815b20c548acfb",
}
ABLATION = ["cma_j_pos", "cma_j_best"]
GOBETA = "cma_j_esdp_without_beta"
GO_CAMPAIGN = "paired_flat_v1_gobeta"
LOG_NAME = "scheduler_extra"


def _yaml(oid: str) -> Path:
    return Path(__file__).resolve().parents[1] / "configs" / f"experiment_ral_v2_{oid}.yaml"


def _grasp_only_ready(oid: str) -> bool:
    cfg = load_config(str(_yaml(oid)), data_mode="full")
    ckpt = str(cfg.paths.grasp_only_checkpoint or "")
    return bool(ckpt) and Path(ckpt).is_file()


def _assert_hash(objects: tuple[str, ...]) -> None:
    for oid in objects:
        want = EXPECTED_HASH[oid]
        cfg = load_config(str(_yaml(oid)), data_mode="full")
        cohorts = json.loads((RAL_V2_ROOT / oid / "paired_cohorts.json").read_text())
        scales = load_e02_sum_scales(oid, CAMPAIGN)
        setup = {
            "num_chains": int(cfg.proposal.num_chains),
            "num_steps": int(cfg.proposal.num_gradient_steps),
            "lr": float(cfg.proposal.step_size),
            "noise_std": float(cfg.proposal.noise_std),
            "anneal_final_frac": 1.0,
            "shortlist_policy": "chain_balanced",
        }
        got = stable_hash({
            "protocol_version": PROTOCOL_VERSION,
            "campaign": CAMPAIGN,
            "prior_spec": prior_spec(0.25),
            "proposed_method": "esdp_cma",
            "config_hash": cfg.config_hash,
            "cohort_hash": str(cohorts["split_hash"]),
            "init_scale": cfg.proposal.init_scale,
            "langevin_setup": setup,
            "cma_popsize": CMA_POPSIZE,
            "cma_updates": CMA_UPDATES,
            "s_max": _load_s_max(oid, None),
            "geometric_filter": False,
            "soft_evals": SOFT_EVALS,
            "shortlist_k": SHORTLIST_K,
            "sigma_esdp": scales.scale_sdp,
            "sigma_pos": scales.scale_pos,
            "bounds": workspace_bounds_hash(),
            "lambda_opt": 0.25,
            "alpha_e_opt": float(cfg.surrogate.gamma_e),
            "hard_cap": None,
        })
        ckpt = str(cfg.paths.grasp_only_checkpoint or "")
        if ckpt and Path(ckpt).is_file():
            continue
        if got != want:
            raise SystemExit(f"{oid} protocol hash {got} != {want}")


def _g10_done(oid: str) -> bool:
    split_p = RAL_V2_ROOT / oid / "g10gate_bank_v1" / "split.json"
    coh_p = RAL_V2_ROOT / oid / "e02_g10gate_s2_cohorts.json"
    if not split_p.is_file() or not coh_p.is_file():
        return False
    split = json.loads(split_p.read_text())
    return len(split.get("e01") or []) >= 100 and len(split.get("e02") or []) >= 80


def _e08_done(oid: str) -> bool:
    pool = RAL_V2_ROOT / oid / "e08_g10gate_pool_v1" / "tasks.json"
    return pool.is_file() and _curves_pending(oid) == 0


def _random_n(oid: str) -> int:
    path = RAL_V2_ROOT / oid / "results" / f"RAL_random_hgdp_{CAMPAIGN}" / "trials.jsonl"
    if not path.is_file():
        return 0
    keys = set()
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        keys.add((row["kind"], row["task_id"], int(row["seed"])))
    return len(keys)


def _random_done(oid: str) -> bool:
    return _random_n(oid) >= _opt_expected(oid, "refinement", [MAIN_METHOD]) + _opt_expected(
        oid, "repair", [MAIN_METHOD]
    )


def build_jobs(objects: tuple[str, ...] = OBJECTS) -> dict[str, Job]:
    jobs: dict[str, Job] = {}

    def add(j: Job) -> None:
        jobs[j.jid] = j

    for oid in objects:
        for kind, pri in (("refinement", 72), ("repair", 71)):
            add(Job(
                f"main_esdp_{oid}_{kind}",
                [PY, "-m", "new_experiment.ral_v2.run_paired_optimization",
                 "--object-id", oid, "--subset", "G20", "--cohort-kind", kind,
                 "--methods", MAIN_METHOD, "--max-new-trials", MAX_NEW_TRIALS,
                 "--campaign", CAMPAIGN],
                oid, 3500, 21600, [], pri,
                expected=_opt_expected(oid, kind, [MAIN_METHOD]),
                artifact=str(opt_dir(oid, "G20", kind, CAMPAIGN) / "trials.jsonl"),
            ))
        add(Job(
            f"soft_obj_{oid}",
            [PY, "-m", "new_experiment.ral_v2.run_paired_optimization",
             "--object-id", oid, "--subset", "G20", "--cohort-kind", "refinement",
             "--methods", *ABLATION, "--max-new-trials", MAX_NEW_TRIALS,
             "--campaign", CAMPAIGN],
            oid, 3500, 21600, [], 35,
            expected=_opt_expected(oid, "refinement", ABLATION),
            artifact=str(opt_dir(oid, "G20", "refinement", CAMPAIGN) / "trials.jsonl"),
        ))
        for kind, pri in (("refinement", 62), ("repair", 60)):
            add(Job(
                f"hard_cma_{oid}_{kind}",
                [PY, "-m", "new_experiment.ral_v2.run_paired_optimization",
                 "--object-id", oid, "--subset", "G20", "--cohort-kind", kind,
                 "--methods", HARD_METHOD, "--max-new-trials", MAX_NEW_TRIALS,
                 "--campaign", CAMPAIGN],
                oid, 3500, 21600, [], pri,
                expected=_opt_expected(oid, kind, [HARD_METHOD]),
                artifact=str(opt_dir(oid, "G20", kind, CAMPAIGN) / "trials.jsonl"),
            ))
        add(Job(
            f"soft_repair_{oid}",
            [PY, "-m", "new_experiment.ral_v2.run_paired_optimization",
             "--object-id", oid, "--subset", "G20", "--cohort-kind", "repair",
             "--methods", *ABLATION, "--max-new-trials", MAX_NEW_TRIALS,
             "--campaign", CAMPAIGN],
            oid, 3500, 21600, [f"hard_cma_{oid}_repair"], 34,
            expected=_opt_expected(oid, "repair", ABLATION),
            artifact=str(opt_dir(oid, "G20", "repair", CAMPAIGN) / "trials.jsonl"),
        ))
        add(Job(
            f"random_{oid}",
            [PY, "-m", "new_experiment.ral_v2.run_random_hgdp_budget",
             "--object-id", oid, "--workers", "4"],
            oid, 0, 21600, [], 40,
            expected=_opt_expected(oid, "refinement", [MAIN_METHOD]) + _opt_expected(oid, "repair", [MAIN_METHOD]),
            artifact=str(RAL_V2_ROOT / oid / "results" / f"RAL_random_hgdp_{CAMPAIGN}" / "trials.jsonl"),
        ))
        add(Job(
            f"g10_collect_{oid}",
            [PY, "-m", "new_experiment.ral_v2.run_g10gate_rerun",
             "--object-id", oid, "--stage", "collect"],
            oid, 3500, 86400, [], 27,
            expected=180,
            artifact=str(RAL_V2_ROOT / oid / "e02_g10gate_s2_cohorts.json"),
        ))
        add(Job(
            f"e02_paper_{oid}",
            [PY, "-m", "new_experiment.ral_v2.run_e02_paper_pool",
             "--object-id", oid, "--subset", "G20", "--campaign", CAMPAIGN],
            oid, 3500, 86400, [f"g10_collect_{oid}", f"grasp_only_ready_{oid}"], 30,
            expected=60,
            artifact=str(e02_paper_dir(oid, "G20", CAMPAIGN) / "e02_candidates.jsonl"),
        ))
        add(Job(
            f"e08_verify_{oid}",
            [PY, "-m", "new_experiment.ral_v2.run_e08_g10gate",
             "--object-id", oid, "--stage", "verify"],
            oid, 3500, 21600, [], 26,
            expected=1,
            artifact=str(RAL_V2_ROOT / oid / "e08_g10gate_pool_v1" / "tasks.json"),
        ))
        add(Job(
            f"down_equal_{oid}",
            [PY, "-m", "new_experiment.ral_v2.run_downstream_paired",
             "--object-id", oid, "--max-new-tasks", "1", "--campaign", CAMPAIGN,
             "--lin-distance", "0.1", "--with-home",
             "--evaluation-objective", "existence", "--skeleton-budget", "10"],
            oid, 0, 21600, [f"e08_verify_{oid}"], 24,
            expected=1,
            artifact=str(downstream_dir(oid, CAMPAIGN) / "downstream.done.json"),
        ))
        add(Job(
            f"freeze_{oid}",
            [PY, "-m", "new_experiment.ral_v2.audit_full_plan_cells",
             "--object-id", oid, "--freeze"],
            None, 0, 1800, [], 22,
            expected=1,
            artifact=str(RAL_V2_ROOT / oid / MANIFEST_NAME),
        ))
        for kind, pri in (("refinement", 33), ("repair", 32)):
            add(Job(
                f"gobeta_{oid}_{kind}",
                [PY, "-m", "new_experiment.ral_v2.run_paired_optimization",
                 "--object-id", oid, "--subset", "G20", "--cohort-kind", kind,
                 "--methods", GOBETA, "--max-new-trials", MAX_NEW_TRIALS,
                 "--campaign", GO_CAMPAIGN],
                oid, 3500, 21600, [f"grasp_only_ready_{oid}"], pri,
                expected=_opt_expected(oid, kind, [GOBETA]),
                artifact=str(opt_dir(oid, "G20", kind, GO_CAMPAIGN) / "trials.jsonl"),
            ))
        add(Job(
            f"down_policy_{oid}",
            [PY, "-m", "new_experiment.ral_v2.run_full_plan_paired",
             "--object-id", oid, "--policy", "all", "--max-new", "1",
             "--campaign", CAMPAIGN, "--lin-distance", "0.1", "--with-home"],
            oid, 3500, 21600, [
                f"freeze_{oid}",
                f"main_esdp_{oid}_refinement",
                f"main_esdp_{oid}_repair",
            ], 20,
            expected=1,
            artifact=str(downstream_policy_dir(oid, CAMPAIGN) / "full_plan_policy.done.json"),
        ))
        add(Job(
            f"grasp_only_ready_{oid}",
            [PY, "-c",
             "import sys; from pathlib import Path; "
             "from new_experiment.common.config import load_config; "
             "cfg = load_config(%r, data_mode='full'); "
             "p = str(cfg.paths.grasp_only_checkpoint or ''); "
             "sys.exit(0 if p and Path(p).is_file() else 75)" % str(_yaml(oid))],
            None, 0, 60, [], 15,
            expected=1,
            artifact=str(_yaml(oid)),
        ))
    return jobs


def mark_done(jobs: dict[str, Job], objects: tuple[str, ...] = OBJECTS) -> None:
    for oid in objects:
        if _opt_artifact_ok(oid, "G20", "refinement", ABLATION, CAMPAIGN):
            jobs[f"soft_obj_{oid}"].state = "done"
        for kind in ("refinement", "repair"):
            if _opt_artifact_ok(oid, "G20", kind, [MAIN_METHOD], CAMPAIGN):
                jobs[f"main_esdp_{oid}_{kind}"].state = "done"
            if _opt_artifact_ok(oid, "G20", kind, [HARD_METHOD], CAMPAIGN):
                jobs[f"hard_cma_{oid}_{kind}"].state = "done"
        if _opt_artifact_ok(oid, "G20", "repair", ABLATION, CAMPAIGN):
            jobs[f"soft_repair_{oid}"].state = "done"
        if _random_done(oid):
            jobs[f"random_{oid}"].state = "done"
        if _g10_done(oid):
            jobs[f"g10_collect_{oid}"].state = "done"
        if _g10_done(oid) and _e02_paper_ok(oid, CAMPAIGN):
            jobs[f"e02_paper_{oid}"].state = "done"
        if _e08_done(oid):
            jobs[f"e08_verify_{oid}"].state = "done"
        if _down_ok(oid, CAMPAIGN):
            jobs[f"down_equal_{oid}"].state = "done"
        if (RAL_V2_ROOT / oid / MANIFEST_NAME).is_file():
            jobs[f"freeze_{oid}"].state = "done"
        if _policy_ok(oid, CAMPAIGN):
            jobs[f"down_policy_{oid}"].state = "done"
        for kind in ("refinement", "repair"):
            if _method_n(oid, kind, GO_CAMPAIGN, GOBETA) >= _opt_expected(oid, kind, [GOBETA]):
                jobs[f"gobeta_{oid}_{kind}"].state = "done"
        if _grasp_only_ready(oid):
            jobs[f"grasp_only_ready_{oid}"].state = "done"


def _method_n(oid: str, kind: str, campaign: str, method: str) -> int:
    path = opt_dir(oid, "G20", kind, campaign) / "trials.jsonl"
    if not path.is_file():
        return 0
    n = 0
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("campaign") == campaign and row.get("method") == method:
            n += 1
    return n


def _hold_prefixes() -> tuple[str, ...]:
    path = log_dir(CAMPAIGN) / "scheduler_extra.hold"
    if not path.is_file():
        return ()
    return tuple(
        line.strip() for line in path.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    )


def _held(j: Job) -> bool:
    return any(j.jid.startswith(prefix) for prefix in _hold_prefixes())


def _adopt_orphans(jobs: dict[str, Job]) -> None:
    for j in jobs.values():
        if j.state == "running" and j.proc is None and not _orphan_alive(j):
            j.state = "pending"
            j.reason = "orphan_exit"
        elif j.state == "pending" and _orphan_alive(j):
            j.state = "running"
            j.reason = "adopted"


def _reap_extra(jobs: dict[str, Job]) -> None:
    _reap(jobs, CAMPAIGN)
    for j in jobs.values():
        if j.jid.startswith("soft_obj_") and j.rc == 0 and _opt_artifact_ok(
            j.jid[len("soft_obj_"):], "G20", "refinement", ABLATION, CAMPAIGN
        ):
            j.state = "done"
            j.reason = "ok"
        elif j.jid.startswith("soft_repair_") and j.rc == 0 and _opt_artifact_ok(
            j.jid[len("soft_repair_"):], "G20", "repair", ABLATION, CAMPAIGN
        ):
            j.state = "done"
            j.reason = "ok"
        if j.jid.startswith("random_") and j.state == "done" and not _random_done(j.object_id):
            j.state = "pending"
            j.reason = "incomplete"
            j.rc = 75
        elif j.jid.startswith("random_") and j.rc == 2 and j.state != "running":
            if _random_done(j.object_id):
                j.state = "done"
                j.reason = "ok"
                j.rc = 0
            else:
                j.state = "pending"
                j.reason = "recycle"
                j.n_requeue = 0
        elif j.jid.startswith("e08_verify_") and j.rc == 0 and not _e08_done(j.object_id):
            j.state = "pending"
            j.reason = "verify_incomplete"
        elif j.jid.startswith("g10_collect_") and j.rc == 0 and not _g10_done(j.object_id):
            j.state = "pending"
            j.reason = "collect_incomplete"


def _status(jobs: dict[str, Job]) -> str:
    lines = [time.strftime("%Y-%m-%d %H:%M:%S"), f"campaign={CAMPAIGN} extra"]
    counts = {s: 0 for s in ("running", "pending", "retry_wait", "done", "failed")}
    for j in jobs.values():
        counts[j.state] = counts.get(j.state, 0) + 1
    lines.append(
        f"jobs done={counts['done']} run={counts['running']} "
        f"pend={counts['pending']} wait={counts['retry_wait']} fail={counts['failed']}"
    )
    for j in jobs.values():
        if j.jid.startswith("random_"):
            have = _random_n(j.object_id)
        elif j.jid.startswith(("soft_obj_", "soft_repair_", "hard_cma_", "main_esdp_")):
            have = 0
            p = Path(j.artifact)
            if p.is_file():
                if j.jid.startswith("soft_"):
                    methods = set(ABLATION)
                elif j.jid.startswith("main_esdp_"):
                    methods = {MAIN_METHOD}
                else:
                    methods = {HARD_METHOD}
                rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
                have = len({
                    (r.get("task_id"), r.get("method"), r.get("seed"))
                    for r in rows if r.get("method") in methods and r.get("campaign") == CAMPAIGN
                })
        else:
            have = 1 if j.state == "done" else 0
        lines.append(
            f"  {j.state:10} {j.jid:28} have={have}/{j.expected} "
            f"retry={j.n_requeue} {j.reason}"
        )
    return "\n".join(lines) + "\n"


def _write_status(jobs: dict[str, Job]) -> None:
    text = _status(jobs)
    print(text, flush=True)
    root = log_dir(CAMPAIGN)
    root.mkdir(parents=True, exist_ok=True)
    with (root / f"{LOG_NAME}.status").open("a") as f:
        f.write(text + "\n")
    (root / f"{LOG_NAME}_queue.json").write_text(json.dumps({
        j.jid: {"state": j.state, "rc": j.rc, "reason": j.reason, "n_requeue": j.n_requeue}
        for j in jobs.values()
    }, indent=2, sort_keys=True) + "\n")


def _same_artifact_running(jobs: dict[str, Job], j: Job) -> bool:
    return any(
        other.jid != j.jid
        and other.artifact
        and other.artifact == j.artifact
        and (other.state == "running" or (other.state != "done" and _orphan_alive(other)))
        for other in jobs.values()
    )


def _can_launch_extra(jobs: dict[str, Job], j: Job) -> str | None:
    """Up to four jobs. Ablations are about one core each; the 1080 Ti still takes two GPU jobs."""
    n_live = 0
    for other in jobs.values():
        if other.jid == j.jid:
            continue
        if other.state == "running" or (other.state != "done" and _orphan_alive(other)):
            n_live += 1
    if n_live >= 4:
        return "four_at_a_time"
    if _same_artifact_running(jobs, j):
        return "same_artifact"
    why = _can_launch(jobs, j, CAMPAIGN)
    if why != "object_busy":
        return why
    # Same object, different output. Skip the one-object lock and keep the GPU cap.
    reserved = sum(x.gpu_mb for x in jobs.values() if x.state == "running")
    n_gpu = sum(1 for x in jobs.values() if x.state == "running" and x.gpu_mb > 0)
    if j.gpu_mb > 0:
        if n_gpu >= 2:
            return "gpu_slots"
        if reserved + j.gpu_mb > MAX_GPU_RESERVE:
            return "gpu_reserve"
        used, free = _gpu()
        if used + free > 1 and free < j.gpu_mb:
            return f"gpu_free {free:.0f}<{j.gpu_mb}"
    if _mem_avail() < MIN_MEM_MB:
        return "mem"
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--objects", nargs="+", default=list(OBJECTS))
    args = ap.parse_args()
    objects = tuple(args.objects)
    unknown = [oid for oid in objects if oid not in OBJECTS]
    if unknown:
        raise SystemExit(f"unknown objects: {unknown}")
    _assert_hash(objects)
    jobs = build_jobs(objects)
    mark_done(jobs, objects)
    logd = log_dir(CAMPAIGN)
    logd.mkdir(parents=True, exist_ok=True)
    os.chdir(ROOT)
    os.environ["PYTHONPATH"] = f"/home/lqin/Desktop/wrs:{ROOT}"
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    os.environ.setdefault("MKL_THREADING_LAYER", "GNU")
    print(
        f"[extra] objects={','.join(objects)} "
        f"{sum(j.state == 'done' for j in jobs.values())}/{len(jobs)} already done",
        flush=True,
    )
    while True:
        mark_done(jobs, objects)
        _adopt_orphans(jobs)
        _reap_extra(jobs)
        now = time.time()
        ready = [j for j in jobs.values() if _ready(jobs, j, now) and not _held(j)]
        ready.sort(key=lambda j: (-j.priority, j.n_requeue, j.jid))
        for j in ready:
            why = _can_launch_extra(jobs, j)
            if why:
                continue
            print(f"[extra] launch {j.jid}", flush=True)
            _launch(jobs, j, CAMPAIGN, rss_mb=40000)
        for j in jobs.values():
            if j.state == "pending" and _held(j):
                j.reason = "hold"
        _write_status(jobs)
        if all(j.state in ("done", "failed") for j in jobs.values()):
            fails = [j.jid for j in jobs.values() if j.state == "failed"]
            print("[extra] STOP failed=" + ",".join(fails), flush=True)
            raise SystemExit(1 if fails else 0)
        time.sleep(15)


if __name__ == "__main__":
    main()
