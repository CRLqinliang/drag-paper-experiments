"""Campaign-driven scheduler: watchdog, hash-checked artifacts, recycle resume."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from new_experiment.ral_v2.atomic_io import write_json_atomic
from new_experiment.ral_v2.campaign import (
    CAMPAIGN,
    HARD_METHOD,
    KINDS,
    MAIN_METHOD,
    REPAIR_ABLATION_OBJECTIVES,
    SOFT_OBJECTIVES,
    downstream_dir,
    downstream_policy_dir,
    done_ok,
    e02_dir,
    e02_paper_dir,
    e08_paper_pool,
    jsonl_rows,
    log_dir,
    matching_rows,
    nova2_dir,
    opt_dir,
    prior_spec,
    summary_path,
)
from new_experiment.ral_v2.connectivity_policies import POLICIES
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT
from new_experiment.ral_v2.objects import OBJECT_IDS

ROOT = RAL_V2_ROOT.parent
PY = "/home/lqin/miniconda3/envs/wrs/bin/python"
MAX_NEW_TRIALS = "3"
MAX_GPU_RESERVE = 20000
MIN_MEM_MB = 8000
MAX_WORKERS = 48
MAX_REQUEUE = 5
OOM_WAIT_S = 90
RECYCLE = 75
SUMMARY_VERSION = "paper_v2"


@dataclass
class Job:
    jid: str
    argv: list[str]
    object_id: str | None
    gpu_mb: int
    timeout: int
    deps: list[str]
    priority: int
    state: str = "pending"
    rc: int | None = None
    n_requeue: int = 0
    next_ts: float = 0.0
    reason: str = ""
    pid: int | None = None
    workers: int = 0
    expected: int = 0
    artifact: str = ""
    proc: subprocess.Popen | None = field(default=None, repr=False)


def _log_root(campaign: str) -> Path:
    return log_dir(campaign)


def _queue(campaign: str) -> Path:
    return _log_root(campaign) / "scheduler_queue.json"


def _status_path(campaign: str) -> Path:
    return _log_root(campaign) / "scheduler.status"


def _cohort(oid: str) -> dict:
    return json.loads((RAL_V2_ROOT / oid / "paired_cohorts.json").read_text())


def _e02_n(oid: str) -> int:
    c = json.loads((RAL_V2_ROOT / oid / "e02_diagnostic_cohorts.json").read_text())
    return len(c["diagnostic_calibration"]) + len(c["diagnostic_test"])


def _opt_expected(oid: str, kind: str, methods: list[str]) -> int:
    c = _cohort(oid)
    return len(c[f"{kind}_test"]) * len(c["optimizer_seeds"]) * len(methods)


def _e02_artifact_ok(oid: str, sub: str, campaign: str) -> bool:
    d = e02_dir(oid, sub, campaign)
    rows = d / "e02_candidates.jsonl"
    meta = d / "e02_run_meta.json"
    if not rows.is_file() or not meta.is_file():
        return False
    run = json.loads(meta.read_text())
    if run.get("campaign") != campaign or run.get("prior_spec") != prior_spec():
        return False
    eids = {
        r.get("endpoint_id")
        for r in jsonl_rows(rows)
        if r.get("campaign") == campaign
        and r.get("prior_spec") == prior_spec()
        and r.get("run_hash") == run.get("run_hash")
    }
    return len(eids) >= _e02_n(oid)


def _e02_paper_n(oid: str) -> int:
    c = json.loads((RAL_V2_ROOT / oid / "e02_g10gate_s2_cohorts.json").read_text())
    ids = list(c["diagnostic_calibration"]) + list(c["diagnostic_test"])[:40]
    bank = RAL_V2_ROOT / oid / "g10gate_bank_v1"
    return sum(1 for eid in ids if (bank / f"{eid}.npz").is_file())


def _e02_paper_ok(oid: str, campaign: str) -> bool:
    d = e02_paper_dir(oid, "G20", campaign)
    rows = d / "e02_candidates.jsonl"
    meta = d / "e02_run_meta.json"
    if not rows.is_file() or not meta.is_file():
        return False
    run = json.loads(meta.read_text())
    if run.get("campaign") != campaign or run.get("prior_spec") != prior_spec():
        return False
    eids = {
        r.get("endpoint_id")
        for r in jsonl_rows(rows)
        if r.get("campaign") == campaign
        and r.get("prior_spec") == prior_spec()
        and r.get("run_hash") == run.get("run_hash")
    }
    if len(eids) >= _e02_paper_n(oid):
        return True
    res_p = d / "e02_results.json"
    if not eids or not res_p.is_file():
        return False
    res = json.loads(res_p.read_text())
    return res.get("status") == "ok" and res.get("run_hash") == run.get("run_hash")


def _down_ok(oid: str, campaign: str) -> bool:
    root = downstream_dir(oid, campaign)
    pool = e08_paper_pool(oid, campaign) / "tasks.json"
    if not pool.is_file():
        return False
    expected = len(json.loads(pool.read_text()).get("tasks") or [])
    return done_ok(
        root / "downstream.done.json",
        artifact=root / "e08_fixed_m_summary.json",
        n_min=expected,
        campaign=campaign,
    )


def _down_expected(oid: str, campaign: str) -> int:
    pool = e08_paper_pool(oid, campaign) / "tasks.json"
    if not pool.is_file():
        return 0
    return len(json.loads(pool.read_text()).get("tasks") or [])


def _policy_expected(oid: str) -> int:
    manifest = RAL_V2_ROOT / oid / "full_plan_policy_manifest.json"
    if not manifest.is_file():
        return 0
    return len(json.loads(manifest.read_text()).get("tasks") or []) * len(POLICIES)


def _policy_ok(oid: str, campaign: str) -> bool:
    root = downstream_policy_dir(oid, campaign)
    expected = _policy_expected(oid)
    return expected > 0 and done_ok(
        root / "full_plan_policy.done.json",
        artifact=root / "full_plan_policy_summary.json",
        n_min=expected,
        campaign=campaign,
    )


def _summary_ok(campaign: str) -> bool:
    path = summary_path("summary", campaign)
    if not path.is_file():
        return False
    data = json.loads(path.read_text())
    return (
        data.get("campaign") == campaign
        and data.get("prior_spec") == prior_spec()
        and data.get("summary_version") == SUMMARY_VERSION
        and data.get("status") == "complete"
    )


def _nova2_ready(campaign: str) -> bool:
    for oid in ("bottle", "bunny", "pitcher"):
        path = nova2_dir(campaign) / f"{oid}_tasks.json"
        if not path.is_file():
            return False
        tasks = json.loads(path.read_text()).get("tasks") or {}
        if len(tasks.get("refinement") or []) < 10 or len(tasks.get("repair") or []) < 10:
            return False
    return True


def _completeness_ok(campaign: str) -> bool:
    path = summary_path("completeness", campaign)
    if not path.is_file():
        return False
    data = json.loads(path.read_text())
    return (
        data.get("campaign") == campaign
        and data.get("prior_spec") == prior_spec()
        and data.get("summary_version") == SUMMARY_VERSION
        and data.get("automated_complete") is True
    )


def _opt_artifact_ok(oid: str, sub: str, kind: str, methods: list[str], campaign: str) -> bool:
    d = opt_dir(oid, sub, kind, campaign)
    p = d / "trials.jsonl"
    if not p.is_file():
        return False
    man = json.loads((d / "run_manifest.json").read_text()) if (d / "run_manifest.json").is_file() else {}
    if man.get("campaign") != campaign or man.get("prior_spec") != prior_spec():
        return False
    have = matching_rows(p, config_hash=man.get("protocol_hash"))
    keys = {(r.get("task_id"), r.get("method"), str(r.get("seed"))) for r in have if r.get("method") in methods}
    return len(keys) >= _opt_expected(oid, kind, methods)


def _gpu() -> tuple[float, float]:
    p = subprocess.run(
        ["/usr/bin/nvidia-smi", "--query-gpu=memory.used,memory.free",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True,
    )
    if p.returncode != 0 or not p.stdout.strip():
        return 0.0, 0.0
    used, free = p.stdout.strip().splitlines()[0].split(",")
    return float(used), float(free)


def _mem_avail() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return float(line.split()[1]) / 1024.0
    return 0.0


def _classify(rc: int, log: Path) -> str:
    if rc == 0:
        return "done"
    if rc == RECYCLE:
        return "recycle"
    tail = log.read_text()[-8000:] if log.is_file() else ""
    if "OutOfMemoryError" in tail or "CUDA out of memory" in tail:
        return "oom"
    if "resume hash mismatch" in tail or "E02 resume hash mismatch" in tail or "prior_spec mismatch" in tail:
        return "fatal"
    if rc == 137:
        return "oom"
    return "error"


def build_jobs(campaign: str) -> dict[str, Job]:
    if campaign != CAMPAIGN:
        raise ValueError(f"unsupported campaign {campaign}")
    jobs: dict[str, Job] = {}

    def add(j: Job):
        jobs[j.jid] = j

    add(Job(
        "preflight",
        [PY, "-m", "new_experiment.ral_v2.preflight_flat"],
        None, 0, 1800, [], 200, expected=1,
        artifact=str(RAL_V2_ROOT / "logs" / campaign / "preflight.done.json"),
    ))
    e02s = []
    for oid in OBJECT_IDS:
        jid = f"e02_{oid}_G20"
        e02s.append(jid)
        add(Job(
            jid, [PY, "-m", "new_experiment.ral_v2.run_e02_paired",
                  "--object-id", oid, "--subset", "G20", "--campaign", campaign],
            oid, 2800, 86400, ["preflight"], 100,
            expected=_e02_n(oid),
            artifact=str(e02_dir(oid, "G20", campaign) / "e02_candidates.jsonl"),
        ))
    add(Job(
        "freeze_jsum",
        [PY, "-m", "new_experiment.ral_v2.freeze_jsum_scales"],
        None, 0, 1800, list(e02s), 95,
        expected=1, artifact=str(summary_path("e02_table_summary", campaign)),
    ))
    add(Job(
        "e02_summarize",
        [PY, "-m", "new_experiment.ral_v2.summarize_e02_paired"],
        None, 0, 1800, ["freeze_jsum"], 94,
        expected=1, artifact=str(summary_path("e02_rank_summary", campaign)),
    ))
    papers = []
    for oid in OBJECT_IDS:
        jid = f"e02_paper_{oid}"
        papers.append(jid)
        add(Job(
            jid, [PY, "-m", "new_experiment.ral_v2.run_e02_paper_pool",
                  "--object-id", oid, "--subset", "G20", "--campaign", campaign],
            oid, 2800, 86400, ["preflight"], 90,
            expected=_e02_paper_n(oid),
            artifact=str(e02_paper_dir(oid, "G20", campaign) / "e02_candidates.jsonl"),
        ))
    add(Job(
        "e02_paper_summarize",
        [PY, "-m", "new_experiment.ral_v2.summarize_e02_paper"],
        None, 0, 1800, papers, 89,
        expected=1, artifact=str(summary_path("e02_paper_rank_summary", campaign)),
    ))
    softs, mains, hards, downs, policies = [], [], [], [], []
    for oid in OBJECT_IDS:
        sj = f"soft_obj_{oid}"
        softs.append(sj)
        add(Job(
            sj,
            [PY, "-m", "new_experiment.ral_v2.run_paired_optimization",
             "--object-id", oid, "--subset", "G20", "--cohort-kind", "refinement",
             "--methods", *SOFT_OBJECTIVES, "--max-new-trials", MAX_NEW_TRIALS,
             "--campaign", campaign],
            oid, 3500, 21600, ["e02_summarize"], 70,
            expected=_opt_expected(oid, "refinement", list(SOFT_OBJECTIVES)),
            artifact=str(opt_dir(oid, "G20", "refinement", campaign) / "trials.jsonl"),
        ))
        add(Job(
            f"soft_repair_{oid}",
            [PY, "-m", "new_experiment.ral_v2.run_paired_optimization",
             "--object-id", oid, "--subset", "G20", "--cohort-kind", "repair",
             "--methods", *REPAIR_ABLATION_OBJECTIVES, "--max-new-trials", MAX_NEW_TRIALS,
             "--campaign", campaign],
            oid, 3500, 21600, [f"hard_cma_{oid}_repair"], 40,
            expected=_opt_expected(oid, "repair", list(REPAIR_ABLATION_OBJECTIVES)),
            artifact=str(opt_dir(oid, "G20", "repair", campaign) / "trials.jsonl"),
        ))
        for kind in KINDS:
            mj = f"main_esdp_{oid}_{kind}"
            mains.append(mj)
            add(Job(
                mj,
                [PY, "-m", "new_experiment.ral_v2.run_paired_optimization",
                 "--object-id", oid, "--subset", "G20", "--cohort-kind", kind,
                 "--methods", MAIN_METHOD, "--max-new-trials", MAX_NEW_TRIALS,
                 "--campaign", campaign],
                oid, 3500, 21600, [sj] if kind == "refinement" else ["e02_summarize"], 65,
                expected=_opt_expected(oid, kind, [MAIN_METHOD]),
                artifact=str(opt_dir(oid, "G20", kind, campaign) / "trials.jsonl"),
            ))
            hj = f"hard_cma_{oid}_{kind}"
            hards.append(hj)
            add(Job(
                hj,
                [PY, "-m", "new_experiment.ral_v2.run_paired_optimization",
                 "--object-id", oid, "--subset", "G20", "--cohort-kind", kind,
                 "--methods", HARD_METHOD, "--max-new-trials", MAX_NEW_TRIALS,
                 "--campaign", campaign],
                oid, 3500, 21600, ["freeze_jsum"], 55,
                expected=_opt_expected(oid, kind, [HARD_METHOD]),
                artifact=str(opt_dir(oid, "G20", kind, campaign) / "trials.jsonl"),
            ))
        dj = f"down_equal_{oid}"
        downs.append(dj)
        add(Job(
            dj,
            [PY, "-m", "new_experiment.ral_v2.run_downstream_paired",
             "--object-id", oid, "--max-new-tasks", "1", "--campaign", campaign],
            oid, 0, 21600, ["e02_paper_summarize"], 45,
            expected=_down_expected(oid, campaign),
            artifact=str(downstream_dir(oid, campaign) / "downstream.done.json"),
        ))
        pj = f"down_policy_{oid}"
        policies.append(pj)
        add(Job(
            pj,
            [PY, "-m", "new_experiment.ral_v2.run_full_plan_paired",
             "--object-id", oid, "--policy", "all", "--max-new", "1",
             "--campaign", campaign],
            oid, 3500, 21600,
            [f"main_esdp_{oid}_refinement", f"main_esdp_{oid}_repair"], 44,
            expected=_policy_expected(oid),
            artifact=str(downstream_policy_dir(oid, campaign) / "full_plan_policy.done.json"),
        ))
    add(Job(
        "summarize_results",
        [PY, "-m", "new_experiment.ral_v2.summarize_flat", "--stage", "all"],
        None, 0, 1800,
        mains + hards + ["e02_paper_summarize"] + downs + policies, 20,
        expected=1, artifact=str(summary_path("summary", campaign)),
    ))
    add(Job(
        "prepare_nova2",
        [PY, "-m", "new_experiment.ral_v2.prepare_nova2_protocol", "--campaign", campaign],
        None, 0, 1800, ["summarize_results"], 12,
        expected=1, artifact=str(nova2_dir(campaign) / "bottle_tasks.json"),
    ))
    add(Job(
        "completeness",
        [PY, "-m", "new_experiment.ral_v2.completeness_report", "--campaign", campaign],
        None, 0, 1800, ["summarize_results", "prepare_nova2"], 9,
        expected=1, artifact=str(summary_path("completeness", campaign)),
    ))
    return jobs


def mark_done(jobs: dict[str, Job], campaign: str) -> None:
    if (RAL_V2_ROOT / "logs" / campaign / "preflight.done.json").is_file():
        jobs["preflight"].state = "done"
    for oid in OBJECT_IDS:
        if _e02_artifact_ok(oid, "G20", campaign):
            jobs[f"e02_{oid}_G20"].state = "done"
        if _e02_paper_ok(oid, campaign):
            jobs[f"e02_paper_{oid}"].state = "done"
        elif jobs[f"e02_paper_{oid}"].state == "done":
            jobs[f"e02_paper_{oid}"].state = "pending"
            jobs[f"e02_paper_{oid}"].reason = "paper_pool_incomplete"
        if _down_ok(oid, campaign):
            jobs[f"down_equal_{oid}"].state = "done"
        elif jobs[f"down_equal_{oid}"].state == "done":
            jobs[f"down_equal_{oid}"].state = "pending"
            jobs[f"down_equal_{oid}"].reason = "equal_cstar_incomplete"
        if _policy_ok(oid, campaign):
            jobs[f"down_policy_{oid}"].state = "done"
        elif jobs[f"down_policy_{oid}"].state == "done":
            jobs[f"down_policy_{oid}"].state = "pending"
            jobs[f"down_policy_{oid}"].reason = "policy_incomplete"
        if _opt_artifact_ok(oid, "G20", "refinement", list(SOFT_OBJECTIVES), campaign):
            jobs[f"soft_obj_{oid}"].state = "done"
        if _opt_artifact_ok(oid, "G20", "repair", list(REPAIR_ABLATION_OBJECTIVES), campaign):
            jobs[f"soft_repair_{oid}"].state = "done"
        for kind in KINDS:
            if _opt_artifact_ok(oid, "G20", kind, [MAIN_METHOD], campaign):
                jobs[f"main_esdp_{oid}_{kind}"].state = "done"
            if _opt_artifact_ok(oid, "G20", kind, [HARD_METHOD], campaign):
                jobs[f"hard_cma_{oid}_{kind}"].state = "done"
    def _deps_done(jid: str) -> bool:
        return all(jobs[d].state == "done" for d in jobs[jid].deps)

    if _deps_done("freeze_jsum") and summary_path("e02_table_summary", campaign).is_file():
        jobs["freeze_jsum"].state = "done"
    if _deps_done("e02_summarize") and summary_path("e02_rank_summary", campaign).is_file():
        jobs["e02_summarize"].state = "done"
    if _deps_done("e02_paper_summarize") and summary_path("e02_paper_rank_summary", campaign).is_file():
        jobs["e02_paper_summarize"].state = "done"
    if _deps_done("summarize_results") and _summary_ok(campaign):
        jobs["summarize_results"].state = "done"
    if _deps_done("prepare_nova2") and _nova2_ready(campaign):
        jobs["prepare_nova2"].state = "done"
    if _deps_done("completeness") and _completeness_ok(campaign):
        jobs["completeness"].state = "done"


def restore_done(jobs: dict[str, Job], campaign: str) -> None:
    q = _queue(campaign)
    if not q.is_file():
        return
    previous = json.loads(q.read_text())
    mark_done(jobs, campaign)
    for jid, saved in previous.items():
        if jid not in jobs or saved.get("state") != "done":
            continue
        if jobs[jid].state != "done":
            jobs[jid].state = "pending"
            jobs[jid].reason = "queue_stale"


def _ready(jobs: dict[str, Job], j: Job, now: float) -> bool:
    if j.state not in ("pending", "retry_wait"):
        return False
    if j.state == "retry_wait" and now < j.next_ts:
        return False
    return all(jobs[d].state == "done" for d in j.deps)


def _is_opt(j: Job) -> bool:
    return j.jid.startswith(("soft_obj_", "main_esdp_", "hard_cma_"))


def _workers_for(j: Job) -> int:
    if j.jid.startswith("hard_cma_"):
        return 6
    return 8 if _is_opt(j) or j.jid.startswith("down_policy_") else 0


def _orphan_alive(j: Job) -> bool:
    needle = f"{j.jid}.heartbeat.json"
    return subprocess.run(["pgrep", "-f", needle], stdout=subprocess.DEVNULL).returncode == 0


def _can_launch(jobs: dict[str, Job], j: Job, campaign: str) -> str | None:
    if j.object_id and any(
        x.object_id == j.object_id and (
            x.state == "running" or (x.state != "done" and _orphan_alive(x))
        )
        for x in jobs.values()
    ):
        return "object_busy"
    reserved = sum(x.gpu_mb for x in jobs.values() if x.state == "running")
    n_gpu = sum(1 for x in jobs.values() if x.state == "running" and x.gpu_mb > 0)
    if j.jid.startswith("e02_paper_") and any(
        x.state == "running" and x.jid.startswith("e02_paper_") for x in jobs.values()
    ):
        return "e02_paper_slot"
    if j.gpu_mb > 0:
        if j.jid.startswith("hard_cma_"):
            n_hard = sum(
                1 for x in jobs.values()
                if x.jid.startswith("hard_cma_") and (
                    x.state == "running" or (x.state != "done" and _orphan_alive(x))
                )
            )
            if n_hard >= 2:
                return "hard_slots"
        if n_gpu >= 2:
            return "gpu_slots"
        if reserved + j.gpu_mb > MAX_GPU_RESERVE:
            return "gpu_reserve"
        used, free = _gpu()
        if used + free > 1 and free < j.gpu_mb:
            return f"gpu_free {free:.0f}<{j.gpu_mb}"
    running_w = sum(x.workers for x in jobs.values() if x.state == "running")
    if running_w + _workers_for(j) > MAX_WORKERS:
        return "workers"
    if _mem_avail() < MIN_MEM_MB:
        return "mem"
    return None


def _launch(jobs: dict[str, Job], j: Job, campaign: str, *, rss_mb: int = 28000) -> None:
    logd = _log_root(campaign)
    logd.mkdir(parents=True, exist_ok=True)
    log = logd / f"{j.jid}.log"
    fail = logd / f"{j.jid}.fail.json"
    hb = logd / f"{j.jid}.heartbeat.json"
    j.workers = _workers_for(j)
    cmd = [
        PY, "-m", "new_experiment.ral_v2.watchdog",
        "--rss-mb", str(int(rss_mb)), "--mem-floor-mb", "8000", "--gpu-mb", "0",
        "--timeout", str(j.timeout), "--retries", "0",
        "--heartbeat", str(hb), "--heartbeat-max-age", "3600",
        "--fail-log", str(fail), "--cwd", str(ROOT), "--", *j.argv,
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = f"/home/lqin/Desktop/wrs:{ROOT}" + (
        f":{env['PYTHONPATH']}" if env.get("PYTHONPATH") else ""
    )
    env["PYTHONUNBUFFERED"] = "1"
    env["ANYTIME_WORKERS"] = str(j.workers)
    env["CUDA_VISIBLE_DEVICES"] = env.get("CUDA_VISIBLE_DEVICES", "0")
    env["MKL_THREADING_LAYER"] = env.get("MKL_THREADING_LAYER", "GNU")
    lf = log.open("a")
    proc = subprocess.Popen(
        cmd, cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    j.pid = proc.pid
    j.proc = proc
    j.state = "running"
    j.reason = ""
    lf.close()


def _artifact_ok(j: Job, campaign: str) -> bool:
    if j.jid == "preflight":
        return Path(j.artifact).is_file()
    if j.jid == "e02_paper_summarize":
        return Path(j.artifact).is_file()
    if j.jid == "e02_summarize":
        return Path(j.artifact).is_file()
    if j.jid.startswith("e02_paper_"):
        return _e02_paper_ok(j.jid[len("e02_paper_"):], campaign)
    if j.jid.startswith("e02_"):
        oid = j.jid[len("e02_"):-len("_G20")]
        return _e02_artifact_ok(oid, "G20", campaign)
    if j.jid.startswith("down_equal_"):
        return _down_ok(j.jid[len("down_equal_"):], campaign)
    if j.jid.startswith("down_policy_"):
        return _policy_ok(j.jid[len("down_policy_"):], campaign)
    if j.jid.startswith("soft_obj_"):
        return _opt_artifact_ok(j.jid[len("soft_obj_"):], "G20", "refinement", list(SOFT_OBJECTIVES), campaign)
    if j.jid.startswith("soft_repair_"):
        return _opt_artifact_ok(
            j.jid[len("soft_repair_"):], "G20", "repair",
            list(REPAIR_ABLATION_OBJECTIVES), campaign,
        )
    if j.jid.startswith("main_esdp_"):
        oid, kind = j.jid[len("main_esdp_"):].rsplit("_", 1)
        return _opt_artifact_ok(oid, "G20", kind, [MAIN_METHOD], campaign)
    if j.jid.startswith("hard_cma_"):
        oid, kind = j.jid[len("hard_cma_"):].rsplit("_", 1)
        return _opt_artifact_ok(oid, "G20", kind, [HARD_METHOD], campaign)
    if j.jid == "summarize_results":
        return _summary_ok(campaign)
    if j.jid == "prepare_nova2":
        return _nova2_ready(campaign)
    if j.jid == "completeness":
        return _completeness_ok(campaign)
    if j.artifact:
        return Path(j.artifact).is_file()
    return True


def _reap(jobs: dict[str, Job], campaign: str) -> None:
    for j in jobs.values():
        if j.state != "running" or j.proc is None:
            continue
        rc = j.proc.poll()
        if rc is None:
            continue
        log = _log_root(campaign) / f"{j.jid}.log"
        kind = _classify(int(rc), log)
        if kind == "done" or rc == 0:
            if not _artifact_ok(j, campaign):
                kind = "error"
                rc = rc or 1
            else:
                j.state = "done"
                j.reason = "ok"
                j.rc = rc
                j.proc = None
                j.pid = None
                continue
        j.rc = int(rc)
        j.proc = None
        j.pid = None
        if kind == "recycle":
            j.state = "pending"
            j.reason = "recycle"
        elif kind == "fatal":
            j.state = "failed"
            j.reason = "fatal"
        elif kind == "oom":
            j.n_requeue += 1
            j.state = "failed" if j.n_requeue > MAX_REQUEUE else "retry_wait"
            j.reason = "oom_max" if j.state == "failed" else f"oom n={j.n_requeue}"
            j.next_ts = time.time() + OOM_WAIT_S
        else:
            j.n_requeue += 1
            j.state = "failed" if j.n_requeue > MAX_REQUEUE else "retry_wait"
            j.reason = f"error rc={rc}" + ("" if j.state == "failed" else f" n={j.n_requeue}")
            j.next_ts = time.time() + OOM_WAIT_S


def _have_n(j: Job, campaign: str) -> int:
    p = Path(j.artifact) if j.artifact else None
    if p is None or not p.is_file():
        return 0
    if p.suffix == ".jsonl":
        if "e02_" in j.jid:
            return len({r.get("endpoint_id") for r in matching_rows(p)})
        rows = matching_rows(p)
        methods = None
        if j.jid.startswith("soft_obj_"):
            methods = set(SOFT_OBJECTIVES)
        elif j.jid.startswith("soft_repair_"):
            methods = set(REPAIR_ABLATION_OBJECTIVES)
        elif j.jid.startswith("main_esdp_"):
            methods = {MAIN_METHOD}
        elif j.jid.startswith("hard_cma_"):
            methods = {HARD_METHOD}
        if methods is not None:
            rows = [r for r in rows if r.get("method") in methods]
        return len({(r.get("task_id"), r.get("method"), r.get("seed")) for r in rows})
    if j.jid.startswith(("down_equal_", "down_policy_")):
        return int(json.loads(p.read_text()).get("n") or 0)
    return 1


def status_text(jobs: dict[str, Job], campaign: str) -> str:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    by = {s: [j.jid for j in jobs.values() if j.state == s]
          for s in ("running", "pending", "retry_wait", "done", "failed")}
    lines = [
        now,
        f"campaign={campaign} prior={prior_spec()}",
        f"jobs done={len(by['done'])} run={len(by['running'])} "
        f"pend={len(by['pending'])} wait={len(by['retry_wait'])} fail={len(by['failed'])}",
    ]
    for j in jobs.values():
        have = _have_n(j, campaign)
        lines.append(
            f"  {j.state:10} {j.jid:28} have={have}/{j.expected} "
            f"retry={j.n_requeue} {j.reason} deps={','.join(j.deps) or '-'}"
        )
    return "\n".join(lines) + "\n"


def _write_status(jobs: dict[str, Job], campaign: str) -> None:
    text = status_text(jobs, campaign)
    print(text, flush=True)
    sp = _status_path(campaign)
    sp.parent.mkdir(parents=True, exist_ok=True)
    with sp.open("a") as f:
        f.write(text + "\n")
    write_json_atomic(_queue(campaign), {
        j.jid: {"state": j.state, "rc": j.rc, "reason": j.reason, "n_requeue": j.n_requeue}
        for j in jobs.values()
    })


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", default=CAMPAIGN)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args()
    campaign = args.campaign
    jobs = build_jobs(campaign)
    restore_done(jobs, campaign)
    mark_done(jobs, campaign)
    if args.dry_run or args.status:
        print(status_text(jobs, campaign), flush=True)
        return
    logd = _log_root(campaign)
    logd.mkdir(parents=True, exist_ok=True)
    os.chdir(ROOT)
    os.environ["PYTHONPATH"] = f"/home/lqin/Desktop/wrs:{ROOT}"
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    os.environ.setdefault("MKL_THREADING_LAYER", "GNU")
    print(f"[scheduler] {sum(j.state=='done' for j in jobs.values())}/{len(jobs)} already done", flush=True)
    while True:
        mark_done(jobs, campaign)
        _reap(jobs, campaign)
        now = time.time()
        ready = [j for j in jobs.values() if _ready(jobs, j, now)]
        ready.sort(key=lambda j: (-j.priority, j.n_requeue, j.jid))
        for j in ready:
            why = _can_launch(jobs, j, campaign)
            if why:
                continue
            print(f"[scheduler] launch {j.jid} workers={_workers_for(j)}", flush=True)
            _launch(jobs, j, campaign)
        _write_status(jobs, campaign)
        if all(j.state in ("done", "failed") for j in jobs.values()) and \
                not any(j.state == "running" for j in jobs.values()):
            fails = [j.jid for j in jobs.values() if j.state == "failed"]
            print("[scheduler] STOP failed=" + ",".join(fails), flush=True)
            raise SystemExit(1 if fails else 0)
        time.sleep(15)


if __name__ == "__main__":
    main()
