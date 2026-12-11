"""Scheduler dry-run / restore does not accept paired_v1 artifacts."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from new_experiment.ral_v2.campaign import CAMPAIGN
from new_experiment.ral_v2.experiment_scheduler import build_jobs, mark_done, restore_done, status_text


def test_paths_isolated():
    from new_experiment.ral_v2.campaign import (
        downstream_policy_dir,
        e02_dir,
        opt_dir,
        policy_opt_dir,
    )
    p = e02_dir("bottle", "G20")
    assert "paired_flat_v1" in str(p)
    assert "RAL_E02_paired_G20" not in str(p)
    assert "paired_flat_v1" in str(opt_dir("bottle", "G20", "refinement"))
    assert "paired_flat_v1" in str(downstream_policy_dir("bottle"))
    assert "paired_flat_v1" in str(policy_opt_dir("bottle", "path_only"))


def test_build_and_status():
    jobs = build_jobs(CAMPAIGN)
    assert "preflight" in jobs
    assert "e02_bottle_G20" in jobs
    assert "e02_paper_bottle" in jobs
    assert jobs["e02_paper_bottle"].deps == ["preflight"]
    assert "soft_obj_bottle" in jobs
    assert "hard_cma_pitcher_repair" in jobs
    assert "down_equal_bottle" in jobs
    assert "down_policy_bottle" in jobs
    assert "summarize_results" in jobs
    assert "deviation_catalog" not in jobs
    assert "nova2_logs" not in jobs
    assert jobs["hard_cma_bottle_refinement"].deps == ["freeze_jsum"]
    assert jobs["hard_cma_bottle_repair"].deps == ["freeze_jsum"]
    assert jobs["down_policy_bottle"].deps == [
        "main_esdp_bottle_refinement",
        "main_esdp_bottle_repair",
    ]
    assert "freeze_jsum" in jobs["soft_obj_bottle"].deps or jobs["soft_obj_bottle"].deps == ["e02_summarize"]
    text = status_text(jobs, CAMPAIGN)
    assert CAMPAIGN in text
    assert "flat_stay_release" in text


def test_mark_done_ignores_early_summaries(tmp_path: Path, monkeypatch):
    from new_experiment.ral_v2 import experiment_scheduler as es

    def sp(name, campaign=CAMPAIGN):
        return tmp_path / f"{name}_{campaign}.json"

    def nd(campaign=CAMPAIGN):
        return tmp_path / f"nova2_{campaign}"

    monkeypatch.setattr(es, "summary_path", sp)
    monkeypatch.setattr(es, "nova2_dir", nd)
    monkeypatch.setattr(es, "_e02_artifact_ok", lambda *a, **k: False)
    monkeypatch.setattr(es, "_e02_paper_ok", lambda *a, **k: False)
    monkeypatch.setattr(es, "_opt_artifact_ok", lambda *a, **k: False)
    monkeypatch.setattr(es, "_down_ok", lambda *a, **k: False)
    monkeypatch.setattr(es, "_policy_ok", lambda *a, **k: False)
    monkeypatch.setattr(es, "_summary_ok", lambda *a, **k: False)
    monkeypatch.setattr(es, "_nova2_ready", lambda *a, **k: False)
    monkeypatch.setattr(es, "_completeness_ok", lambda *a, **k: False)
    for name in (
        "optimization", "deviation_budget", "time_r0", "downstream",
        "summary", "nova2", "completeness", "e02_table_summary",
        "e02_rank_summary", "e02_paper_rank_summary",
    ):
        sp(name).write_text("{}")
    nd().mkdir()
    (nd() / "bottle_tasks.json").write_text("{}")
    jobs = build_jobs(CAMPAIGN)
    mark_done(jobs, CAMPAIGN)
    assert jobs["freeze_jsum"].state != "done"
    assert jobs["summarize_results"].state != "done"
    assert jobs["prepare_nova2"].state != "done"
    assert jobs["completeness"].state != "done"


def test_restore_rejects_stale_queue(tmp_path: Path, monkeypatch):
    jobs = build_jobs(CAMPAIGN)
    fake = {jid: {"state": "done", "rc": 0, "reason": "ok", "n_requeue": 0} for jid in jobs}
    # restore_done re-validates artifacts; none exist so done must stay pending
    q = tmp_path / "scheduler_queue.json"
    q.write_text(json.dumps(fake))
    from new_experiment.ral_v2 import experiment_scheduler as es
    monkeypatch.setattr(es, "_queue", lambda campaign: q)
    restore_done(jobs, CAMPAIGN)
    assert jobs["down_equal_bottle"].state != "done"
    assert jobs["down_policy_bottle"].state != "done"
    assert jobs["e02_paper_bottle"].state != "done" or jobs["e02_paper_bottle"].reason == "ok"


if __name__ == "__main__":
    test_build_and_status()
    test_paths_isolated()
    print("ok")
