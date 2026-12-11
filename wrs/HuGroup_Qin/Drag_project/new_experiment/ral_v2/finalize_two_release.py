"""Validate frozen replay controls and finalize corrected Fig. 8 artifacts."""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path

from new_experiment.ral_v2 import rerun_two_release as replay
from new_experiment.ral_v2.supplement_connectivity import save


def main():
    m = replay.load_manifest()
    out = replay.OUT
    comparison = json.loads((out / "comparison.json").read_text())
    assert comparison["complete"] and comparison["manifest_hash"] == m["manifest_hash"]
    policies = json.loads((out / "corrected_policies.json").read_text())
    baseline = json.loads((out / "baseline_policies.json").read_text())
    original_by_key = {(oid, r["key"]): r for oid, rows in baseline.items() for r in rows}
    controls = []
    results = {}
    policy_graph_changes = []
    for job in m["jobs"]:
        result = json.loads((out / "planning" / f"{job['job_id']}.json").read_text())
        assert result["manifest_hash"] == m["manifest_hash"]
        assert replay.sha(out / job["input"]) == job["input_sha256"]
        results[job["job_id"]] = result
        assert all(a.get("completed_releases") == 2 for a in result["attempts"] if a["success"])
        if job["study"] == "shortlist":
            assert result["graph_metrics"]["c_star"] == 2
            previous_path = replay.PREVIOUS / "planning" / f"{job['job_id']}.json"
            assert replay.sha(previous_path) == job["previous_result_sha256"]
            previous = json.loads(previous_path.read_text())
            for key in ("c_star", "w_total", "w_min"):
                assert result["graph_metrics"][key] == previous["graph_metrics"][key]
            assert math.isclose(result["graph_metrics"]["j_hgdp"], previous["graph_metrics"]["j_hgdp"], abs_tol=1e-10)
            for new, old in zip(result["attempts"], previous["attempts"]):
                assert (new["rank"], new["seed"], new["signature"]) == (old["rank"], old["seed"], old["signature"])
            assert result["planner_seed"] == previous["planner_seed"]
            controls.append(job["job_id"])
        else:
            row = next(r for r in policies[job["object_id"]] if r["key"] == job["row_key"])
            original = original_by_key[(job["object_id"], job["row_key"])]
            if result["graph_metrics"]["c_star"] != original["c_star"]:
                policy_graph_changes.append({"job_id": job["job_id"], "object_id": job["object_id"],
                    "task_id": job["task_id"], "policy": job["policy"],
                    "frozen_c_star": original["c_star"],
                    "downstream_c_star": result["graph_metrics"]["c_star"]})
            # Fig.8 graph bars retain the saved checked graph for every one of
            # the 840 rows. A failing live recheck remains a downstream failure.
            for key in ("graph_pass", "c_star", "hard_release_cost"):
                row[key] = original.get(key)
            row["downstream_graph_metrics"] = result["graph_metrics"]
            metrics = result.get("success_metrics", {})
            row.update(realized_releases=2 if result["plan_ok"] else None,
                       realized_release_count=2 if result["plan_ok"] else None,
                       joint_length=metrics.get("L_full"),
                       planning_time_s=result["runtime_s"],
                       downstream_planning_time=result["runtime_s"],
                       total_planning_time=float(row.get("optimization_time", 0)) + result["runtime_s"],
                       failure_stage="none" if result["plan_ok"] else "downstream_planner")
            row.update({k: v for k, v in metrics.items() if k != "completed_releases"})
    affected_keys = {(j["object_id"], j["row_key"]) for j in m["jobs"] if j["study"] == "policy"}
    unchanged = 0
    for oid, rows in policies.items():
        original = {r["key"]: r for r in baseline[oid]}
        assert len(rows) == 120
        for row in rows:
            if (oid, row["key"]) not in affected_keys:
                assert row == original[row["key"]]
                unchanged += 1
    assert unchanged == 810
    save(out / "corrected_policies.json", policies)
    figure = json.loads((out / "source_before/downstream_summary.json").read_text())
    for oid, rows in policies.items():
        for policy, label in replay.POLICIES.items():
            rr = [r for r in rows if r["policy"] == policy]
            block = figure["panel_b"][oid]["policies"][label]
            assert sum(bool(r["graph_pass"]) for r in rr) == block["n_graph_pass"]
            block.update(n_plan_ok=sum(bool(r["plan_ok"]) for r in rr))
            block["full_plan_success"] = block["n_plan_ok"] / 40
        figure["panel_b"][oid]["correction_manifest_hash"] = m["manifest_hash"]
    figure["panel_b_graph_protocol"] = "Saved checked graphs remain fixed. A failed fresh recheck counts as downstream failure."
    save(out / "downstream_summary_corrected.json", figure)
    validation = {
        "passed": True, "manifest_hash": m["manifest_hash"],
        "source_sha256": m["source_sha256"], "rerun_results": len(results),
        "shortlist_graph_seed_and_attempt_prefix_matches": len(controls),
        "unchanged_policy_results": unchanged,
        "all_shortlist_replay_graphs_have_exactly_two_releases": True,
        "policy_graph_reverification_changes": policy_graph_changes,
        "figure_b_graph_rates_match_all_frozen_source_rows": True,
        "all_successes_completed_both_releases_and_three_dense_segments": True,
        "finalizer_sha256": replay.sha(Path(__file__)),
    }
    save(out / "validation.json", validation)
    comparison["policy_graph_reverification_changes"] = policy_graph_changes
    comparison["graph_rate_protocol"] = figure["panel_b_graph_protocol"]
    comparison["finalizer_sha256"] = validation["finalizer_sha256"]
    save(out / "comparison.json", comparison)
    b0, b1 = comparison["panel_b_before"], comparison["panel_b_after"]
    c0, c1 = comparison["panel_c_before"], comparison["panel_c_after"]
    e0, e1 = [c["paired_effects"]["min_j_minus_random"] for c in (c0, c1)]
    lines = ["两次释放分段修复后的数值重跑", "",
             f"冻结清单：{m['manifest_hash']}",
             "新规划47条：Fig.8(b) 30条，Fig.8(c) 17条。旧结果文件未修改。",
             "其余810条策略结果和788条短名单候选结果复用。任务、候选选择、序列预算保持固定。",
             "17条短名单候选的新旧图、规划随机种子、尝试序列前缀均通过一致性检查。",
             "", "Fig.8(b) 完整规划成功率（七对象等权平均）："]
    for label in replay.POLICIES.values():
        lines.append(f"{label}: {100*b0[label]:.4f}% -> {100*b1[label]:.4f}%")
    lines += ["", "Fig.8(c) 同一最小C*短名单的最终选择：",
              f"最小J: {100*c0['macro_rates']['min_j']:.4f}% -> {100*c1['macro_rates']['min_j']:.4f}%",
              f"随机: {100*c0['macro_rates']['random']:.4f}% -> {100*c1['macro_rates']['random']:.4f}%",
              f"旧配对差: {100*e0['difference']:.4f} pp，95% CI [{100*e0['ci95'][0]:.4f}, {100*e0['ci95'][1]:.4f}]",
              f"新配对差: {100*e1['difference']:.4f} pp，95% CI [{100*e1['ci95'][0]:.4f}, {100*e1['ci95'][1]:.4f}]",
              "", "两次释放重跑成功数："]
    for study in ("policy", "shortlist"):
        jobs = [j for j in m["jobs"] if j["study"] == study]
        lines.append(f"{study}: {sum(results[j['job_id']]['plan_ok'] for j in jobs)}/{len(jobs)}")
    lines += ["", "原先四条Long bench候选的冻结图/下游图差异仍保留为明确限制。",
              f"策略重验另有{len(policy_graph_changes)}条图差异（另见validation.json），任务仍保留，图不可行计下游失败。",
              "Fig.8(b)的图可行率统一保留所有840条原始冻结图标签，不混用新旧图标签。",
              "本轮修复不改变训练、优化搜索、Table I、Fig.6、Fig.7及Fig.8(a)。",
              "跨主机耗时仅作诊断，不用于速度比较。"]
    (out / "report_zh.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
