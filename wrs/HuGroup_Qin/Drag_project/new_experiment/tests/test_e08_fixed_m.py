"""Unit tests for the E08 fixed-M mechanism protocol."""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from new_experiment.experiments.e08_downstream_robot.run import select_groups_for_task
from new_experiment.experiments.e08_downstream_robot.run_fixed_m import fixed_m_scan
from new_experiment.ral_v2.hash_utils import stable_hash


@dataclass(frozen=True)
class _Skeleton:
    signature: tuple


def test_fixed_m_does_not_stop_after_success_and_resumes():
    skeletons = [_Skeleton((i,)) for i in range(4)]
    order = np.arange(4)
    np.random.default_rng(0).shuffle(order)
    missing_id = stable_hash((int(order[0]),))
    existing = {}
    committed = []

    def plan_one(sk, skeleton_id, rank):
        counts = skeleton_id != missing_id
        return {
            "skeleton_id": skeleton_id,
            "skeleton_rank": rank,
            "counts_toward_budget": counts,
            "skeleton_success": counts,
        }

    n_new = fixed_m_scan(
        skeletons=skeletons,
        budget=3,
        scan_cap=4,
        rng=np.random.default_rng(0),
        existing=existing,
        plan_one=plan_one,
        commit=committed.append,
    )
    assert n_new == 4
    assert sum(r["counts_toward_budget"] for r in committed) == 3
    assert sum(r["skeleton_success"] for r in committed) == 3

    n_new = fixed_m_scan(
        skeletons=skeletons,
        budget=3,
        scan_cap=4,
        rng=np.random.default_rng(0),
        existing=existing,
        plan_one=plan_one,
        commit=committed.append,
    )
    assert n_new == 0
    assert len(committed) == 4


def test_select_groups_has_distinct_j_extremes():
    candidates = []
    for i, j in enumerate((3.0, 1.0, 5.0)):
        candidates.append({
            "candidate_id": f"c{i}",
            "traj_type": "curve",
            "subset_scores": {
                "G20": {"c_star": 1.0, "j_shgdp": j},
            },
            "skeleton_stats": {
                "G20": {"n_skel_regrasp": 2, "n_skel_total": 3},
            },
        })
    groups = select_groups_for_task(
        candidates,
        grasp_subset="G20",
        action_type="regrasp",
        rng=np.random.default_rng(0),
    )
    assert groups["Min-J-C1"]["candidate_id"] == "c1"
    assert groups["Max-J-C1"]["candidate_id"] == "c2"
    release_groups = select_groups_for_task(
        candidates,
        grasp_subset="G20",
        action_type="release",
        rng=np.random.default_rng(0),
    )
    assert release_groups["Min-J-C1"]["candidate_id"] == "c1"


def test_existence_scan_stops_at_first_success():
    skeletons = [_Skeleton((i,)) for i in range(4)]
    existing = {}
    committed = []

    def plan_one(sk, skeleton_id, rank):
        return {
            "skeleton_id": skeleton_id,
            "skeleton_rank": rank,
            "counts_toward_budget": True,
            "skeleton_success": True,
        }

    n_new = fixed_m_scan(
        skeletons=skeletons,
        budget=0,
        scan_cap=4,
        rng=np.random.default_rng(0),
        existing=existing,
        plan_one=plan_one,
        commit=committed.append,
        stop_on_success=True,
    )
    assert n_new == 1
    assert len(committed) == 1


def test_success_at_p_and_max_w1():
    from new_experiment.experiments.e08_downstream_robot.analyze_fixed_m import (
        add_max_w1,
        candidate_rows,
    )

    trials = []
    for rank, ok in enumerate((False, True, True), start=1):
        trials.append({
            "task_id": "t0",
            "grasp_subset": "G10",
            "action_type": "release",
            "method": "Min-J-C1",
            "candidate_id": "min",
            "initial_j_shgdp": 1.0,
            "j_spread": 2.0,
            "n_skel_total": 8,
            "scan_cap": 8,
            "skeleton_rank": rank,
            "counts_toward_budget": True,
            "skeleton_success": ok,
            "planning_time_s": 1.0,
            "evaluation_objective": "existence",
        })
    for rank, ok in enumerate((False, False, False), start=1):
        trials.append({
            "task_id": "t0",
            "grasp_subset": "G10",
            "action_type": "release",
            "method": "Max-J-C1",
            "candidate_id": "max",
            "initial_j_shgdp": 3.0,
            "j_spread": 2.0,
            "n_skel_total": 3,
            "scan_cap": 3,
            "skeleton_rank": rank,
            "counts_toward_budget": True,
            "skeleton_success": ok,
            "planning_time_s": 1.0,
            "evaluation_objective": "existence",
        })
    rows = add_max_w1(candidate_rows(trials, p_sweep=(1, 5, 10)))
    by = {(r["method"], r["candidate_id"]): r for r in rows}
    assert by["Min-J-C1", "min"]["success_at_p"][1] is False
    assert by["Min-J-C1", "min"]["success_at_p"][5] is True
    assert by["Min-J-C1", "min"]["any_success"] is True
    assert by["Min-J-C1", "min"]["first_success_attempt"] == 2
    assert by["Max-J-C1", "max"]["success_at_p"][10] is False
    assert by["Max-J-C1", "max"]["any_success"] is False
    w1 = [r for r in rows if r["method"] == "Max-W1"][0]
    assert w1["candidate_id"] == "min"


def test_analyze_paired_delta_and_spearman(tmp_path):
    from new_experiment.experiments.e08_downstream_robot.analyze_fixed_m import analyze

    rows_path = tmp_path / "trials.csv"
    fields = [
        "task_id", "grasp_subset", "action_type", "method", "candidate_id",
        "initial_j_shgdp", "j_spread", "n_skel_total", "scan_cap",
        "skeleton_rank", "counts_toward_budget", "skeleton_success",
        "planning_time_s", "evaluation_objective",
    ]
    trials = []
    for tid, min_ok, max_ok, rnd_ok in (
        ("t0", (False, True), (False, False, False), (False, False, True)),
        ("t1", (True,), (False, True), (False, True)),
        ("t2", (False, False, True), (False, False, False), (True,)),
    ):
        for method, cand, j, oks in (
            ("Min-J-C1", "min", 1.0, min_ok),
            ("Max-J-C1", "max", 3.0, max_ok),
            ("Random-C1", "rnd", 2.0, rnd_ok),
        ):
            for rank, ok in enumerate(oks, start=1):
                trials.append({
                    "task_id": tid,
                    "grasp_subset": "G10",
                    "action_type": "release",
                    "method": method,
                    "candidate_id": cand,
                    "initial_j_shgdp": j,
                    "j_spread": 2.0,
                    "n_skel_total": len(oks) + (5 if method == "Min-J-C1" else 0),
                    "scan_cap": len(oks),
                    "skeleton_rank": rank,
                    "counts_toward_budget": True,
                    "skeleton_success": ok,
                    "planning_time_s": 1.0,
                    "evaluation_objective": "existence",
                })
    import csv
    with rows_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(trials)
    blob = analyze(rows_path, tmp_path / "out", B=20, seed=0, p_sweep=(1, 5, 10))
    by = {(c["method"]): c for c in blob["cells"]}
    assert by["Min-J-C1"]["success_at_1"]["mean"] == 1 / 3
    assert by["Min-J-C1"]["success_all"]["mean"] == 1.0
    pair = next(p for p in blob["pairs"] if p["baseline"] == "Max-J-C1")
    assert pair["success_all"]["mean"] > 0
    assert blob["correlations"][0]["rho_j_log_w1"] is not None
    assert by["Oracle"]["success_all"]["mean"] == 1.0
    assert by["Oracle"]["success_at_1"]["mean"] == 2 / 3
    tex = (tmp_path / "out" / "e08_downstream_table.tex").read_text(encoding="utf-8")
    assert r"$\Delta$ Random" in tex
    assert r"$\max W_1$" in tex
    assert r"Oracle" in tex


def test_c2_style_and_enumerate():
    from new_experiment.experiments.e08_downstream_robot.analyze_fixed_m import _style_for
    from new_experiment.experiments.e08_downstream_robot.run_fixed_m import _enumerate_skeletons
    from new_experiment.core.mode_index import ModeIndex

    assert _style_for([{"method": "Min-J-C2"}])["c_star"] == 2
    mi = ModeIndex(num_grasps=2, num_families=8)
    valid = np.zeros((6, 16), dtype=bool)
    drag = np.zeros((5, 16), dtype=bool)
    sk = _enumerate_skeletons(valid, drag, mi, c_star=2.0, kinds=("regrasp", "ik_switch"), max_skeletons=10)
    assert sk == []


def test_joint_path_wrap_and_segments():
    from new_experiment.core.release_planner import joint_path_length, release_path_metrics, wrap_pi

    assert np.allclose(wrap_pi(np.array([np.pi + 0.1])), [-np.pi + 0.1])
    # crossing +pi/-pi should be short
    assert joint_path_length([[np.pi - 0.1], [-np.pi + 0.1]]) < 0.3
    m = release_path_metrics(
        depart_jv=[[0.0, 0.0], [1.0, 0.0]],
        rrt_jv=[[1.0, 0.0], [1.0, 1.0], [2.0, 1.0]],
        approach_jv=[[2.0, 1.0], [2.0, 2.0]],
    )
    assert abs(m["L_rel"] - (1.0 + 2.0 + 1.0)) < 1e-9
    assert abs(m["L_depart"] - 1.0) < 1e-9
    assert abs(m["L_rrt"] - 2.0) < 1e-9
    assert abs(m["L_approach"] - 1.0) < 1e-9
    assert abs(joint_path_length([[0.0], [3.0], [4.0]]) + m["L_rel"] - 8.0) < 1e-9


def test_quality_best_of_p_and_paired_outcome(tmp_path):
    from new_experiment.experiments.e08_downstream_robot.analyze_quality import (
        analyze,
        best_of_p,
        paired_outcome,
    )

    attempts = [
        {"counts_toward_budget": True, "skeleton_rank": 1, "skeleton_success": False, "L_rel": None},
        {"counts_toward_budget": True, "skeleton_rank": 2, "skeleton_success": True, "L_rel": 3.0},
        {"counts_toward_budget": True, "skeleton_rank": 3, "skeleton_success": True, "L_rel": 1.0},
        {"counts_toward_budget": True, "skeleton_rank": 4, "skeleton_success": True, "L_rel": 2.0},
    ]
    assert best_of_p(attempts, 1) == float("inf")
    assert best_of_p(attempts, 2) == 3.0
    assert best_of_p(attempts, 3) == 1.0
    assert best_of_p(attempts, 4) == 1.0
    assert best_of_p(
        [{"counts_toward_budget": True, "skeleton_rank": 1, "skeleton_success": True,
          "L_rel": 9.0, "L_full": 4.0}],
        1,
    ) == 4.0
    assert paired_outcome(1.0, float("inf")) == "win"
    assert paired_outcome(float("inf"), 1.0) == "loss"
    assert paired_outcome(float("inf"), float("inf")) == "tie"
    assert paired_outcome(1.0, 1.02) == "tie"  # <5%
    assert paired_outcome(1.0, 1.10) == "win"

    rows = []
    for tid, min_L, rnd_L in (("t0", 1.0, 2.0), ("t1", None, 1.5), ("t2", 1.0, 1.01)):
        for method, L in (("Min-J-C1", min_L), ("Random-C1", rnd_L), ("Max-J-C1", 5.0), ("Max-W1", 4.0)):
            ok = L is not None
            rows.append({
                "task_id": tid,
                "grasp_subset": "G10",
                "action_type": "release",
                "method": method,
                "replicate": 0,
                "candidate_id": method,
                "initial_j_shgdp": 1.0 if method == "Min-J-C1" else 3.0,
                "n_skel_total": 1,
                "skeleton_budget": 10,
                "scan_cap": 1,
                "counts_toward_budget": True,
                "skeleton_rank": 1,
                "skeleton_success": ok,
                "L_rel": L,
                "evaluation_objective": "quality",
            })
    path = tmp_path / "q.jsonl"
    import json
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    blob = analyze(path, tmp_path / "out", B=50, seed=0, p_sweep=(1, 3, 5, 10))
    pair = next(p for p in blob["pairs"] if p["baseline"] == "Random-C1")
    assert pair["paired_outcome_at_10"]["n"] == 3
    assert pair["paired_outcome_at_10"]["win"]["mean"] > 0


def test_quality_group_selection_random_redraw():
    from new_experiment.experiments.e08_downstream_robot.run_fixed_m import _select_quality_groups

    candidates = []
    for i, j in enumerate((1.0, 2.0, 3.0, 4.0)):
        candidates.append({
            "candidate_id": f"c{i}",
            "traj_type": "curve",
            "subset_scores": {"G10": {"c_star": 1.0, "j_shgdp": j}},
            "skeleton_stats": {"G10": {"n_skel_regrasp": i + 1, "n_skel_total": (i + 1) * 2}},
        })
    keep = {"Min-J-C1", "Max-J-C1", "Random-C1", "Max-W1"}
    g0 = _select_quality_groups(
        candidates, grasp_subset="G10", action_type="release",
        c_star=1.0, seed=7, eid="e", replicate=0, groups_keep=keep,
    )
    g1 = _select_quality_groups(
        candidates, grasp_subset="G10", action_type="release",
        c_star=1.0, seed=7, eid="e", replicate=1, groups_keep=keep,
    )
    assert g0["Min-J-C1"]["candidate_id"] == g1["Min-J-C1"]["candidate_id"]
    assert g0["Max-W1"]["candidate_id"] == "c3"
    # Random may redraw; at least selection succeeds
    assert "Random-C1" in g0 and "Random-C1" in g1


def test_heuristic_order_and_full_scan():
    from new_experiment.experiments.e08_downstream_robot.skeleton_order import order_skeletons

    skeletons = [_Skeleton((i,)) for i in range(5)]
    scores = {0: 3.0, 1: 1.0, 2: 2.0, 3: 0.5, 4: 4.0}
    order = order_skeletons(
        skeletons,
        mode="heuristic",
        rng=np.random.default_rng(0),
        score_fn=lambda sk: scores[sk.signature[0]],
    )
    assert order == [3, 1, 2, 0, 4]

    committed = []
    existing = {}

    def plan_one(sk, skeleton_id, rank):
        return {
            "skeleton_id": skeleton_id,
            "skeleton_rank": rank,
            "counts_toward_budget": True,
            "skeleton_success": sk.signature[0] == 0,
        }

    n_new = fixed_m_scan(
        skeletons=skeletons,
        budget=0,
        scan_cap=5,
        rng=np.random.default_rng(0),
        existing=existing,
        plan_one=plan_one,
        commit=committed.append,
        order_mode="heuristic",
        score_fn=lambda sk: scores[sk.signature[0]],
    )
    assert n_new == 5
    assert [r["skeleton_rank"] for r in committed] == [1, 2, 3, 4, 5]
    assert committed[0]["skel_order_mode"] == "heuristic"
