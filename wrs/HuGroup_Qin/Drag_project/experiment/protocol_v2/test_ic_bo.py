"""Unit tests for IC Pareto BO protocol (no WRS / robot required)."""
from __future__ import annotations

from experiment.protocol_v2.bo_objectives import FixedScales, SurrogateOutcome, TaskOutcome
from experiment.protocol_v2.bo_ic import (
    CASE_SEARCH_SPACE_IC,
    bo_proxy_stage1_ic,
    freeze_knee_from_stage2,
    params_fingerprint_ic,
    select_stage2_candidates_from_stage1,
    stage2_metrics,
    weights_from_params_ic,
)
from experiment.protocol_v2.ic_diagnostic import (
    evaluate_adoption_rule,
    select_diagnostic_tasks,
)
from experiment.protocol_v2.pareto_utils import (
    ObjectivePoint,
    apply_near_best_gate,
    crowding_distances,
    knee_utopia,
    nondominated_indices,
    paired_common_recovered,
    pareto_front_2d,
    select_diverse,
)
from experiment.protocol_v2.selection import (
    Candidate,
    SelectionScales,
    select,
    select_ic_verified,
    verified_score_ic,
)


def test_ic_verified_selection_weight_consistent():
    scales = SelectionScales(j_scale=10.0, dev_scale=1.0, cmp_scale=1.0, worst_q=1.0)
    low_j = Candidate("a", j_shgdp=1.0, dev=10.0, hard_pass=True)
    low_d = Candidate("b", j_shgdp=9.0, dev=0.1, hard_pass=True)
    # lambda_dev=0 -> prefer lower J
    res0 = select_ic_verified([low_j, low_d], lambda_dev=0.0, scales=scales)
    assert res0.selected.candidate_id == "a"
    # large lambda_dev -> prefer lower Dev
    res1 = select_ic_verified([low_j, low_d], lambda_dev=10.0, scales=scales)
    assert res1.selected.candidate_id == "b"
    # Same tau* gives both axes from one candidate.
    assert verified_score_ic(low_j, lambda_dev=0.0, scales=scales) < verified_score_ic(
        low_d, lambda_dev=0.0, scales=scales,
    )
    print("PASS  test_ic_verified_selection_weight_consistent")


def test_select_dispatch_ic_uses_verified_score():
    scales = SelectionScales(j_scale=1.0, dev_scale=1.0, worst_q=1.0)
    a = Candidate("a", j_shgdp=0.2, dev=5.0, hard_pass=True)
    b = Candidate("b", j_shgdp=1.0, dev=0.1, hard_pass=True)
    res = select(
        "infeasible_connectivity", [a, b], None,
        initial_hard_pass=False,
        lambda_dev=100.0,
        selection_scales=scales,
    )
    assert res.ok and res.selected.candidate_id == "b"
    print("PASS  test_select_dispatch_ic_uses_verified_score")


def test_stage1_proxy_normalized_dual():
    outs = [
        SurrogateOutcome("t0", connectivity=1.0, connectivity0=0.0, dev=0.2, j_cmp=0.0, improved=False),
        SurrogateOutcome("t1", connectivity=3.0, connectivity0=0.0, dev=0.4, j_cmp=0.0, improved=False),
    ]
    f_c, f_p = bo_proxy_stage1_ic(outs)
    assert abs(f_c - 2.0) < 1e-12
    assert abs(f_p - 0.3) < 1e-12
    print("PASS  test_stage1_proxy_normalized_dual")


def test_pareto_gate_knee_and_diverse():
    pts = [
        ObjectivePoint("a", 1.0, 3.0, meta={"R_5": 0.9, "fingerprint": "a"}),
        ObjectivePoint("b", 2.0, 2.0, meta={"R_5": 0.9, "fingerprint": "b"}),
        ObjectivePoint("c", 3.0, 1.0, meta={"R_5": 0.9, "fingerprint": "c"}),
        ObjectivePoint("d", 2.5, 2.5, meta={"R_5": 0.9, "fingerprint": "d"}),  # dominated
        ObjectivePoint("e", 1.5, 1.5, meta={"R_5": 0.5, "fingerprint": "e"}),  # low recovery
    ]
    gated = apply_near_best_gate(pts, tolerance=1.0 / 30.0)
    assert "e" not in {p.config_id for p in gated}
    front = pareto_front_2d(gated)
    assert {p.config_id for p in front} == {"a", "b", "c"}
    knee = knee_utopia(front)
    assert knee is not None
    assert knee.config_id in {"a", "b", "c"}
    diverse = select_diverse(pts, 3)
    assert len(diverse) == 3
    crowd = crowding_distances(front)
    assert crowd.shape == (3,)
    print("PASS  test_pareto_gate_knee_and_diverse")


def test_knee_fallbacks():
    single = [ObjectivePoint("only", 1.0, 2.0, meta={"R_5": 1.0, "fingerprint": "only"})]
    assert knee_utopia(single).config_id == "only"
    zero_var = [
        ObjectivePoint("a", 1.0, 1.0, meta={"R_5": 0.8, "fingerprint": "b"}),
        ObjectivePoint("b", 1.0, 1.0, meta={"R_5": 0.9, "fingerprint": "a"}),
    ]
    k = knee_utopia(zero_var)
    assert k.config_id == "b"  # higher R_5
    print("PASS  test_knee_fallbacks")


def test_select_stage2_from_stage1_rows():
    rows = []
    for i in range(20):
        rows.append({
            "config_id": f"c{i}",
            "F_conn_surr": float(i),
            "F_pre_surr": float(20 - i),
            "params": {
                "lambda_sdp": 1.0, "lambda_pos": 1.0,
                "lambda_dev": 0.01 * (i % 5), "noise_std": 0.01,
            },
            "fingerprint": [1.0, 1.0, 0.01 * (i % 5), 0.01],
        })
    chosen = select_stage2_candidates_from_stage1(rows, k=12)
    assert len(chosen) == 12
    print("PASS  test_select_stage2_from_stage1_rows")


def test_freeze_knee_from_stage2_bundle():
    rows = []
    for i, (jn, dn, r5) in enumerate([
        (1.0, 3.0, 0.9),
        (2.0, 2.0, 0.9),
        (3.0, 1.0, 0.9),
        (2.2, 2.2, 0.6),
    ]):
        rows.append({
            "config_id": f"c{i}",
            "fingerprint": [i],
            "params": {"lambda_sdp": 1.0, "lambda_pos": 1.0, "lambda_dev": 0.01 * i, "noise_std": 0.0},
            "metrics": {
                "R_5": r5,
                "mean_j_shgdp_rec": jn,
                "mean_j_dev_rec": dn,
                "mean_j_cmp_rec": 0.1,
                "mean_j_shgdp_rec_n": jn,
                "mean_j_dev_rec_n": dn,
                "recovered_task_ids": [f"t{j}" for j in range(int(30 * r5))],
                "per_task": [
                    {"task_id": f"t{j}", "recovered": j < int(30 * r5),
                     "j_shgdp": jn, "j_dev": dn, "j_cmp": 0.1}
                    for j in range(30)
                ],
            },
        })
    decision = freeze_knee_from_stage2(rows)
    assert decision["knee_config_id"] is not None
    assert decision["n_pareto"] >= 1
    assert "paired_sensitivity" in decision
    print("PASS  test_freeze_knee_from_stage2_bundle")


def test_paired_common_recovered():
    out = paired_common_recovered(
        ["a", "b"], [1.0, 2.0], [0.5, 0.5],
        ["b", "c"], [3.0, 4.0], [1.0, 1.0],
    )
    assert out["n_common"] == 1
    assert abs(out["mean_j_a"] - 2.0) < 1e-12
    assert abs(out["mean_j_b"] - 3.0) < 1e-12
    print("PASS  test_paired_common_recovered")


def test_adoption_rule_picks_smallest_valid_lambda():
    scales = FixedScales(j_scale=1.0, dev_scale=1.0)
    plus_dev = [
        TaskOutcome(f"t{i}", True, j_shgdp=1.0, dev=1.0, j_cmp=1.0) for i in range(8)
    ]
    # 0.025: cmp improves but recovery drops
    bad = [TaskOutcome(f"t{i}", i < 6, j_shgdp=1.0, dev=1.0, j_cmp=0.5) for i in range(8)]
    # 0.05: valid
    good = [TaskOutcome(f"t{i}", True, j_shgdp=1.02, dev=1.02, j_cmp=0.8) for i in range(8)]
    # 0.1: also valid but larger
    also = [TaskOutcome(f"t{i}", True, j_shgdp=1.0, dev=1.0, j_cmp=0.5) for i in range(8)]
    decision = evaluate_adoption_rule(
        plus_dev,
        {0.025: bad, 0.05: good, 0.1: also},
        scales,
    )
    assert decision["adopt"]
    assert abs(decision["lambda_cmp"] - 0.05) < 1e-12
    print("PASS  test_adoption_rule_picks_smallest_valid_lambda")


def test_select_diagnostic_tasks_quantiles():
    ids = [f"t{i}" for i in range(30)]
    diffs = {t: float(i) for i, t in enumerate(ids)}
    pick = select_diagnostic_tasks(ids, diffs, n=8)
    assert len(pick.task_ids) == 8
    assert len(set(pick.task_ids)) == 8
    assert pick.plot_task_id in pick.task_ids
    print("PASS  test_select_diagnostic_tasks_quantiles")


def test_params_fingerprint_and_weights_ic():
    params = {
        "lambda_sdp": 1.0, "lambda_pos": 2.0, "lambda_dev": 0.05,
        "noise_std": 0.01, "lambda_cmp": 0.0,
    }
    fp = params_fingerprint_ic(params)
    assert len(fp) == 4
    w, noise, lr = weights_from_params_ic(params)
    assert abs(w.lambda_dev - 0.05) < 1e-12
    assert abs(w.lambda_cmp - 0.0) < 1e-12
    assert abs(noise - 0.01) < 1e-12
    assert set(CASE_SEARCH_SPACE_IC) == {"lambda_sdp", "lambda_pos", "lambda_dev", "noise_std"}
    print("PASS  test_params_fingerprint_and_weights_ic")


def test_stage2_metrics_recovery():
    outs = [
        TaskOutcome("a", True, 2.0, 0.5, j_cmp=0.1),
        TaskOutcome("b", False, float("inf"), float("inf"), j_cmp=float("inf")),
        TaskOutcome("c", True, 4.0, 1.5, j_cmp=0.3),
    ]
    m = stage2_metrics(outs, FixedScales(j_scale=2.0, dev_scale=0.5))
    assert abs(m["R_5"] - 2.0 / 3.0) < 1e-12
    assert abs(m["mean_j_shgdp_rec"] - 3.0) < 1e-12
    assert set(m["recovered_task_ids"]) == {"a", "c"}
    print("PASS  test_stage2_metrics_recovery")


_ALL_TESTS = [
    test_ic_verified_selection_weight_consistent,
    test_select_dispatch_ic_uses_verified_score,
    test_stage1_proxy_normalized_dual,
    test_pareto_gate_knee_and_diverse,
    test_knee_fallbacks,
    test_select_stage2_from_stage1_rows,
    test_freeze_knee_from_stage2_bundle,
    test_paired_common_recovered,
    test_adoption_rule_picks_smallest_valid_lambda,
    test_select_diagnostic_tasks_quantiles,
    test_params_fingerprint_and_weights_ic,
    test_stage2_metrics_recovery,
]


if __name__ == "__main__":
    failed = 0
    for fn in _ALL_TESTS:
        try:
            fn()
        except Exception as exc:
            failed += 1
            print(f"FAIL  {fn.__name__}: {exc}")
    if failed:
        raise SystemExit(failed)
    print(f"All {len(_ALL_TESTS)} IC BO tests passed.")
