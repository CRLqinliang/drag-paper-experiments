"""Unit tests for compact IC Union-repair helpers (no GPU)."""
from __future__ import annotations

from experiment.protocol_v2.ic_compact import (
    ABLATION_BASE_PARAMS,
    PROTOCOL_TAG,
    SANITY_BASE_PARAMS,
    SURROGATE_ARM_IDS,
    SURROGATE_ARMS,
    arm_params,
    freeze_knee_raw,
    params_fingerprint_compact,
    sample_weights_compact,
    search_space_compact,
    search_space_surrogate,
    select_ablation_winner,
    select_cmp_weight,
    weights_from_params_compact,
)
from experiment.protocol_v2.progressive_repair import ProgressiveRepairResult
from experiment.protocol_v2.pareto_utils import apply_near_best_gate, knee_utopia, ObjectivePoint


class _FakeTrial:
    def __init__(self):
        self.user_attrs = {}
        self._i = 0

    def suggest_int(self, name: str, low: int, high: int) -> int:
        self._i += 1
        return (self._i - 1) % (high - low + 1)

    def set_user_attr(self, name: str, value) -> None:
        self.user_attrs[name] = value


def test_surrogate_arms_defined():
    assert set(SURROGATE_ARM_IDS) == set(SURROGATE_ARMS)
    assert set(SURROGATE_ARM_IDS) == {"grasp_esdp_pos", "fa_esdp_pos"}
    assert SURROGATE_ARMS["grasp_esdp_pos"]["uses_grasp_only"]
    assert not SURROGATE_ARMS["grasp_esdp_pos"]["force_lambda_pos_zero"]
    assert not SURROGATE_ARMS["fa_esdp_pos"]["uses_grasp_only"]
    assert not SURROGATE_ARMS["fa_esdp_pos"]["force_lambda_pos_zero"]
    assert PROTOCOL_TAG == "ic_repair_compact_v3_prior"
    assert SANITY_BASE_PARAMS["lambda_dev"] == 0.0
    assert SANITY_BASE_PARAMS["lambda_cmp"] == 0.0
    assert SANITY_BASE_PARAMS["lambda_pos"] == 2.0
    print("PASS  test_surrogate_arms_defined")


def test_arm_params_keep_pos():
    p = arm_params("grasp_esdp_pos")
    assert p["lambda_pos"] == SANITY_BASE_PARAMS["lambda_pos"]
    assert p["lambda_cmp"] == 0.0
    assert p["lambda_dev"] == 0.0
    p2 = arm_params("fa_esdp_pos")
    assert p2["lambda_pos"] == ABLATION_BASE_PARAMS["lambda_pos"]
    print("PASS  test_arm_params_keep_pos")


def test_weights_lambda_cmp_enables_structure():
    w, noise, lr = weights_from_params_compact({
        "lambda_sdp": 0.25,
        "lambda_pos": 2.0,
        "lambda_dev": 0.0,
        "lambda_cmp": 0.05,
        "noise_std": 0.1,
    })
    assert w.lambda_cmp == 0.05
    assert w.lambda_len == 1.0 and w.lambda_cur == 1.0
    w0, _, _ = weights_from_params_compact({
        "lambda_sdp": 0.25, "lambda_pos": 2.0, "lambda_dev": 0.1,
        "lambda_cmp": 0.0, "noise_std": 0.1,
    })
    assert w0.lambda_pos == 2.0
    assert w0.lambda_cmp == 0.0
    print("PASS  test_weights_lambda_cmp_enables_structure", noise, lr)


def test_surrogate_and_cp_search_spaces():
    surr = search_space_surrogate()
    assert set(surr) == {"lambda_sdp", "lambda_pos", "noise_std"}
    assert "lambda_dev" not in surr and "lambda_cmp" not in surr
    cp = search_space_compact()
    assert "lambda_dev" in cp and "lambda_cmp" not in cp
    trial = _FakeTrial()
    w, noise, lr = sample_weights_compact(trial, mode="surrogate")
    assert w.lambda_dev == 0.0 and w.lambda_cmp == 0.0
    assert w.lambda_pos > 0.0
    fp = params_fingerprint_compact({
        "lambda_sdp": w.lambda_sdp,
        "lambda_pos": w.lambda_pos,
        "noise_std": noise,
    }, mode="surrogate")
    assert len(fp) == 3
    trial2 = _FakeTrial()
    w2, n2, _ = sample_weights_compact(trial2, mode="cp")
    assert w2.lambda_cmp == 0.0
    fp2 = params_fingerprint_compact({
        "lambda_sdp": w2.lambda_sdp,
        "lambda_pos": w2.lambda_pos,
        "lambda_dev": w2.lambda_dev,
        "noise_std": n2,
    }, mode="cp")
    assert len(fp2) == 4
    print("PASS  test_surrogate_and_cp_search_spaces", fp, fp2, lr)


def test_clean_success_property():
    base = dict(
        task_id="t", mode="union_regions", n_patches_run=1,
        selected_j_shgdp=1.0, selected_j_dev=0.1, selected_init_perturb_std=0.1,
        initial_anatomy={}, iterations=[], n_chains_total=10, n_verifies_total=5,
        elapsed_sec=1.0, empty_omega=False, selected_j_cmp=0.2,
    )
    ok = ProgressiveRepairResult(recovered=True, self_intersects=False, **base)
    bad = ProgressiveRepairResult(recovered=True, self_intersects=True, **base)
    fail = ProgressiveRepairResult(recovered=False, self_intersects=False, **base)
    assert ok.clean_success and not bad.clean_success and not fail.clean_success
    print("PASS  test_clean_success_property")


def test_freeze_knee_uses_raw_gate_and_utopia():
    rows = []
    specs = [
        ("a", 0.9, 1.0, 3.0),   # best connectivity
        ("b", 0.9, 2.0, 1.0),   # best preserve
        ("c", 0.9, 1.5, 1.5),   # knee candidate
        ("d", 0.7, 0.5, 0.5),   # gated out by R_raw
    ]
    for cid, r, jn, dn in specs:
        rows.append({
            "config_id": cid,
            "fingerprint": [cid],
            "params": {"lambda_sdp": 1.0, "lambda_cmp": 0.0, "noise_std": 0.1},
            "metrics": {
                "R_clean": r - 0.1,  # diagnostic only; should not gate
                "R_raw": r,
                "R_5": r,
                "mean_j_shgdp_rec_n": jn,
                "mean_j_dev_rec_n": dn,
                "mean_j_shgdp_rec": jn,
                "mean_j_dev_rec": dn,
                "mean_j_cmp_rec": 0.1,
                "self_intersect_rate": 0.0,
                "recovered_task_ids": [f"t{i}" for i in range(int(r * 10))],
                "per_task": [
                    {
                        "task_id": f"t{i}",
                        "raw_recovery": True,
                        "clean_recovery": True,
                        "j_shgdp": jn,
                        "j_dev": dn,
                    }
                    for i in range(int(r * 10))
                ],
            },
        })
    decision = freeze_knee_raw(rows, tolerance=1.0 / 30.0)
    assert decision["gate_metric"] == "R_raw"
    assert "d" not in decision["gated_config_ids"]
    assert set(decision["gated_config_ids"]) == {"a", "b", "c"}
    assert decision["knee_config_id"] == "c"
    assert decision["connectivity_endpoint_id"] == "a"
    assert decision["preserve_endpoint_id"] == "b"
    assert "d" in decision["gate_out_config_ids"]
    pts = [
        ObjectivePoint("a", 1.0, 3.0, meta={"R_raw": 0.9, "fingerprint": "a"}),
        ObjectivePoint("b", 2.0, 1.0, meta={"R_raw": 0.9, "fingerprint": "b"}),
        ObjectivePoint("c", 1.5, 1.5, meta={"R_raw": 0.9, "fingerprint": "c"}),
    ]
    gated = apply_near_best_gate(pts, r5_key="R_raw", tolerance=1 / 30)
    assert knee_utopia(gated, r5_key="R_raw").config_id == "c"
    print("PASS  test_freeze_knee_uses_raw_gate_and_utopia", decision["knee_config_id"])


def test_select_ablation_winner():
    arms = [
        {"arm_id": "grasp_esdp_pos", "metrics": {
            "R_raw": 8 / 13, "mean_j_shgdp_raw": 400.0,
            "mean_j_dev_raw": 0.2, "total_elapsed_sec": 100.0,
        }},
        {"arm_id": "fa_esdp_pos", "metrics": {
            "R_raw": 10 / 13, "mean_j_shgdp_raw": 350.0,
            "mean_j_dev_raw": 0.15, "total_elapsed_sec": 120.0,
        }},
    ]
    d = select_ablation_winner(arms)
    assert d["winner_arm_id"] == "fa_esdp_pos"
    assert "R_raw" in d["selection_rule"]
    print("PASS  test_select_ablation_winner")


def test_select_cmp_weight_minimal_effective():
    rows = []
    for lam, r, j, d, c in [
        (0.0, 10 / 13, 300.0, 0.20, 0.50),
        (0.05, 10 / 13, 305.0, 0.21, 0.30),  # accepted, smallest positive
        (0.10, 10 / 13, 310.0, 0.22, 0.20),
        (0.50, 8 / 13, 280.0, 0.18, 0.05),   # hurts recovery
    ]:
        rows.append({
            "params": {"lambda_cmp": lam},
            "metrics": {
                "R_raw": r,
                "mean_j_shgdp_raw": j,
                "mean_j_dev_raw": d,
                "mean_j_cmp_raw": c,
                "self_intersect_rate": 0.1,
            },
        })
    dec = select_cmp_weight(rows, baseline_lambda_cmp=0.0)
    assert dec["chosen_lambda_cmp"] == 0.05
    print("PASS  test_select_cmp_weight_minimal_effective")


if __name__ == "__main__":
    test_surrogate_arms_defined()
    test_arm_params_keep_pos()
    test_weights_lambda_cmp_enables_structure()
    test_surrogate_and_cp_search_spaces()
    test_clean_success_property()
    test_freeze_knee_uses_raw_gate_and_utopia()
    test_select_ablation_winner()
    test_select_cmp_weight_minimal_effective()
    print("ALL PASS")
