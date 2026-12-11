"""Tests for BO weight loading and Exp.2 task splits."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

from experiment.protocol_v2.bo_weights import (
    load_all_case_presets,
    weights_from_best_params,
    write_preset_weights_json,
)
from experiment.protocol_v2.exp2_v2 import select_test_ids


def test_weights_from_best_params():
    params = {
        "lambda_sdp": 1.2,
        "lambda_pos": 0.3,
        "lambda_btl": 0.4,
        "lambda_dev": 2.0,
        "lambda_cmp": 0.1,
        "lambda_ctl": 0.02,
        "noise_std": 0.025,
    }
    w, noise = weights_from_best_params(params)
    assert abs(w.lambda_sdp - 1.2) < 1e-9
    assert abs(noise - 0.025) < 1e-9
    print("PASS  test_weights_from_best_params")


def test_disjoint_cal_test_split():
    trs = {}
    for i in range(30):
        trs[f"f{i}"] = {"full_dp": {"success": True}}
    for i in range(30):
        trs[f"i{i}"] = {"full_dp": {"success": False}}
    cal, test = select_test_ids(trs, "feasible_preserve", n_cal=10, n_test=15, seed=0)
    assert len(cal) == 10
    assert len(test) == 15
    assert set(cal).isdisjoint(test)
    cal2, test2 = select_test_ids(trs, "infeasible_connectivity", n_cal=10, n_test=15, seed=0)
    assert len(cal2) == 10 and len(test2) == 15
    print("PASS  test_disjoint_cal_test_split")


def test_write_preset_json_roundtrip():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for case in ("feasible_preserve", "feasible_connectivity", "infeasible_preserve", "infeasible_connectivity"):
            d = root / case
            d.mkdir(parents=True)
            blob = {
                "best_value": 0.1,
                "best_params": {
                    "lambda_sdp": 1.0, "lambda_pos": 0.5, "lambda_btl": 0.2,
                    "lambda_dev": 1.5, "lambda_cmp": 0.05, "lambda_ctl": 0.01,
                    "noise_std": 0.02,
                },
            }
            (d / f"{case}_best.json").write_text(__import__("json").dumps(blob))
        out = root / "preset_weights_v2.json"
        data = write_preset_weights_json(root, out)
        assert out.exists()
        assert len(data) == 4
    print("PASS  test_write_preset_json_roundtrip")


def test_revised_bo_preset_restores_full_search_configuration():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        case = "feasible_preserve"
        d = root / case
        d.mkdir(parents=True)
        scales = {
            "scale_sdp": 10.0, "scale_pos": 2.0, "scale_btl": 1.0,
            "scale_dev": 0.05, "scale_cmp": 1.0,
        }
        blob = {
            "protocol_version": "j_shgdp_v4_dbs_scaled",
            "best_value": 0.1,
            "best_params": {
                "lambda_sdp": 0.8, "lambda_pos": 0.5,
                "lambda_dev": 1.5, "noise_std": 0.02,
            },
            "component_scales": scales,
            "r_theta": 0.12,
            "opt_scale_xy": 0.05,
            "opt_scale_theta": 0.3,
            "init_perturb_std": 0.1,
            "apply_fp_projection": False,
            "calibration_task_ids": ["a", "b"],
        }
        (d / f"{case}_best.json").write_text(__import__("json").dumps(blob))
        preset = load_all_case_presets(root, cases=(case,))[case]
        assert preset["weights"].lambda_sdp == 0.8
        assert preset["weights"].lambda_btl == 0.0
        assert preset["weights"].lambda_geo == 0.0
        assert preset["lr"] == 0.02
        assert preset["component_scales"] == scales
        assert preset["r_theta"] == 0.12
        assert preset["opt_scale_xy"] == 0.05
        assert preset["opt_scale_theta"] == 0.3
        assert preset["init_perturb_std"] == 0.1
        assert preset["calibration_task_ids"] == ["a", "b"]
    print("PASS  test_revised_bo_preset_restores_full_search_configuration")


if __name__ == "__main__":
    test_weights_from_best_params()
    test_disjoint_cal_test_split()
    test_write_preset_json_roundtrip()
    test_revised_bo_preset_restores_full_search_configuration()
    print("ALL exp2_v2 helper tests passed")
