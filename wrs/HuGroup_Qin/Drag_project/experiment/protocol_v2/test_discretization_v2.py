"""Unit tests for discretization_v2 grid helpers."""
from __future__ import annotations

from experiment.protocol_v2.discretization_v2 import (
    ALPHA_VALUES,
    TAU_JOINT_DEG_VALUES,
    ProposalOutcome,
    build_heatmap_matrices,
    default_settings,
    scaled_resample_kwargs,
    summarize_proposals,
)


def test_grid_shape():
    settings = default_settings()
    assert len(ALPHA_VALUES) == 5
    assert len(TAU_JOINT_DEG_VALUES) == 5
    assert len(settings) == 25


def test_scaled_resample_kwargs():
    kw = scaled_resample_kwargs(1.25)
    assert abs(kw["target_step_xy"] - 0.0125) < 1e-12
    assert abs(kw["target_step_theta"] - 0.0625) < 1e-12


def test_heatmap_pack():
    settings = default_settings()
    summaries = []
    for s in settings:
        summaries.append({
            "setting_id": s.setting_id,
            "alpha": s.alpha,
            "tau_joint_deg": s.tau_joint_deg,
            "hard_pass_rate": 0.5,
            "n_star_total_mean": 1.0,
            "verify_time_mean_sec": 2.0,
        })
    heat = build_heatmap_matrices(summaries)
    assert len(heat["hard_pass_rate"]) == 5
    assert len(heat["hard_pass_rate"][0]) == 5
    outcomes = [
        ProposalOutcome(0, True, 10.0, 1.0, 0.5, 1, 1, 30, 1.0),
        ProposalOutcome(1, False, None, None, None, None, None, 28, 0.8),
    ]
    agg = summarize_proposals(outcomes)
    assert abs(agg["hard_pass_rate"] - 0.5) < 1e-9
    assert abs(agg["n_star_total_mean"] - 2.0) < 1e-9
    print("PASS  discretization_v2 grid helper tests")


if __name__ == "__main__":
    test_grid_shape()
    test_scaled_resample_kwargs()
    test_heatmap_pack()
