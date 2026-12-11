"""Two-class B-spline trajectory selector: infeasible_trajectory / feasible_trajectory.

Classification depends only on the Full-DP verifier output for the candidate
trajectory itself -- no neighbor sampling / improve-rate search is required.

Infeasible trajectories are further stratified into easy / hard difficulty
tiers (driven by broken_window_ratio and pose_feasible_ratio) with separate
quotas, while ``case_type`` remains ``infeasible_trajectory`` for downstream
repair compatibility.

Rules:
    infeasible_trajectory: Full-DP fails, and failed_window_ratio <= max_failed_window_ratio
                            (reject hopeless cases where too much of the path is broken).
    feasible_trajectory:   Full-DP succeeds, and it is not already trivially optimal
                            (N_rg > 0 or N_sw > 0 or J_sFDP > min_feasible_quality_gap).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SelectorConfig:
    enabled: bool = True
    num_infeasible_trajectory: int = 50
    num_feasible_trajectory: int = 50
    num_infeasible_easy: int | None = None
    num_infeasible_hard: int | None = None
    hard_broken_window_ratio: float = 0.25
    hard_pose_feasible_ratio: float = 0.50
    max_failed_window_ratio: float = 0.35
    min_feasible_quality_gap: float = 0.0
    # Reject infeasible candidates whose failed_windows touch the first/last
    # H=2 window at all (not just when it is the *only* failure). Those
    # windows are anchored to the fixed start/goal pose (never touched by the
    # interior-only repair optimizer, see
    # family_softdp.run_inner_family_softdp_optimization), so any failure
    # overlapping them is structurally unrepairable regardless of
    # objective/hyperparameters -- the start/goal waypoints themselves must
    # never be classified as part of an infeasible window.
    exclude_boundary_only_failures: bool = False


def _resolve_infeasible_quotas(d: dict) -> tuple[int, int]:
    """Return (num_easy, num_hard) from flat config dict."""
    total = int(d.get("selector_num_infeasible_trajectory", 50))
    easy_raw = d.get("selector_num_infeasible_easy")
    hard_raw = d.get("selector_num_infeasible_hard")
    if easy_raw is not None or hard_raw is not None:
        easy = int(easy_raw if easy_raw is not None else 0)
        hard = int(hard_raw if hard_raw is not None else 0)
        if easy + hard == 0:
            easy = total // 2
            hard = total - easy
        return easy, hard
    easy = total // 2
    hard = total - easy
    return easy, hard


def config_from_dict(d: dict) -> SelectorConfig:
    cfg = SelectorConfig()
    cfg.enabled = bool(d.get("selector_enabled", True))
    cfg.num_infeasible_trajectory = int(d.get("selector_num_infeasible_trajectory", 50))
    cfg.num_feasible_trajectory = int(d.get("selector_num_feasible_trajectory", 50))
    easy, hard = _resolve_infeasible_quotas(d)
    cfg.num_infeasible_easy = easy
    cfg.num_infeasible_hard = hard
    cfg.hard_broken_window_ratio = float(d.get("selector_hard_broken_window_ratio", 0.25))
    cfg.hard_pose_feasible_ratio = float(d.get("selector_hard_pose_feasible_ratio", 0.50))
    cfg.max_failed_window_ratio = float(d.get("selector_max_failed_window_ratio", 0.35))
    cfg.min_feasible_quality_gap = float(d.get("selector_min_feasible_quality_gap", 0.0))
    cfg.exclude_boundary_only_failures = bool(d.get("selector_exclude_boundary_only_failures", False))
    return cfg


def failed_window_ratio(full_dp_result: dict, n_pos: int) -> float:
    num_windows = max(0, int(n_pos) - 2)
    if num_windows == 0:
        return 0.0
    return len(full_dp_result.get("failed_windows", [])) / num_windows


def classify_infeasible_difficulty(
    broken_window_ratio: float,
    pose_feasible_ratio: float,
    cfg: SelectorConfig,
) -> str:
    """Return ``easy`` or ``hard`` for an infeasible candidate."""
    if (
        broken_window_ratio >= cfg.hard_broken_window_ratio
        or pose_feasible_ratio < cfg.hard_pose_feasible_ratio
    ):
        return "hard"
    return "easy"


def classify_case_type(
    full_dp_result: dict,
    n_pos: int,
    cfg: SelectorConfig,
) -> str | None:
    """Return "infeasible_trajectory" / "feasible_trajectory" / None (reject)."""
    if bool(full_dp_result.get("success", False)):
        n_rg = float(full_dp_result.get("n_rg") or 0)
        n_sw = float(full_dp_result.get("n_sw") or 0)
        j_sfdp = full_dp_result.get("J_sFDP", full_dp_result.get("J_q"))
        j_sfdp = 0.0 if j_sfdp is None else float(j_sfdp)
        already_optimal = n_rg <= 0 and n_sw <= 0 and j_sfdp <= cfg.min_feasible_quality_gap
        return None if already_optimal else "feasible_trajectory"

    ratio = failed_window_ratio(full_dp_result, n_pos)
    if ratio > cfg.max_failed_window_ratio:
        return None
    if cfg.exclude_boundary_only_failures:
        num_windows = max(0, int(n_pos) - 2)
        failed = set(full_dp_result.get("failed_windows", []))
        if failed and num_windows > 0 and (0 in failed or (num_windows - 1) in failed):
            return None
    return "infeasible_trajectory"


@dataclass
class SelectorQuota:
    infeasible_trajectory: int = 0
    infeasible_easy: int = 0
    infeasible_hard: int = 0
    feasible_trajectory: int = 0

    def count(self, cat: str) -> int:
        return getattr(self, cat, 0)

    def increment(self, cat: str) -> None:
        setattr(self, cat, self.count(cat) + 1)

    def increment_infeasible(self, difficulty: str) -> None:
        self.increment("infeasible_trajectory")
        if difficulty == "hard":
            self.increment("infeasible_hard")
        else:
            self.increment("infeasible_easy")

    def quota_met_infeasible_difficulty(self, difficulty: str, cfg: SelectorConfig) -> bool:
        limit = (
            cfg.num_infeasible_hard
            if difficulty == "hard"
            else cfg.num_infeasible_easy
        )
        key = "infeasible_hard" if difficulty == "hard" else "infeasible_easy"
        return self.count(key) >= int(limit)

    def quota_met(self, cat: str, cfg: SelectorConfig) -> bool:
        if cat == "infeasible_trajectory":
            return (
                self.count("infeasible_easy") >= cfg.num_infeasible_easy
                and self.count("infeasible_hard") >= cfg.num_infeasible_hard
            )
        limits = {
            "feasible_trajectory": cfg.num_feasible_trajectory,
        }
        return self.count(cat) >= limits.get(cat, 0)

    def all_met(self, cfg: SelectorConfig) -> bool:
        return self.quota_met("infeasible_trajectory", cfg) and self.quota_met("feasible_trajectory", cfg)

    def total(self) -> int:
        return self.infeasible_trajectory + self.feasible_trajectory

    def to_dict(self) -> dict:
        return {
            "infeasible_trajectory": self.infeasible_trajectory,
            "infeasible_easy": self.infeasible_easy,
            "infeasible_hard": self.infeasible_hard,
            "feasible_trajectory": self.feasible_trajectory,
        }
