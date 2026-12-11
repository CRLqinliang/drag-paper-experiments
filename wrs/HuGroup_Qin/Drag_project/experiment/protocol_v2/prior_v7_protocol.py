"""Frozen prior-v7 experiment protocol (paper Exp1/2/3 redesign).

All Exp1/Exp2/BO/IC prior-v7 runs MUST load the same manifest so task
splits, prior hyperparameters, seeds, and candidate-pool budgets cannot
silently drift between stages.
"""
from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from experiment.protocol_v2 import transition_prior
from experiment.protocol_v2.repair_v2 import PROTOCOL_VERSION, SCORE_KIND

PROTOCOL_TAG = "prior_v7"
DEFAULT_OUT_ROOT = Path("experiment/results/paper/prior_v7")

# Paper-frozen prior / temperatures (not tuned on Exp1/2).
DEFAULT_LAMBDA_RG = transition_prior.DEFAULT_LAMBDA_RG  # 0.5
DEFAULT_LAMBDA_SW = transition_prior.DEFAULT_LAMBDA_SW  # 0.5
DEFAULT_T_H = 0.5
DEFAULT_T_S = 0.5
DEFAULT_T_P = 0.5
DEFAULT_MU_RG = 1.0  # Viterbi diagnostic only
DEFAULT_MU_SW = 1.0

# Common-pool construction (BO-free).
DEFAULT_SEED = 7
DEFAULT_N_CALIB = 5
DEFAULT_N_TEST = 30
DEFAULT_N_PILOT = 5
DEFAULT_N_RANDOM_PER_SCALE = 10
DEFAULT_PERTURB_SCALES = (0.02, 0.05)  # frozen after pilot; do not retune on test
DEFAULT_K_SWEEP = (1, 3, 5, 10)
DEFAULT_N_RANDOM_RANKINGS = 100
PRIOR_MASS_COVERAGE = 0.999


@dataclass(frozen=True)
class PriorV7Manifest:
    protocol_tag: str
    protocol_version: str
    score_kind: str
    seed: int
    lambda_rg: float
    lambda_sw: float
    t_h: float
    t_s: float
    t_p: float
    mu_rg: float
    mu_sw: float
    cache_path: str
    family_aware_checkpoint: str
    grasp_only_checkpoint: str
    scale_calibration_task_ids: list[str]
    pilot_task_ids: list[str]
    test_task_ids: list[str]
    ic_calibration_task_ids: list[str]
    ic_holdout_task_ids: list[str]
    perturb_scales: list[float]
    n_random_per_scale: int
    k_sweep: list[int]
    n_random_rankings: int
    prior_mass_coverage: float
    notes: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @staticmethod
    def load(path: Path) -> "PriorV7Manifest":
        blob = json.loads(Path(path).read_text(encoding="utf-8"))
        return PriorV7Manifest(**blob)


def k_max_for_lambda(
    lambda_rg: float,
    lambda_sw: float,
    *,
    num_grasps: int = 57,
    num_families: int = 8,
    num_release_layers: int = 40,
    mass_threshold: float = PRIOR_MASS_COVERAGE,
) -> int:
    """Auto ``K_max`` under the paper's 99.9% prior-mass rule."""
    from experiment.protocol_v2.mode_index import ModeIndex

    mi = ModeIndex(num_grasps=num_grasps, num_families=num_families)
    prior = transition_prior.layer_probabilities(
        lambda_rg, lambda_sw, mi, num_release_layers,
    )
    return transition_prior.k_max_for_mass_coverage(prior, mass_threshold=mass_threshold)


def _load_cache_rows(cache_path: str) -> list[dict]:
    from experiment.lib.io.exp1_precomputed import load_any_cache

    blob = load_any_cache(Path(cache_path).expanduser().resolve())
    return list(blob.get("trajectories") or [])


def _legacy_feasible_ids(rows: list[dict]) -> tuple[list[str], list[str]]:
    feas, infeas = [], []
    for tr in rows:
        tid = str(tr.get("trajectory_id", "") or "")
        if not tid:
            continue
        ok = bool((tr.get("full_dp") or {}).get("success", False))
        (feas if ok else infeas).append(tid)
    return feas, infeas


def build_task_split(
    cache_path: str,
    *,
    seed: int = DEFAULT_SEED,
    n_calib: int = DEFAULT_N_CALIB,
    n_test: int = DEFAULT_N_TEST,
    n_pilot: int = DEFAULT_N_PILOT,
    ic_calibration_task_ids: list[str] | None = None,
    ic_holdout_task_ids: list[str] | None = None,
) -> dict[str, list[str]]:
    """Freeze disjoint scale-calib / pilot / Exp1-2 test / IC splits.

    Scale calibration may mix feasible/infeasible (only used for z-scores).
    Pilot + test are drawn from initially-feasible tasks (legacy full_dp),
    excluding all IC IDs so repair never trains on the Exp1/2 pool.
    """
    rows = _load_cache_rows(cache_path)
    all_ids = [str(tr.get("trajectory_id", "")) for tr in rows if tr.get("trajectory_id")]
    feas, _infeas = _legacy_feasible_ids(rows)

    ic_cal = list(ic_calibration_task_ids or [])
    ic_hold = list(ic_holdout_task_ids or [])
    reserved = set(ic_cal) | set(ic_hold)

    rng = random.Random(int(seed))
    calib_pool = [t for t in all_ids if t not in reserved]
    rng.shuffle(calib_pool)
    scale_calib = calib_pool[:n_calib]
    reserved |= set(scale_calib)

    feas_free = [t for t in feas if t not in reserved]
    rng.shuffle(feas_free)
    if len(feas_free) < n_pilot + n_test:
        raise RuntimeError(
            f"need {n_pilot + n_test} free feasible tasks, found {len(feas_free)}"
        )
    pilot = feas_free[:n_pilot]
    test = feas_free[n_pilot : n_pilot + n_test]
    return {
        "scale_calibration_task_ids": scale_calib,
        "pilot_task_ids": pilot,
        "test_task_ids": test,
        "ic_calibration_task_ids": ic_cal,
        "ic_holdout_task_ids": ic_hold,
    }


def freeze_manifest(
    out_root: Path,
    *,
    cache_path: str,
    family_aware_checkpoint: str,
    grasp_only_checkpoint: str,
    ic_calibration_task_ids: list[str],
    ic_holdout_task_ids: list[str],
    seed: int = DEFAULT_SEED,
    perturb_scales: tuple[float, ...] = DEFAULT_PERTURB_SCALES,
    notes: dict[str, Any] | None = None,
) -> PriorV7Manifest:
    split = build_task_split(
        cache_path,
        seed=seed,
        ic_calibration_task_ids=ic_calibration_task_ids,
        ic_holdout_task_ids=ic_holdout_task_ids,
    )
    k_max = k_max_for_lambda(DEFAULT_LAMBDA_RG, DEFAULT_LAMBDA_SW)
    manifest = PriorV7Manifest(
        protocol_tag=PROTOCOL_TAG,
        protocol_version=PROTOCOL_VERSION,
        score_kind=SCORE_KIND,
        seed=int(seed),
        lambda_rg=float(DEFAULT_LAMBDA_RG),
        lambda_sw=float(DEFAULT_LAMBDA_SW),
        t_h=float(DEFAULT_T_H),
        t_s=float(DEFAULT_T_S),
        t_p=float(DEFAULT_T_P),
        mu_rg=float(DEFAULT_MU_RG),
        mu_sw=float(DEFAULT_MU_SW),
        cache_path=str(Path(cache_path).expanduser().resolve()),
        family_aware_checkpoint=str(Path(family_aware_checkpoint).expanduser().resolve()),
        grasp_only_checkpoint=str(Path(grasp_only_checkpoint).expanduser().resolve()),
        scale_calibration_task_ids=split["scale_calibration_task_ids"],
        pilot_task_ids=split["pilot_task_ids"],
        test_task_ids=split["test_task_ids"],
        ic_calibration_task_ids=split["ic_calibration_task_ids"],
        ic_holdout_task_ids=split["ic_holdout_task_ids"],
        perturb_scales=[float(x) for x in perturb_scales],
        n_random_per_scale=int(DEFAULT_N_RANDOM_PER_SCALE),
        k_sweep=list(DEFAULT_K_SWEEP),
        n_random_rankings=int(DEFAULT_N_RANDOM_RANKINGS),
        prior_mass_coverage=float(PRIOR_MASS_COVERAGE),
        notes={
            "k_max_lambda1_example": int(k_max),
            "common_pool": "reference + dual-scale random B-spline; no Langevin/EBM/BO",
            **(notes or {}),
        },
    )
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "common_pool").mkdir(exist_ok=True)
    (out_root / "exp1_utility").mkdir(exist_ok=True)
    (out_root / "exp2_surrogate").mkdir(exist_ok=True)
    (out_root / "bo_ic").mkdir(exist_ok=True)
    (out_root / "ic_repair_compact_v3_prior").mkdir(exist_ok=True)
    manifest.write(out_root / "manifest.json")
    return manifest
