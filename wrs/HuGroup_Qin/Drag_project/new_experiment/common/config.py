"""YAML config loader with frozen dataclass + config hash."""
from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from new_experiment.paths import NEW_EXPERIMENT_ROOT


DEFAULT_PERTURB_SCALES: dict[str, float] = {
    "s002": 0.02,
    "s004": 0.04,
    "s007": 0.07,
    "s011": 0.11,
    "s016": 0.16,
}


@dataclass(frozen=True)
class GraphConfig:
    num_grasps: int = 40
    num_ik_families: int = 8
    mu_switch: float = 1.0
    mu_regrasp: float = 1.0
    tau_joint_deg: float = 17.2
    lambda_eval: float = 0.25

    @property
    def tau_joint(self) -> float:
        return math.radians(float(self.tau_joint_deg))


@dataclass(frozen=True)
class SurrogateConfig:
    energy_threshold: Any = "FROM_CALIBRATION"
    energy_temperature: Any = "FROM_CALIBRATION"
    gamma_e: float = 32.0


@dataclass(frozen=True)
class ProposalConfig:
    num_chains: int = 10
    num_gradient_steps: int = 5
    shortlist_k: int = 5
    cma_budget: int = 5
    step_size: float = 0.02
    init_scale: float = 0.1
    noise_std: float = 0.0
    n_ctrl: int = 13
    degree: int = 3
    opt_scale_xy: float = 0.05
    opt_scale_theta: float = 0.3
    lambda_gen: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0)
    seeds: tuple[int, ...] = (0, 1, 2)
    resample: dict[str, Any] = field(default_factory=lambda: {
        "target_step_xy": 0.01,
        "target_step_theta": 0.05,
        "min_waypoints": 20,
        "max_waypoints": 300,
    })


@dataclass(frozen=True)
class DataConfig:
    mode: str = "smoke"
    common_pool_tasks: int = 5
    perturbations_per_scale: int = 3
    calibration_tasks_per_cohort: int = 3
    test_tasks_per_cohort: int = 5
    sensitivity_tasks: int = 5
    e3_n_pass: int = 20
    e3_n_fail: int = 20
    perturb_scales: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_PERTURB_SCALES))
    hard_pass_target_lo: float = 0.4
    hard_pass_target_hi: float = 0.7
    # Infeasible references below this cache-reported pose_feasible_ratio are
    # too deeply infeasible to ever flip under interior-control-point noise,
    # so they contribute all-fail tasks with no within-task label variation.
    min_pose_feasible_ratio: float = 0.0
    mixed_task_target: float = 0.6


@dataclass(frozen=True)
class PathsConfig:
    grasp_pickle: str = ""
    object_mesh: str = ""
    trajectory_cache: str = ""
    family_aware_checkpoint: str = ""
    grasp_only_checkpoint: str = ""
    mask_cache_dir: str = ""
    master_grasp_manifest: str = ""


@dataclass(frozen=True)
class StraightSamplingConfig:
    step_xy: float = 0.01
    step_theta: float = 0.05
    min_waypoints: int = 20
    max_waypoints: int = 300


@dataclass(frozen=True)
class ExperimentConfig:
    protocol_version: str
    paths: PathsConfig
    graph: GraphConfig
    surrogate: SurrogateConfig
    proposal: ProposalConfig
    data: DataConfig
    e1: dict[str, Any]
    e2: dict[str, Any]
    e3: dict[str, Any]
    e7: dict[str, Any]
    e8: dict[str, Any]
    stats: dict[str, Any]
    device: str
    seed: int
    config_hash: str
    source_path: str
    object_id: str = "bottle"
    object_radius: float = 0.14570976208970923
    grasp_subset: str = "G20"
    stretch_max: float = 1.5
    straight_sampling: StraightSamplingConfig = field(default_factory=StraightSamplingConfig)

    def lambda_pair(self, lam: float | None = None) -> tuple[float, float]:
        """Symmetric ``(λ_rg, λ_sw) = (Λ/2, Λ/2)`` for SoftDP/HG-DP."""
        from new_experiment.core.transition_prior import prior_lambdas
        lam_v = float(self.graph.lambda_eval if lam is None else lam)
        return prior_lambdas(lam_v)


def _as_tuple(x: Any) -> tuple:
    if isinstance(x, (list, tuple)):
        return tuple(x)
    return (x,)


def _data_from_raw(raw: dict[str, Any]) -> DataConfig:
    mode = str(raw.get("mode", "smoke"))
    scale = dict(raw.get(mode, raw.get("smoke", {})))
    return DataConfig(
        mode=mode,
        common_pool_tasks=int(scale.get("common_pool_tasks", 5)),
        perturbations_per_scale=int(scale.get("perturbations_per_scale", 3)),
        calibration_tasks_per_cohort=int(scale.get("calibration_tasks_per_cohort", 3)),
        test_tasks_per_cohort=int(scale.get("test_tasks_per_cohort", 5)),
        sensitivity_tasks=int(scale.get("sensitivity_tasks", 5)),
        e3_n_pass=int(scale.get("e3_n_pass", 20)),
        e3_n_fail=int(scale.get("e3_n_fail", 20)),
        perturb_scales=dict(raw.get("perturb_scales") or DEFAULT_PERTURB_SCALES),
        hard_pass_target_lo=float(raw.get("hard_pass_target_lo", 0.4)),
        hard_pass_target_hi=float(raw.get("hard_pass_target_hi", 0.7)),
        min_pose_feasible_ratio=float(raw.get("min_pose_feasible_ratio", 0.0)),
        mixed_task_target=float(raw.get("mixed_task_target", 0.6)),
    )


def config_hash_from_dict(d: dict[str, Any]) -> str:
    blob = json.dumps(d, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha1(blob).hexdigest()[:16]


def load_config(path: str | Path | None = None, *, data_mode: str | None = None) -> ExperimentConfig:
    p = Path(path) if path is not None else NEW_EXPERIMENT_ROOT / "configs" / "experiment_default.yaml"
    if os.environ.get("DRAG_CONFIG_DIR") and p.name.startswith("experiment_ral_v2_"):
        p = Path(os.environ["DRAG_CONFIG_DIR"]) / p.name
    p = p.expanduser().resolve()
    with p.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    # Portable campaign configs use explicit placeholders, never a different
    # machine's absolute paths. Legacy configs retain their original behavior.
    portable = bool(os.environ.get("DRAG_RAL_ROOT"))
    if portable:
        from new_experiment.paths import DRAG_PROJECT_ROOT
        tokens = {"@PROJECT@": str(DRAG_PROJECT_ROOT),
                  "@HU@": str(DRAG_PROJECT_ROOT.parent),
                  "@RAL@": str(Path(os.environ["DRAG_RAL_ROOT"]).resolve())}
        for k, v in raw.get("paths", {}).items():
            for token, dest in tokens.items():
                v = str(v).replace(token, dest)
            raw["paths"][k] = v
    if data_mode is not None:
        raw.setdefault("data", {})["mode"] = str(data_mode)
    paths_raw = {k: str(v) for k, v in dict(raw.get("paths", {})).items()}
    paths = PathsConfig(**{k: paths_raw[k] for k in PathsConfig.__dataclass_fields__ if k in paths_raw})
    graph_raw = dict(raw.get("graph", {}))
    graph = GraphConfig(**{k: graph_raw[k] for k in GraphConfig.__dataclass_fields__ if k in graph_raw})
    sur_raw = dict(raw.get("surrogate", {}))
    sur_raw.pop("pointwise_temperature", None)  # fixed to 1; ignore legacy YAML
    sur = SurrogateConfig(**{k: sur_raw[k] for k in SurrogateConfig.__dataclass_fields__ if k in sur_raw})
    straight_raw = dict(raw.get("straight_sampling", {}))
    straight = StraightSamplingConfig(
        **{k: straight_raw[k] for k in StraightSamplingConfig.__dataclass_fields__ if k in straight_raw}
    )
    prop_raw = dict(raw.get("proposal", {}))
    resample = dict(prop_raw.pop("resample", {}))
    proposal = ProposalConfig(
        num_chains=int(prop_raw.get("num_chains", 10)),
        num_gradient_steps=int(prop_raw.get("num_gradient_steps", 5)),
        shortlist_k=int(prop_raw.get("shortlist_k", 5)),
        cma_budget=int(prop_raw.get("cma_budget", prop_raw.get("shortlist_k", 5))),
        step_size=float(prop_raw.get("step_size", 0.02)),
        init_scale=float(prop_raw.get("init_scale", 0.1)),
        noise_std=float(prop_raw.get("noise_std", 0.0)),
        n_ctrl=int(prop_raw.get("n_ctrl", 13)),
        degree=int(prop_raw.get("degree", 3)),
        opt_scale_xy=float(prop_raw.get("opt_scale_xy", 0.05)),
        opt_scale_theta=float(prop_raw.get("opt_scale_theta", 0.3)),
        lambda_gen=_as_tuple(prop_raw.get("lambda_gen", [0.25, 0.5, 1.0, 2.0, 4.0])),
        seeds=tuple(int(s) for s in _as_tuple(prop_raw.get("seeds", [0, 1, 2]))),
        resample=resample,
    )
    data = _data_from_raw(dict(raw.get("data", {})))
    serializable = {
        "protocol_version": raw.get("protocol_version", "drag_v8"),
        "object_id": str(raw.get("object_id", "bottle")),
        "object_radius": float(raw.get("object_radius", 0.14570976208970923)),
        "grasp_subset": str(raw.get("grasp_subset", "G20")),
        "stretch_max": float(raw.get("stretch_max", 1.5)),
        "straight_sampling": asdict(straight),
        "paths": asdict(paths),
        "graph": asdict(graph),
        "surrogate": asdict(sur),
        "proposal": {**asdict(proposal), "lambda_gen": list(proposal.lambda_gen), "seeds": list(proposal.seeds)},
        "data": asdict(data),
        "e1": dict(raw.get("e1", {})),
        "e2": dict(raw.get("e2", {})),
        "e3": dict(raw.get("e3", {})),
        "e7": dict(raw.get("e7", {})),
        "e8": dict(raw.get("e8", {})),
        "stats": dict(raw.get("stats", {})),
        "device": raw.get("device", "cuda"),
        "seed": int(raw.get("seed", 7)),
    }
    hash_payload = serializable
    if portable:
        # Result shards from local and SSH must have the same scientific hash.
        encoded = json.dumps(serializable, sort_keys=True)
        for token, dest in sorted(tokens.items(), key=lambda x: -len(x[1])):
            encoded = encoded.replace(dest, token)
        hash_payload = json.loads(encoded)
    return ExperimentConfig(
        protocol_version=str(serializable["protocol_version"]),
        paths=paths,
        graph=graph,
        surrogate=sur,
        proposal=proposal,
        data=data,
        e1=dict(serializable["e1"]),
        e2=dict(serializable["e2"]),
        e3=dict(serializable["e3"]),
        e7=dict(serializable["e7"]),
        e8=dict(serializable["e8"]),
        stats=dict(serializable["stats"]),
        device=str(serializable["device"]),
        seed=int(serializable["seed"]),
        config_hash=config_hash_from_dict(hash_payload),
        source_path=str(p),
        object_id=str(serializable["object_id"]),
        object_radius=float(serializable["object_radius"]),
        grasp_subset=str(serializable["grasp_subset"]),
        stretch_max=float(serializable["stretch_max"]),
        straight_sampling=straight,
    )
