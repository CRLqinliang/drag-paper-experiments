"""Frozen calibration knobs and E02 σ-scales for e04/e05."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Sequence

import yaml

from new_experiment.common.config import ExperimentConfig
from new_experiment.common.pool_utils import make_repair_config
from new_experiment.core.proposal import ComponentScales, ProposalWeights
from new_experiment.core.repair_v2 import RepairConfig
from new_experiment.paths import NEW_EXPERIMENT_ROOT

DEFAULT_SCALE_FILE = (
    NEW_EXPERIMENT_ROOT / "experiments" / "e02_surrogate_ranking" / "results" / "e02_scales.json"
)
DEFAULT_SCALES_PLAN: tuple[tuple[float, int], ...] = ((0.7, 3), (1.5, 3), (2.0, 4))


def _stable_hash(obj: Any, *, n: int = 16) -> str:
    import hashlib
    blob = json.dumps(obj, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha1(blob).hexdigest()[:n]


@dataclass(frozen=True)
class SharedCalConfig:
    lambda_gen: float = 0.25
    scale_file: str = str(DEFAULT_SCALE_FILE)
    scale_hash: str = ""


E04_NUM_CHAINS = 10
E04_NUM_GRAD_STEPS = 10
E04_SOFT_EVALS = E04_NUM_CHAINS * (E04_NUM_GRAD_STEPS + 1)  # 110
E04_SHORTLIST_K = 10


@dataclass(frozen=True)
class E04CalKnobs:
    step_size: float = 0.01
    init_scale: float = 0.3
    noise_std: float = 0.02
    lambda_pos: float = 1.0
    noise_anneal_final_frac: float = 1.0
    grad_clip_norm: float | None = None
    num_chains: int = E04_NUM_CHAINS
    num_gradient_steps: int = E04_NUM_GRAD_STEPS
    shortlist_k: int = E04_SHORTLIST_K


@dataclass(frozen=True)
class E05CalKnobs:
    step_size: float = 0.01
    noise_std: float = 0.02
    scales_plan: tuple[tuple[float, int], ...] = DEFAULT_SCALES_PLAN


# Backward-compatible aggregate used by hash helpers / older call sites.
@dataclass(frozen=True)
class CalKnobs:
    lambda_gen: float = 0.25
    step_size: float = 0.01
    init_scale: float = 0.3
    noise_std: float = 0.02
    scales_plan: tuple[tuple[float, int], ...] = DEFAULT_SCALES_PLAN
    experiment: str = "e04"
    lambda_pos: float = 1.0
    noise_anneal_final_frac: float = 1.0
    grad_clip_norm: float | None = None
    num_chains: int = E04_NUM_CHAINS
    num_gradient_steps: int = E04_NUM_GRAD_STEPS
    shortlist_k: int = E04_SHORTLIST_K


def _raw_cal(cfg: ExperimentConfig) -> dict[str, Any]:
    path = Path(cfg.source_path)
    if not path.is_file():
        raise RuntimeError(f"missing calibrated config: {path}")
    with path.open("r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f)
    return dict((loaded or {}).get("cal") or {})


def verify_e02_scales(path: Path | None = None) -> tuple[dict[str, dict[str, float]], str]:
    scale_path = Path(path) if path is not None else DEFAULT_SCALE_FILE
    if not scale_path.is_file():
        raise RuntimeError(f"missing E02 scales: {scale_path}")
    stats = json.loads(scale_path.read_text(encoding="utf-8"))
    required = ("j_pos", "j_esdp", "j_esdp_without_beta", "j_best")
    missing = [k for k in required if k not in stats]
    if missing:
        raise RuntimeError(f"{scale_path} lacks scales {missing}")
    payload = {}
    for key in required:
        mean = float(stats[key]["mean"])
        std = float(stats[key]["std"])
        if not (mean == mean and std == std):
            raise RuntimeError(f"{scale_path}:{key} has non-finite mean/std")
        if std <= 1e-9:
            raise RuntimeError(f"{scale_path}:{key} std too small: {std}")
        payload[key] = {"mean": mean, "std": std}
    return payload, _stable_hash(payload)


def e02_scale_hash(path: Path | None = None) -> str:
    _, h = verify_e02_scales(path)
    return h


def load_shared_cal(cfg: ExperimentConfig) -> SharedCalConfig:
    d = _raw_cal(cfg)
    if "shared" not in d:
        raise RuntimeError(
            f"{cfg.source_path}: cal.shared missing; refuse legacy flat cal "
            "(no lambda_pos fallback)"
        )
    shared = dict(d["shared"] or {})
    if "scale_file" not in shared:
        raise RuntimeError(f"{cfg.source_path}: cal.shared.scale_file required")
    scale_file = str(shared["scale_file"])
    if not Path(scale_file).is_absolute():
        scale_path = NEW_EXPERIMENT_ROOT / scale_file
    else:
        scale_path = Path(scale_file)
    _, h = verify_e02_scales(scale_path)
    want = shared.get("scale_hash")
    if want is None or not str(want):
        raise RuntimeError(f"{cfg.source_path}: cal.shared.scale_hash required")
    if str(want) != h:
        raise RuntimeError(f"e02 scale_hash mismatch: config={want} file={h}")
    return SharedCalConfig(
        lambda_gen=float(shared.get("lambda_gen", 0.25)),
        scale_file=str(scale_path),
        scale_hash=h,
    )


def load_e04_knobs(cfg: ExperimentConfig) -> E04CalKnobs:
    d = _raw_cal(cfg)
    if "e04" not in d:
        raise RuntimeError(f"{cfg.source_path}: cal.e04 missing")
    block = dict(d["e04"] or {})
    for key in ("step_size", "init_scale", "noise_std"):
        if key not in block:
            raise RuntimeError(f"{cfg.source_path}: cal.e04.{key} required")
    clip = block.get("grad_clip_norm", None)
    return E04CalKnobs(
        step_size=float(block["step_size"]),
        init_scale=float(block["init_scale"]),
        noise_std=float(block["noise_std"]),
        lambda_pos=float(block.get("lambda_pos", 1.0)),
        noise_anneal_final_frac=float(block.get("noise_anneal_final_frac", 1.0)),
        grad_clip_norm=None if clip is None else float(clip),
        num_chains=int(block.get("num_chains", E04_NUM_CHAINS)),
        num_gradient_steps=int(block.get("num_gradient_steps", E04_NUM_GRAD_STEPS)),
        shortlist_k=int(block.get("shortlist_k", E04_SHORTLIST_K)),
    )


def _parse_scales_plan(raw: Any) -> tuple[tuple[float, int], ...]:
    if raw is None:
        return DEFAULT_SCALES_PLAN
    out = []
    for item in raw:
        scale, n = item
        out.append((float(scale), int(n)))
    plan = tuple(out)
    if sum(n for _, n in plan) != 10:
        raise RuntimeError(f"E05 scales_plan must sum to 10 chains, got {plan}")
    return plan


def load_e05_knobs(cfg: ExperimentConfig) -> E05CalKnobs:
    d = _raw_cal(cfg)
    if "e05" not in d:
        raise RuntimeError(f"{cfg.source_path}: cal.e05 missing")
    block = dict(d["e05"] or {})
    for key in ("step_size", "noise_std", "scales_plan"):
        if key not in block:
            raise RuntimeError(f"{cfg.source_path}: cal.e05.{key} required")
    return E05CalKnobs(
        step_size=float(block["step_size"]),
        noise_std=float(block["noise_std"]),
        scales_plan=_parse_scales_plan(block["scales_plan"]),
    )


def load_cal_knobs(cfg: ExperimentConfig, *, experiment: str = "e04") -> CalKnobs:
    """Load regime-specific knobs as a flat CalKnobs for e04/e05 runners."""
    shared = load_shared_cal(cfg)
    exp = str(experiment).lower()
    if exp == "e04":
        kn = load_e04_knobs(cfg)
        return CalKnobs(
            lambda_gen=shared.lambda_gen,
            step_size=kn.step_size,
            init_scale=kn.init_scale,
            noise_std=kn.noise_std,
            scales_plan=DEFAULT_SCALES_PLAN,
            experiment="e04",
            lambda_pos=kn.lambda_pos,
            noise_anneal_final_frac=kn.noise_anneal_final_frac,
            grad_clip_norm=kn.grad_clip_norm,
            num_chains=kn.num_chains,
            num_gradient_steps=kn.num_gradient_steps,
            shortlist_k=kn.shortlist_k,
        )
    if exp == "e05":
        kn = load_e05_knobs(cfg)
        return CalKnobs(
            lambda_gen=shared.lambda_gen,
            step_size=kn.step_size,
            init_scale=0.0,
            noise_std=kn.noise_std,
            scales_plan=kn.scales_plan,
            experiment="e05",
        )
    raise ValueError(f"unknown experiment {experiment!r}")


def weights_for_method(method: str, cfg: ExperimentConfig, knobs: CalKnobs | None = None) -> ProposalWeights:
    """Build proposal weights. Full E04 objective uses frozen ``lambda_pos``."""
    base = dict(
        lambda_sdp=0.0, lambda_pos=0.0, lambda_btl=0.0, lambda_dev=0.0,
        lambda_cmp=0.0, lambda_ctl=0.0, lambda_best=0.0,
        t_s=1.0,
        t_p=1.0,
        t_b=0.3,
    )
    m = method.replace("_union_mask", "")
    lam_pos = 1.0 if knobs is None else float(knobs.lambda_pos)
    if m == "j_pos":
        base["lambda_pos"] = 1.0
    elif m == "j_esdp_only":
        base["lambda_sdp"] = 1.0
    elif m == "j_best":
        base["lambda_best"] = 1.0
        base["lambda_pos"] = 1.0
    elif m in ("j_esdp", "j_esdp_without_beta"):
        # Full family-aware objective: lambda_esdp=1, calibrated lambda_pos.
        base["lambda_sdp"] = 1.0
        base["lambda_pos"] = lam_pos if (knobs is not None and knobs.experiment == "e04") else 1.0
    return ProposalWeights(**base)


def make_calibrated_repair_config(
    cfg: ExperimentConfig,
    knobs: CalKnobs,
    weights: ProposalWeights,
) -> RepairConfig:
    rcfg = make_repair_config(cfg, lambda_gen=knobs.lambda_gen)
    if knobs.experiment == "e04":
        s = int(knobs.num_chains)
        k = int(knobs.shortlist_k)
        steps = int(knobs.num_gradient_steps)
        anneal = float(knobs.noise_anneal_final_frac)
        clip = knobs.grad_clip_norm
    else:
        s = int(cfg.proposal.num_chains)
        k = int(cfg.proposal.shortlist_k)
        steps = int(cfg.proposal.num_gradient_steps)
        anneal = 1.0
        clip = None
    return replace(
        rcfg,
        weights=weights,
        noise_std=float(knobs.noise_std),
        lr=float(knobs.step_size),
        init_perturb_std=float(knobs.init_scale),
        S=s,
        K=k,
        opt_steps=steps,
        noise_anneal_final_frac=anneal,
        grad_clip_norm=None if clip is None else float(clip),
    )


def load_calibrated_scales(method: str, scale_file: str | Path | None = None) -> ComponentScales:
    path = Path(scale_file) if scale_file is not None else DEFAULT_SCALE_FILE
    stats, _ = verify_e02_scales(path)
    name = method.replace("_union_mask", "")
    sdp_key = "j_esdp_without_beta" if name == "j_esdp_without_beta" else "j_esdp"
    return ComponentScales(
        mean_sdp=float(stats[sdp_key]["mean"]),
        scale_sdp=float(stats[sdp_key]["std"]),
        mean_pos=float(stats["j_pos"]["mean"]),
        scale_pos=float(stats["j_pos"]["std"]),
        mean_best=float(stats["j_best"]["mean"]),
        scale_best=float(stats["j_best"]["std"]),
    )


def cal_knobs_to_yaml_dict(knobs: CalKnobs) -> dict[str, Any]:
    d = asdict(knobs)
    d["scales_plan"] = [list(x) for x in knobs.scales_plan]
    return d


def shared_to_yaml(shared: SharedCalConfig) -> dict[str, Any]:
    scale_file = str(shared.scale_file)
    try:
        scale_file = str(Path(scale_file).resolve().relative_to(NEW_EXPERIMENT_ROOT.resolve()))
    except ValueError:
        pass
    return {
        "lambda_gen": float(shared.lambda_gen),
        "scale_file": scale_file,
        "scale_hash": str(shared.scale_hash),
    }


def e04_to_yaml(knobs: E04CalKnobs) -> dict[str, Any]:
    return {
        "step_size": float(knobs.step_size),
        "init_scale": float(knobs.init_scale),
        "noise_std": float(knobs.noise_std),
        "lambda_pos": float(knobs.lambda_pos),
        "noise_anneal_final_frac": float(knobs.noise_anneal_final_frac),
        "grad_clip_norm": None if knobs.grad_clip_norm is None else float(knobs.grad_clip_norm),
        "num_chains": int(knobs.num_chains),
        "num_gradient_steps": int(knobs.num_gradient_steps),
        "shortlist_k": int(knobs.shortlist_k),
    }


def e05_to_yaml(knobs: E05CalKnobs) -> dict[str, Any]:
    return {
        "step_size": float(knobs.step_size),
        "noise_std": float(knobs.noise_std),
        "scales_plan": [list(x) for x in knobs.scales_plan],
    }


def scales_plan_chains(plan: Sequence[tuple[float, int]]) -> int:
    return int(sum(int(n) for _, n in plan))
