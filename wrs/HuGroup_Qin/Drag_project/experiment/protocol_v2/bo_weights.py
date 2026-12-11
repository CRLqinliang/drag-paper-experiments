"""Load frozen BO weights for protocol_v2 Exp.2 / qualitative runs."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from experiment.protocol_v2.proposal import ProposalWeights, make_component_scales, make_proposal_weights

_CASES = (
    "feasible_preserve",
    "feasible_connectivity",
    "infeasible_preserve",
    "infeasible_connectivity",
)

_LEGACY_ALIASES = {
    "lambda_geo": "lambda_cmp",
    "scale_geo": "scale_cmp",
}


def _normalize_param_keys(params: dict[str, Any]) -> dict[str, Any]:
    """Map legacy ``*_geo`` keys onto canonical ``*_cmp`` names."""
    out = dict(params)
    for old, new in _LEGACY_ALIASES.items():
        if old in out and new not in out:
            out[new] = out.pop(old)
        elif old in out:
            out.pop(old)
    return out


def weights_from_best_params(best_params: dict[str, Any]) -> tuple[ProposalWeights, float]:
    """Convert legacy ``j_shgdp_v1_case_aware`` (``bo_v2/``) Optuna
    ``best_params`` -- which searched all 6 ``lambda_*`` fields -- to
    ``ProposalWeights`` + noise. NOT valid for ``j_shgdp_v2_normalized``
    (``bo_v3_normalized/``) results; use ``weights_from_best_params_v3`` for
    those (v3 only searches <=4 dims per case, so most ``lambda_*`` fields
    are absent from ``best_params`` and must come from ``CASE_FIXED_NUISANCE``
    instead).
    """
    params = _normalize_param_keys(best_params)
    noise_std = float(params["noise_std"])
    weights = make_proposal_weights(
        lambda_sdp=float(params["lambda_sdp"]),
        lambda_pos=float(params["lambda_pos"]),
        lambda_btl=float(params["lambda_btl"]),
        lambda_dev=float(params["lambda_dev"]),
        lambda_cmp=float(params.get("lambda_cmp", params.get("lambda_geo", 0.0))),
        lambda_ctl=float(params["lambda_ctl"]),
        lambda_len=0.0,
        lambda_cur=0.0,
        lambda_box=0.0,
        t_s=0.5,
        t_p=0.5,
        t_b=0.3,
    )
    return weights, noise_std


def weights_from_best_params_v3(case: str, best_params: dict[str, Any]) -> tuple[ProposalWeights, float, float]:
    """Convert revised D_BS/lex BO params to weights, noise, and fixed lr.

    Retired fields come from ``CASE_FIXED_NUISANCE`` (v3/v4) or
    ``CASE_FIXED_NUISANCE_V5`` (v5 FP/FC) and are all zero unless overridden.
    """
    from experiment.protocol_v2.bo_v2 import (
        CASE_FIXED_NUISANCE,
        FIXED_TEMPERATURES,
        _ALL_PROPOSAL_WEIGHT_FIELDS,
    )
    from experiment.protocol_v2.bo_v5 import CASE_FIXED_NUISANCE_V5

    if case in CASE_FIXED_NUISANCE_V5 and any(
        k in best_params for k in ("lambda_cmp", "lambda_cmp_idx")
    ):
        fixed = CASE_FIXED_NUISANCE_V5[case]
    elif case in CASE_FIXED_NUISANCE:
        fixed = CASE_FIXED_NUISANCE[case]
    else:
        raise ValueError(f"case must be one of {tuple(CASE_FIXED_NUISANCE)}, got {case!r}")
    values = dict(fixed)
    params = _normalize_param_keys(best_params)
    # Decode categorical index attrs if present.
    for name in list(params):
        if name.endswith("_idx"):
            continue
        if name in _ALL_PROPOSAL_WEIGHT_FIELDS or name in ("noise_std", "lr"):
            values[name] = float(params[name])
    for name in _ALL_PROPOSAL_WEIGHT_FIELDS:
        values.setdefault(name, 0.0)
    weights = make_proposal_weights(
        lambda_sdp=values["lambda_sdp"], lambda_pos=values["lambda_pos"], lambda_btl=values["lambda_btl"],
        lambda_dev=values["lambda_dev"], lambda_cmp=values["lambda_cmp"], lambda_ctl=values["lambda_ctl"],
        lambda_len=values["lambda_len"], lambda_cur=values["lambda_cur"], lambda_box=values["lambda_box"],
        **FIXED_TEMPERATURES,
    )
    noise_std = float(params["noise_std"])
    lr = float(params.get("lr", 0.02))
    return weights, noise_std, lr


def load_case_best(bo_dir: Path, case: str) -> dict[str, Any]:
    path = bo_dir / case / f"{case}_best.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing BO result: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_all_case_presets(
    bo_dir: Path,
    *,
    cases: tuple[str, ...] = _CASES,
    require_all: bool = True,
) -> dict[str, dict[str, Any]]:
    """Load legacy or revised BO presets with all evaluation-time settings."""
    out: dict[str, dict[str, Any]] = {}
    missing: list[str] = []
    for case in cases:
        try:
            blob = load_case_best(bo_dir, case)
        except FileNotFoundError:
            missing.append(case)
            continue
        protocol = str(blob.get("protocol_version", ""))
        revised = protocol.startswith(
            ("j_shgdp_v2_", "j_shgdp_v3_", "j_shgdp_v4_", "j_shgdp_v5_", "j_shgdp_v6_")
        )
        if revised:
            if protocol.startswith("j_shgdp_v6_"):
                from experiment.protocol_v2.bo_ic import weights_from_params_ic
                weights, noise_std, lr = weights_from_params_ic(blob["best_params"])
            elif protocol.startswith("j_shgdp_v5_"):
                from experiment.protocol_v2.bo_v5 import weights_from_params_v5
                weights, noise_std, lr = weights_from_params_v5(case, blob["best_params"])
            else:
                weights, noise_std, lr = weights_from_best_params_v3(case, blob["best_params"])
            if protocol.startswith(("j_shgdp_v3_dbs_", "j_shgdp_v4_dbs_", "j_shgdp_v5_", "j_shgdp_v6_")):
                if blob.get("component_scales") is None:
                    raise ValueError(f"{case}: revised BO result is missing component_scales")
                if bool(blob.get("apply_fp_projection", False)):
                    raise ValueError(f"{case}: revised BO result must not use FP projection")
            if protocol.startswith(("j_shgdp_v4_dbs_", "j_shgdp_v5_", "j_shgdp_v6_")):
                missing_runtime = [
                    name for name in ("opt_scale_xy", "opt_scale_theta", "init_perturb_std")
                    if name not in blob
                ]
                if missing_runtime:
                    raise ValueError(
                        f"{case}: scaled BO result is missing {missing_runtime}"
                    )
            # Normalize legacy scale_geo keys in component_scales.
            scales_blob = blob.get("component_scales")
            if isinstance(scales_blob, dict):
                scales_blob = _normalize_param_keys(scales_blob)
                out_scales = make_component_scales(**{
                    k: float(scales_blob[k])
                    for k in ("scale_sdp", "scale_pos", "scale_btl", "scale_dev", "scale_cmp")
                    if k in scales_blob
                }) if scales_blob else None
            else:
                out_scales = scales_blob
        else:
            weights, noise_std = weights_from_best_params(blob["best_params"])
            lr = 0.02
            out_scales = blob.get("component_scales")
        out[case] = {
            "case": case,
            "protocol_version": protocol or "j_shgdp_v1_case_aware",
            "best_value": blob.get("best_value"),
            "best_params": _normalize_param_keys(dict(blob["best_params"])),
            "diagnostic_note": blob.get("note_diagnostic") or blob.get("note_override"),
            "noise_std": noise_std,
            "lr": lr,
            "weights": weights,
            "component_scales": (
                {
                    "scale_sdp": out_scales.scale_sdp,
                    "scale_pos": out_scales.scale_pos,
                    "scale_btl": out_scales.scale_btl,
                    "scale_dev": out_scales.scale_dev,
                    "scale_cmp": out_scales.scale_cmp,
                }
                if hasattr(out_scales, "scale_sdp")
                else out_scales
            ),
            "r_theta": float(blob.get("r_theta", 1.0)),
            "grad_clip_norm": (
                None
                if blob.get("grad_clip_norm") is None
                else float(blob["grad_clip_norm"])
            ),
            "noise_anneal_final_frac": float(
                blob.get("noise_anneal_final_frac", 1.0)
            ),
            "opt_scale_xy": float(blob.get("opt_scale_xy", 1.0)),
            "opt_scale_theta": float(blob.get("opt_scale_theta", 1.0)),
            "init_perturb_std": float(blob.get("init_perturb_std", 0.0)),
            "init_corr_length": float(blob.get("init_corr_length", 0.0)),
            "apply_fp_projection": bool(blob.get("apply_fp_projection", False)),
            "calibration_task_ids": list(blob.get("calibration_task_ids", [])),
            "n_cal": blob.get("n_cal"),
            "seed": blob.get("seed", 0),
            "bo_stage": blob.get("bo_stage"),
            "search_space": blob.get("search_space"),
        }
    if require_all and missing:
        raise FileNotFoundError(
            f"Missing BO results for: {missing} under {bo_dir}"
        )
    return out


def write_preset_weights_json(
    bo_dir: Path,
    out_path: Path,
    *,
    cases: tuple[str, ...] = _CASES,
    require_all: bool = True,
) -> dict[str, dict[str, Any]]:
    """Merge four ``*_best.json`` files into a single preset file for downstream CLIs."""
    presets = load_all_case_presets(bo_dir, cases=cases, require_all=require_all)
    serializable = {
        case: {
            "protocol_version": entry["protocol_version"],
            "best_value": entry["best_value"],
            "best_params": entry["best_params"],
            "diagnostic_note": entry["diagnostic_note"],
            "noise_std": entry["noise_std"],
            "lr": entry["lr"],
            "component_scales": entry["component_scales"],
            "r_theta": entry["r_theta"],
            "grad_clip_norm": entry["grad_clip_norm"],
            "noise_anneal_final_frac": entry["noise_anneal_final_frac"],
            "opt_scale_xy": entry["opt_scale_xy"],
            "opt_scale_theta": entry["opt_scale_theta"],
            "init_perturb_std": entry["init_perturb_std"],
            "init_corr_length": entry["init_corr_length"],
            "calibration_task_ids": entry["calibration_task_ids"],
        }
        for case, entry in presets.items()
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(serializable, indent=2) + "\n", encoding="utf-8")
    return serializable
