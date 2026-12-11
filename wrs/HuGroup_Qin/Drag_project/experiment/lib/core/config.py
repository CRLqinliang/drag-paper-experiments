"""加载实验 JSON 配置，合并默认值，解析为 ExperimentConfig。"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional, Union

from .schemas import ExperimentConfig

_DEFAULTS = {
    "exp1_h": 4,
    "exp1_phase_setting": "single",
    "exp1_precomputed_path": None,
    "use_6d_rotation": True,
    "gamma_feas": 0.0,
    "rho_min": 0.95,
    "H_list": [4, 8, 16],
    "phase_settings": ["single", "two", "full"],
    "beta": 1.0,
    "mix_a_avg": 1.0,
    "mix_a_max": 1.0,
    "mix_a_bn": 1.0,
    "lambda_rg": 0.1,
    "lambda_cone": 1.0,
    "lambda_bn": 1.0,
    "lambda_E": 1.0,
    "lambda_sw": 0.0,
    "max_k_h": 4,
    "tau_joint": 0.5,
    "family_joints": [0, 2, 4],
    "device": "cuda",
    "batch_size": 256,
    "seed": 42,
    "hidden_dims": [512, 512, 512],
    "num_layers": 3,
    "dropout_rate": 0.1,
}


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def infer_default_exp_root(config_path: Path) -> str:
    """由配置文件路径推断 ``experiment/`` 根目录（其下可有 ``results/``）。"""
    p = config_path.parent
    for anc in [p, *p.parents]:
        if anc.name == "pipeline_configs":
            exp = anc.parent.parent
            if (exp / "__init__.py").is_file() and (exp / "pipelines").is_dir():
                return str(exp)
        if anc.name == "configs" and (anc.parent / "__init__.py").is_file() and (anc.parent / "pipelines").is_dir():
            return str(anc.parent)
    return str(p)


def load_experiment_config(
    path: Union[str, Path],
    exp_root: Optional[Union[str, Path]] = None,
) -> ExperimentConfig:
    path = Path(path).expanduser().resolve()
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    merged = _deep_merge(dict(_DEFAULTS), raw)
    if exp_root is None:
        exp_root = infer_default_exp_root(path)
    else:
        exp_root = str(Path(exp_root).expanduser().resolve())
    merged["exp_root"] = exp_root
    if "family_joints" in merged and isinstance(merged["family_joints"], list):
        merged["family_joints"] = tuple(merged["family_joints"])
    return ExperimentConfig.from_dict(merged, exp_root)


def config_to_simple_namespace(cfg: ExperimentConfig) -> SimpleNamespace:
    d = {k: getattr(cfg, k) for k in cfg.__dataclass_fields__ if k != "extra"}
    d["extra"] = dict(cfg.extra)
    return SimpleNamespace(**d)


def load_json_dict(path: Union[str, Path]) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)
