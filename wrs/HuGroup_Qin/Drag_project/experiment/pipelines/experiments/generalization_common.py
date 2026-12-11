"""Shared helpers for generalization experiments (Exp3/4/5)."""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_CACHE_TEMPLATE = (
    _PROJECT_ROOT / "experiment/trajectory_cache/sample_config_bspline_near_infeasible.json"
)
_SHARED_GRASP_ROOT = _PROJECT_ROOT.parent / "Shared_grasp_project/grasps"
_OBJECT_MESH_ROOT = _PROJECT_ROOT.parent / "objects/meshes"
_EBM_CKPT_ROOT = _PROJECT_ROOT / "family_aware_ebm/checkpoints"


@dataclass
class Setting:
    """One generalization evaluation setting (object / grasp set / count)."""
    name: str
    experiment_id: str  # exp3_objects | exp4_unseen_grasps | exp5_grasp_counts
    object_mesh_path: str
    grasp_pickle: str
    precomputed_cache: str
    family_aware_checkpoint: str
    dataset_dir: str
    grasp_max: int | None = None
    base_config: str = "experiment/pipelines/pipeline_configs/core_exp.example.json"
    smoke: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    def resolve_paths(self, project_root: Path | None = None) -> "Setting":
        root = project_root or _PROJECT_ROOT

        def _rp(p: str) -> str:
            pp = Path(p)
            return str(pp if pp.is_absolute() else (root / pp).resolve())

        return Setting(
            name=self.name,
            experiment_id=self.experiment_id,
            object_mesh_path=_rp(self.object_mesh_path),
            grasp_pickle=_rp(self.grasp_pickle),
            precomputed_cache=_rp(self.precomputed_cache),
            family_aware_checkpoint=_rp(self.family_aware_checkpoint),
            dataset_dir=_rp(self.dataset_dir),
            grasp_max=self.grasp_max,
            base_config=_rp(self.base_config),
            smoke=self.smoke,
            extra=dict(self.extra),
        )


def load_settings(json_path: str | Path) -> tuple[dict[str, Any], list[Setting]]:
    """Load experiment manifest + settings list from a JSON file."""
    with open(json_path, encoding="utf-8") as f:
        blob = json.load(f)
    meta = {
        k: blob[k]
        for k in ("experiment_id", "title", "weights_mode", "description")
        if k in blob
    }
    settings: list[Setting] = []
    for raw in blob.get("settings", []):
        settings.append(Setting(
            name=str(raw["name"]),
            experiment_id=str(raw.get("experiment_id") or meta.get("experiment_id", "")),
            object_mesh_path=str(raw["object_mesh_path"]),
            grasp_pickle=str(raw["grasp_pickle"]),
            precomputed_cache=str(raw["precomputed_cache"]),
            family_aware_checkpoint=str(raw["family_aware_checkpoint"]),
            dataset_dir=str(raw["dataset_dir"]),
            grasp_max=raw.get("grasp_max"),
            base_config=str(raw.get("base_config", "experiment/pipelines/pipeline_configs/core_exp.example.json")),
            smoke=bool(raw.get("smoke", False)),
            extra=dict(raw.get("extra") or {}),
        ))
    return meta, [s.resolve_paths() for s in settings]


def emit_cache_builder_config(
    setting: Setting,
    *,
    template_path: str | Path | None = None,
    job_suffix: str = "full",
) -> dict[str, Any]:
    """Clone the trajectory-cache builder template for one setting."""
    tpl_path = Path(template_path or _DEFAULT_CACHE_TEMPLATE)
    with open(tpl_path, encoding="utf-8") as f:
        cfg = copy.deepcopy(json.load(f))

    cfg["object"]["mesh_path"] = setting.object_mesh_path
    cfg["grasps"]["pickle_path"] = setting.grasp_pickle
    if setting.grasp_max is not None:
        cfg["grasps"]["grasp_max"] = int(setting.grasp_max)
    elif "grasp_max" in cfg.get("grasps", {}):
        del cfg["grasps"]["grasp_max"]

    out_stem = Path(setting.precomputed_cache).stem
    data_type = f"bspline_near_infeasible_{job_suffix}_{setting.name}"
    out_rel = f"./data/{out_stem}.pkl"

    jobs = cfg.get("jobs") or []
    if not jobs:
        jobs = [{"data_type": data_type, "output": {"out": out_rel}}]
    pick = jobs[1] if job_suffix == "full" and len(jobs) > 1 else jobs[0]
    pick = copy.deepcopy(pick)
    pick["data_type"] = data_type
    pick.setdefault("output", {})["out"] = out_rel
    if setting.smoke and "benchmark" in pick:
        sel = pick["benchmark"].setdefault("selector", {})
        sel["num_infeasible_trajectory"] = 20
        sel["num_feasible_trajectory"] = 20
    cfg["jobs"] = [pick]
    return cfg


def write_cache_builder_config(setting: Setting, out_path: str | Path, *, smoke: bool = False) -> Path:
    cfg = emit_cache_builder_config(setting, job_suffix="smoke" if smoke else "full")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    return out_path


def aggregate_settings(
    results: list[dict[str, Any]],
    *,
    experiment_id: str,
    title: str = "",
    weights_mode: str = "",
) -> dict[str, Any]:
    """Collect per-setting summaries into a master payload for export."""
    rows: list[dict[str, Any]] = []
    for r in results:
        summary = r.get("summary") or {}
        row = {
            "name": r.get("name"),
            "experiment_id": r.get("experiment_id", experiment_id),
            "grasp_max": r.get("grasp_max"),
            "object_mesh_path": r.get("object_mesh_path"),
            "grasp_pickle": r.get("grasp_pickle"),
            "HCP@K": summary.get("HCP@K"),
            "Rec@K": summary.get("Rec@K"),
            "Imp@K": summary.get("Imp@K"),
            "J_sFDP_best@K": summary.get("J_sFDP_best@K"),
            "delta_J_sFDP_best@K": summary.get("delta_J_sFDP_best@K"),
            "Dev.": summary.get("Dev."),
            "mean_Nrg@best": summary.get("mean_Nrg@best"),
            "mean_Nsw@best": summary.get("mean_Nsw@best"),
        }
        rows.append(row)
    return {
        "experiment_id": experiment_id,
        "title": title,
        "weights_mode": weights_mode,
        "settings": rows,
    }


def planned_commands(
    setting: Setting,
    *,
    sweep_out: Path,
    weights_mode: str,
    bottle_preset_weights: str | None = None,
    skip_cache_build: bool = False,
) -> list[list[str]]:
    """Return argv lists for the full pipeline for one setting (for --dry_run)."""
    cmds: list[list[str]] = []
    cache_cfg = sweep_out / "cache_configs" / f"{setting.name}.json"
    if not skip_cache_build:
        cmds.append([
            "python3", "-m", "experiment.trajectory_cache",
            "--config", str(cache_cfg),
            "--job-index", "0",
            "--no-subprocess-jobs",
        ])
    cmds.append([
        "python3", "-m", "experiment.pipelines.cli.build_dataset",
        "--base_config", setting.base_config,
        "--precomputed", setting.precomputed_cache,
        "--dataset_dir", setting.dataset_dir,
    ] + (["--smoke"] if setting.smoke else []))
    gen_argv = [
        "python3", "-m", "experiment.pipelines.cli.run_generalization",
        "--settings", "(manifest)",
        "--sweep_out", str(sweep_out),
        "--weights_mode", weights_mode,
        "--only", setting.name,
        "--skip_cache_build",
    ]
    if bottle_preset_weights:
        gen_argv.extend(["--bottle_preset_weights", bottle_preset_weights])
    cmds.append(gen_argv)
    return cmds
