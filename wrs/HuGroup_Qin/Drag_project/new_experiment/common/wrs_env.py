"""Single entry point for robot / grasps / EBM loading."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from new_experiment.common.config import ExperimentConfig
from new_experiment.paths import DRAG_PROJECT_ROOT, ensure_pythonpath


@dataclass
class WrsEnv:
    robot: Any
    obj_cmodel: Any
    grasp_collect: Any
    grasp_feat_cpu: torch.Tensor
    fa_rt: Any
    h_e: float
    t_e: float
    go_rt: Any | None
    go_h_e: float | None
    go_t_e: float | None
    tau_joint: float
    family_joints: tuple[int, ...]
    trs_by_id: dict[str, Any]
    trajectory_ids: list[str]
    device: torch.device


def _bridge_path(cfg: ExperimentConfig) -> Path:
    """Per-object/config bridge file; never share a global bridge across objects."""
    object_id = getattr(cfg, "object_id", None) or "unknown"
    return (
        DRAG_PROJECT_ROOT
        / "new_experiment"
        / "datasets"
        / "cache"
        / "bridges"
        / f"bridge_{object_id}_{cfg.config_hash}.json"
    )


def _write_bridge_json(cfg: ExperimentConfig, path: Path) -> None:
    """Minimal JSON compatible with experiment.lib.core.config / BORunner."""
    payload = {
        "grasp_pickle": cfg.paths.grasp_pickle,
        "object_mesh_path": cfg.paths.object_mesh,
        "exp1_precomputed_path": cfg.paths.trajectory_cache,
        "family_aware_checkpoint": cfg.paths.family_aware_checkpoint,
        "seed": cfg.seed,
        "device": cfg.device,
        "tau_joint": cfg.graph.tau_joint,
        "family_joints": [0, 2, 4],
        "n_ctrl": cfg.proposal.n_ctrl,
        "mu_rg": cfg.graph.mu_regrasp,
        "mu_sw": cfg.graph.mu_switch,
        "object_id": getattr(cfg, "object_id", None),
        "config_hash": cfg.config_hash,
        "protocol_version": cfg.protocol_version,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def _load_calibration(checkpoint_path: str, device: torch.device) -> tuple[float, float]:
    from family_aware_ebm.utils.checkpoint import get_calibration, load_checkpoint
    ckpt = load_checkpoint(checkpoint_path, device)
    cal = get_calibration(ckpt, required=True)
    return float(cal["h_e"]), float(cal["t_e"])


def load_wrs_env(cfg: ExperimentConfig, *, need_grasp_only: bool = True) -> WrsEnv:
    ensure_pythonpath()
    from experiment.lib.core.config import load_experiment_config
    from experiment.lib.models.family_aware_adapter import FamilyAwareRuntime
    from experiment.pipelines.experiments.bo_common import BORunner

    bridge = _bridge_path(cfg)
    _write_bridge_json(cfg, bridge)
    exp_cfg = load_experiment_config(str(bridge))
    if cfg.device:
        exp_cfg.device = cfg.device
    runner = BORunner(
        exp_cfg,
        cfg.paths.trajectory_cache,
        family_aware_checkpoint=cfg.paths.family_aware_checkpoint,
    )
    h_e, t_e = _load_calibration(cfg.paths.family_aware_checkpoint, runner.fa_rt.device)
    go_rt = go_h_e = go_t_e = None
    go_path = Path(cfg.paths.grasp_only_checkpoint)
    if need_grasp_only and go_path.is_file():
        go_rt = FamilyAwareRuntime.from_checkpoint(str(go_path), device=runner.fa_rt.device)
        go_h_e, go_t_e = _load_calibration(str(go_path), runner.fa_rt.device)
    tids = sorted(runner.trs_by_id.keys())
    return WrsEnv(
        robot=runner.robot,
        obj_cmodel=runner.obj_cmodel,
        grasp_collect=runner.grasp_collect,
        grasp_feat_cpu=runner.gf_cpu,
        fa_rt=runner.fa_rt,
        h_e=h_e,
        t_e=t_e,
        go_rt=go_rt,
        go_h_e=go_h_e,
        go_t_e=go_t_e,
        tau_joint=float(runner.tau_joint),
        family_joints=tuple(int(j) for j in runner.family_joints),
        trs_by_id=runner.trs_by_id,
        trajectory_ids=tids,
        device=runner.fa_rt.device,
    )


def task_payload(env: WrsEnv, task_id: str):
    """Return (grasp_by_id, grasp_ids, initial_se2, pos0, rot0)."""
    from experiment.pipelines.experiments.repair_common import trajectory_row_to_trajectory
    tr = env.trs_by_id[task_id]
    tau0 = trajectory_row_to_trajectory(tr)
    grasp_ids = sorted(int(k) for k in tr["grasps"].keys())
    grasp_by_id = {gid: env.grasp_collect._grasp_list[gid] for gid in grasp_ids}
    pos0 = torch.as_tensor(tau0.pos[0], dtype=torch.float32)
    rot0 = torch.as_tensor(tau0.rotmat[0], dtype=torch.float32)
    return grasp_by_id, grasp_ids, tau0.se2, pos0, rot0
