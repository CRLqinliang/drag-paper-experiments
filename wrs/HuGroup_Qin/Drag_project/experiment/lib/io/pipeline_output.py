"""统一 pipeline 返回结构、写入 ``results/runs/<run_id>/`` 产物。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from experiment.lib.core.schemas import ExperimentConfig
from experiment.lib.io.data_storage import save_json
from experiment.lib.io.result_paths import ResultLayout, RunPaths, ensure_run_dirs, make_run_paths


def persist_run_bundle(
    *,
    experiment: str,
    run_id: str,
    cfg: ExperimentConfig,
    config_path: Optional[str],
    layout: ResultLayout,
    summary: dict[str, Any],
    legacy_summary_path: Optional[Path] = None,
    artifacts_extra: Optional[dict[str, Any]] = None,
) -> tuple[RunPaths, dict[str, Any]]:
    rp = make_run_paths(layout, run_id)
    ensure_run_dirs(rp)
    save_json(cfg.to_json_dict(), rp.config_json)
    save_json(summary, rp.summary_json)
    art: dict[str, Any] = {
        "experiment": experiment,
        "run_id": run_id,
        "config_path": config_path,
        "run_summary_json": str(rp.summary_json.resolve()),
    }
    if artifacts_extra:
        art.update(artifacts_extra)
    save_json(art, rp.artifacts_json)
    base: dict[str, Any] = {
        "run_id": run_id,
        "experiment": experiment,
        "config": cfg.to_json_dict(),
        "config_path": config_path,
        "summary": summary,
        "figure_paths": [],
        "artifacts": art,
        "run_dir": rp.root,
        "run_figures_dir": rp.figures,
    }
    return rp, base
