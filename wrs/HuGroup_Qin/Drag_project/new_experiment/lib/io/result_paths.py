"""统一 results/ 下 raw、cache、figures、summaries 路径与命名。"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional, Union

from ..core.constants import (
    SUBDIR_CACHE,
    SUBDIR_FIGURES,
    SUBDIR_RAW,
    SUBDIR_RUNS,
    SUBDIR_SUMMARIES,
    CACHE_ENERGY,
    CACHE_WINDOWS,
)


@dataclass
class ResultLayout:
    root: Path
    raw: Path
    cache: Path
    figures: Path
    summaries: Path
    runs: Path


def make_result_layout(exp_root: Union[str, Path]) -> ResultLayout:
    root = Path(exp_root) / "results"
    raw = root / SUBDIR_RAW
    cache = root / SUBDIR_CACHE
    figures = root / SUBDIR_FIGURES
    summaries = root / SUBDIR_SUMMARIES
    runs = root / SUBDIR_RUNS
    for p in (raw, cache, figures, summaries, runs):
        p.mkdir(parents=True, exist_ok=True)
    return ResultLayout(root=root, raw=raw, cache=cache, figures=figures, summaries=summaries, runs=runs)


@dataclass(frozen=True)
class RunPaths:
    """单次 pipeline 运行的标准产物目录 ``results/runs/<run_id>/``。"""

    root: Path
    config_json: Path
    summary_json: Path
    artifacts_json: Path
    figures: Path
    logs: Path


def make_run_paths(layout: ResultLayout, run_id: str) -> RunPaths:
    root = layout.runs / run_id
    return RunPaths(
        root=root,
        config_json=root / "config.json",
        summary_json=root / "summary.json",
        artifacts_json=root / "artifacts.json",
        figures=root / "figures",
        logs=root / "logs",
    )


def ensure_run_dirs(rp: RunPaths) -> None:
    rp.root.mkdir(parents=True, exist_ok=True)
    rp.figures.mkdir(parents=True, exist_ok=True)
    rp.logs.mkdir(parents=True, exist_ok=True)


def run_tag(
    exp_name: str,
    H: Optional[int] = None,
    phase: Optional[str] = None,
    gamma: Optional[float] = None,
    timestamp: Optional[str] = None,
) -> str:
    ts = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    parts = [exp_name, ts]
    if H is not None:
        parts.insert(1, f"H{H}")
    if phase is not None:
        parts.insert(1, str(phase))
    if gamma is not None:
        parts.insert(1, f"g{gamma}")
    return "_".join(str(p) for p in parts if p is not None)


def cache_energy_npz(cache_dir: Path, tag: str) -> Path:
    return cache_dir / f"{CACHE_ENERGY}_{tag}.npz"


def cache_windows_pickle(cache_dir: Path, tag: str) -> Path:
    return cache_dir / f"{CACHE_WINDOWS}_{tag}.pkl"
