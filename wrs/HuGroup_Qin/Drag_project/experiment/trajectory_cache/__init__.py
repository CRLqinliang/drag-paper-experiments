"""Trajectory cache 公共 API。builder 延后加载，避免无 Panda3D 时 import 失败。"""

from __future__ import annotations

from .config import load_config_file, merge_job_defaults, raw_job_to_flat, resolve_path_against
from .schema import EXP1_V2_VERSION, validate_exp1_v2_cache_blob
from .stats import compute_and_save_stats, compute_stats
from .summary import flatten_v2_for_summary, save_summary_csv

__all__ = [
    "EXP1_V2_VERSION",
    "validate_exp1_v2_cache_blob",
    "load_config_file",
    "merge_job_defaults",
    "raw_job_to_flat",
    "resolve_path_against",
    "flatten_v2_for_summary",
    "save_summary_csv",
    "compute_stats",
    "compute_and_save_stats",
    "run_core",
    "run_jobs",
    "run_from_config_path",
    "main_cli",
]


def __getattr__(name: str):
    if name == "main_cli":
        from .builder import main_cli

        return main_cli
    if name == "run_core":
        from .builder import run_core

        return run_core
    if name == "run_from_config_path":
        from .builder import run_from_config_path

        return run_from_config_path
    if name == "run_jobs":
        from .builder import run_jobs

        return run_jobs
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
