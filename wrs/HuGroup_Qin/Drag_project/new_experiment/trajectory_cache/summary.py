"""Lightweight CSV summary of B-spline ideal trajectory cache."""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any


def k_star_csv_cell(k: Any) -> str:
    if k is None:
        return ""
    x = float(k)
    if math.isfinite(x) and x == int(x):
        return str(int(x))
    return str(x)


_SUMMARY_FIELDS = (
    "summary_version",
    "cache_path",
    "trajectory_id",
    "case_type",
    "sampling_mode",
    "traj_type",
    "grasp_id",
    "y_true",
    "K_star",
    "n_pos",
    # Full-DP
    "full_dp_success",
    "full_dp_n_rg",
    "full_dp_n_sw",
    "full_dp_J_sFDP",
    "full_dp_n_failed_windows",
    "full_dp_failed_window_ratio",
    "full_dp_reach_gap",
    "full_dp_M_reach",
    # waypoint density
    "target_step_xy",
    "num_waypoints",
    "mean_step_xy",
    "max_step_xy",
    # geometry
    "pose_feasible_ratio",
    "broken_window_ratio",
    "infeasible_difficulty",
    "path_length",
    "smoothness",
    "min_boundary_margin",
)


def _full_dp_cells(tr: dict) -> dict:
    fdp = tr.get("full_dp")
    if not fdp:
        return {
            "full_dp_success": "",
            "full_dp_n_rg": "",
            "full_dp_n_sw": "",
            "full_dp_J_sFDP": "",
            "full_dp_n_failed_windows": "",
            "full_dp_reach_gap": "",
            "full_dp_M_reach": "",
        }
    return {
        "full_dp_success": int(bool(fdp.get("success", False))),
        "full_dp_n_rg": fdp.get("n_rg", ""),
        "full_dp_n_sw": fdp.get("n_sw", ""),
        "full_dp_J_sFDP": fdp.get("J_sFDP", ""),
        "full_dp_n_failed_windows": len(fdp.get("failed_windows", [])),
        "full_dp_reach_gap": fdp.get("reach_gap", ""),
        "full_dp_M_reach": fdp.get("M_reach", ""),
    }


def _meta_cells(tr: dict) -> dict:
    meta = tr.get("meta") or {}
    return {
        "case_type": tr.get("case_type") or meta.get("case_type", ""),
        "sampling_mode": meta.get("sampling_mode", ""),
        "full_dp_failed_window_ratio": meta.get("failed_window_ratio", ""),
        "target_step_xy": meta.get("target_step_xy", ""),
        "num_waypoints": meta.get("num_waypoints", ""),
        "mean_step_xy": meta.get("mean_step_xy", ""),
        "max_step_xy": meta.get("max_step_xy", ""),
        "pose_feasible_ratio": meta.get("pose_feasible_ratio", ""),
        "broken_window_ratio": meta.get("broken_window_ratio", ""),
        "infeasible_difficulty": meta.get("infeasible_difficulty", ""),
        "path_length": meta.get("path_length", ""),
        "smoothness": meta.get("smoothness", ""),
        "min_boundary_margin": meta.get("min_boundary_margin", ""),
    }


def _make_row(
    cache_path: str,
    tr: dict,
    gk: Any,
    g: dict,
    fdp_cells: dict,
    meta_cells: dict,
    version: int,
) -> dict:
    meta = tr.get("meta") or {}
    return {
        "summary_version": version,
        "cache_path": cache_path,
        "trajectory_id": tr["trajectory_id"],
        "case_type": meta_cells["case_type"],
        "sampling_mode": meta_cells["sampling_mode"],
        "traj_type": tr.get("traj_type") or meta.get("traj_type", ""),
        "grasp_id": int(gk),
        "y_true": int(bool(g.get("y_true"))),
        "K_star": k_star_csv_cell(g.get("K_star")),
        "n_pos": tr.get("n_pos", ""),
        **fdp_cells,
        **{k: v for k, v in meta_cells.items() if k not in ("case_type", "sampling_mode")},
    }


def save_summary_csv(path: Path, rows: list, *, cache_path: str = "", version: int = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=_SUMMARY_FIELDS)
        w.writeheader()
        for r in rows:
            row = dict(r)
            if cache_path:
                row["cache_path"] = cache_path
            row["summary_version"] = version
            w.writerow(row)


def append_summary_csv(path: Path, rows: list, *, cache_path: str = "", version: int = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.is_file()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=_SUMMARY_FIELDS)
        if write_header:
            w.writeheader()
        for r in rows:
            row = dict(r)
            if cache_path:
                row["cache_path"] = cache_path
            row["summary_version"] = version
            w.writerow(row)


def flatten_v2_for_summary(trajs: list, *, cache_path: str = "", version: int = 2) -> list:
    """Flatten a list of trajectory dicts to one row per (trajectory, grasp)."""
    rows = []
    for tr in trajs:
        fdp_cells = _full_dp_cells(tr)
        meta_cells = _meta_cells(tr)
        for gk, g in tr.get("grasps", {}).items():
            rows.append(_make_row(cache_path, tr, gk, g, fdp_cells, meta_cells, version))
    return rows
