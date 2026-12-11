"""从含 case_type 字段的 v2 cache 导出理想初始轨迹数据集。

输出文件：
    <name>.npz               - trajectory array dataset
    <name>_summary.csv       - per-trajectory summary
    <name>_summary.json      - dataset-level stats

用法：
    python -m experiment.trajectory_cache.export_ideal_dataset \\
        --cache data/ideal_smoke_bottle_57.pkl \\
        --out data/ideal_test_trajectories \\
        --name ideal_test_trajectories
"""
from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np


# ---------- 加载 ----------

def _load_trajectories(path: Path) -> list[dict]:
    s = str(path).lower()
    if s.endswith((".pkl", ".pickle")):
        with open(path, "rb") as f:
            blob = pickle.load(f)
    else:
        with open(path, encoding="utf-8") as f:
            blob = json.load(f)

    if isinstance(blob, dict) and blob.get("format") == "trajectory_cache_v2_parts":
        trajs: list = []
        for ent in sorted(blob.get("parts", []), key=lambda e: int(e.get("part_index", 0))):
            sub_path = Path(str(ent["path"]))
            with open(sub_path, "rb") as f:
                sub = pickle.load(f)
            trajs.extend(sub.get("trajectories", []))
        return trajs
    return list(blob.get("trajectories", []))


def _filter_ideal(trajs: list[dict]) -> list[dict]:
    """保留含 case_type 字段的轨迹（即已通过 ideal_filter 的）。"""
    return [t for t in trajs if t.get("case_type") or (t.get("meta") or {}).get("case_type")]


# ---------- 构造 npz ----------

def _pad_se2(se2_list: list[np.ndarray], target_len: int) -> np.ndarray:
    """把不同长度的 se2 序列 pad 到 target_len，最后维度 3。"""
    n = len(se2_list)
    out = np.zeros((n, target_len, 3), dtype=np.float64)
    for i, s in enumerate(se2_list):
        l = min(len(s), target_len)
        out[i, :l] = s[:l]
    return out


def build_npz(trajs: list[dict]) -> dict[str, Any]:
    """构造 npz 字段：兼容 core_exp.md 的 TrajectoryDataset 格式，含 bspline 字段。"""
    se2_list = [np.asarray(t.get("se2", np.zeros((1, 3))), dtype=np.float64) for t in trajs]
    max_len = max(len(s) for s in se2_list) if se2_list else 1
    trajectories = _pad_se2(se2_list, max_len)   # [N, L+1, 3]

    def _cat(t: dict) -> str:
        return t.get("case_type") or (t.get("meta") or {}).get("case_type") or "unknown"

    def _tid(t: dict) -> str:
        return str(t.get("trajectory_id", ""))

    case_type = np.array([_cat(t) for t in trajs], dtype=object)
    trajectory_id = np.array([_tid(t) for t in trajs], dtype=object)
    p_init = np.array([se2_list[i][0] for i in range(len(trajs))], dtype=np.float64)
    p_goal = np.array([se2_list[i][-1] for i in range(len(trajs))], dtype=np.float64)
    sampling_mode = np.array(
        [(t.get("meta") or {}).get("sampling_mode") or "" for t in trajs], dtype=object
    )

    # control_points: pad to max N_ctrl; None for trajectories without bspline ctrl pts
    ctrl_list = [t.get("control_points") for t in trajs]
    has_ctrl = any(c is not None for c in ctrl_list)
    if has_ctrl:
        max_ctrl = max(
            (len(c) for c in ctrl_list if c is not None), default=1
        )
        ctrl_arr = np.zeros((len(trajs), max_ctrl, 3), dtype=np.float64)
        for i, c in enumerate(ctrl_list):
            if c is not None:
                arr = np.asarray(c, dtype=np.float64)
                ctrl_arr[i, :len(arr)] = arr
    else:
        ctrl_arr = None

    context_json = np.array([json.dumps({
        "start_goal_id": t.get("start_goal_id") or (t.get("meta") or {}).get("start_goal_id"),
        "traj_type": t.get("traj_type"),
        "traj_class": t.get("traj_class"),
        "case_type": _cat(t),
        "sampling_mode": (t.get("meta") or {}).get("sampling_mode"),
        "bspline_enabled": (t.get("meta") or {}).get("bspline_enabled", False),
    }) for t in trajs], dtype=object)

    initial_eval_json = np.array([
        json.dumps(t.get("full_dp")) if t.get("full_dp") is not None else "null"
        for t in trajs
    ], dtype=object)

    nb_rows = []
    for t in trajs:
        nb = (t.get("meta") or {}).get("neighbor_stats")
        nb_rows.append(json.dumps(nb) if nb else "null")
    neighbor_stats_json = np.array(nb_rows, dtype=object)

    out: dict[str, Any] = {
        "trajectories": trajectories,
        "case_type": case_type,
        "trajectory_id": trajectory_id,
        "p_init": p_init,
        "p_goal": p_goal,
        "sampling_mode": sampling_mode,
        "initial_eval_json": initial_eval_json,
        "neighbor_stats_json": neighbor_stats_json,
        "context_json": context_json,
    }
    if ctrl_arr is not None:
        out["control_points"] = ctrl_arr
    return out


# ---------- 构造 CSV ----------

_CSV_FIELDS = [
    "trajectory_id", "case_type", "sampling_mode", "feasible", "N_rg", "N_sw",
    "B_D_count", "num_better_neighbors", "random_improve_rate",
    "best_neighbor_feasible", "best_neighbor_N_rg", "best_neighbor_N_sw",
    "best_neighbor_B_D_count",
    "path_length", "smoothness",
    "max_epsilon_xy", "max_epsilon_theta",
    "max_delta_epsilon_xy", "max_delta_epsilon_theta",
    "min_boundary_margin",
    "n_pos", "traj_type", "start_goal_id",
]


def _csv_row(t: dict) -> dict:
    meta = t.get("meta") or {}
    fdp = t.get("full_dp") or {}
    nb = meta.get("neighbor_stats") or {}
    bvt = meta.get("best_neighbor_verified_tuple") or {}

    success = bool(fdp.get("success", False))
    return {
        "trajectory_id": t.get("trajectory_id", ""),
        "case_type": t.get("case_type") or meta.get("case_type", ""),
        "sampling_mode": meta.get("sampling_mode", ""),
        "feasible": int(success),
        "N_rg": fdp.get("n_rg", "") if success else "",
        "N_sw": fdp.get("n_sw", "") if success else "",
        "B_D_count": len(fdp.get("failed_windows", [])) if not success else 0,
        "num_better_neighbors": nb.get("num_better_neighbors", ""),
        "random_improve_rate": nb.get("random_improve_rate", ""),
        "best_neighbor_feasible": int(bool(bvt.get("feasible_rank") == 0)) if bvt else "",
        "best_neighbor_N_rg": bvt.get("N_rg", "") if bvt else "",
        "best_neighbor_N_sw": bvt.get("N_sw", "") if bvt else "",
        "best_neighbor_B_D_count": bvt.get("B_D_count", "") if bvt else "",
        "path_length": meta.get("path_length", ""),
        "smoothness": meta.get("smoothness", ""),
        "max_epsilon_xy": meta.get("max_epsilon_xy", ""),
        "max_epsilon_theta": meta.get("max_epsilon_theta", ""),
        "max_delta_epsilon_xy": meta.get("max_delta_epsilon_xy", ""),
        "max_delta_epsilon_theta": meta.get("max_delta_epsilon_theta", ""),
        "min_boundary_margin": meta.get("min_boundary_margin", ""),
        "n_pos": t.get("n_pos", ""),
        "traj_type": t.get("traj_type") or meta.get("traj_type", ""),
        "start_goal_id": t.get("start_goal_id") or meta.get("start_goal_id", ""),
    }


# ---------- Summary JSON ----------

def build_summary_json(trajs: list[dict], name: str) -> dict:
    cat_counter = Counter()
    feasible_count = 0
    n_rg_vals = []
    n_sw_vals = []
    bd_vals = []
    nb_rates = []

    for t in trajs:
        meta = t.get("meta") or {}
        cat = t.get("case_type") or meta.get("case_type", "unknown")
        cat_counter[cat] += 1
        fdp = t.get("full_dp") or {}
        if fdp.get("success"):
            feasible_count += 1
            n_rg = fdp.get("n_rg")
            n_sw = fdp.get("n_sw")
            if n_rg is not None:
                n_rg_vals.append(float(n_rg))
            if n_sw is not None and isinstance(n_sw, (int, float)) and n_sw < 1e6:
                n_sw_vals.append(float(n_sw))
        else:
            bd = len(fdp.get("failed_windows", []))
            bd_vals.append(bd)
        nb = meta.get("neighbor_stats") or {}
        rate = nb.get("random_improve_rate")
        if rate is not None:
            nb_rates.append(float(rate))

    n = len(trajs)
    return {
        "name": name,
        "n_total": n,
        "category_counts": dict(cat_counter),
        "feasible_count": feasible_count,
        "infeasible_count": n - feasible_count,
        "mean_N_rg": round(float(np.mean(n_rg_vals)), 3) if n_rg_vals else None,
        "mean_N_sw": round(float(np.mean(n_sw_vals)), 3) if n_sw_vals else None,
        "mean_B_D_count": round(float(np.mean(bd_vals)), 3) if bd_vals else None,
        "mean_random_improve_rate": round(float(np.mean(nb_rates)), 4) if nb_rates else None,
    }


# ---------- 主函数 ----------

def export_ideal_dataset(
    cache_path: str | Path,
    out_prefix: str | Path,
    name: str = "ideal_test_trajectories",
) -> dict[str, Path]:
    """从 v2 cache 导出理想数据集。

    Returns:
        dict with keys 'npz', 'csv', 'json' pointing to output paths.
    """
    trajs = _load_trajectories(Path(cache_path))
    ideal_trajs = _filter_ideal(trajs)
    if not ideal_trajs:
        print(f"[export_ideal_dataset] 警告：cache 中无 case_type 字段，请先以 ideal_filter 模式生成。",
              file=sys.stderr)

    out_prefix = Path(out_prefix).expanduser().resolve()
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    # npz
    npz_path = out_prefix.parent / f"{name}.npz"
    if ideal_trajs:
        arrays = build_npz(ideal_trajs)
        np.savez(str(npz_path), **arrays)
        print(f"npz -> {npz_path}  ({len(ideal_trajs)} trajectories)")
    else:
        print(f"[skip] npz: no ideal trajectories")

    # csv
    csv_path = out_prefix.parent / f"{name}_summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=_CSV_FIELDS)
        w.writeheader()
        for t in ideal_trajs:
            w.writerow(_csv_row(t))
    print(f"csv -> {csv_path}")

    # summary json
    json_path = out_prefix.parent / f"{name}_summary.json"
    summary = build_summary_json(ideal_trajs, name)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(f"json -> {json_path}")
    print(f"  categories: {summary['category_counts']}")

    return {"npz": npz_path, "csv": csv_path, "json": json_path}


def _cli() -> None:
    ap = argparse.ArgumentParser(description="Export ideal trajectory dataset from v2 cache")
    ap.add_argument("--cache", required=True, help="v2 cache pkl or manifest json")
    ap.add_argument("--out", required=True, help="Output prefix path (parent dir / stem)")
    ap.add_argument("--name", default="ideal_test_trajectories", help="Dataset name stem")
    args = ap.parse_args()
    export_ideal_dataset(args.cache, args.out, args.name)


if __name__ == "__main__":
    _cli()
