"""从 v2 trajectory cache 计算统计信息，输出 *_stats.json。

可被 builder.py 调用（自动生成），也可单独对已有 cache 运行：
    python -m experiment.trajectory_cache.stats --cache <pkl_or_manifest>
"""

from __future__ import annotations

import json
import math
import pickle
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any


def _load_raw(path: Path) -> Any:
    s = str(path).lower()
    if s.endswith((".pkl", ".pickle")):
        with open(path, "rb") as f:
            return pickle.load(f)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _collect_trajectories(blob_or_path: Any) -> tuple[list, dict]:
    """从 blob dict 或 manifest/单文件路径收集所有 trajectory 列表和顶层 meta。

    Returns ``(trajectories, blob_meta)`` where ``blob_meta`` is the top-level
    ``meta`` dict from the blob (or ``{}`` when not available).
    """
    if isinstance(blob_or_path, (str, Path)):
        p = Path(blob_or_path).expanduser().resolve()
        blob = _load_raw(p)
    else:
        blob = blob_or_path

    if isinstance(blob, dict) and blob.get("format") == "trajectory_cache_v2_parts":
        trs = []
        merged_meta: dict = {}
        for ent in sorted(blob.get("parts", []), key=lambda e: int(e.get("part_index", 0))):
            sub = _load_raw(Path(str(ent["path"])))
            trs.extend(sub.get("trajectories", []))
            # last part's meta wins (it has the most complete counters)
            if isinstance(sub.get("meta"), dict):
                merged_meta = sub["meta"]
        return trs, merged_meta

    if isinstance(blob, dict):
        return list(blob.get("trajectories", [])), dict(blob.get("meta") or {})
    return [], {}


def compute_stats(trajectories: list, blob_meta: dict | None = None) -> dict:
    """一次遍历计算所有统计项，返回可 JSON 序列化的 dict。"""
    n_traj = len(trajectories)

    # ---------- 逐轨迹 ----------
    n_pos_list: list[int] = []
    stable_idx_counter: Counter = Counter()

    # per-grasp 聚合：各 grasp 的 (total, feasible) 计数
    grasp_total: defaultdict[int, int] = defaultdict(int)
    grasp_feas: defaultdict[int, int] = defaultdict(int)

    # per-trajectory
    traj_feas_counts: list[int] = []

    # k_star（仅 feasible 样本）
    k_star_counter: Counter = Counter()

    # failure
    reason_counter: Counter = Counter()
    failure_step_list: list[int] = []

    # 全局
    total_samples = 0
    total_feas = 0

    for tr in trajectories:
        n_pos = int(tr.get("n_pos", 0))
        n_pos_list.append(n_pos)

        sidx = tr.get("stable_idx")
        if sidx is not None:
            stable_idx_counter[int(sidx)] += 1

        gmap = tr.get("grasps", {})
        feas_in_traj = 0
        for gk, gdata in gmap.items():
            gid = int(gk)
            y = gdata.get("y_true", False)
            is_feas = bool(y is True or y == 1 or y == 1.0)
            grasp_total[gid] += 1
            if is_feas:
                grasp_feas[gid] += 1
                feas_in_traj += 1
                k = gdata.get("K_star")
                if k is not None and math.isfinite(float(k)):
                    k_star_counter[int(round(float(k)))] += 1
            else:
                reason = gdata.get("failure_reason")
                if reason:
                    reason_counter[str(reason)] += 1
                fstep = gdata.get("failure_step")
                if fstep is not None:
                    failure_step_list.append(int(fstep))

            total_samples += 1
            if is_feas:
                total_feas += 1

        traj_feas_counts.append(feas_in_traj)

    # ---------- 计算 ----------
    feas_rate = total_feas / total_samples if total_samples > 0 else 0.0
    n_traj_zero_feas = sum(1 for c in traj_feas_counts if c == 0)

    # n_pos 分布
    if n_pos_list:
        import statistics
        n_pos_min = min(n_pos_list)
        n_pos_max = max(n_pos_list)
        n_pos_mean = statistics.mean(n_pos_list)
        n_pos_median = statistics.median(n_pos_list)
    else:
        n_pos_min = n_pos_max = n_pos_mean = n_pos_median = 0

    # n_pos 直方图（10 个等宽桶）
    n_pos_hist = _hist(n_pos_list, bins=10)

    # per_trajectory feas count 分布
    traj_feas_hist = _hist(traj_feas_counts, bins=10)
    feas_count_mean = sum(traj_feas_counts) / len(traj_feas_counts) if traj_feas_counts else 0.0

    # stable_idx：可行率
    stable_idx_feas: dict[int, int] = defaultdict(int)
    stable_idx_total: dict[int, int] = defaultdict(int)
    for tr in trajectories:
        sidx = tr.get("stable_idx")
        if sidx is None:
            continue
        sidx = int(sidx)
        for gdata in tr.get("grasps", {}).values():
            y = gdata.get("y_true", False)
            stable_idx_total[sidx] += 1
            if bool(y is True or y == 1 or y == 1.0):
                stable_idx_feas[sidx] += 1
    stable_feas_rate = {
        str(k): round(stable_idx_feas[k] / stable_idx_total[k], 4)
        for k in stable_idx_total
        if stable_idx_total[k] > 0
    }

    # per_grasp 可行率
    all_gids = sorted(grasp_total.keys())
    grasp_feas_rate = {
        gid: round(grasp_feas[gid] / grasp_total[gid], 4)
        for gid in all_gids
        if grasp_total[gid] > 0
    }
    sorted_by_rate = sorted(grasp_feas_rate.items(), key=lambda x: x[1], reverse=True)
    top5 = [{"grasp_id": int(g), "feas_rate": r} for g, r in sorted_by_rate[:5]]
    bot5 = [{"grasp_id": int(g), "feas_rate": r} for g, r in sorted_by_rate[-5:]]
    n_always_infeas = sum(1 for g in all_gids if grasp_feas[g] == 0 and grasp_total[g] > 0)

    # k_star 分布
    k_star_total = sum(k_star_counter.values())
    k_star_hist = {str(k): v for k, v in sorted(k_star_counter.items())}
    k_star_vals = sum((k * v for k, v in k_star_counter.items()), 0)
    k_star_mean = k_star_vals / k_star_total if k_star_total > 0 else 0.0
    k_star_max = max(k_star_counter.keys()) if k_star_counter else 0

    # failure_step 分布（前 20 步统计，后续截断）
    fs_counter: Counter = Counter(failure_step_list)
    max_step_show = max(fs_counter.keys()) + 1 if fs_counter else 0
    failure_step_hist = [int(fs_counter.get(i, 0)) for i in range(min(max_step_show, 50))]

    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "global": {
            "n_trajectories": n_traj,
            "n_grasps": len(all_gids),
            "n_samples_total": total_samples,
            "n_feasible": total_feas,
            "n_infeasible": total_samples - total_feas,
            "feas_rate": round(feas_rate, 4),
            "n_trajectories_with_zero_feas": n_traj_zero_feas,
        },
        "n_pos": {
            "min": n_pos_min,
            "max": n_pos_max,
            "mean": round(n_pos_mean, 1),
            "median": n_pos_median,
            "hist": n_pos_hist,
        },
        "stable_idx": {
            "counts": {str(k): v for k, v in sorted(stable_idx_counter.items())},
            "feas_rate_by_stable_idx": stable_feas_rate,
        },
        "per_grasp": {
            "n_grasps_always_infeasible": n_always_infeas,
            "feas_rate_all": {str(g): r for g, r in grasp_feas_rate.items()},
            "top5_easiest": top5,
            "top5_hardest": bot5,
        },
        "per_trajectory": {
            "feas_grasp_count_mean": round(feas_count_mean, 2),
            "feas_grasp_count_hist": traj_feas_hist,
            "n_trajectories_with_zero_feas": n_traj_zero_feas,
        },
        "k_star": {
            "n_feasible_samples": k_star_total,
            "hist": k_star_hist,
            "mean": round(k_star_mean, 3),
            "max": k_star_max,
            "rate_by_k": {
                str(k): round(v / k_star_total, 4) if k_star_total > 0 else 0.0
                for k, v in k_star_counter.items()
            },
        },
        "failure": {
            "reason_counts": dict(reason_counter.most_common()),
            "reason_rates": {
                r: round(c / (total_samples - total_feas), 4)
                for r, c in reason_counter.items()
                if (total_samples - total_feas) > 0
            },
            "failure_step_hist": failure_step_hist,
        },
        **_compute_benchmark_stats(trajectories, blob_meta or {}),
    }


def _compute_benchmark_stats(trajectories: list, blob_meta: dict) -> dict:
    """Compute grouped benchmark statistics when trajectories have full_dp and start_goal_id.

    Returns a ``benchmark`` key with task-level and traj_type-level aggregates.
    Returns empty dict when no benchmark metadata is present (backward compatible).
    """
    has_sg = any(tr.get("start_goal_id") or (tr.get("meta") or {}).get("start_goal_id") for tr in trajectories)
    has_fdp = any(tr.get("full_dp") for tr in trajectories)
    if not has_sg:
        return {}

    # Group by start_goal_id
    task_map: dict[str, list] = defaultdict(list)
    ttype_fdp_ok: defaultdict[str, int] = defaultdict(int)
    ttype_fdp_total: defaultdict[str, int] = defaultdict(int)
    ttype_class_count: defaultdict[str, Counter] = defaultdict(Counter)

    success_trajectory_count = 0
    failure_trajectory_count = 0
    repairable_failure_count = 0
    broken_failure_count = 0

    # waypoint density / geometry metrics
    max_step_xy_vals: list[float] = []
    max_delta_step_xy_vals: list[float] = []
    target_step_xy_counter: Counter = Counter()

    # two-class selector metrics
    ideal_case_type_counter: Counter = Counter()
    reach_gap_vals: list[float] = []
    m_reach_vals: list[float] = []
    j_sfdp_vals: list[float] = []
    failed_window_ratio_vals: list[float] = []

    for tr in trajectories:
        meta = tr.get("meta") or {}
        sg_id = tr.get("start_goal_id") or meta.get("start_goal_id") or ""
        ttype = tr.get("traj_type") or meta.get("traj_type") or "unknown"
        fdp = tr.get("full_dp")
        traj_class = tr.get("traj_class") or meta.get("traj_class") or ""
        case_type = tr.get("case_type") or meta.get("case_type")
        task_map[sg_id].append({
            "traj_type": ttype, "full_dp": fdp,
            "trajectory_id": tr.get("trajectory_id"),
            "traj_class": traj_class,
        })
        if case_type:
            ideal_case_type_counter[case_type] += 1
        tsxy = meta.get("target_step_xy")
        if tsxy is not None:
            target_step_xy_counter[round(float(tsxy), 4)] += 1
        rg = meta.get("reach_gap")
        if rg is not None:
            reach_gap_vals.append(float(rg))
        mr = meta.get("M_reach")
        if mr is not None:
            m_reach_vals.append(float(mr))
        js = meta.get("J_sFDP")
        if js is not None and math.isfinite(float(js)):
            j_sfdp_vals.append(float(js))
        fwr = meta.get("failed_window_ratio")
        if fwr is not None:
            failed_window_ratio_vals.append(float(fwr))
        if fdp:
            ttype_fdp_total[ttype] += 1
            if fdp.get("success"):
                ttype_fdp_ok[ttype] += 1
                success_trajectory_count += 1
            else:
                failure_trajectory_count += 1

        if traj_class:
            ttype_class_count[ttype][traj_class] += 1
            if traj_class == "repairable_failure":
                repairable_failure_count += 1
            elif traj_class == "broken_failure":
                broken_failure_count += 1

        mxy = meta.get("max_step_xy")
        if mxy is not None:
            max_step_xy_vals.append(float(mxy))
        dxy = meta.get("max_delta_step_xy")
        if dxy is not None:
            max_delta_step_xy_vals.append(float(dxy))

    n_tasks = len(task_map)
    traj_counts = [len(v) for v in task_map.values()]

    # Task-level: count repairable tasks (has success + repairable)
    mixed_task_count = 0
    repairable_task_count = 0
    zero_success_task_count = 0
    all_success_task_count = 0
    best_success_per_task: list[int] = []
    if has_fdp:
        for entries in task_map.values():
            fdp_results = [e["full_dp"]["success"] for e in entries if e.get("full_dp")]
            if not fdp_results:
                continue
            n_suc = sum(fdp_results)
            n_fail = len(fdp_results) - n_suc
            if all(fdp_results):
                all_success_task_count += 1
            elif n_suc == 0:
                zero_success_task_count += 1
            else:
                mixed_task_count += 1
            best_success_per_task.append(1 if any(fdp_results) else 0)
    else:
        for entries in task_map.values():
            has_success = any(e.get("traj_class") == "full_dp_success" for e in entries)
            has_repairable = any(e.get("traj_class") == "repairable_failure" for e in entries)
            best_success_per_task.append(1 if has_success else 0)
            if has_success and has_repairable:
                repairable_task_count += 1

    if has_fdp:
        for entries in task_map.values():
            has_success = any(e.get("full_dp") and e["full_dp"].get("success") for e in entries)
            has_repairable = any(e.get("traj_class") == "repairable_failure" for e in entries)
            if has_success and has_repairable:
                repairable_task_count += 1

    ttype_success_rate = {}
    for tt, tot in ttype_fdp_total.items():
        ttype_success_rate[tt] = round(ttype_fdp_ok[tt] / tot, 4) if tot > 0 else None

    result: dict = {
        "n_tasks": n_tasks,
        "traj_per_task_mean": round(sum(traj_counts) / max(n_tasks, 1), 2),
        "traj_per_task_min": min(traj_counts) if traj_counts else 0,
        "traj_per_task_max": max(traj_counts) if traj_counts else 0,
        "traj_types_present": sorted(ttype_fdp_total.keys()) if ttype_fdp_total else [],
        "full_dp_available": has_fdp,
    }
    if has_fdp:
        result.update({
            "mixed_task_count": mixed_task_count,
            "zero_success_task_count": zero_success_task_count,
            "all_success_task_count": all_success_task_count,
            "repairable_task_count": repairable_task_count,
            "task_any_success_rate": round(sum(best_success_per_task) / max(len(best_success_per_task), 1), 4),
            "full_dp_success_rate_by_traj_type": ttype_success_rate,
            "full_dp_success_count": success_trajectory_count,
            "repairable_failure_count": repairable_failure_count,
            "broken_failure_count": broken_failure_count,
            "failure_trajectory_count": failure_trajectory_count,
        })
    if ttype_class_count:
        result["class_count_by_traj_type"] = {
            tt: dict(cnt) for tt, cnt in ttype_class_count.items()
        }

    # EBM postprocess stats
    if max_step_xy_vals:
        result["max_step_xy_mean"] = round(sum(max_step_xy_vals) / len(max_step_xy_vals), 6)
        result["max_step_xy_max"] = round(max(max_step_xy_vals), 6)
    if max_delta_step_xy_vals:
        result["max_delta_step_xy_mean"] = round(sum(max_delta_step_xy_vals) / len(max_delta_step_xy_vals), 6)
        result["max_delta_step_xy_max"] = round(max(max_delta_step_xy_vals), 6)

    # two-class selector stats
    if ideal_case_type_counter:
        result["ideal_filter_case_type_counts"] = dict(ideal_case_type_counter)
        result["ideal_filter_total"] = sum(ideal_case_type_counter.values())
    if target_step_xy_counter:
        result["target_step_xy_counts"] = {
            str(k): v for k, v in sorted(target_step_xy_counter.items())
        }
    if reach_gap_vals:
        result["mean_reach_gap"] = round(sum(reach_gap_vals) / len(reach_gap_vals), 3)
    if m_reach_vals:
        result["mean_M_reach"] = round(sum(m_reach_vals) / len(m_reach_vals), 3)
    if j_sfdp_vals:
        result["mean_J_sFDP"] = round(sum(j_sfdp_vals) / len(j_sfdp_vals), 4)
    if failed_window_ratio_vals:
        result["mean_failed_window_ratio"] = round(
            sum(failed_window_ratio_vals) / len(failed_window_ratio_vals), 4
        )

    # Enrich from blob-level sampling meta (bspline_simple mode)
    for key in (
        "mode", "total_attempts", "rejected_geom", "rejected_dp", "rejected_selector",
        "quota_complete", "selector_quota",
        "bspline_num_control_points", "bspline_degree", "bspline_num_waypoints",
        "density_sweep_enabled", "target_step_xy",
    ):
        if key in blob_meta:
            result[key] = blob_meta[key]

    if result.get("total_attempts") and result.get("ideal_filter_total"):
        result["ideal_accept_rate"] = round(
            result["ideal_filter_total"] / result["total_attempts"], 4
        )

    return {"benchmark": result}


def _hist(values: list[int | float], bins: int = 10) -> dict:
    """生成直方图描述，包含 bin_edges 和 counts。"""
    if not values:
        return {"bin_edges": [], "counts": []}
    lo, hi = min(values), max(values)
    if lo == hi:
        return {"bin_edges": [lo, hi], "counts": [len(values)]}
    width = (hi - lo) / bins
    counts = [0] * bins
    for v in values:
        idx = min(int((v - lo) / width), bins - 1)
        counts[idx] += 1
    edges = [round(lo + i * width, 3) for i in range(bins + 1)]
    return {"bin_edges": edges, "counts": counts}


def print_summary(stats: dict) -> None:
    """终端打印关键数字。"""
    g = stats["global"]
    k = stats["k_star"]
    f = stats["failure"]
    print("=" * 58)
    print("  Trajectory Cache Statistics")
    print("=" * 58)
    print(f"  trajectories     : {g['n_trajectories']}")
    print(f"  grasps           : {g['n_grasps']}")
    print(f"  total samples    : {g['n_samples_total']}")
    print(f"  feasible         : {g['n_feasible']}  ({g['feas_rate']:.1%})")
    print(f"  infeasible       : {g['n_infeasible']}")
    print(f"  traj zero-feas   : {g['n_trajectories_with_zero_feas']}")
    n = stats["n_pos"]
    print(f"  n_pos  mean/med  : {n['mean']} / {n['median']}  [{n['min']}~{n['max']}]")
    if k["n_feasible_samples"] > 0:
        print(f"  K_star mean      : {k['mean']}  max={k['max']}  hist={k['hist']}")
    rc = f["reason_counts"]
    if rc:
        print(f"  failure reasons  : {rc}")
    pg = stats["per_grasp"]
    print(f"  always-infeas grasps: {pg['n_grasps_always_infeasible']}")
    bm = stats.get("benchmark")
    if bm:
        print("-" * 58)
        print("  B-spline Simple Collection (infeasible / feasible)")
        if bm.get("total_attempts") is not None:
            print(f"  total attempts   : {bm['total_attempts']}")
        if bm.get("rejected_geom") is not None:
            print(f"  rej geometry     : {bm['rejected_geom']}")
        if bm.get("rejected_dp") is not None:
            print(f"  rej low pose feas: {bm['rejected_dp']}")
        if bm.get("rejected_selector") is not None:
            print(f"  rej selector     : {bm['rejected_selector']}")
        ict = bm.get("ideal_filter_case_type_counts")
        if ict:
            print(f"  case total       : {bm.get('ideal_filter_total', '?')}")
            for cat, cnt in sorted(ict.items()):
                print(f"    {cat:<30}: {cnt}")
            if bm.get("ideal_accept_rate") is not None:
                print(f"  accept rate      : {bm['ideal_accept_rate']:.3%}")
        sq = bm.get("selector_quota")
        if sq:
            print(f"  quota complete   : {bm.get('quota_complete', False)}")
            print(f"  quota            : {sq}")
        tsx = bm.get("target_step_xy_counts")
        if tsx:
            print(f"  target_step_xy   : {tsx}")
        if bm.get("mean_reach_gap") is not None:
            print(f"  mean reach_gap   : {bm['mean_reach_gap']}")
        if bm.get("mean_M_reach") is not None:
            print(f"  mean M_reach     : {bm['mean_M_reach']}")
        if bm.get("mean_failed_window_ratio") is not None:
            print(f"  mean fwd_ratio   : {bm['mean_failed_window_ratio']}")
        if bm.get("full_dp_available"):
            print(f"  full_dp_success  : {bm.get('full_dp_success_count', '?')}")
            sr = bm.get("full_dp_success_rate_by_traj_type") or {}
            if sr:
                print(f"  fdp success/type : {sr}")
    print("=" * 58)


def compute_and_save_stats(
    cache_path: str | Path,
    stats_out: str | Path | None = None,
    *,
    print_to_terminal: bool = True,
) -> Path:
    """
    从 cache 文件（单文件 .pkl 或 manifest.json）计算统计并写入 *_stats.json。

    Args:
        cache_path: 主 .pkl 路径（或 *_manifest.json）。
        stats_out: 可选；指定输出路径；默认在 cache_path 同目录下生成 <stem>_stats.json。
        print_to_terminal: 是否在 stdout 打印关键统计摘要。

    Returns:
        写入的 stats JSON 路径。
    """
    cp = Path(cache_path).expanduser().resolve()
    trajectories, blob_meta = _collect_trajectories(cp)
    stats = compute_stats(trajectories, blob_meta)
    stats["cache_path"] = str(cp)

    if stats_out is None:
        out = cp.with_name(cp.stem.replace("_manifest", "") + "_stats.json")
    else:
        out = Path(stats_out).expanduser().resolve()

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
        f.write("\n")

    if print_to_terminal:
        print_summary(stats)
        print(f"stats -> {out}")

    return out


def main_cli(argv: list[str] | None = None) -> None:
    import argparse

    p = argparse.ArgumentParser(description="对已有 v2 cache 计算统计信息")
    p.add_argument("--cache", type=str, required=True, help="cache .pkl 或 *_manifest.json 路径")
    p.add_argument("--out", type=str, default=None, help="stats JSON 输出路径（默认与 cache 同目录）")
    args = p.parse_args(argv)
    compute_and_save_stats(args.cache, args.out)


if __name__ == "__main__":
    main_cli()
