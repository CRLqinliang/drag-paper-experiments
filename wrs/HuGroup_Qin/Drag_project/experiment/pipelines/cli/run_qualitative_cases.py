"""Qualitative four-case figure: same trajectories under preserve vs connectivity.

Uses BO anchor weights from ``preset_weights.json`` (4 independent studies).
Fixed 5 feasible + 5 infeasible trajectory ids (``qualitative_ids.json`` or
first 5 from ``eval_set.json``).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiment.lib.core.config import load_experiment_config
from experiment.pipelines.experiments.bo_common import BORunner, weights_for_method
from experiment.pipelines.experiments.dataset_utils import (
    dataset_paths,
    load_qualitative_ids,
    require_cache_intersection,
    resolve_dataset_dir,
)
from experiment.pipelines.experiments.repair_viz_common import (
    draw_before_after,
    run_geometry,
    short_tid,
    status_label,
)

_DEFAULT_CACHE = (
    "experiment/trajectory_cache/data/bspline_near_infeasible_full_bottle_57.pkl"
)


def _save_cross_preset_grid(
    rows: list[tuple[dict, dict, dict]],
    out_path: Path,
    *,
    case_type: str,
    suptitle: str,
) -> None:
    n = len(rows)
    if n == 0:
        return
    fig, axes = plt.subplots(n, 3, figsize=(14, 3.8 * n), squeeze=False)
    for i, (before, pres, conn) in enumerate(rows):
        tid = before["tid"]
        title_base = short_tid(tid)
        draw_before_after(
            axes[i, 0], before["se2_before"], before["se2_before"],
            before["failed_windows"],
            title=f"{title_base}\ninitial",
            recovered=before["ini_ok"],
            rg_sw_label="before",
        )
        draw_before_after(
            axes[i, 1], pres["se2_before"], pres["se2_after"],
            pres["failed_windows"],
            title=f"preserve [{status_label(pres)}]",
            recovered=pres["recovered"] or pres["improved"],
            rg_sw_label=pres["rg_sw"],
        )
        draw_before_after(
            axes[i, 2], conn["se2_before"], conn["se2_after"],
            conn["failed_windows"],
            title=f"connectivity [{status_label(conn)}]",
            recovered=conn["recovered"] or conn["improved"],
            rg_sw_label=conn["rg_sw"],
        )
    if n == 1:
        axes[0, 0].set_ylabel(case_type, fontsize=10)
    else:
        axes[0, 1].set_title("preserve", fontsize=10)
        axes[0, 2].set_title("connectivity", fontsize=10)
    fig.suptitle(suptitle, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="Qualitative preserve vs connectivity figure")
    p.add_argument("--base_config", type=str, required=True)
    p.add_argument("--precomputed", type=str, default=_DEFAULT_CACHE)
    p.add_argument("--family_aware_checkpoint", type=str, default=None)
    p.add_argument("--dataset_dir", type=str, default=None)
    p.add_argument("--preset_weights_path", type=str, default=None)
    p.add_argument("--out_dir", type=str, default="experiment/results/paper/figures/qualitative_cases")
    p.add_argument("--method", type=str, default="proposed")
    p.add_argument("--n_per_group", type=int, default=5)
    args = p.parse_args()

    ds = resolve_dataset_dir(args.dataset_dir)
    paths = dataset_paths(ds)
    preset_path = args.preset_weights_path
    if not preset_path:
        candidate = paths["root"] / "preset_weights.json"
        if candidate.exists():
            preset_path = str(candidate)
    if not preset_path or not Path(preset_path).exists():
        raise SystemExit(
            "preset_weights.json required (run BO x4 + apply-presets first) "
            "or pass --preset_weights_path"
        )

    cfg = load_experiment_config(str(Path(args.base_config).expanduser().resolve()))
    precomputed = args.precomputed
    if precomputed == _DEFAULT_CACHE:
        cfg_pre = str(getattr(cfg, "exp1_precomputed_path", "") or "").strip()
        if cfg_pre and Path(cfg_pre).exists():
            precomputed = cfg_pre

    runner = BORunner(cfg, precomputed, family_aware_checkpoint=args.family_aware_checkpoint)
    avail = set(runner.all_trajectory_ids())
    qids = load_qualitative_ids(ds, n_per_group=args.n_per_group, avail=avail)
    feas_tids = require_cache_intersection(
        qids["feasible"], avail, label="qualitative/feasible", requested=len(qids["feasible"]),
    )
    infeas_tids = require_cache_intersection(
        qids["infeasible"], avail, label="qualitative/infeasible", requested=len(qids["infeasible"]),
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {"feasible": [], "infeasible": []}

    for case_type, tids in (("feasible", feas_tids), ("infeasible", infeas_tids)):
        w_pres = weights_for_method(
            args.method, preset="preserve", case_type=case_type,
            preset_weights_path=preset_path,
        )
        w_conn = weights_for_method(
            args.method, preset="connectivity", case_type=case_type,
            preset_weights_path=preset_path,
        )
        rows: list[tuple[dict, dict, dict]] = []
        for i, tid in enumerate(tids, 1):
            print(f"[qual] {case_type} ({i}/{len(tids)}) {tid}", flush=True)
            g_before = run_geometry(runner, tid, w_pres, args.method)
            g_pres = run_geometry(runner, tid, w_pres, args.method)
            g_conn = run_geometry(runner, tid, w_conn, args.method)
            rows.append((g_before, g_pres, g_conn))
            manifest[case_type].append({
                "tid": tid,
                "preserve": {"status": status_label(g_pres), "rg_sw": g_pres["rg_sw"]},
                "connectivity": {"status": status_label(g_conn), "rg_sw": g_conn["rg_sw"]},
            })

        _save_cross_preset_grid(
            rows,
            out_dir / f"qualitative_{case_type}.png",
            case_type=case_type,
            suptitle=f"{case_type}: same trajectories — preserve vs connectivity (BO anchors)",
        )

    with open(out_dir / "qualitative_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"[qual] done -> {out_dir}")


if __name__ == "__main__":
    main()
