"""Qualitative Exp.2 figure (protocol_v2): same trajectories under Preserve vs Connectivity.

Uses frozen per-case BO weights from ``preset_weights_v2.json`` / ``*_best.json``.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from experiment.lib.core.config import load_experiment_config
from experiment.pipelines.experiments.bo_common import BORunner
from experiment.pipelines.experiments.repair_common import trajectory_row_to_trajectory
from experiment.protocol_v2.bo_weights import load_all_case_presets
from experiment.protocol_v2.exp2_v2 import ids_for_split, preference_for_case
from experiment.protocol_v2.proposal import ComponentScales
from experiment.protocol_v2.repair_v2 import RepairConfig, repair_trajectory_v2
from experiment.pipelines.cli.run_exp2_v2 import _base_repair_cfg, _load_runner, _task_loader

_DEFAULT_CACHE = "experiment/trajectory_cache/data/bspline_near_infeasible_full_bottle_57.pkl"


def _default_qual_ids(
    trs_by_id: dict, presets: dict, n_each: int, seed: int,
) -> dict[str, list[str]]:
    def held_out(want_feasible: bool, cases: tuple[str, str]) -> list[str]:
        excluded = {
            tid
            for case in cases
            for tid in presets[case].get("calibration_task_ids", [])
        }
        pool = ids_for_split(trs_by_id, want_feasible)
        random.Random(seed).shuffle(pool)
        return [tid for tid in pool if tid not in excluded][:n_each]

    return {
        "feasible": held_out(True, ("feasible_preserve", "feasible_connectivity")),
        "infeasible": held_out(False, ("infeasible_preserve", "infeasible_connectivity")),
    }


def _plot_pair(
    rows: list[tuple[str, np.ndarray, np.ndarray | None, np.ndarray | None]],
    out_path: Path,
    *,
    title: str,
) -> None:
    n = len(rows)
    fig, axes = plt.subplots(n, 3, figsize=(12, 3.2 * n), squeeze=False)
    for i, (tid, ini, pres, conn) in enumerate(rows):
        for j, (se2, label) in enumerate(
            ((ini, "initial"), (pres, "preserve"), (conn, "connectivity"))
        ):
            ax = axes[i, j]
            if se2 is None:
                ax.set_title(f"{label}\n(failed)")
                ax.axis("off")
                continue
            ax.plot(se2[:, 0], se2[:, 1], "-o", ms=2, lw=1.2)
            ax.set_aspect("equal", adjustable="box")
            ax.grid(True, ls=":", alpha=0.4)
            short = tid if len(tid) <= 28 else tid[:25] + "..."
            ax.set_title(f"{short}\n{label}")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _run_case_pair(
    runner: BORunner,
    h_e: float,
    t_e: float,
    base_cfg: RepairConfig,
    presets: dict,
    tid: str,
    *,
    preserve_case: str,
    connectivity_case: str,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    from dataclasses import replace

    grasp_by_id, grasp_ids, initial_se2, pos0, rot0 = _task_loader(runner, tid)
    ini = None
    pres = None
    conn = None
    for label, case in (("preserve", preserve_case), ("connectivity", connectivity_case)):
        preset = presets[case]
        scales_blob = preset.get("component_scales")
        cfg = replace(
            base_cfg,
            weights=preset["weights"],
            noise_std=preset["noise_std"],
            lr=preset["lr"],
            scales=ComponentScales(**scales_blob) if scales_blob is not None else None,
            r_theta=preset["r_theta"],
            apply_fp_projection=False,
            opt_scale_xy=preset["opt_scale_xy"],
            opt_scale_theta=preset["opt_scale_theta"],
            init_perturb_std=preset["init_perturb_std"],
        )
        out = repair_trajectory_v2(
            runner.robot, runner.obj_cmodel, grasp_by_id, grasp_ids, initial_se2,
            pos0, rot0, runner.fa_rt, runner.gf_cpu, h_e, t_e,
            preference_for_case(case), cfg,
        )
        if ini is None:
            ini = out.initial_se2
        if label == "preserve":
            pres = out.selected_se2
        else:
            conn = out.selected_se2
    return ini, pres, conn


def main() -> None:
    p = argparse.ArgumentParser(description="Qualitative preserve vs connectivity (protocol_v2)")
    p.add_argument("--base_config", required=True)
    p.add_argument("--cache", default=_DEFAULT_CACHE)
    p.add_argument("--family_aware_checkpoint", default=None)
    p.add_argument("--bo_dir", default="experiment/results/paper/bo_v4_dbs")
    p.add_argument("--out_dir", default="experiment/results/paper/exp2_v2/figures")
    p.add_argument("--ids_json", default=None, help="JSON with feasible/infeasible id lists")
    p.add_argument("--n_each", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--S", type=int, default=10)
    p.add_argument("--K", type=int, default=5)
    p.add_argument("--opt_steps", type=int, default=10)
    p.add_argument("--device", default=None)
    args = p.parse_args()

    class _A:
        pass

    ns = _A()
    for k, v in vars(args).items():
        setattr(ns, k, v)

    runner, h_e, t_e = _load_runner(ns)
    presets = load_all_case_presets(Path(args.bo_dir))
    base_cfg = _base_repair_cfg(runner, ns)

    if args.ids_json and Path(args.ids_json).exists():
        qual = json.loads(Path(args.ids_json).read_text(encoding="utf-8"))
    else:
        qual = _default_qual_ids(runner.trs_by_id, presets, args.n_each, args.seed)

    out_dir = Path(args.out_dir)
    feas_rows = []
    for tid in qual.get("feasible", [])[: args.n_each]:
        ini, pres, conn = _run_case_pair(
            runner, h_e, t_e, base_cfg, presets, tid,
            preserve_case="feasible_preserve",
            connectivity_case="feasible_connectivity",
        )
        feas_rows.append((tid, ini, pres, conn))

    inf_rows = []
    for tid in qual.get("infeasible", [])[: args.n_each]:
        ini, pres, conn = _run_case_pair(
            runner, h_e, t_e, base_cfg, presets, tid,
            preserve_case="infeasible_preserve",
            connectivity_case="infeasible_connectivity",
        )
        inf_rows.append((tid, ini, pres, conn))

    _plot_pair(feas_rows, out_dir / "qualitative_feasible.png", title="Quasi-feasible: Preserve vs Connectivity")
    _plot_pair(inf_rows, out_dir / "qualitative_infeasible.png", title="Quasi-infeasible: Preserve vs Connectivity")
    (out_dir / "qualitative_ids.json").write_text(json.dumps(qual, indent=2) + "\n", encoding="utf-8")
    print(f"[run_qualitative_v2] wrote {out_dir / 'qualitative_feasible.png'}")
    print(f"[run_qualitative_v2] wrote {out_dir / 'qualitative_infeasible.png'}")


if __name__ == "__main__":
    main()
