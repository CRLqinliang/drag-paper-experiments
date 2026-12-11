"""Preview a few successful Union repairs under the frozen CP knee weights."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import torch

from experiment.pipelines.cli import run_bo_v2 as bo_v2_cli
from experiment.pipelines.cli.run_bo_ic import _build_tasks
from experiment.pipelines.cli.run_ic_compact import (
    _base_cfg_with_scales,
    _load_arm_runtime,
    _load_runner,
    _load_scales,
    _resolve_ckpt,
)
from experiment.protocol_v2.ic_compact import (
    CUT_WINDOW,
    MAX_PATCHES,
    N_CTRL,
    PROTOCOL_TAG,
    pack_task_row,
    prepare_union_task,
    run_union_repair_one,
    weights_from_params_compact,
)
from experiment.protocol_v2.recovery85 import anatomy_dict_for_se2


DEFAULT_KNEE = "experiment/results/paper/bo_ic/ic_repair_compact_v2_raw/knee_provisional.json"
DEFAULT_OUT = "experiment/results/paper/bo_ic/ic_repair_compact_v2_raw/preview_knee_repairs"

_COLOR_INIT = "0.55"
_COLOR_BROKEN = "#d62728"
_COLOR_REPAIRED = "#1f77b4"
_COLOR_START = "k"
_COLOR_GOAL = "0.25"


def _pick_tasks(knee_path: Path, n: int) -> tuple[dict, list[str], list[dict]]:
    knee = json.loads(knee_path.read_text(encoding="utf-8"))
    out_root = knee_path.parent
    s2 = json.loads((out_root / "weight_search" / "stage2_union_results.json").read_text())
    row = next(r for r in s2["results"] if r["config_id"] == knee["config_id"])
    ok = [t for t in row["metrics"]["per_task"] if t.get("raw_recovery")]
    ok_sorted = sorted(
        ok,
        key=lambda t: (
            0 if t.get("clean_recovery") else 1,
            float(t["j_shgdp"]),
            float(t["j_dev"]),
        ),
    )
    clean = [t for t in ok_sorted if t.get("clean_recovery")]
    dirty = [t for t in ok_sorted if not t.get("clean_recovery")]
    chosen = clean[: max(1, n - 1)]
    if dirty and len(chosen) < n:
        chosen.append(dirty[0])
    while len(chosen) < n and len(chosen) < len(ok_sorted):
        for t in ok_sorted:
            if t not in chosen:
                chosen.append(t)
            if len(chosen) >= n:
                break
    return knee, [t["task_id"] for t in chosen], chosen


def _broken_edge_mask(n_wp: int, anatomy: dict | None) -> np.ndarray:
    """True if the edge between waypoint i and i+1 is broken / in a broken region."""
    mask = np.zeros(max(n_wp - 1, 0), dtype=bool)
    if not anatomy or n_wp < 2:
        return mask
    for s in anatomy.get("broken_segments") or ():
        i = int(s)
        if 0 <= i < n_wp - 1:
            mask[i] = True
    # Also paint edges adjacent to broken waypoints.
    for w in anatomy.get("broken_waypoints") or ():
        i = int(w)
        if 0 <= i - 1 < n_wp - 1:
            mask[i - 1] = True
        if 0 <= i < n_wp - 1:
            mask[i] = True
    for r in anatomy.get("regions") or ():
        lo = int(r.get("waypoint_lo", 0))
        hi = int(r.get("waypoint_hi", lo))
        for i in range(max(lo, 0), min(hi, n_wp - 1)):
            mask[i] = True
    return mask


def _heading_arrows(ax, se2: np.ndarray, *, color: str, scale: float, n: int = 8) -> None:
    se2 = np.asarray(se2, dtype=np.float64)
    if se2.shape[0] < 2:
        return
    indices = np.unique(np.linspace(0, len(se2) - 1, n).astype(int))
    points = se2[indices]
    ax.quiver(
        points[:, 0],
        points[:, 1],
        np.cos(points[:, 2]) * scale,
        np.sin(points[:, 2]) * scale,
        angles="xy",
        scale_units="xy",
        scale=1.0,
        width=0.008,
        headwidth=3.2,
        headlength=4.0,
        color=color,
        alpha=0.95,
        zorder=7,
    )


def _plot_polyline_segments(ax, xy: np.ndarray, edge_mask: np.ndarray, *, color, lw, zorder, label=None):
    """Draw polyline edges; only edges where edge_mask is True (or all if mask empty)."""
    labeled = False
    for i in range(xy.shape[0] - 1):
        if edge_mask.size and not bool(edge_mask[i]):
            continue
        ax.plot(
            xy[i : i + 2, 0], xy[i : i + 2, 1],
            "-", color=color, lw=lw, zorder=zorder,
            label=(label if not labeled else None),
        )
        labeled = True


def _plot_one(
    ax,
    init_se2,
    sel_se2,
    anatomy: dict | None,
    title: str,
    *,
    arrow_scale: float,
    show_labels: bool = False,
) -> list:
    """Draw one panel; returns legend handles used on this axes."""
    ini = np.asarray(init_se2, dtype=np.float64)
    xy = ini[:, :2]
    broken = _broken_edge_mask(ini.shape[0], anatomy)
    ok = ~broken if broken.size else np.ones(max(ini.shape[0] - 1, 0), dtype=bool)

    # Initial feasible (non-broken) parts in gray.
    _plot_polyline_segments(
        ax, xy, ok, color=_COLOR_INIT, lw=1.7, zorder=2,
        label="initial (ok)" if show_labels else None,
    )
    # Broken parts in red.
    if broken.any():
        _plot_polyline_segments(
            ax, xy, broken, color=_COLOR_BROKEN, lw=2.4, zorder=3,
            label="initial (broken)" if show_labels else None,
        )
        bw = [int(w) for w in (anatomy or {}).get("broken_waypoints") or () if 0 <= int(w) < len(xy)]
        if bw:
            ax.scatter(
                xy[bw, 0], xy[bw, 1], c=_COLOR_BROKEN, s=18, zorder=4,
                label="broken waypoint" if show_labels else None,
            )

    h_start = ax.scatter(
        xy[0, 0], xy[0, 1], c=_COLOR_START, s=32, zorder=6,
        label="start" if show_labels else None,
    )
    h_goal = ax.scatter(
        xy[-1, 0], xy[-1, 1], c=_COLOR_GOAL, s=32, marker="s", zorder=6,
        label="goal" if show_labels else None,
    )

    if sel_se2 is not None:
        sel = np.asarray(sel_se2, dtype=np.float64)
        ax.plot(
            sel[:, 0], sel[:, 1], "-", color=_COLOR_REPAIRED, lw=2.2, zorder=5,
            label="repaired" if show_labels else None,
        )
        _heading_arrows(ax, sel, color=_COLOR_REPAIRED, scale=arrow_scale)

    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.set_title(title, fontsize=9)
    return []


def _legend_handles() -> list:
    return [
        Line2D([0], [0], color=_COLOR_INIT, lw=1.8, label="initial (ok)"),
        Line2D([0], [0], color=_COLOR_BROKEN, lw=2.4, label="initial (broken)"),
        Line2D([0], [0], color=_COLOR_REPAIRED, lw=2.2, label="repaired"),
        Line2D([0], [0], color=_COLOR_REPAIRED, lw=0, marker=r"$\rightarrow$",
               markersize=12, label=r"repaired $\theta$"),
        Line2D([0], [0], color=_COLOR_START, lw=0, marker="o", markersize=7, label="start"),
        Line2D([0], [0], color=_COLOR_GOAL, lw=0, marker="s", markersize=7, label="goal"),
    ]


def _apply_equal_panel_limits(axes, panels_xy: list[np.ndarray], pad_frac: float = 0.12) -> float:
    """Same square data window side for every panel + identical physical box aspect."""
    sides = []
    centers = []
    for xy in panels_xy:
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        lo = xy.min(axis=0)
        hi = xy.max(axis=0)
        span = float(np.max(hi - lo))
        if span < 1e-9:
            span = 1e-3
        sides.append(span)
        centers.append(0.5 * (lo + hi))
    side = max(sides) * (1.0 + pad_frac)
    half = 0.5 * side
    for ax, c in zip(axes, centers):
        ax.set_xlim(c[0] - half, c[0] + half)
        ax.set_ylim(c[1] - half, c[1] + half)
        ax.set_aspect("equal", adjustable="box")
        # Keep every axes box a square so subplot physical sizes match.
        ax.set_box_aspect(1)
    return side


def _save_figures(
    *,
    fig_dir: Path,
    knee: dict,
    params: dict,
    plot_rows: list[tuple],
) -> Path:
    """plot_rows: list of (tid, init_se2, sel_se2, metrics_row, anatomy)."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    n = len(plot_rows)
    panels_xy = []
    for _, ini, sel, _, _ in plot_rows:
        xy = [np.asarray(ini)[:, :2]]
        if sel is not None:
            xy.append(np.asarray(sel)[:, :2])
        panels_xy.append(np.vstack(xy))

    # Shared arrow scale from global panel side.
    tmp_side = max(float(np.max(xy.max(0) - xy.min(0))) for xy in panels_xy)
    arrow_scale = 0.045 * max(tmp_side, 1e-3)

    # Per-task figures (also equal square limits within each figure).
    for tid, ini, sel, row, anat in plot_rows:
        fig, ax = plt.subplots(figsize=(4.2, 4.2))
        title = (
            f"{tid}\nraw={row['raw_recovery']} clean={row['clean_recovery']} SI={row['self_intersects']}\n"
            f"J={row['j_shgdp'] if np.isfinite(row['j_shgdp']) else float('nan'):.1f}  "
            f"D={row['j_dev'] if np.isfinite(row['j_dev']) else float('nan'):.3f}"
        )
        _plot_one(ax, ini, sel, anat, title, arrow_scale=arrow_scale)
        xy = [np.asarray(ini)[:, :2]]
        if sel is not None:
            xy.append(np.asarray(sel)[:, :2])
        _apply_equal_panel_limits([ax], [np.vstack(xy)])
        fig.legend(
            handles=_legend_handles(), loc="lower center", ncol=3,
            fontsize=8, frameon=True, bbox_to_anchor=(0.5, -0.02),
        )
        fig.tight_layout(rect=(0, 0.10, 1, 1))
        fig.savefig(fig_dir / f"{tid}.png", dpi=180, bbox_inches="tight")
        fig.savefig(fig_dir / f"{tid}.pdf", bbox_inches="tight")
        plt.close(fig)

    # Grid figure: identical square panels + shared outside legend.
    panel = 3.5
    fig_w = panel * n + 0.6
    fig_h = panel + 1.35  # room for title + outside legend
    fig, axes = plt.subplots(
        1, n, figsize=(fig_w, fig_h), squeeze=False,
        gridspec_kw={"wspace": 0.22},
    )
    ax_list = list(axes[0])
    for ax, (tid, ini, sel, row, anat) in zip(ax_list, plot_rows):
        short = tid if len(tid) <= 22 else tid[:19] + "..."
        title = (
            f"{short}\n"
            f"{'pass' if row['raw_recovery'] else 'fail'}"
            f"{'' if row['clean_recovery'] else '+SI'}  "
            f"J={row['j_shgdp'] if np.isfinite(row['j_shgdp']) else float('nan'):.0f} "
            f"D={row['j_dev'] if np.isfinite(row['j_dev']) else float('nan'):.2f}"
        )
        _plot_one(ax, ini, sel, anat, title, arrow_scale=arrow_scale)
    _apply_equal_panel_limits(ax_list, panels_xy)
    fig.suptitle(
        f"IC knee preview ({knee['config_id']}): "
        f"λ=({params['lambda_sdp']},{params['lambda_pos']},{params['lambda_dev']},"
        f"{params['lambda_cmp']}), σ={params['noise_std']}",
        fontsize=11,
        y=0.98,
    )
    fig.subplots_adjust(left=0.04, right=0.99, top=0.86, bottom=0.18, wspace=0.22)
    fig.legend(
        handles=_legend_handles(),
        loc="upper center",
        ncol=6,
        fontsize=9,
        frameon=True,
        bbox_to_anchor=(0.5, 0.08),
        borderaxespad=0.0,
    )
    grid_png = fig_dir / "preview_grid.png"
    # Do not use bbox_inches='tight' here — it can rescale panels unevenly.
    fig.savefig(grid_png, dpi=180)
    fig.savefig(fig_dir / "preview_grid.pdf")
    plt.close(fig)
    return grid_png


def _anatomy_for_initial(task, cfg, runner, fa_rt, h_e, t_e, init_se2) -> dict:
    work = prepare_union_task(
        task, cfg,
        robot=runner.robot, obj_cmodel=runner.obj_cmodel,
        fa_rt=fa_rt, gf_cpu=runner.gf_cpu, h_e=h_e, t_e=t_e, n_ctrl=N_CTRL,
    )
    cfg_n = replace_n_ctrl(cfg)
    return anatomy_dict_for_se2(
        work, np.asarray(init_se2, dtype=np.float64), cfg_n,
        runner.robot, runner.obj_cmodel,
    )


def replace_n_ctrl(cfg):
    from dataclasses import replace
    return replace(cfg, n_ctrl=N_CTRL)


def _replot_from_saved(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    fig_dir = out_dir / "figures"
    manifest_path = out_dir / "manifest.json"
    if not manifest_path.exists():
        raise SystemExit(f"missing {manifest_path}; run without --replot first")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    knee = {
        "config_id": manifest["knee_config_id"],
        "winner_arm_id": manifest["winner_arm_id"],
        "best_params": manifest["params"],
    }
    params = dict(manifest["params"])
    arm_id = str(manifest["winner_arm_id"])
    task_ids = list(manifest["task_ids"])

    ns = argparse.Namespace(
        base_config=args.base_config,
        device=args.device,
        family_aware_checkpoint=args.family_aware_checkpoint,
        grasp_only_checkpoint=args.grasp_only_checkpoint,
        cache=args.cache,
        bo_dir=args.bo_dir,
    )
    runner, fa_h_e, fa_t_e, _ = _load_runner(ns)
    scales, bo_scales = _load_scales(Path(args.bo_dir))
    cfg = _base_cfg_with_scales(runner, scales, bo_scales)
    tasks = _build_tasks(runner, task_ids, fa_h_e, fa_t_e, cfg)
    grasp_ckpt = _resolve_ckpt(args.grasp_only_checkpoint)
    fa_rt, h_e, t_e = _load_arm_runtime(
        arm_id, runner=runner, fa_h_e=fa_h_e, fa_t_e=fa_t_e, grasp_ckpt=grasp_ckpt,
    )

    plot_rows = []
    for task, tid in zip(tasks, task_ids):
        npz_path = out_dir / f"{tid}.npz"
        json_path = out_dir / f"{tid}.json"
        if npz_path.exists():
            data = np.load(npz_path)
            ini = np.asarray(data["initial_se2"])
            sel = np.asarray(data["selected_se2"])
            if sel.size == 0:
                sel = None
        else:
            blob = json.loads(json_path.read_text(encoding="utf-8"))
            ini = np.asarray(blob["initial_se2"])
            sel = None if blob.get("selected_se2") is None else np.asarray(blob["selected_se2"])
        blob = json.loads(json_path.read_text(encoding="utf-8"))
        metrics = blob["metrics"]
        saved = blob.get("initial_anatomy") or {}
        if saved.get("broken_waypoints") is not None or saved.get("broken_segments") is not None:
            print(f"[replot] reuse saved anatomy {tid}", flush=True)
            anat = saved
        else:
            print(f"[replot] anatomy {tid}", flush=True)
            anat = _anatomy_for_initial(task, cfg, runner, fa_rt, h_e, t_e, ini)
            blob["initial_anatomy"] = {
                "broken_waypoints": list(anat.get("broken_waypoints") or []),
                "broken_segments": list(anat.get("broken_segments") or []),
                "n_regions": anat.get("n_regions"),
                "hard_pass": anat.get("hard_pass") or anat.get("regions_hard_pass"),
            }
            json_path.write_text(json.dumps(blob, indent=2) + "\n", encoding="utf-8")
        plot_rows.append((tid, ini, sel, metrics, anat))

    grid_png = _save_figures(fig_dir=fig_dir, knee=knee, params=params, plot_rows=plot_rows)
    print(f"[replot] wrote {grid_png}", flush=True)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--knee_json", default=DEFAULT_KNEE)
    p.add_argument("--out_dir", default=DEFAULT_OUT)
    p.add_argument("--n_tasks", type=int, default=5)
    p.add_argument("--device", default="cuda")
    p.add_argument("--bo_dir", default="experiment/results/paper/bo_ic")
    p.add_argument("--base_config", default="experiment/pipelines/pipeline_configs/core_exp.example.json")
    p.add_argument("--family_aware_checkpoint", default="family_aware_ebm/checkpoints/family_aware_ebm/best.pt")
    p.add_argument("--grasp_only_checkpoint", default="family_aware_ebm/checkpoints/grasp_only_ebm/best.pt")
    p.add_argument("--cache", default=bo_v2_cli._DEFAULT_CACHE)
    p.add_argument("--seed_base", type=int, default=0)
    p.add_argument("--replot", action="store_true", help="Replot from saved npz/json (no Langevin)")
    args = p.parse_args(argv)

    if args.replot:
        return _replot_from_saved(args)

    knee_path = Path(args.knee_json)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    knee, task_ids, stage2_rows = _pick_tasks(knee_path, int(args.n_tasks))
    params = dict(knee["best_params"])
    arm_id = str(knee["winner_arm_id"])
    print(f"[preview] knee={knee['config_id']} arm={arm_id} params={params}", flush=True)
    print(f"[preview] tasks={task_ids}", flush=True)

    ns = argparse.Namespace(
        base_config=args.base_config,
        device=args.device,
        family_aware_checkpoint=args.family_aware_checkpoint,
        grasp_only_checkpoint=args.grasp_only_checkpoint,
        cache=args.cache,
        bo_dir=args.bo_dir,
    )
    runner, fa_h_e, fa_t_e, _ = _load_runner(ns)
    scales, bo_scales = _load_scales(Path(args.bo_dir))
    cfg = _base_cfg_with_scales(runner, scales, bo_scales)
    tasks = _build_tasks(runner, task_ids, fa_h_e, fa_t_e, cfg)
    grasp_ckpt = _resolve_ckpt(args.grasp_only_checkpoint)
    fa_rt, h_e, t_e = _load_arm_runtime(
        arm_id, runner=runner, fa_h_e=fa_h_e, fa_t_e=fa_t_e, grasp_ckpt=grasp_ckpt,
    )
    weights, noise, lr = weights_from_params_compact(params)

    results = []
    plot_rows = []
    for task in tasks:
        tid = str(task.task_id)
        print(f"[preview] START {tid}", flush=True)
        t0 = time.perf_counter()
        res = run_union_repair_one(
            task, cfg,
            robot=runner.robot, obj_cmodel=runner.obj_cmodel,
            fa_rt=fa_rt, gf_cpu=runner.gf_cpu, h_e=h_e, t_e=t_e,
            weights=weights, noise_std=noise, lr=lr,
            seed_base=int(args.seed_base),
            n_ctrl=N_CTRL, cut_window=CUT_WINDOW, max_patches=MAX_PATCHES,
        )
        row = pack_task_row(res)
        row["elapsed_sec_wall"] = float(time.perf_counter() - t0)
        init_se2 = None if res.initial_se2 is None else np.asarray(res.initial_se2)
        sel_se2 = None if res.selected_se2 is None else np.asarray(res.selected_se2)
        anat = dict(res.initial_anatomy or {})
        blob = {
            "task_id": tid,
            "metrics": row,
            "initial_se2": None if init_se2 is None else init_se2.tolist(),
            "selected_se2": None if sel_se2 is None else sel_se2.tolist(),
            "n_patches_run": int(res.n_patches_run),
            "initial_anatomy": {
                "broken_waypoints": list(anat.get("broken_waypoints") or []),
                "broken_segments": list(anat.get("broken_segments") or []),
                "n_regions": anat.get("n_regions"),
                "hard_pass": anat.get("hard_pass") or anat.get("regions_hard_pass"),
            },
        }
        (out_dir / f"{tid}.json").write_text(json.dumps(blob, indent=2) + "\n", encoding="utf-8")
        if init_se2 is not None:
            np.savez_compressed(
                out_dir / f"{tid}.npz",
                initial_se2=init_se2,
                selected_se2=sel_se2 if sel_se2 is not None else np.zeros((0, 3)),
            )
        results.append(blob)
        plot_rows.append((tid, init_se2, sel_se2, row, anat))
        print(
            f"[preview] DONE {tid} raw={row['raw_recovery']} clean={row['clean_recovery']} "
            f"SI={row['self_intersects']} J={row['j_shgdp']} D={row['j_dev']} "
            f"broken_seg={len(anat.get('broken_segments') or [])} t={row['elapsed_sec']:.1f}s",
            flush=True,
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    grid_png = _save_figures(fig_dir=fig_dir, knee=knee, params=params, plot_rows=plot_rows)

    manifest = {
        "protocol_tag": PROTOCOL_TAG,
        "knee_config_id": knee["config_id"],
        "winner_arm_id": arm_id,
        "params": params,
        "task_ids": task_ids,
        "stage2_reference": [
            {
                "task_id": t["task_id"],
                "j_shgdp": t["j_shgdp"],
                "j_dev": t["j_dev"],
                "clean_recovery": t["clean_recovery"],
                "self_intersects": t["self_intersects"],
            }
            for t in stage2_rows
        ],
        "rerun": [
            {
                "task_id": r["task_id"],
                "raw_recovery": r["metrics"]["raw_recovery"],
                "clean_recovery": r["metrics"]["clean_recovery"],
                "self_intersects": r["metrics"]["self_intersects"],
                "j_shgdp": r["metrics"]["j_shgdp"],
                "j_dev": r["metrics"]["j_dev"],
                "elapsed_sec": r["metrics"]["elapsed_sec"],
                "broken_waypoints": r.get("initial_anatomy", {}).get("broken_waypoints"),
                "broken_segments": r.get("initial_anatomy", {}).get("broken_segments"),
            }
            for r in results
        ],
        "figures": {
            "grid": str(grid_png),
            "per_task": [str(fig_dir / f"{tid}.png") for tid in task_ids],
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest["rerun"], indent=2), flush=True)
    print(f"[preview] wrote {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
