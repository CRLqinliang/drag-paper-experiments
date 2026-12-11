"""HG-DP failure anatomy + offline difficulty grouping for IC recovery.

Modes:
  - ``run``: live forward-reach anatomy on the frozen 30-task initials
  - ``group``: combine anatomy JSON with bridge/boundary diagnostics into
    distance-to-basin proxies and difficulty buckets (strategy only)
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from dataclasses import replace

from experiment.pipelines.cli import run_bo_v2 as bo_v2_cli
from experiment.pipelines.cli.run_bo_ic import _build_tasks
from experiment.pipelines.cli.run_ic_budget_diagnostic import _json_float, _load_common
from experiment.pipelines.cli.run_ic_boundary_diagnostic import DEFAULT_TASK_IDS as PERSISTENT_EMPTY
from experiment.protocol_v2.hgdp_diagnostics import hgdp_failure_anatomy
from experiment.protocol_v2.repair_v2 import PROTOCOL_VERSION, verify_se2_with_inputs


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base_config", required=True)
    p.add_argument("--cache", default=bo_v2_cli._DEFAULT_CACHE)
    p.add_argument("--family_aware_checkpoint", default=None)
    p.add_argument("--bo_dir", required=True)
    p.add_argument("--out_dir", default=None)
    p.add_argument("--device", default=None)
    p.add_argument(
        "--condition",
        required=True,
        choices=("run", "group"),
    )
    p.add_argument("--task_ids", nargs="*", default=None)
    p.add_argument(
        "--bridge_dir",
        default=None,
        help="Defaults to <bo_dir>/bridge_diagnostic",
    )
    p.add_argument(
        "--boundary_dir",
        default=None,
        help="Defaults to <bo_dir>/boundary_diagnostic",
    )
    p.add_argument(
        "--anatomy_json",
        default=None,
        help="For group: path to initials_anatomy.json (default: out_dir)",
    )
    return p


def _run(args: argparse.Namespace, out_dir: Path) -> int:
    cal = json.loads((Path(args.bo_dir) / "calibration.json").read_text(encoding="utf-8"))
    task_ids = list(args.task_ids) if args.task_ids else list(cal["task_ids"])
    args.task_ids = task_ids

    (
        runner, h_e, t_e, base_cfg, scales, selection_scales,
        params, weights, knee_noise, knee_lr,
    ) = _load_common(args)
    cfg = replace(
        base_cfg,
        scales=scales,
        selection_scales=selection_scales,
        weights=weights,
        noise_std=float(knee_noise),
        lr=float(knee_lr),
        verify_topk=True,
    )
    tasks = _build_tasks(runner, task_ids, h_e, t_e, cfg)
    rows: list[dict[str, Any]] = []
    cut_counts: Counter[str] = Counter()
    for task in tasks:
        hres, inputs = verify_se2_with_inputs(
            runner.robot, runner.obj_cmodel, task.grasp_by_id, task.grasp_ids,
            task.context.resampled0.se2, task.pos0, task.rot0,
            task.context.mode_index, cfg,
        )
        anat = hgdp_failure_anatomy(inputs.valid, inputs.drag_valid)
        assert anat.hard_pass == bool(hres.hard_pass), (
            f"{task.task_id}: anatomy hard_pass mismatch"
        )
        cut_counts[anat.cut_kind] += 1
        row = {
            "task_id": task.task_id,
            "source": "initial",
            "hgdp_hard_pass": bool(hres.hard_pass),
            "hgdp_failure_reason": hres.failure_reason,
            "j_shgdp": _json_float(hres.j_shgdp),
            "anatomy": anat.to_dict(),
        }
        rows.append(row)
        print(
            f"[ic_anatomy] {task.task_id} cut={anat.cut_kind} "
            f"first={anat.first_cut_layer} l_max={anat.l_max_fwd} "
            f"gap={anat.reach_gap} hard={anat.hard_pass}",
            flush=True,
        )

    blob = {
        "protocol_version": PROTOCOL_VERSION,
        "source": "initial_trajectories",
        "knee_params": params,
        "task_ids": task_ids,
        "n_tasks": len(rows),
        "cut_kind_counts": dict(cut_counts),
        "persistent_empty_task_ids": list(PERSISTENT_EMPTY),
        "tasks": rows,
    }
    out_path = out_dir / "initials_anatomy.json"
    out_path.write_text(json.dumps(blob, indent=2) + "\n", encoding="utf-8")
    print(f"[ic_anatomy] wrote {out_path}", flush=True)
    return 0


def _load_cell_tasks(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    blob = json.loads(path.read_text(encoding="utf-8"))
    return {row["task_id"]: row for row in blob.get("tasks", [])}


def _min_success_init(task_rows: list[dict[str, Any]]) -> float | None:
    """Smallest init scale among recovered selections; None if never recovered."""
    vals: list[float] = []
    for row in task_rows:
        if not row.get("recovered"):
            continue
        v = row.get("selected_init_perturb_std")
        if v is not None:
            vals.append(float(v))
        # Also inspect hard_pass_by_init for any hard-pass generation.
        by_init = row.get("hard_pass_by_init") or {}
        for k, n in by_init.items():
            if int(n) > 0:
                vals.append(float(k))
    return min(vals) if vals else None


def _min_success_dev(task_rows: list[dict[str, Any]]) -> float | None:
    vals = [
        float(row["selected_j_dev"])
        for row in task_rows
        if row.get("recovered") and row.get("selected_j_dev") is not None
    ]
    return min(vals) if vals else None


def _group(args: argparse.Namespace, out_dir: Path) -> int:
    bo_dir = Path(args.bo_dir)
    bridge_dir = Path(args.bridge_dir) if args.bridge_dir else bo_dir / "bridge_diagnostic"
    boundary_dir = (
        Path(args.boundary_dir) if args.boundary_dir else bo_dir / "boundary_diagnostic"
    )
    anatomy_path = (
        Path(args.anatomy_json) if args.anatomy_json
        else out_dir / "initials_anatomy.json"
    )
    if not anatomy_path.exists():
        raise SystemExit(f"missing anatomy JSON: {anatomy_path} (run --condition run first)")

    anatomy = json.loads(anatomy_path.read_text(encoding="utf-8"))
    anat_by_id = {row["task_id"]: row for row in anatomy["tasks"]}
    cal = json.loads((bo_dir / "calibration.json").read_text(encoding="utf-8"))
    task_ids = list(args.task_ids) if args.task_ids else list(cal["task_ids"])

    bridge_cells = {
        f"multi_k5_r{r}": _load_cell_tasks(bridge_dir / f"multi_k5_r{r}.json")
        for r in (0, 1, 2)
    }
    boundary_cells = {
        f"{cond}_r{r}": _load_cell_tasks(boundary_dir / f"{cond}_r{r}.json")
        for cond in ("current", "expand_15", "oracle_20")
        for r in (0, 1, 2)
    }

    persistent = set(PERSISTENT_EMPTY)
    oracle_union = set()
    for r in (0, 1, 2):
        cell = boundary_cells.get(f"oracle_20_r{r}", {})
        for tid, row in cell.items():
            if row.get("recovered"):
                oracle_union.add(tid)
    multi_union = set()
    multi_any_success_rate: dict[str, float] = {}
    for tid in task_ids:
        succ = 0
        for r in (0, 1, 2):
            row = bridge_cells.get(f"multi_k5_r{r}", {}).get(tid)
            if row and row.get("recovered"):
                succ += 1
                multi_union.add(tid)
        multi_any_success_rate[tid] = succ / 3.0

    groups: dict[str, list[str]] = defaultdict(list)
    task_reports: list[dict[str, Any]] = []

    for tid in task_ids:
        arow = anat_by_id.get(tid, {})
        anat = arow.get("anatomy") or {}
        cut = anat.get("cut_kind")
        first_cut = anat.get("first_cut_layer")

        bridge_rows = [
            bridge_cells[f"multi_k5_r{r}"][tid]
            for r in (0, 1, 2)
            if tid in bridge_cells[f"multi_k5_r{r}"]
        ]
        bound_rows = []
        for cond in ("current", "expand_15", "oracle_20"):
            for r in (0, 1, 2):
                row = boundary_cells.get(f"{cond}_r{r}", {}).get(tid)
                if row is not None:
                    bound_rows.append(row)

        min_init = _min_success_init(bridge_rows + bound_rows)
        min_dev = _min_success_dev(bridge_rows + bound_rows)
        recovered_multi = tid in multi_union
        recovered_oracle = tid in oracle_union
        censored = (tid in persistent) and (not recovered_oracle)

        # Success-rate curve vs init upper bound (from boundary when available).
        rate_by_bound: dict[str, float] = {}
        for cond, ub in (("current", 1.0), ("expand_15", 1.5), ("oracle_20", 2.0)):
            rows_c = [
                boundary_cells[f"{cond}_r{r}"][tid]
                for r in (0, 1, 2)
                if tid in boundary_cells.get(f"{cond}_r{r}", {})
            ]
            if rows_c:
                rate_by_bound[str(ub)] = sum(1 for x in rows_c if x.get("recovered")) / len(rows_c)

        if recovered_multi and multi_any_success_rate[tid] >= 2 / 3:
            bucket = "near-basin"
        elif recovered_multi or recovered_oracle:
            bucket = "wide-basin"
        elif censored:
            # Never recovered even at init upper=2.0: right-censored distance.
            # Keep cut_kind on the task report for Round-3 strategy.
            bucket = "unresolved-censored"
        elif cut == "empty_valid_at_layer":
            bucket = "local-waypoint-cut"
        elif cut in ("no_drag_from_any_reachable", "release_disconnect"):
            bucket = "drag-transition-cut"
        else:
            bucket = "unresolved-censored"

        groups[bucket].append(tid)
        task_reports.append({
            "task_id": tid,
            "difficulty_bucket": bucket,
            "cut_kind": cut,
            "first_cut_layer": first_cut,
            "l_max_fwd": anat.get("l_max_fwd"),
            "reach_gap": anat.get("reach_gap"),
            "min_success_init": min_init,
            "min_success_j_dev": min_dev,
            "multi_k5_success_rate": multi_any_success_rate[tid],
            "recovered_under_multi_k5": recovered_multi,
            "recovered_under_oracle_20": recovered_oracle,
            "persistent_empty_multi": tid in persistent,
            "right_censored_at_init_2": censored,
            "success_rate_by_init_upper": rate_by_bound,
        })

    summary = {
        "protocol_version": PROTOCOL_VERSION,
        "n_tasks": len(task_ids),
        "bucket_counts": {k: len(v) for k, v in sorted(groups.items())},
        "buckets": {k: sorted(v) for k, v in sorted(groups.items())},
        "cut_kind_counts": anatomy.get("cut_kind_counts", {}),
        "note": (
            "Buckets select Round-2/3 repair strategy only; "
            "they do not change the frozen 30-task evaluation set."
        ),
        "tasks": task_reports,
    }
    out_path = out_dir / "difficulty_groups.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[ic_anatomy] wrote {out_path}", flush=True)
    print(f"[ic_anatomy] buckets={summary['bucket_counts']}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    out_dir = Path(
        args.out_dir or str(Path(args.bo_dir) / "failure_anatomy")
    ).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.condition == "run":
        return _run(args, out_dir)
    return _group(args, out_dir)


if __name__ == "__main__":
    raise SystemExit(main())
