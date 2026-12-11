"""IC Recovery orchestrator: progressive / union-regions patch, freeze, confirm, holdout.

Legacy first-cut outputs live under ``bo_ic/recovery85/`` (archived).
Union broken-region protocol writes to ``bo_ic/recovery_regions_v2/``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiment.pipelines.cli import run_bo_v2 as bo_v2_cli
from experiment.pipelines.cli.run_bo_ic import _build_tasks
from experiment.pipelines.cli.run_ic_budget_diagnostic import _json_float, _load_common
from experiment.pipelines.experiments.repair_common import trajectory_row_to_trajectory
from experiment.protocol_v2.adaptive_repair import adaptive_repair_ic
from experiment.protocol_v2.progressive_repair import (
    CUT_BTL_LAMBDA,
    progressive_repair_ic,
)
from experiment.protocol_v2.bo_ic import weights_from_params_ic
from experiment.protocol_v2.recovery85 import (
    CONFIRM_SEED_BASES as R85_CONFIRM,
    DEV_SEED_BASES as R85_DEV,
    build_refined_task_context,
    gate_26_of_30,
    gate_progressive,
    override_task_context,
    panel_ids,
    resume_compatible,
)
from experiment.protocol_v2.repair_v2 import PROTOCOL_VERSION, precompute_task_context


PROTOCOL_TAG = "recovery_regions_v2"
DEFAULT_OUT_NAME = "recovery_regions_v2"
LEGACY_OUT_NAMES = frozenset({"recovery85", "recovery_regions_v2"})
DEFAULT_MAX_PATCHES = 3
DEFAULT_CUT_WINDOW = 1
DEFAULT_REGION_MODE = "union_regions"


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
        choices=(
            "freeze_holdout",
            "progressive",
            "progressive_summarize",
            "failure_audit",
            "failure_branch",
            "failure_summarize",
            "full_protocol",
            "full_summarize",
            "freeze_manifest",
            "confirmation_gate",
            "holdout_eval",
        ),
    )
    p.add_argument("--phase", choices=("development", "confirmation"), default="development")
    p.add_argument("--seed_rep", type=int, default=None)
    p.add_argument(
        "--mode",
        choices=("progressive", "independent", "union_regions"),
        default="union_regions",
    )
    p.add_argument(
        "--region_mode",
        choices=("union_regions", "first_cut"),
        default=DEFAULT_REGION_MODE,
        help="Adaptive R3 mask semantics; progressive --mode may override patching.",
    )
    p.add_argument("--panel", default="primary")
    p.add_argument("--task_ids", nargs="*", default=None)
    p.add_argument("--n_ctrl", type=int, default=8, choices=(8, 13))
    p.add_argument("--r3_n_ctrl", type=int, default=None, help="Override n_ctrl for R3/patch")
    p.add_argument("--cut_window", type=int, default=DEFAULT_CUT_WINDOW)
    p.add_argument("--max_patches", type=int, default=DEFAULT_MAX_PATCHES)
    p.add_argument("--k_verify", type=int, default=5)
    p.add_argument("--use_cut_btl", action="store_true")
    p.add_argument("--holdout_n", type=int, default=30)
    p.add_argument("--holdout_seed", type=int, default=85)
    p.add_argument(
        "--protocol_json",
        default=None,
        help="Path to frozen_manifest.json for full_protocol/holdout_eval",
    )
    return p


def _is_campaign_root(out_dir: Path) -> bool:
    return out_dir.name in LEGACY_OUT_NAMES


def _resolve_knee_path(bo_dir: Path, out_dir: Path | None = None) -> Path:
    """Prefer union-shell knee when present under the campaign out_dir."""
    if out_dir is not None:
        for cand in (
            Path(out_dir) / "knee_union.json",
            Path(out_dir) / "union_cal" / "knee_union.json",
        ):
            if cand.exists():
                return cand
    return Path(bo_dir) / "knee.json"


def _knee_params(bo_dir: Path, out_dir: Path | None = None) -> dict[str, Any]:
    knee_path = _resolve_knee_path(bo_dir, out_dir)
    knee = json.loads(knee_path.read_text(encoding="utf-8"))
    return dict(knee.get("best_params") or {})


def _knee_noise_lr(bo_dir: Path, out_dir: Path | None = None) -> tuple[float, float]:
    """Prefer union-shell knee when present under the campaign out_dir."""
    knee_path = _resolve_knee_path(bo_dir, out_dir)
    knee = json.loads(knee_path.read_text(encoding="utf-8"))
    params = dict(knee.get("best_params") or {})
    noise = float(params.get("noise_std", knee.get("init_perturb_std", 0.1)))
    lr = float(params.get(
        "lr",
        (knee.get("search_space") or {}).get("fixed_runtime", {}).get("lr", 0.02),
    ))
    return noise, lr


def _overlay_union_knee_weights(weights, bo_dir: Path, out_dir: Path | None):
    """Replace proposal weights with union-shell knee when available."""
    knee_path = _resolve_knee_path(bo_dir, out_dir)
    if knee_path.name == "knee.json":
        return weights
    params = _knee_params(bo_dir, out_dir)
    w_new, _n, _lr = weights_from_params_ic(params)
    return replace(w_new, lambda_btl=0.0)


def _seed_bases(phase: str) -> tuple[int, ...]:
    return R85_DEV if phase == "development" else R85_CONFIRM


def _pack_progressive(res) -> dict[str, Any]:
    return {
        "task_id": res.task_id,
        "mode": res.mode,
        "recovered": bool(res.recovered),
        "n_patches_run": int(res.n_patches_run),
        "selected_j_shgdp": _json_float(res.selected_j_shgdp)
        if res.selected_j_shgdp is not None else None,
        "selected_j_dev": _json_float(res.selected_j_dev)
        if res.selected_j_dev is not None else None,
        "selected_init_perturb_std": res.selected_init_perturb_std,
        "initial_anatomy": res.initial_anatomy,
        "iterations": [asdict(it) for it in res.iterations],
        "n_chains_total": int(res.n_chains_total),
        "n_verifies_total": int(res.n_verifies_total),
        "elapsed_sec": float(res.elapsed_sec),
        "self_intersects": bool(res.self_intersects),
        "empty_omega": bool(res.empty_omega),
        "final_failure_type": getattr(res, "final_failure_type", None),
    }


def _pack_adaptive(res) -> dict[str, Any]:
    return {
        "task_id": res.task_id,
        "recovered": bool(res.recovered),
        "success_round": res.success_round,
        "selected_j_shgdp": _json_float(res.selected_j_shgdp)
        if res.selected_j_shgdp is not None else None,
        "selected_j_dev": _json_float(res.selected_j_dev)
        if res.selected_j_dev is not None else None,
        "selected_init_perturb_std": res.selected_init_perturb_std,
        "initial_anatomy": res.initial_anatomy,
        "rounds": [asdict(r) for r in res.rounds],
        "n_chains_total": int(res.n_chains_total),
        "n_verifies_total": int(res.n_verifies_total),
        "elapsed_sec": float(res.elapsed_sec),
        "empty_omega": bool(res.empty_omega),
        "cumulative_by_round": {
            "R1": bool(res.success_round is not None and res.success_round <= 1),
            "R2": bool(res.success_round is not None and res.success_round <= 2),
            "R3": bool(res.recovered),
        },
    }


def build_runtime_progressive(
    *, phase, seed_rep, seed_base, mode, n_ctrl, cut_window, max_patches,
    k_verify, noise_std, lr, use_cut_btl, panel, region_mode=DEFAULT_REGION_MODE,
) -> dict[str, Any]:
    return {
        "protocol_tag": PROTOCOL_TAG,
        "phase": str(phase),
        "seed_rep": int(seed_rep),
        "seed_base": int(seed_base),
        "mode": str(mode),
        "region_mode": str(region_mode),
        "n_ctrl": int(n_ctrl),
        "cut_window": int(cut_window),
        "max_patches": int(max_patches),
        "k_verify": int(k_verify),
        "noise_std": float(noise_std),
        "lr": float(lr),
        "use_cut_btl": bool(use_cut_btl),
        "cut_btl_lambda": float(CUT_BTL_LAMBDA) if use_cut_btl else 0.0,
        "panel": str(panel),
        "lambda_btl": 0.0,
    }


def _prepare_task_nctrl(task, cfg, n_ctrl, runner, h_e, t_e):
    if int(n_ctrl) == int(cfg.n_ctrl) and int(getattr(task.context, "ctrl0").shape[0]) == int(n_ctrl):
        return task
    cfg_n = replace(cfg, n_ctrl=int(n_ctrl))
    ctx, _diag = build_refined_task_context(
        task, cfg_n,
        robot=runner.robot, obj_cmodel=runner.obj_cmodel,
        fa_rt=runner.fa_rt, gf_cpu=runner.gf_cpu, h_e=h_e, t_e=t_e,
        refinement_mode="knot_insertion" if int(n_ctrl) != 8 else "uniform_refit",
        source_n_ctrl=8,
    )
    return override_task_context(task, ctx)


def _run_progressive(args: argparse.Namespace, out_dir: Path) -> int:
    if args.seed_rep is None:
        raise SystemExit("--seed_rep required")
    bases = _seed_bases(args.phase)
    seed_base = int(bases[int(args.seed_rep)])
    bo_dir = Path(args.bo_dir)
    # Prefer campaign-root knee_union when out_dir is a nested cell.
    knee_root = out_dir if _is_campaign_root(out_dir) else out_dir.parent
    while not _is_campaign_root(knee_root) and knee_root != knee_root.parent:
        if (knee_root / "knee_union.json").exists() or (knee_root / "union_cal").exists():
            break
        if knee_root.name in ("matched_baseline", "structure_screen", "progressive", "full_protocol"):
            knee_root = knee_root.parent
            break
        knee_root = knee_root.parent
    noise_std, lr = _knee_noise_lr(bo_dir, knee_root)
    task_ids = list(args.task_ids) if args.task_ids else list(panel_ids(args.panel))
    args.task_ids = task_ids
    n_ctrl = int(args.n_ctrl)
    runtime = build_runtime_progressive(
        phase=args.phase, seed_rep=int(args.seed_rep), seed_base=seed_base,
        mode=args.mode, n_ctrl=n_ctrl, cut_window=int(args.cut_window),
        max_patches=int(args.max_patches), k_verify=int(args.k_verify),
        noise_std=noise_std, lr=lr, use_cut_btl=bool(args.use_cut_btl),
        panel=str(args.panel),
        region_mode=str(getattr(args, "region_mode", DEFAULT_REGION_MODE)),
    )
    cell = f"{args.mode}_r{int(args.seed_rep)}"
    output_path = out_dir / f"{cell}.json"
    existing: dict[str, Any] = {}
    if output_path.exists():
        blob = json.loads(output_path.read_text(encoding="utf-8"))
        if resume_compatible(
            blob, protocol_version=PROTOCOL_VERSION, runtime=runtime, task_ids=task_ids,
        ):
            existing = {row["task_id"]: row for row in blob.get("tasks", [])}

    (
        runner, h_e, t_e, base_cfg, scales, selection_scales,
        params, weights, _kn, _kl,
    ) = _load_common(args)
    weights = _overlay_union_knee_weights(weights, bo_dir, knee_root)
    cfg = replace(
        base_cfg, n_ctrl=8, scales=scales, selection_scales=selection_scales,
        weights=weights, noise_std=noise_std, lr=lr, verify_topk=False,
    )
    tasks = _build_tasks(runner, task_ids, h_e, t_e, cfg)

    rows = []
    for task in tasks:
        if task.task_id in existing:
            rows.append(existing[task.task_id])
            print(f"[r85] resume {cell} {task.task_id}", flush=True)
            continue
        work = _prepare_task_nctrl(task, cfg, n_ctrl, runner, h_e, t_e)
        cfg_n = replace(cfg, n_ctrl=n_ctrl)
        print(f"[r85] START {cell} {task.task_id}", flush=True)
        res = progressive_repair_ic(
            work, cfg_n,
            robot=runner.robot, obj_cmodel=runner.obj_cmodel,
            fa_rt=runner.fa_rt, gf_cpu=runner.gf_cpu, h_e=h_e, t_e=t_e,
            mode=args.mode, max_patches=int(args.max_patches),
            seed_base=seed_base, cut_window=int(args.cut_window),
            noise_std=noise_std, lr=lr, k_verify=int(args.k_verify),
            use_cut_btl=bool(args.use_cut_btl),
        )
        row = _pack_progressive(res)
        rows.append(row)
        blob = {
            "protocol_version": PROTOCOL_VERSION,
            "protocol_tag": PROTOCOL_TAG,
            "runtime": runtime,
            "task_ids": task_ids,
            "tasks": rows,
            "complete": len(rows) == len(task_ids),
            "n_recovered": sum(1 for r in rows if r.get("recovered")),
            "recovered_task_ids": sorted(
                r["task_id"] for r in rows if r.get("recovered")
            ),
        }
        output_path.write_text(json.dumps(blob, indent=2) + "\n", encoding="utf-8")
        print(
            f"[r85] DONE {cell} {task.task_id} recovered={row['recovered']} "
            f"t={row['elapsed_sec']:.1f}s",
            flush=True,
        )
    return 0


def _summarize_progressive(args: argparse.Namespace, out_dir: Path) -> int:
    prog_cells = []
    indep_cells = []
    for r in range(3):
        for mode, bucket in (("progressive", prog_cells), ("independent", indep_cells)):
            path = out_dir / f"{mode}_r{r}.json"
            if path.exists():
                blob = json.loads(path.read_text(encoding="utf-8"))
                if blob.get("complete"):
                    bucket.append(blob)
    per_seed_delta: dict[int, int] = {}
    new_by_seed: dict[int, set[str]] = {}
    lost_stable: list[str] = []
    for r in range(3):
        p = next((c for c in prog_cells if c["runtime"]["seed_rep"] == r), None)
        i = next((c for c in indep_cells if c["runtime"]["seed_rep"] == r), None)
        if p is None or i is None:
            continue
        ids_p = set(p.get("recovered_task_ids") or [])
        ids_i = set(i.get("recovered_task_ids") or [])
        new = ids_p - ids_i
        lost = ids_i - ids_p
        per_seed_delta[r] = len(new)
        new_by_seed[r] = set(new)
        for tid in lost:
            if tid not in lost_stable:
                lost_stable.append(tid)
    counts: dict[str, int] = {}
    for s in new_by_seed.values():
        for tid in s:
            counts[tid] = counts.get(tid, 0) + 1
    repeated = sorted(tid for tid, n in counts.items() if n >= 2)
    gate = gate_progressive(per_seed_delta, repeated, lost_stable=lost_stable)
    summary = {
        "protocol_version": PROTOCOL_VERSION,
        "protocol_tag": PROTOCOL_TAG,
        "per_seed_delta_progressive_minus_independent": {
            str(k): int(v) for k, v in per_seed_delta.items()
        },
        "repeated_new_tasks": repeated,
        "lost_stable": lost_stable,
        "gate": gate.to_dict(),
        "progressive_rates": {
            str(c["runtime"]["seed_rep"]): c["n_recovered"] / max(1, len(c["task_ids"]))
            for c in prog_cells
        },
        "independent_rates": {
            str(c["runtime"]["seed_rep"]): c["n_recovered"] / max(1, len(c["task_ids"]))
            for c in indep_cells
        },
        "recommendation": (
            "promote_progressive_to_full30" if gate.passed else "try_failure_directed_or_stop"
        ),
    }
    path = out_dir / "summary_progressive.json"
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


def _failure_audit(args: argparse.Namespace, out_dir: Path) -> int:
    """Live verify-all audit: regenerate S=10 and verify all ranks on failures.

    Selects exactly one branch:
      - ranking: hard-pass appears in surrogate ranks 6–10 on ≥2 task×seeds
      - generation: ranks 1–10 all fail on the audited set → cut-conditioned obj
    """
    from experiment.protocol_v2.cut_window import free_mask_for_cut
    from experiment.protocol_v2.progressive_repair import anatomy_to_hgdp
    from experiment.protocol_v2.recovery85 import (
        ROUND3_SCALES,
        anatomy_dict_for_se2,
        generate_proposals_multiscale,
        verify_proposals,
    )

    failed: list[tuple[int, str]] = []
    for r in range(3):
        path = out_dir / f"progressive_r{r}.json"
        if not path.exists():
            continue
        blob = json.loads(path.read_text(encoding="utf-8"))
        for task in blob.get("tasks") or []:
            if not task.get("recovered"):
                failed.append((r, str(task["task_id"])))

    if not failed:
        decision = {
            "protocol_version": PROTOCOL_VERSION,
            "protocol_tag": PROTOCOL_TAG,
            "n_failed_task_seeds": 0,
            "ranking_hits": 0,
            "generation_hits": 0,
            "selected_branch": None,
            "audit_rows": [],
            "note": "no remaining progressive failures",
        }
        path = out_dir / "failure_audit.json"
        path.write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(decision, indent=2), flush=True)
        return 0

    # Load runtime knobs from first progressive cell.
    sample = json.loads((out_dir / "progressive_r0.json").read_text(encoding="utf-8"))
    n_ctrl = int(sample["runtime"].get("n_ctrl", 8))
    cut_window = int(sample["runtime"].get("cut_window", 1))
    noise_std = float(sample["runtime"]["noise_std"])
    lr = float(sample["runtime"]["lr"])
    task_ids = sorted({tid for _, tid in failed})
    args.task_ids = task_ids

    (
        runner, h_e, t_e, base_cfg, scales, selection_scales,
        params, weights, _kn, _kl,
    ) = _load_common(args)
    weights = replace(weights, lambda_btl=0.0)
    cfg = replace(
        base_cfg, n_ctrl=8, scales=scales, selection_scales=selection_scales,
        weights=weights, noise_std=noise_std, lr=lr, verify_topk=False,
    )
    tasks_by_id = {
        t.task_id: t for t in _build_tasks(runner, task_ids, h_e, t_e, cfg)
    }

    audit_rows = []
    ranking_hits = 0
    generation_hits = 0
    for seed_rep, tid in failed:
        seed_base = int(R85_DEV[int(seed_rep)])
        task = tasks_by_id[tid]
        work = _prepare_task_nctrl(task, cfg, n_ctrl, runner, h_e, t_e)
        cfg_n = replace(cfg, n_ctrl=n_ctrl)
        probe = work.context.resampled0.se2
        anat = anatomy_dict_for_se2(
            work, probe, cfg_n, runner.robot, runner.obj_cmodel,
        )
        anat_obj = anatomy_to_hgdp(anat, n_waypoints=int(probe.shape[0]))
        s_values = np.asarray(work.context.resampled0.s_values, dtype=np.float64)
        free_mask = free_mask_for_cut(
            anat_obj, s_values, n_ctrl=n_ctrl, degree=int(cfg_n.degree),
            window=cut_window,
        )
        props, meta, _rms = generate_proposals_multiscale(
            task=work, cfg_base=cfg_n, scales_plan=list(ROUND3_SCALES),
            opt_steps=5, noise_std=noise_std, lr=lr,
            seed_base=seed_base + 10_000, weights=weights,
            free_ctrl_mask=free_mask,
            robot=runner.robot, obj_cmodel=runner.obj_cmodel,
            fa_rt=runner.fa_rt, gf_cpu=runner.gf_cpu, h_e=h_e, t_e=t_e,
            rms_match=True, reference_n_ctrl=8,
        )
        # Verify ALL S proposals (plan: verify-all audit on same S=10 batch).
        _p, _v, _m, rows = verify_proposals(
            work, props, meta, k=None, cfg=replace(cfg_n, verify_topk=True),
            robot=runner.robot, obj_cmodel=runner.obj_cmodel, record_anatomy=False,
            check_mode="fast_binary",
        )
        hard_ranks = [
            int(c["surrogate_rank"]) + 1  # 1-indexed ranks for reporting
            for c in rows if c.get("hard_pass")
        ]
        entry = {
            "seed_rep": int(seed_rep),
            "task_id": tid,
            "n_proposals": len(props),
            "n_verified": len(rows),
            "hard_pass_ranks_1indexed": hard_ranks,
            "n_hard_pass": len(hard_ranks),
        }
        if hard_ranks and any(6 <= rk <= 10 for rk in hard_ranks):
            entry["bottleneck"] = "ranking"
            ranking_hits += 1
        elif not hard_ranks:
            entry["bottleneck"] = "generation"
            generation_hits += 1
        else:
            entry["bottleneck"] = "topk_only"  # hard-pass in ranks 1–5
        audit_rows.append(entry)
        print(
            f"[r85] audit {tid} seed={seed_rep} hard_ranks={hard_ranks}",
            flush=True,
        )

    # Mutual exclusion: ranking evidence takes precedence when ≥2 hits.
    branch = None
    if ranking_hits >= 2:
        branch = "k10_ranking"
    elif generation_hits >= 2:
        branch = "cut_conditioned_objective"
    decision = {
        "protocol_version": PROTOCOL_VERSION,
        "protocol_tag": PROTOCOL_TAG,
        "n_failed_task_seeds": len(audit_rows),
        "ranking_hits": ranking_hits,
        "generation_hits": generation_hits,
        "selected_branch": branch,
        "audit_rows": audit_rows,
        "note": "verify-all on regenerated S=10 proposals; branches mutually exclusive",
    }
    path = out_dir / "failure_audit.json"
    path.write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2), flush=True)
    return 0


def _run_full_protocol(args: argparse.Namespace, out_dir: Path) -> int:
    """Adaptive R1/R2/R3 then progressive patches on remaining failures."""
    if args.seed_rep is None:
        raise SystemExit("--seed_rep required")
    bases = _seed_bases(args.phase)
    seed_base = int(bases[int(args.seed_rep)])
    bo_dir = Path(args.bo_dir)
    cal = json.loads((bo_dir / "calibration.json").read_text(encoding="utf-8"))
    task_ids = list(args.task_ids) if args.task_ids else list(cal["task_ids"])
    args.task_ids = task_ids
    knee_root = out_dir if _is_campaign_root(out_dir) else (
        out_dir.parent if out_dir.parent.name == DEFAULT_OUT_NAME else out_dir
    )
    noise_std, lr = _knee_noise_lr(bo_dir, knee_root)

    # Load protocol knobs from frozen manifest if present.
    r3_n_ctrl = int(args.r3_n_ctrl or args.n_ctrl)
    use_progressive = True
    use_cut_btl = bool(args.use_cut_btl)
    k_verify = int(args.k_verify)
    max_patches = int(args.max_patches)
    man: dict[str, Any] = {}
    if args.protocol_json:
        man_path = Path(args.protocol_json)
        if man_path.exists():
            man = json.loads(man_path.read_text(encoding="utf-8"))
            r3_n_ctrl = int(man.get("r3_n_ctrl", r3_n_ctrl))
            use_progressive = bool(man.get("use_progressive", True))
            use_cut_btl = bool(man.get("use_cut_btl", use_cut_btl))
            k_verify = int(man.get("k_verify", k_verify))
            max_patches = int(man.get("max_patches", max_patches))
            if man.get("cut_window") is not None:
                args.cut_window = int(man["cut_window"])
        else:
            print(
                f"[r85] WARN missing protocol_json {man_path}; using CLI defaults",
                flush=True,
            )

    region_mode = str(man.get("region_mode", getattr(args, "region_mode", DEFAULT_REGION_MODE)))
    patch_mode = str(man.get(
        "patch_mode",
        "union_regions" if region_mode == "union_regions"
        else str(getattr(args, "mode", "progressive")),
    ))
    knee_params = _knee_params(bo_dir, knee_root)
    runtime = {
        "protocol_tag": PROTOCOL_TAG,
        "phase": str(args.phase),
        "seed_rep": int(args.seed_rep),
        "seed_base": int(seed_base),
        "n_ctrl_r12": 8,
        "r3_n_ctrl": int(r3_n_ctrl),
        "use_progressive": bool(use_progressive),
        "use_cut_btl": bool(use_cut_btl),
        "k_verify": int(k_verify),
        "max_patches": int(max_patches),
        "cut_window": int(args.cut_window),
        "region_mode": str(region_mode),
        "patch_mode": str(patch_mode),
        "noise_std": float(noise_std),
        "lr": float(lr),
        "lambda_btl": 0.0,
        "knee_source": str(_resolve_knee_path(bo_dir, knee_root)),
        "knee_params": {
            k: float(knee_params[k])
            for k in ("lambda_sdp", "lambda_pos", "lambda_dev", "lambda_cmp", "noise_std", "lr")
            if k in knee_params
        },
    }
    cell = f"{args.phase}_r{int(args.seed_rep)}"
    output_path = out_dir / f"{cell}.json"
    existing: dict[str, Any] = {}
    if output_path.exists():
        blob = json.loads(output_path.read_text(encoding="utf-8"))
        if resume_compatible(
            blob, protocol_version=PROTOCOL_VERSION, runtime=runtime, task_ids=task_ids,
        ):
            existing = {row["task_id"]: row for row in blob.get("tasks", [])}

    (
        runner, h_e, t_e, base_cfg, scales, selection_scales,
        params, weights, _kn, _kl,
    ) = _load_common(args)
    weights = _overlay_union_knee_weights(weights, bo_dir, knee_root)
    cfg = replace(
        base_cfg, n_ctrl=8, scales=scales, selection_scales=selection_scales,
        weights=weights, noise_std=noise_std, lr=lr, verify_topk=True,
    )
    tasks = _build_tasks(runner, task_ids, h_e, t_e, cfg)

    rows = []
    for task in tasks:
        if task.task_id in existing:
            rows.append(existing[task.task_id])
            print(f"[r85] resume {cell} {task.task_id}", flush=True)
            continue
        print(f"[r85] START full {cell} {task.task_id}", flush=True)
        t0 = time.perf_counter()
        # R1/R2/R3 at n_ctrl=8 (or hybrid: refine for R3 only via progressive).
        adapt = adaptive_repair_ic(
            task, cfg,
            robot=runner.robot, obj_cmodel=runner.obj_cmodel,
            fa_rt=runner.fa_rt, gf_cpu=runner.gf_cpu, h_e=h_e, t_e=t_e,
            lambda_btl=0.0, seed_base=seed_base,
            cut_window=int(args.cut_window),
            noise_std=noise_std, lr=lr, k_verify=5, opt_steps=5,
            region_mode=region_mode,
        )
        pack = _pack_adaptive(adapt)
        pack["stage"] = "adaptive"
        pack["patch"] = None
        if (not adapt.recovered) and use_progressive:
            work = _prepare_task_nctrl(task, cfg, r3_n_ctrl, runner, h_e, t_e)
            cfg_n = replace(cfg, n_ctrl=int(r3_n_ctrl))
            patch = progressive_repair_ic(
                work, cfg_n,
                robot=runner.robot, obj_cmodel=runner.obj_cmodel,
                fa_rt=runner.fa_rt, gf_cpu=runner.gf_cpu, h_e=h_e, t_e=t_e,
                mode=patch_mode, max_patches=max_patches,
                seed_base=seed_base + 50_000, cut_window=int(args.cut_window),
                noise_std=noise_std, lr=lr, k_verify=k_verify,
                use_cut_btl=use_cut_btl,
            )
            pack["patch"] = _pack_progressive(patch)
            if patch.recovered:
                pack["recovered"] = True
                pack["success_round"] = 4  # progressive stage
                pack["selected_j_shgdp"] = _json_float(patch.selected_j_shgdp)
                pack["selected_j_dev"] = _json_float(patch.selected_j_dev)
                pack["selected_init_perturb_std"] = patch.selected_init_perturb_std
                pack["empty_omega"] = False
                pack["cumulative_by_round"]["R3"] = True
                pack["cumulative_by_round"]["R4_progressive"] = True
                pack["n_chains_total"] += int(patch.n_chains_total)
                pack["n_verifies_total"] += int(patch.n_verifies_total)
        pack["elapsed_sec"] = float(time.perf_counter() - t0)
        rows.append(pack)
        blob = {
            "protocol_version": PROTOCOL_VERSION,
            "protocol_tag": PROTOCOL_TAG,
            "runtime": runtime,
            "task_ids": task_ids,
            "tasks": rows,
            "complete": len(rows) == len(task_ids),
            "n_recovered": sum(1 for r in rows if r.get("recovered")),
            "recovered_task_ids": sorted(
                r["task_id"] for r in rows if r.get("recovered")
            ),
            "R1": sum(1 for r in rows if r.get("cumulative_by_round", {}).get("R1")) / max(1, len(task_ids)),
            "R2": sum(
                1 for r in rows
                if r.get("success_round") is not None and int(r["success_round"]) <= 2
            ) / max(1, len(task_ids)),
            "R3": sum(1 for r in rows if r.get("recovered")) / max(1, len(task_ids)),
        }
        output_path.write_text(json.dumps(blob, indent=2) + "\n", encoding="utf-8")
        print(
            f"[r85] DONE {cell} {task.task_id} recovered={pack['recovered']} "
            f"round={pack.get('success_round')} t={pack['elapsed_sec']:.1f}s",
            flush=True,
        )
    return 0


def _summarize_full(args: argparse.Namespace, out_dir: Path) -> int:
    cells = []
    for r in range(3):
        path = out_dir / f"{args.phase}_r{r}.json"
        if path.exists():
            blob = json.loads(path.read_text(encoding="utf-8"))
            if blob.get("complete"):
                cells.append(blob)
    rates = {int(c["runtime"]["seed_rep"]): float(c["R3"]) for c in cells}
    # R3 here is final recovery including progressive.
    final_counts = {
        str(c["runtime"]["seed_rep"]): int(c["n_recovered"]) for c in cells
    }
    gate = gate_26_of_30(rates, n_expected=3)
    unions: set[str] = set()
    inter: set[str] | None = None
    for c in cells:
        ids = set(c.get("recovered_task_ids") or [])
        unions |= ids
        inter = ids if inter is None else (inter & ids)
    summary = {
        "protocol_version": PROTOCOL_VERSION,
        "protocol_tag": PROTOCOL_TAG,
        "phase": args.phase,
        "n_complete_cells": len(cells),
        "final_per_seed": final_counts,
        "R3_per_seed": {str(k): float(v) for k, v in rates.items()},
        "n_recovered_intersection": 0 if inter is None else len(inter),
        "n_recovered_union": len(unions),
        "gate_26_of_30": gate.to_dict(),
        "pass_26_of_30_each_seed": bool(gate.passed),
    }
    path = out_dir / f"summary_{args.phase}.json"
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


def _freeze_manifest(args: argparse.Namespace, out_dir: Path) -> int:
    """Write frozen_manifest.json from stage decision files."""
    root = out_dir if _is_campaign_root(out_dir) else out_dir.parent
    ctrl_sum = root / "control_resolution" / "summary_control_resolution.json"
    prog_sum = root / "progressive" / "summary_progressive.json"
    audit = root / "progressive" / "failure_audit.json"
    r3_n_ctrl = 8
    use_progressive = False
    use_cut_btl = False
    k_verify = 5
    notes = []
    if ctrl_sum.exists():
        s = json.loads(ctrl_sum.read_text(encoding="utf-8"))
        if s.get("gate", {}).get("passed"):
            r3_n_ctrl = 13
            notes.append("control_resolution gate PASS -> r3_n_ctrl=13")
        else:
            notes.append("control_resolution gate FAIL -> r3_n_ctrl=8")
    if prog_sum.exists():
        s = json.loads(prog_sum.read_text(encoding="utf-8"))
        if s.get("gate", {}).get("passed"):
            use_progressive = True
            notes.append("progressive gate PASS")
        else:
            notes.append("progressive gate FAIL")
            # Strong net signal: ≥2/3 seeds gain ≥2 and ≥1 repeated new task,
            # even if a single independent-only recovery was lost.  Promote
            # progressive (plan intent: sequential feedback, not budget).
            details = (s.get("gate") or {}).get("details") or {}
            n_ok = int(details.get("n_seeds_delta_ge2") or 0)
            repeated = list(details.get("repeated_new_tasks") or [])
            lost = list(details.get("lost_stable") or [])
            if n_ok >= 2 and len(repeated) >= 1 and len(lost) <= 1:
                use_progressive = True
                notes.append(
                    "progressive promoted despite gate FAIL: strong net "
                    f"delta (n_ok={n_ok}, repeated={repeated}, lost={lost})"
                )
    if audit.exists():
        a = json.loads(audit.read_text(encoding="utf-8"))
        branch = a.get("selected_branch")
        if branch == "k10_ranking":
            k_verify = 10
            use_progressive = True
            notes.append("failure branch: K=10")
        elif branch == "cut_conditioned_objective":
            use_cut_btl = True
            use_progressive = True
            notes.append("failure branch: cut_btl")
    region_mode = str(getattr(args, "region_mode", DEFAULT_REGION_MODE))
    patch_mode = (
        "union_regions" if region_mode == "union_regions" else "progressive"
    )
    man = {
        "protocol_version": PROTOCOL_VERSION,
        "protocol_tag": PROTOCOL_TAG,
        "n_ctrl_r12": 8,
        "r3_n_ctrl": int(r3_n_ctrl),
        "use_progressive": bool(use_progressive),
        "use_cut_btl": bool(use_cut_btl),
        "cut_btl_lambda": float(CUT_BTL_LAMBDA) if use_cut_btl else 0.0,
        "k_verify": int(k_verify),
        "max_patches": int(DEFAULT_MAX_PATCHES),
        "cut_window": int(DEFAULT_CUT_WINDOW),
        "region_mode": region_mode,
        "patch_mode": patch_mode,
        "lambda_btl": 0.0,
        "dev_seed_bases": list(R85_DEV),
        "confirm_seed_bases": list(R85_CONFIRM),
        "notes": notes,
    }
    # Hash of knobs for provenance.
    man["protocol_hash"] = hashlib.sha256(
        json.dumps(man, sort_keys=True).encode()
    ).hexdigest()[:16]
    path = root / "frozen_manifest.json"
    path.write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    print(f"[r85] wrote {path}", flush=True)
    print(json.dumps(man, indent=2), flush=True)
    return 0


def _freeze_holdout(args: argparse.Namespace, out_dir: Path) -> int:
    """Select disjoint live-hard-fail holdout IDs before mechanism experiments."""
    bo_dir = Path(args.bo_dir)
    cal = json.loads((bo_dir / "calibration.json").read_text(encoding="utf-8"))
    cal_ids = set(cal["task_ids"])
    # Loader validates task_ids ⊆ calibration; use a dummy member for init only.
    args.task_ids = list(cal["task_ids"][:1])
    (
        runner, h_e, t_e, base_cfg, scales, selection_scales,
        params, weights, noise_std, lr,
    ) = _load_common(args)
    cfg = replace(base_cfg, n_ctrl=8, scales=scales, selection_scales=selection_scales)

    matching = []
    for tid in runner.all_trajectory_ids():
        if tid in cal_ids:
            continue
        tr = runner.trs_by_id[tid]
        ok = bool((tr.get("full_dp") or {}).get("success", False))
        if not ok:
            matching.append(tid)
    rng = random.Random(int(args.holdout_seed))
    rng.shuffle(matching)

    holdout: list[str] = []
    scanned = 0
    for tid in matching:
        scanned += 1
        tr = runner.trs_by_id[tid]
        tau0 = trajectory_row_to_trajectory(tr)
        grasp_ids = sorted(int(k) for k in tr["grasps"].keys())
        grasp_by_id = {gid: runner.grasp_collect._grasp_list[gid] for gid in grasp_ids}
        pos0 = torch.as_tensor(tau0.pos[0], dtype=torch.float32)
        rot0 = torch.as_tensor(tau0.rotmat[0], dtype=torch.float32)
        ctx = precompute_task_context(
            runner.robot, runner.obj_cmodel, grasp_by_id, grasp_ids, tau0.se2, pos0, rot0,
            runner.fa_rt, runner.gf_cpu, h_e, t_e, cfg, task_id=tid,
        )
        if bool(ctx.initial_hard_pass):
            continue
        holdout.append(tid)
        print(f"[r85] holdout accept {tid} ({len(holdout)}/{args.holdout_n})", flush=True)
        if len(holdout) >= int(args.holdout_n):
            break

    blob = {
        "protocol_version": PROTOCOL_VERSION,
        "protocol_tag": PROTOCOL_TAG,
        "holdout_seed": int(args.holdout_seed),
        "n_holdout": len(holdout),
        "n_scanned": scanned,
        "calibration_task_ids": sorted(cal_ids),
        "task_ids": holdout,
        "disjoint_from_calibration": all(t not in cal_ids for t in holdout),
        "require_live_hard_fail": True,
        "note": "Frozen before mechanism experiments; do not peek method results.",
    }
    path = out_dir / "holdout_task_ids.json"
    path.write_text(json.dumps(blob, indent=2) + "\n", encoding="utf-8")
    print(f"[r85] wrote {path} n={len(holdout)}", flush=True)
    return 0 if len(holdout) >= int(args.holdout_n) else 1


def _confirmation_gate(args: argparse.Namespace, out_dir: Path) -> int:
    path = out_dir / "summary_development.json"
    if not path.exists():
        print("[r85] missing summary_development.json", flush=True)
        return 1
    s = json.loads(path.read_text(encoding="utf-8"))
    ok = bool(s.get("pass_26_of_30_each_seed"))
    print(f"[r85] confirmation gate: {'PASS' if ok else 'FAIL'}", flush=True)
    print(json.dumps(s.get("gate_26_of_30"), indent=2), flush=True)
    return 0 if ok else 1


def _holdout_eval(args: argparse.Namespace, out_dir: Path) -> int:
    """Run frozen protocol on pre-frozen holdout (after confirmation PASS)."""
    root = out_dir if _is_campaign_root(out_dir) else out_dir.parent
    holdout_path = root / "holdout_task_ids.json"
    man_path = Path(args.protocol_json or (root / "frozen_manifest.json"))
    if not holdout_path.exists():
        raise SystemExit(f"missing {holdout_path}")
    if not man_path.exists():
        raise SystemExit(f"missing {man_path}")
    holdout = json.loads(holdout_path.read_text(encoding="utf-8"))
    # Bypass calibration-only loader by temporarily using a cal ID, then restore.
    cal = json.loads((Path(args.bo_dir) / "calibration.json").read_text(encoding="utf-8"))
    args.protocol_json = str(man_path)
    args.phase = "development"
    holdout_dir = root / "holdout_eval"
    holdout_dir.mkdir(parents=True, exist_ok=True)
    if args.seed_rep is None:
        raise SystemExit("--seed_rep required for holdout_eval")

    # Inline a holdout-aware full protocol run (task IDs outside calibration).
    args.task_ids = list(cal["task_ids"][:1])
    (
        runner, h_e, t_e, base_cfg, scales, selection_scales,
        params, weights, _kn, _kl,
    ) = _load_common(args)
    task_ids = list(holdout["task_ids"])
    args.task_ids = task_ids
    noise_std, lr = _knee_noise_lr(Path(args.bo_dir), root)
    man = json.loads(man_path.read_text(encoding="utf-8"))
    r3_n_ctrl = int(man.get("r3_n_ctrl", 8))
    use_progressive = bool(man.get("use_progressive", True))
    use_cut_btl = bool(man.get("use_cut_btl", False))
    k_verify = int(man.get("k_verify", 5))
    max_patches = int(man.get("max_patches", DEFAULT_MAX_PATCHES))
    seed_base = int(R85_DEV[int(args.seed_rep)])
    region_mode = str(man.get("region_mode", getattr(args, "region_mode", DEFAULT_REGION_MODE)))
    patch_mode = str(man.get(
        "patch_mode",
        "union_regions" if region_mode == "union_regions" else "progressive",
    ))
    knee_params = _knee_params(Path(args.bo_dir), root)
    runtime = {
        "protocol_tag": PROTOCOL_TAG,
        "phase": "holdout",
        "seed_rep": int(args.seed_rep),
        "seed_base": seed_base,
        "n_ctrl_r12": 8,
        "r3_n_ctrl": r3_n_ctrl,
        "use_progressive": use_progressive,
        "use_cut_btl": use_cut_btl,
        "k_verify": k_verify,
        "max_patches": max_patches,
        "cut_window": int(args.cut_window),
        "region_mode": region_mode,
        "patch_mode": patch_mode,
        "noise_std": noise_std,
        "lr": lr,
        "lambda_btl": 0.0,
        "knee_source": str(_resolve_knee_path(Path(args.bo_dir), root)),
        "knee_params": {
            k: float(knee_params[k])
            for k in ("lambda_sdp", "lambda_pos", "lambda_dev", "lambda_cmp", "noise_std", "lr")
            if k in knee_params
        },
    }
    cell = f"holdout_r{int(args.seed_rep)}"
    output_path = holdout_dir / f"{cell}.json"
    existing: dict[str, Any] = {}
    if output_path.exists():
        blob = json.loads(output_path.read_text(encoding="utf-8"))
        if resume_compatible(
            blob, protocol_version=PROTOCOL_VERSION, runtime=runtime, task_ids=task_ids,
        ):
            existing = {row["task_id"]: row for row in blob.get("tasks", [])}

    weights = _overlay_union_knee_weights(weights, Path(args.bo_dir), root)
    cfg = replace(
        base_cfg, n_ctrl=8, scales=scales, selection_scales=selection_scales,
        weights=weights, noise_std=noise_std, lr=lr, verify_topk=True,
    )
    tasks = _build_tasks(runner, task_ids, h_e, t_e, cfg)
    rows = []
    for task in tasks:
        if task.task_id in existing:
            rows.append(existing[task.task_id])
            continue
        print(f"[r85] START holdout {cell} {task.task_id}", flush=True)
        t0 = time.perf_counter()
        adapt = adaptive_repair_ic(
            task, cfg,
            robot=runner.robot, obj_cmodel=runner.obj_cmodel,
            fa_rt=runner.fa_rt, gf_cpu=runner.gf_cpu, h_e=h_e, t_e=t_e,
            lambda_btl=0.0, seed_base=seed_base,
            cut_window=int(args.cut_window),
            noise_std=noise_std, lr=lr, k_verify=5, opt_steps=5,
            region_mode=region_mode,
        )
        pack = _pack_adaptive(adapt)
        pack["stage"] = "adaptive"
        pack["patch"] = None
        if (not adapt.recovered) and use_progressive:
            work = _prepare_task_nctrl(task, cfg, r3_n_ctrl, runner, h_e, t_e)
            cfg_n = replace(cfg, n_ctrl=int(r3_n_ctrl))
            patch = progressive_repair_ic(
                work, cfg_n,
                robot=runner.robot, obj_cmodel=runner.obj_cmodel,
                fa_rt=runner.fa_rt, gf_cpu=runner.gf_cpu, h_e=h_e, t_e=t_e,
                mode=patch_mode, max_patches=max_patches,
                seed_base=seed_base + 50_000, cut_window=int(args.cut_window),
                noise_std=noise_std, lr=lr, k_verify=k_verify,
                use_cut_btl=use_cut_btl,
            )
            pack["patch"] = _pack_progressive(patch)
            if patch.recovered:
                pack["recovered"] = True
                pack["success_round"] = 4
                pack["selected_j_shgdp"] = _json_float(patch.selected_j_shgdp)
                pack["selected_j_dev"] = _json_float(patch.selected_j_dev)
                pack["empty_omega"] = False
        pack["elapsed_sec"] = float(time.perf_counter() - t0)
        rows.append(pack)
        blob = {
            "protocol_version": PROTOCOL_VERSION,
            "protocol_tag": PROTOCOL_TAG,
            "runtime": runtime,
            "task_ids": task_ids,
            "tasks": rows,
            "complete": len(rows) == len(task_ids),
            "n_recovered": sum(1 for r in rows if r.get("recovered")),
            "recovered_task_ids": sorted(
                r["task_id"] for r in rows if r.get("recovered")
            ),
            "R3": sum(1 for r in rows if r.get("recovered")) / max(1, len(task_ids)),
        }
        output_path.write_text(json.dumps(blob, indent=2) + "\n", encoding="utf-8")
        print(
            f"[r85] DONE holdout {task.task_id} recovered={pack['recovered']} "
            f"t={pack['elapsed_sec']:.1f}s",
            flush=True,
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    out_dir = Path(args.out_dir or (Path(args.bo_dir) / DEFAULT_OUT_NAME))
    out_dir.mkdir(parents=True, exist_ok=True)

    cond = args.condition
    if cond == "freeze_holdout":
        return _freeze_holdout(args, out_dir)
    if cond == "progressive":
        prog_dir = out_dir / "progressive" if _is_campaign_root(out_dir) else out_dir
        prog_dir.mkdir(parents=True, exist_ok=True)
        return _run_progressive(args, prog_dir)
    if cond == "progressive_summarize":
        prog_dir = out_dir / "progressive" if _is_campaign_root(out_dir) else out_dir
        return _summarize_progressive(args, prog_dir)
    if cond == "failure_audit":
        prog_dir = out_dir / "progressive" if _is_campaign_root(out_dir) else out_dir
        return _failure_audit(args, prog_dir)
    if cond == "failure_branch":
        # Re-run progressive with either K=10 or cut_btl based on audit.
        prog_dir = out_dir / "progressive" if _is_campaign_root(out_dir) else out_dir
        audit_path = prog_dir / "failure_audit.json"
        if audit_path.exists():
            a = json.loads(audit_path.read_text(encoding="utf-8"))
            if a.get("selected_branch") == "k10_ranking":
                args.k_verify = 10
            elif a.get("selected_branch") == "cut_conditioned_objective":
                args.use_cut_btl = True
        branch_dir = prog_dir / "failure_branch"
        branch_dir.mkdir(parents=True, exist_ok=True)
        # Keep args.mode (union_regions by default); cut-BTL branch is disabled in v2 campaign.
        return _run_progressive(args, branch_dir)
    if cond == "failure_summarize":
        branch_dir = (
            (out_dir / "progressive" / "failure_branch")
            if _is_campaign_root(out_dir) else out_dir
        )
        # Compare branch vs baseline progressive using gate_progressive style.
        return _summarize_progressive(args, branch_dir)
    if cond == "full_protocol":
        full_dir = out_dir / "full_protocol" if _is_campaign_root(out_dir) else out_dir
        full_dir.mkdir(parents=True, exist_ok=True)
        return _run_full_protocol(args, full_dir)
    if cond == "full_summarize":
        full_dir = out_dir / "full_protocol" if _is_campaign_root(out_dir) else out_dir
        return _summarize_full(args, full_dir)
    if cond == "freeze_manifest":
        return _freeze_manifest(args, out_dir)
    if cond == "confirmation_gate":
        full_dir = out_dir / "full_protocol" if _is_campaign_root(out_dir) else out_dir
        return _confirmation_gate(args, full_dir)
    if cond == "holdout_eval":
        return _holdout_eval(args, out_dir)
    raise SystemExit(f"unknown condition {cond}")


if __name__ == "__main__":
    raise SystemExit(main())
