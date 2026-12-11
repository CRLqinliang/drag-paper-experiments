"""Build BO-free common candidate pool with one full HG-DP + mask/W_rs cache per candidate.

Usage (OOM-safe chunks; restart process between chunks):
  cd Drag_project
  PYTHONPATH=. python -m new_experiment.datasets.build_common_pool --chunk 5
  # repeat until [done] reports all tasks finished
"""
from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path

import numpy as np
import torch

from new_experiment.common.config import ExperimentConfig, load_config
from new_experiment.common.pool_utils import (
    generate_multiscale_candidates,
    make_local_costs,
    make_repair_config,
    score_surrogates,
)
from new_experiment.common.results_io import load_json, write_json
from new_experiment.common.workspace_bounds import bounds_hash, bounds_meta, se2_in_bounds
from new_experiment.common.wrs_env import load_wrs_env, task_payload
from new_experiment.core.hgdp_spectrum import log_w_by_rs
from new_experiment.core.mask_cache import cache_key, cache_path_for_key, save_mask_entry
from new_experiment.core.mode_index import ModeIndex
from new_experiment.core.repair_v2 import verify_se2_with_inputs
from new_experiment.paths import NEW_EXPERIMENT_ROOT, ensure_pythonpath


def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build common pool (E1–E3 shared)")
    p.add_argument("--config", default=str(NEW_EXPERIMENT_ROOT / "configs" / "experiment_default.yaml"))
    p.add_argument("--task-start", type=int, default=0)
    p.add_argument("--task-end", type=int, default=None)
    p.add_argument("--output", default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--chunk", type=int, default=5, help="max new tasks this process (0=all)")
    return p.parse_args()


def _select_task_ids(env, n_tasks: int, seed: int, min_pfr: float = 0.0) -> list[str]:
    """Balanced feasible / infeasible references (≈ half each).

    Infeasible references are restricted to the near-boundary ones
    (``pose_feasible_ratio >= min_pfr``); deeply infeasible references stay
    hard-fail under every perturbation and yield tasks with no label variation.
    """
    feas, infeas = [], []
    for tid in sorted(env.trs_by_id):
        tr = env.trs_by_id[tid]
        if str(tr.get("case_type", "")) == "feasible_trajectory":
            feas.append(tid)
            continue
        pfr = float((tr.get("meta") or {}).get("pose_feasible_ratio", 1.0))
        if pfr >= min_pfr:
            infeas.append(tid)
    rng = np.random.default_rng(seed)
    rng.shuffle(feas)
    rng.shuffle(infeas)
    n_f = min(len(feas), (n_tasks + 1) // 2)
    n_i = min(len(infeas), n_tasks - n_f)
    if n_f + n_i < n_tasks:
        n_f = min(len(feas), n_tasks - n_i)
    out = []
    for i in range(max(n_f, n_i)):
        if i < n_f:
            out.append(feas[i])
        if i < n_i:
            out.append(infeas[i])
    return out[:n_tasks]


def _release() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def build_pool_for_task(
    cfg: ExperimentConfig,
    env,
    task_id: str,
    *,
    seed: int,
    max_r: int,
    max_s: int,
) -> dict:
    grasp_by_id, grasp_ids, initial_se2, pos0, rot0 = task_payload(env, task_id)
    if not se2_in_bounds(np.asarray(initial_se2, dtype=np.float64)):
        raise AssertionError(f"common-pool anchor OOD: {task_id}")
    mode_index = ModeIndex(num_grasps=len(grasp_ids), num_families=8)
    rcfg = make_repair_config(cfg)
    fa_fn, go_fn = make_local_costs(env, grasp_ids, pos0, rot0, cfg)
    bundle = generate_multiscale_candidates(initial_se2, cfg, seed=seed)

    candidates = []
    n_hp = 0
    n_ood_skip = 0
    t_hgdp = 0.0
    bh = bounds_hash("ebm")
    for i, (se2, s_vals, delta, meta) in enumerate(
        zip(bundle.se2_list, bundle.s_values, bundle.deltas, bundle.meta)
    ):
        if not se2_in_bounds(np.asarray(se2, dtype=np.float64)):
            n_ood_skip += 1
            continue
        t0 = time.perf_counter()
        hres, inputs = verify_se2_with_inputs(
            env.robot, env.obj_cmodel, grasp_by_id, grasp_ids,
            se2, pos0, rot0, mode_index, rcfg, drag_edge_mode="seeded_live",
        )
        t_hgdp += time.perf_counter() - t0
        valid_np = inputs.valid.detach().cpu().numpy().astype(bool)
        drag_np = inputs.drag_valid.detach().cpu().numpy().astype(bool)
        log_w = log_w_by_rs(inputs.valid, inputs.drag_valid, mode_index, max_r=max_r, max_s=max_s)
        key = cache_key(
            se2, tau_joint=rcfg.tau_joint,
            resample_kwargs=rcfg.resample_kwargs, grasp_ids=grasp_ids,
        )
        cache_p = cache_path_for_key(cfg.paths.mask_cache_dir, key)
        save_mask_entry(
            cache_p, key=key, se2=se2, valid=valid_np, drag_valid=drag_np,
            log_w_rs=log_w, tau_joint=rcfg.tau_joint,
            resample_kwargs=rcfg.resample_kwargs, grasp_ids=grasp_ids,
            meta={"task_id": task_id, "candidate_idx": i, **meta},
        )
        scores = score_surrogates(
            se2, s_vals, delta, bundle.ctrl0,
            local_cost_fn=fa_fn, go_cost_fn=go_fn,
            mode_index=mode_index, cfg=cfg,
        )
        n_rg = None if hres.n_rg_star is None else int(hres.n_rg_star)
        n_sw = None if hres.n_sw_star is None else int(hres.n_sw_star)
        c_star = float(hres.c_star)
        if hres.hard_pass:
            n_hp += 1
        candidates.append({
            "candidate_id": f"{task_id}_c{len(candidates)}",
            "task_id": task_id,
            "se2": np.asarray(se2, dtype=np.float64).tolist(),
            "s_values": np.asarray(s_vals, dtype=np.float64).tolist(),
            "delta": delta.detach().cpu().numpy().tolist(),
            "ctrl0": bundle.ctrl0.detach().cpu().numpy().tolist(),
            "meta": meta,
            "mask_key": key,
            "mask_path": str(cache_p),
            "hard_pass": bool(hres.hard_pass),
            "j_shgdp": float(hres.j_shgdp),
            "log_s_h": float(hres.log_s_h),
            "c_star": c_star,
            "n_rg_star": n_rg,
            "n_sw_star": n_sw,
            "n_rg_bar": None if hres.n_rg_bar is None else float(hres.n_rg_bar),
            "n_sw_bar": None if hres.n_sw_bar is None else float(hres.n_sw_bar),
            "scores": scores,
            "failure_reason": hres.failure_reason,
            "bounds_hash": bh,
        })
        del hres, inputs
        _release()

    return {
        "task_id": task_id,
        "n_candidates": len(candidates),
        "n_hard_pass": n_hp,
        "n_ood_skipped": n_ood_skip,
        "hard_pass_rate": float(n_hp) / max(len(candidates), 1),
        "runtime_hgdp": t_hgdp,
        "candidates": candidates,
        "initial_hard_pass": bool(candidates[0]["hard_pass"]) if candidates else False,
        **bounds_meta(),
    }


def _write_summary(out_dir: Path, tids: list[str], cfg: ExperimentConfig) -> dict:
    tasks = []
    missing = []
    for tid in tids:
        p = out_dir / f"{tid}.json"
        if p.is_file():
            tasks.append(load_json(p))
        else:
            missing.append(tid)
    n_cand = sum(t["n_candidates"] for t in tasks)
    n_hp = sum(t["n_hard_pass"] for t in tasks)
    r_hp = float(n_hp) / max(n_cand, 1)
    kinds = {"all_pass": [], "all_fail": [], "mixed": []}
    for t in tasks:
        n, hp = int(t["n_candidates"]), int(t["n_hard_pass"])
        key = "all_pass" if hp == n else ("all_fail" if hp == 0 else "mixed")
        kinds[key].append(t["task_id"])
    r_mixed = float(len(kinds["mixed"])) / max(len(tasks), 1)
    summary = {
        "n_tasks": len(tids),
        "n_done": len(tasks),
        "n_missing": len(missing),
        "n_candidates": n_cand,
        "n_hard_pass": n_hp,
        "hard_pass_rate": r_hp,
        "target_lo": cfg.data.hard_pass_target_lo,
        "target_hi": cfg.data.hard_pass_target_hi,
        # Within-task label variation: E2/E3 need candidates of both classes
        # inside a task, which a global hard-pass rate alone does not ensure.
        "n_mixed_tasks": len(kinds["mixed"]),
        "n_all_pass_tasks": len(kinds["all_pass"]),
        "n_all_fail_tasks": len(kinds["all_fail"]),
        "mixed_task_rate": r_mixed,
        "mixed_task_target": cfg.data.mixed_task_target,
        "all_pass_task_ids": kinds["all_pass"],
        "all_fail_task_ids": kinds["all_fail"],
        "config_hash": cfg.config_hash,
        "task_ids": tids,
        "missing_task_ids": missing,
        "warning": None,
        **bounds_meta(),
    }
    if missing:
        summary["warning"] = f"incomplete: {len(missing)}/{len(tids)} tasks remaining"
    elif r_hp > 0.8:
        summary["warning"] = "R_HP > 0.8: increase upper perturbation scales"
    elif r_hp < 0.3:
        summary["warning"] = "R_HP < 0.3: decrease perturbation"
    elif r_mixed < cfg.data.mixed_task_target:
        summary["warning"] = (
            f"mixed_task_rate {r_mixed:.2f} < {cfg.data.mixed_task_target:.2f}: "
            f"{len(kinds['all_pass'])} all-pass / {len(kinds['all_fail'])} all-fail tasks "
            "give E2/E3 no within-task ranking signal"
        )
    write_json(out_dir / "summary.json", summary)
    return summary


def main() -> None:
    ensure_pythonpath()
    args = _parse()
    cfg = load_config(args.config)
    seed0 = int(cfg.seed if args.seed is None else args.seed)
    out_dir = Path(args.output) if args.output else NEW_EXPERIMENT_ROOT / "datasets" / "cache" / "common_pool"
    out_dir.mkdir(parents=True, exist_ok=True)

    env = load_wrs_env(cfg, need_grasp_only=True)
    n_tasks = min(int(cfg.data.common_pool_tasks), len(env.trs_by_id))
    list_path = out_dir / "task_ids.json"
    frozen = load_json(list_path) if args.resume and list_path.is_file() else None
    bh = bounds_hash("ebm")
    if frozen and frozen.get("task_ids"):
        # Keep frozen task IDs when anchors stay in-domain; only replace OOD anchors.
        tids_all = list(frozen["task_ids"])
        replaced = 0
        for i, tid in enumerate(list(tids_all)):
            _, _, se2, _, _ = task_payload(env, tid)
            if se2_in_bounds(np.asarray(se2, dtype=np.float64)):
                continue
            # Replace this slot with a fresh in-domain task of similar kind.
            used = set(tids_all)
            kind = str(env.trs_by_id[tid].get("case_type", ""))
            alt = None
            for cand in _select_task_ids(env, len(env.trs_by_id), seed0 + 17 + i, cfg.data.min_pose_feasible_ratio):
                if cand in used:
                    continue
                if str(env.trs_by_id[cand].get("case_type", "")) != kind and kind:
                    continue
                _, _, se2_c, _, _ = task_payload(env, cand)
                if se2_in_bounds(np.asarray(se2_c, dtype=np.float64)):
                    alt = cand
                    break
            if alt is None:
                raise RuntimeError(f"no in-domain replacement for OOD anchor {tid}")
            tids_all[i] = alt
            replaced += 1
        write_json(list_path, {
            "task_ids": tids_all,
            "seed": seed0,
            "config_hash": cfg.config_hash,
            "replaced_ood_anchors": replaced,
            **bounds_meta(),
        })
        print(f"[select] keep frozen list n={len(tids_all)} replaced_ood={replaced}", flush=True)
    else:
        tids_all = _select_task_ids(env, n_tasks, seed0, cfg.data.min_pose_feasible_ratio)
        # Drop any accidental OOD anchors from selection.
        tids_all = [
            tid for tid in tids_all
            if se2_in_bounds(np.asarray(task_payload(env, tid)[2], dtype=np.float64))
        ][:n_tasks]
        write_json(list_path, {
            "task_ids": tids_all,
            "seed": seed0,
            "config_hash": cfg.config_hash,
            **bounds_meta(),
        })
        print(
            "[select] "
            + ", ".join(
                f"{tid}:{env.trs_by_id[tid].get('case_type', '?')}" for tid in tids_all
            ),
            flush=True,
        )

    start = int(args.task_start)
    end = int(args.task_end) if args.task_end is not None else len(tids_all)
    tids = tids_all[start:end]
    pending = []
    for i, tid in enumerate(tids):
        p = out_dir / f"{tid}.json"
        if args.resume and p.is_file():
            old = load_json(p)
            if old.get("config_hash") == cfg.config_hash and old.get("bounds_hash") == bh:
                continue
            print(f"[recompute] {tid} config/bounds hash mismatch", flush=True)
        pending.append((start + i, tid))
    if args.chunk > 0:
        pending = pending[: int(args.chunk)]
    print(
        f"[plan] range=[{start}:{end}] pending_this_run={len(pending)} "
        f"resume={args.resume} chunk={args.chunk}",
        flush=True,
    )

    max_r = int(cfg.e1.get("max_r", 10))
    max_s = int(cfg.e1.get("max_s", 10))
    for k, (idx, tid) in enumerate(pending):
        print(f"[pool] {tid} ({k+1}/{len(pending)} global={idx})", flush=True)
        result = build_pool_for_task(
            cfg, env, tid, seed=seed0 + idx, max_r=max_r, max_s=max_s,
        )
        write_json(out_dir / f"{tid}.json", {
            **result,
            "config_hash": cfg.config_hash,
            "protocol_version": cfg.protocol_version,
        })
        _release()

    summary = _write_summary(out_dir, tids_all, cfg)
    print(
        f"[done] n_done={summary['n_done']}/{summary['n_tasks']} "
        f"n_cand={summary['n_candidates']} n_hp={summary['n_hard_pass']} "
        f"R_HP={summary['hard_pass_rate']:.3f} "
        f"mixed={summary['n_mixed_tasks']} allpass={summary['n_all_pass_tasks']} "
        f"allfail={summary['n_all_fail_tasks']} warn={summary['warning']}",
        flush=True,
    )
    if summary["n_missing"]:
        print(f"[next] re-run same command to continue ({summary['n_missing']} left)", flush=True)


if __name__ == "__main__":
    main()
