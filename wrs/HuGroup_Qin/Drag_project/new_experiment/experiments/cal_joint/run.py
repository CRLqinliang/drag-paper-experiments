"""E04/E05 recalibration: frozen E02 σ-scales, regime-specific Langevin grids."""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from new_experiment.common.cal_hash import e04_knobs_hash, e05_knobs_hash
from new_experiment.common.cal_knobs import (
    DEFAULT_SCALE_FILE,
    DEFAULT_SCALES_PLAN,
    CalKnobs,
    E04CalKnobs,
    E05CalKnobs,
    SharedCalConfig,
    e04_to_yaml,
    e05_to_yaml,
    load_calibrated_scales,
    make_calibrated_repair_config,
    shared_to_yaml,
    verify_e02_scales,
    weights_for_method,
)
from new_experiment.common.config import load_config
from new_experiment.common.pool_utils import make_local_costs, task_ctrl
from new_experiment.common.results_io import load_json, write_json
from new_experiment.common.workspace_bounds import bounds_hash as workspace_bounds_hash
from new_experiment.common.wrs_env import load_wrs_env, task_payload
from new_experiment.core.bspline import resample_once
from new_experiment.core.mode_index import ModeIndex, action_matrix
from new_experiment.core.proposal import langevin_search
from new_experiment.core.progressive_repair import progressive_repair_ic
from new_experiment.core.repair_v2 import (
    _verify_se2,
    load_task_context_numeric,
    precompute_task_context,
    save_task_context_numeric,
    structural_config_fingerprint,
)
from new_experiment.core.selection import Candidate, select_hard_output
from new_experiment.experiments.e05_infeasible_repair.run import RepairTask
from new_experiment.paths import NEW_EXPERIMENT_ROOT, ensure_pythonpath

PROTOCOL_VERSION = "recal_v1"
E04_GRID = [
    E04CalKnobs(0.010, 0.3, 0.02),
    E04CalKnobs(0.005, 0.3, 0.02),
    E04CalKnobs(0.020, 0.3, 0.02),
    E04CalKnobs(0.010, 0.1, 0.02),
    E04CalKnobs(0.010, 0.5, 0.02),
    E04CalKnobs(0.010, 0.3, 0.01),
    E04CalKnobs(0.020, 0.5, 0.02),
    E04CalKnobs(0.010, 0.7, 0.02),
    E04CalKnobs(0.020, 0.7, 0.02),
]
E05_GRID = [
    E05CalKnobs(0.010, 0.02, DEFAULT_SCALES_PLAN),
    E05CalKnobs(0.005, 0.02, DEFAULT_SCALES_PLAN),
    E05CalKnobs(0.020, 0.02, DEFAULT_SCALES_PLAN),
    E05CalKnobs(0.010, 0.01, DEFAULT_SCALES_PLAN),
    E05CalKnobs(0.010, 0.02, ((0.3, 3), (0.7, 3), (1.5, 4))),
    E05CalKnobs(0.010, 0.02, ((1.0, 3), (2.0, 3), (3.0, 4))),
    E05CalKnobs(0.020, 0.02, ((1.0, 3), (2.0, 3), (3.0, 4))),
    E05CalKnobs(0.010, 0.02, ((1.5, 3), (3.0, 3), (4.0, 4))),
    E05CalKnobs(0.020, 0.02, ((1.5, 3), (3.0, 3), (4.0, 4))),
]


def _parse():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(NEW_EXPERIMENT_ROOT / "configs" / "experiment_opt.yaml"))
    p.add_argument("--out-config", default=str(NEW_EXPERIMENT_ROOT / "configs" / "experiment_calibrated.yaml"))
    p.add_argument(
        "--output",
        default=str(NEW_EXPERIMENT_ROOT / "experiments" / "cal_joint" / "results_recalibration"),
    )
    p.add_argument("--seed", type=int, default=None)
    p.add_argument(
        "--stage",
        choices=(
            "verify_e02_scales",
            "split_tasks",
            "e04_screen",
            "e04_select",
            "e04_validate",
            "e04_finalize",
            "e05_screen",
            "e05_select",
            "e05_validate",
            "e05_finalize",
            "finalize_config",
        ),
        required=True,
    )
    p.add_argument("--config-start", type=int, default=0)
    p.add_argument("--config-end", type=int, default=None)
    p.add_argument("--max-tasks", type=int, default=None, help="smoke: limit tasks per stage")
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    return p.parse_args()


def _safe_tid(tid: str) -> str:
    return str(tid).replace("/", "_")


def _c_star_bin(c: float) -> str:
    if c <= 1.0:
        return "1"
    if c <= 2.0:
        return "2"
    return "3+"


def _bin_hist(tasks: list[dict]) -> dict[str, float]:
    if not tasks:
        return {"1": 0.0, "2": 0.0, "3+": 0.0}
    counts = {"1": 0, "2": 0, "3+": 0}
    for t in tasks:
        counts[_c_star_bin(float(t["c_star"]))] += 1
    n = float(len(tasks))
    return {k: counts[k] / n for k in counts}


def _hist_l1(a: dict[str, float], b: dict[str, float]) -> float:
    return sum(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in ("1", "2", "3+"))


def split_tasks(pos_cal: list[dict], fail_cal: list[dict], cohort_hash: str) -> dict:
    # E04: choose 5 parents with n_tasks closest to 10 and C* hist closest to full.
    by_p: dict[str, list[dict]] = {}
    for t in pos_cal:
        by_p.setdefault(str(t["parent_id"]), []).append(t)
    parents = sorted(by_p)
    assert len(parents) == 10, f"expected 10 e04 parents, got {len(parents)}"
    full_hist = _bin_hist(pos_cal)
    best = None
    for combo in itertools.combinations(parents, 5):
        tasks = [t for p in combo for t in by_p[p]]
        n = len(tasks)
        dist_n = abs(n - 10)
        dist_h = _hist_l1(_bin_hist(tasks), full_hist)
        key = (dist_n, dist_h, tuple(sorted(combo)))
        if best is None or key < best[0]:
            best = (key, combo, tasks)
    assert best is not None
    screen_parents = set(best[1])
    e04_screen = sorted(best[2], key=lambda t: (t["parent_id"], t["task_id"]))
    e04_validate = sorted(
        [t for t in pos_cal if str(t["parent_id"]) not in screen_parents],
        key=lambda t: (t["parent_id"], t["task_id"]),
    )
    # Uneven parent task counts => nearest-to-10 may be 9 or 11; keep both sides covering all 20.
    assert len(e04_screen) + len(e04_validate) == len(pos_cal)
    assert abs(len(e04_screen) - 10) <= 1 and abs(len(e04_validate) - 10) <= 1

    # E05: parent-disjoint alternate sorted parents -> 5+5 parents, 10+10 tasks
    fail_by_p: dict[str, list[dict]] = {}
    for t in fail_cal:
        fail_by_p.setdefault(str(t["parent_id"]), []).append(t)
    fail_parents = sorted(fail_by_p)
    assert len(fail_parents) == 10
    e05_screen, e05_validate = [], []
    for i, pid in enumerate(fail_parents):
        rows = sorted(fail_by_p[pid], key=lambda t: t["task_id"])
        assert len(rows) == 2, f"e05 parent {pid} needs 2 tasks, got {len(rows)}"
        if i % 2 == 0:
            e05_screen.extend(rows)
        else:
            e05_validate.extend(rows)
    assert len(e05_screen) == 10 and len(e05_validate) == 10

    def _ids(rows):
        return [r["task_id"] for r in rows]

    def _pids(rows):
        return sorted({str(r["parent_id"]) for r in rows})

    out = {
        "cohort_hash": cohort_hash,
        "protocol_version": PROTOCOL_VERSION,
        "e04": {
            "screen_task_ids": _ids(e04_screen),
            "validate_task_ids": _ids(e04_validate),
            "screen_parents": _pids(e04_screen),
            "validate_parents": _pids(e04_validate),
        },
        "e05": {
            "screen_task_ids": _ids(e05_screen),
            "validate_task_ids": _ids(e05_validate),
            "screen_parents": _pids(e05_screen),
            "validate_parents": _pids(e05_validate),
        },
    }
    assert not set(out["e04"]["screen_task_ids"]) & set(out["e04"]["validate_task_ids"])
    assert not set(out["e04"]["screen_parents"]) & set(out["e04"]["validate_parents"])
    assert set(out["e04"]["screen_parents"]) | set(out["e04"]["validate_parents"]) == set(parents)
    assert not set(out["e05"]["screen_task_ids"]) & set(out["e05"]["validate_task_ids"])
    assert not set(out["e05"]["screen_parents"]) & set(out["e05"]["validate_parents"])
    assert set(out["e05"]["screen_parents"]) | set(out["e05"]["validate_parents"]) == set(fail_parents)
    assert len(out["e05"]["screen_parents"]) == 5 and len(out["e05"]["validate_parents"]) == 5
    return out


def _task_ckpt(out_dir: Path, exp: str, stage: str, cfg_idx: int, tid: str, seed: int) -> Path:
    d = out_dir / exp / f"{stage}_tasks" / f"{cfg_idx:03d}"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{_safe_tid(tid)}__s{seed}.json"


def _load_task_row(path: Path, *, scale_hash: str, cohort_hash: str, bounds_hash: str | None = None) -> dict | None:
    if not path.is_file():
        return None
    r = json.loads(path.read_text(encoding="utf-8"))
    if r.get("e02_scale_hash") != scale_hash or r.get("cohort_hash") != cohort_hash:
        return None
    if r.get("protocol_version") != PROTOCOL_VERSION:
        return None
    if bounds_hash is not None and r.get("bounds_hash") != bounds_hash:
        return None
    return r


def _commit_task_row(path: Path, row: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(row, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)


def _run_e04_trial(env, cfg, shared: SharedCalConfig, knobs: E04CalKnobs, task, seed: int) -> dict:
    from dataclasses import replace
    flat = CalKnobs(
        lambda_gen=shared.lambda_gen,
        step_size=knobs.step_size,
        init_scale=knobs.init_scale,
        noise_std=knobs.noise_std,
        experiment="e04",
    )
    weights = weights_for_method("j_esdp", cfg, flat)
    rcfg = make_calibrated_repair_config(cfg, flat, weights)
    rcfg = replace(rcfg, scales=load_calibrated_scales("j_esdp", shared.scale_file))
    payload_tid = task.get("pool_task_id") or task["task_id"]
    grasp_by_id, grasp_ids, _, pos0, rot0 = task_payload(env, payload_tid)
    mode_index = ModeIndex(num_grasps=len(grasp_ids), num_families=8)
    fa_fn, _ = make_local_costs(env, grasp_ids, pos0, rot0, cfg)
    c0 = np.asarray(task_ctrl(task), dtype=np.float64)
    ctrl0 = torch.as_tensor(c0, dtype=torch.float64)
    interior_mask = np.zeros(rcfg.n_ctrl, dtype=bool)
    interior_mask[1:-1] = True
    from new_experiment.common.workspace_bounds import assert_se2_in_ebm_domain
    tau0 = resample_once(c0, **rcfg.resample_kwargs, degree=rcfg.degree)
    assert_se2_in_ebm_domain(tau0.se2, name=f"cal_tau0:{task.get('task_id')}")
    h0 = _verify_se2(env.robot, env.obj_cmodel, grasp_by_id, grasp_ids, tau0.se2, pos0, rot0, mode_index, rcfg)
    c0v = float(h0.c_star)
    tau0_cand = Candidate(
        candidate_id="tau0", j_shgdp=float(h0.j_shgdp), dev=0.0,
        hard_pass=bool(h0.hard_pass), is_initial=True, c_star=c0v,
    )
    A = action_matrix(mode_index, rcfg.mu_rg, rcfg.mu_sw, dtype=torch.float64)
    t0 = time.perf_counter()
    props = []
    for i in range(rcfg.S):
        props.append(langevin_search(
            ctrl0, interior_mask, fa_fn, A, weights,
            num_steps=rcfg.opt_steps, lr=rcfg.lr, noise_std=rcfg.noise_std,
            resample_kwargs=rcfg.resample_kwargs, degree=rcfg.degree,
            seed=seed + i, mode_index=mode_index,
            lambda_rg=rcfg.lambda_rg, lambda_sw=rcfg.lambda_sw,
            scales=rcfg.scales,
            opt_scale_xy=rcfg.opt_scale_xy, opt_scale_theta=rcfg.opt_scale_theta,
            init_perturb_std=rcfg.init_perturb_std,
        ))
    short = sorted(props, key=lambda p: float(p.j_pr))[: rcfg.K]
    omega, h_by_id = [], {}
    for i, pr in enumerate(short):
        assert_se2_in_ebm_domain(np.asarray(pr.se2, dtype=np.float64), name=f"cal_short_{i}")
        h = _verify_se2(
            env.robot, env.obj_cmodel, grasp_by_id, grasp_ids, pr.se2, pos0, rot0, mode_index, rcfg,
        )
        cid = f"p{i}"
        if h.hard_pass:
            omega.append(Candidate(
                candidate_id=cid, j_shgdp=float(h.j_shgdp), dev=0.0,
                hard_pass=True, c_star=float(h.c_star),
            ))
        h_by_id[cid] = h
    sel = select_hard_output(omega, tau0_cand)
    if sel.selected is None or sel.selected.candidate_id == "tau0":
        h1 = h0
    else:
        h1 = h_by_id[sel.selected.candidate_id]
    c1 = float(h1.c_star)
    return {
        "task_id": task["task_id"],
        "parent_id": task.get("parent_id"),
        "seed": int(seed),
        "zero_release": bool(h1.hard_pass and c1 == 0.0),
        "final_hard_pass": bool(h1.hard_pass),
        "initial_c_star": c0v if math.isfinite(c0v) else None,
        "final_c_star": c1 if math.isfinite(c1) else None,
        "initial_j_shgdp": float(h0.j_shgdp) if math.isfinite(h0.j_shgdp) else None,
        "final_j_shgdp": float(h1.j_shgdp) if math.isfinite(h1.j_shgdp) else None,
        "num_proposals": int(rcfg.S),
        "num_hgdp_calls": 1 + len(short),
        "runtime_s": time.perf_counter() - t0,
    }


def _ctx_cache_dir(out_dir: Path) -> Path:
    d = out_dir / "task_context_cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _get_fail_context(env, cfg, flat: CalKnobs, shared: SharedCalConfig, spec, out_dir: Path):
    from dataclasses import replace
    tid = spec["task_id"]
    payload_tid = spec.get("pool_task_id") or tid
    grasp_by_id, grasp_ids, _, pos0, rot0 = task_payload(env, payload_tid)
    weights = weights_for_method("j_esdp_union_mask", cfg, flat)
    rcfg = make_calibrated_repair_config(cfg, flat, weights)
    rcfg = replace(rcfg, scales=load_calibrated_scales("j_esdp", shared.scale_file))
    ref_se2 = np.asarray(spec["reference_se2"], dtype=np.float64)
    ctrl_exact = task_ctrl(spec)
    fp = structural_config_fingerprint(rcfg)
    cache = _ctx_cache_dir(out_dir) / f"{_safe_tid(tid)}__{fp}.npz"
    ctx = None
    if cache.is_file():
        ctx = load_task_context_numeric(
            cache,
            fingerprint=fp,
            fa_rt=env.fa_rt,
            grasp_feat_cpu=env.grasp_feat_cpu,
            grasp_ids=grasp_ids,
            pos0=pos0,
            rot0=rot0,
            h_e=env.h_e,
            t_e=env.t_e,
        )
    if ctx is None:
        ctx = precompute_task_context(
            env.robot, env.obj_cmodel, grasp_by_id, grasp_ids, ref_se2, pos0, rot0,
            env.fa_rt, env.grasp_feat_cpu, env.h_e, env.t_e, rcfg, task_id=tid,
            ctrl_override=ctrl_exact,
        )
        save_task_context_numeric(cache, ctx, fp)
    return grasp_by_id, grasp_ids, pos0, rot0, ref_se2, weights, rcfg, ctx


def _run_e05_trial(env, cfg, shared: SharedCalConfig, knobs: E05CalKnobs, spec, seed: int, ti: int, out_dir: Path) -> dict:
    from dataclasses import replace
    flat = CalKnobs(
        lambda_gen=shared.lambda_gen,
        step_size=knobs.step_size,
        init_scale=0.0,
        noise_std=knobs.noise_std,
        scales_plan=knobs.scales_plan,
        experiment="e05",
    )
    grasp_by_id, grasp_ids, pos0, rot0, ref_se2, weights, rcfg, ctx = _get_fail_context(
        env, cfg, flat, shared, spec, out_dir,
    )
    task = RepairTask(
        task_id=spec["task_id"], grasp_by_id=grasp_by_id, grasp_ids=grasp_ids,
        initial_se2=ref_se2, pos0=pos0, rot0=rot0, context=ctx,
    )
    t0 = time.perf_counter()
    result = progressive_repair_ic(
        task, rcfg,
        robot=env.robot, obj_cmodel=env.obj_cmodel,
        fa_rt=env.fa_rt, gf_cpu=env.grasp_feat_cpu, h_e=env.h_e, t_e=env.t_e,
        mode="union_regions", max_patches=3,
        seed_base=seed + ti * 17,
        k_verify=rcfg.K, opt_steps=rcfg.opt_steps,
        scales_plan=knobs.scales_plan,
        reference_n_ctrl=rcfg.n_ctrl,
        shortlist_mode="j_pr",
    )
    c_star = result.selected_c_star
    return {
        "task_id": spec["task_id"],
        "parent_id": spec.get("parent_id"),
        "seed": int(seed),
        "recovered": bool(result.recovered),
        "zero_release": bool(result.recovered and c_star is not None and float(c_star) == 0.0),
        "final_n_switch": result.selected_n_sw,
        "num_hgdp_calls": 1 + int(result.n_verifies_total),
        "n_rounds": int(result.n_patches_run),
        "runtime_s": time.perf_counter() - t0,
    }


def _metrics_e04(rows: list[dict]) -> dict:
    n = len(rows)
    if not n:
        return {
            "R0_trial": 0.0, "mean_delta_C_star": 0.0,
            "mean_delta_J_shgdp_positive": 0.0, "hard_pass_retention": 0.0,
            "mean_runtime": 0.0, "n_rows": 0,
        }
    r0 = float(np.mean([bool(r["zero_release"]) for r in rows]))
    hp = float(np.mean([bool(r["final_hard_pass"]) for r in rows]))
    dcs = [
        float(r["final_c_star"]) - float(r["initial_c_star"])
        for r in rows
        if r.get("final_c_star") is not None and r.get("initial_c_star") is not None
    ]
    djs = [
        float(r["final_j_shgdp"]) - float(r["initial_j_shgdp"])
        for r in rows
        if (
            r.get("final_c_star") is not None and float(r["final_c_star"]) > 0.0
            and r.get("final_j_shgdp") is not None and r.get("initial_j_shgdp") is not None
        )
    ]
    return {
        "R0_trial": r0,
        "mean_delta_C_star": float(np.mean(dcs)) if dcs else 0.0,
        "mean_delta_J_shgdp_positive": float(np.mean(djs)) if djs else 0.0,
        "hard_pass_retention": hp,
        "mean_runtime": float(np.mean([float(r["runtime_s"]) for r in rows])),
        "n_rows": n,
    }


def _metrics_e05(rows: list[dict]) -> dict:
    n = len(rows)
    tids = sorted({r["task_id"] for r in rows})
    r_trial = float(np.mean([bool(r["recovered"]) for r in rows])) if n else 0.0
    r_task = float(np.mean([
        any(r["recovered"] for r in rows if r["task_id"] == tid) for tid in tids
    ])) if tids else 0.0
    r0_task = float(np.mean([
        any(r["zero_release"] for r in rows if r["task_id"] == tid) for tid in tids
    ])) if tids else 0.0
    nsw = [float(r["final_n_switch"]) for r in rows if r.get("recovered") and r.get("final_n_switch") is not None]
    return {
        "R_trial": r_trial,
        "R_task": r_task,
        "R0_task": r0_task,
        "mean_N_sw_star": float(np.mean(nsw)) if nsw else 0.0,
        "mean_runtime": float(np.mean([float(r["runtime_s"]) for r in rows])) if n else 0.0,
        "n_rows": n,
        "n_task": len(tids),
    }


def _rank_key_e04(m: dict, cfg_idx: int):
    return (
        -float(m["R0_trial"]),
        float(m["mean_delta_C_star"]),
        float(m["mean_delta_J_shgdp_positive"]),
        -float(m["hard_pass_retention"]),
        float(m["mean_runtime"]),
        int(cfg_idx),
    )


def _rank_key_e05(m: dict, cfg_idx: int):
    return (
        -float(m["R_trial"]),
        -float(m["R_task"]),
        -float(m["R0_task"]),
        float(m["mean_N_sw_star"]),
        float(m["mean_runtime"]),
        int(cfg_idx),
    )


def _select_tasks(blob: dict, ids: list[str]) -> list[dict]:
    by_id = {t["task_id"]: t for t in blob["calibration"]}
    return [by_id[i] for i in ids]


def _write_cfg_summary(out_dir: Path, exp: str, stage: str, result: dict) -> None:
    d = out_dir / exp / f"{stage}_ckpt"
    d.mkdir(parents=True, exist_ok=True)
    write_json(d / f"{int(result['config_idx']):03d}.json", result)


def _merge_cfg_summaries(out_dir: Path, exp: str, stage: str) -> list[dict]:
    d = out_dir / exp / f"{stage}_ckpt"
    rows = []
    if d.is_dir():
        for p in sorted(d.glob("*.json")):
            rows.append(load_json(p))
    rows.sort(key=lambda r: tuple(r["rank_key"]))
    return rows


def _eval_e04_grid(env, cfg, shared, grid, tasks, seeds, out_dir, stage, scale_hash, cohort_hash, resume, bh):
    results = []
    for cfg_idx, knobs in grid:
        rows = []
        for ti, task in enumerate(tasks):
            for seed in seeds:
                path = _task_ckpt(out_dir, "e04", stage, cfg_idx, task["task_id"], seed)
                cached = _load_task_row(
                    path, scale_hash=scale_hash, cohort_hash=cohort_hash, bounds_hash=bh,
                ) if resume else None
                if cached is not None:
                    rows.append(cached)
                    continue
                row = _run_e04_trial(env, cfg, shared, knobs, task, int(seed))
                row.update({
                    "experiment": "e04",
                    "stage": stage,
                    "config_idx": int(cfg_idx),
                    "knobs": e04_to_yaml(knobs),
                    "cohort_hash": cohort_hash,
                    "e02_scale_hash": scale_hash,
                    "bounds_hash": bh,
                    "protocol_version": PROTOCOL_VERSION,
                    "cal_knobs_hash": e04_knobs_hash(shared, knobs),
                })
                _commit_task_row(path, row)
                rows.append(row)
                print(f"[cal:e04:{stage}] cfg={cfg_idx} {len(rows)}/{len(tasks)*len(seeds)} {task['task_id']}", flush=True)
        metrics = _metrics_e04(rows)
        result = {
            "config_idx": int(cfg_idx),
            "knobs": e04_to_yaml(knobs),
            "metrics": metrics,
            "rank_key": list(_rank_key_e04(metrics, cfg_idx)),
            "e02_scale_hash": scale_hash,
            "cohort_hash": cohort_hash,
            "bounds_hash": bh,
            "cal_knobs_hash": e04_knobs_hash(shared, knobs),
        }
        _write_cfg_summary(out_dir, "e04", stage, result)
        results.append(result)
    results.sort(key=lambda r: tuple(r["rank_key"]))
    return results


def _eval_e05_grid(env, cfg, shared, grid, tasks, seeds, out_dir, stage, scale_hash, cohort_hash, resume, seed0, bh):
    results = []
    for cfg_idx, knobs in grid:
        rows = []
        for ti, spec in enumerate(tasks):
            for seed in seeds:
                path = _task_ckpt(out_dir, "e05", stage, cfg_idx, spec["task_id"], seed)
                cached = _load_task_row(
                    path, scale_hash=scale_hash, cohort_hash=cohort_hash, bounds_hash=bh,
                ) if resume else None
                if cached is not None:
                    rows.append(cached)
                    continue
                row = _run_e05_trial(env, cfg, shared, knobs, spec, seed0 + int(seed), ti, out_dir)
                row.update({
                    "experiment": "e05",
                    "stage": stage,
                    "config_idx": int(cfg_idx),
                    "knobs": e05_to_yaml(knobs),
                    "cohort_hash": cohort_hash,
                    "e02_scale_hash": scale_hash,
                    "bounds_hash": bh,
                    "protocol_version": PROTOCOL_VERSION,
                    "cal_knobs_hash": e05_knobs_hash(shared, knobs),
                })
                _commit_task_row(path, row)
                rows.append(row)
                print(f"[cal:e05:{stage}] cfg={cfg_idx} {len(rows)}/{len(tasks)*len(seeds)} {spec['task_id']}", flush=True)
        metrics = _metrics_e05(rows)
        result = {
            "config_idx": int(cfg_idx),
            "knobs": e05_to_yaml(knobs),
            "metrics": metrics,
            "rank_key": list(_rank_key_e05(metrics, cfg_idx)),
            "e02_scale_hash": scale_hash,
            "cohort_hash": cohort_hash,
            "bounds_hash": bh,
            "cal_knobs_hash": e05_knobs_hash(shared, knobs),
        }
        _write_cfg_summary(out_dir, "e05", stage, result)
        results.append(result)
    results.sort(key=lambda r: tuple(r["rank_key"]))
    return results


def _write_calibrated_yaml(
    base_config: Path,
    out_config: Path,
    shared: SharedCalConfig,
    e04: E04CalKnobs,
    e05: E05CalKnobs,
):
    with base_config.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    raw = copy.deepcopy(raw)
    raw["cal"] = {
        "shared": shared_to_yaml(shared),
        "e04": e04_to_yaml(e04),
        "e05": e05_to_yaml(e05),
    }
    raw["proposal"]["step_size"] = e04.step_size
    raw["proposal"]["init_scale"] = e04.init_scale
    with out_config.open("w", encoding="utf-8") as f:
        yaml.safe_dump(raw, f, sort_keys=False, default_flow_style=False)


def main():
    ensure_pythonpath()
    args = _parse()
    cfg = load_config(args.config)
    seed0 = int(cfg.seed if args.seed is None else args.seed)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.stage == "verify_e02_scales":
        stats, h = verify_e02_scales(DEFAULT_SCALE_FILE)
        manifest = NEW_EXPERIMENT_ROOT / "experiments" / "e02_surrogate_ranking" / "results" / "e02_split_manifest.json"
        split = load_json(manifest) if manifest.is_file() else {}
        write_json(out_dir / "e02_scale_check.json", {
            "scale_file": str(DEFAULT_SCALE_FILE),
            "e02_scale_hash": h,
            "stats": stats,
            "calibration_task_ids": split.get("calibration_task_ids"),
            "n_calibration_tasks": split.get("n_calibration_tasks"),
            "pool_provenance_hash": split.get("pool_provenance_hash"),
        })
        print(f"[cal] e02_scale_hash={h}", flush=True)
        return

    pos_blob = load_json(NEW_EXPERIMENT_ROOT / "datasets" / "cache" / "feasible_costly.json")
    fail_blob = load_json(NEW_EXPERIMENT_ROOT / "datasets" / "cache" / "infeasible_repair.json")
    ch_pos, ch_fail = pos_blob.get("cohort_hash"), fail_blob.get("cohort_hash")
    assert ch_pos and ch_fail and ch_pos == ch_fail, f"cohort_hash mismatch {ch_pos} vs {ch_fail}"
    cohort_hash = ch_pos
    stamp = out_dir / "cohort_hash.txt"
    if stamp.is_file():
        prev = stamp.read_text().strip()
        assert prev == cohort_hash, f"refuse resume: {prev} != {cohort_hash}; archive {out_dir}"
    else:
        stamp.write_text(cohort_hash + "\n")

    scale_stats, scale_hash = verify_e02_scales(DEFAULT_SCALE_FILE)
    shared = SharedCalConfig(lambda_gen=0.25, scale_file=str(DEFAULT_SCALE_FILE), scale_hash=scale_hash)
    bh = workspace_bounds_hash("ebm")
    assert pos_blob.get("bounds_hash") == bh and fail_blob.get("bounds_hash") == bh, (
        f"cohort bounds_hash mismatch: {pos_blob.get('bounds_hash')} / {fail_blob.get('bounds_hash')} != {bh}"
    )

    if args.stage == "split_tasks":
        split = split_tasks(list(pos_blob["calibration"]), list(fail_blob["calibration"]), cohort_hash)
        # no overlap with test
        test_ids = {t["task_id"] for t in pos_blob["test"]} | {t["task_id"] for t in fail_blob["test"]}
        test_parents = {str(t["parent_id"]) for t in pos_blob["test"]} | {str(t["parent_id"]) for t in fail_blob["test"]}
        for side in ("e04", "e05"):
            assert not set(split[side]["screen_task_ids"]) & test_ids
            assert not set(split[side]["validate_task_ids"]) & test_ids
            assert not set(split[side]["screen_parents"]) & test_parents
            assert not set(split[side]["validate_parents"]) & test_parents
        write_json(out_dir / "cal_task_split.json", split)
        write_json(out_dir / "scale_audit.json", {
            "note": "diagnostic only; do not retune scales from this file",
            "e02_scale_hash": scale_hash,
            "e02_stats": scale_stats,
            "ratio_std_pos_over_esdp": (
                float(scale_stats["j_pos"]["std"]) / float(scale_stats["j_esdp"]["std"])
            ),
        })
        print(f"[cal] wrote cal_task_split.json e04={len(split['e04']['screen_task_ids'])}+{len(split['e04']['validate_task_ids'])}", flush=True)
        return

    split_path = out_dir / "cal_task_split.json"
    assert split_path.is_file(), f"missing {split_path}; run split_tasks"
    split = load_json(split_path)
    assert split.get("cohort_hash") == cohort_hash

    if args.stage == "finalize_config":
        e04_best = load_json(out_dir / "e04" / "best.json")
        e05_best = load_json(out_dir / "e05" / "best.json")
        e04 = E04CalKnobs(**e04_best["knobs"])
        e05_raw = e05_best["knobs"]
        e05 = E05CalKnobs(
            step_size=float(e05_raw["step_size"]),
            noise_std=float(e05_raw["noise_std"]),
            scales_plan=tuple((float(a), int(b)) for a, b in e05_raw["scales_plan"]),
        )
        _write_calibrated_yaml(Path(args.config), Path(args.out_config), shared, e04, e05)
        write_json(out_dir / "calibration_manifest.json", {
            "cohort_hash": cohort_hash,
            "e02_scale_hash": scale_hash,
            "e04_knobs_hash": e04_knobs_hash(shared, e04),
            "e05_knobs_hash": e05_knobs_hash(shared, e05),
            "e04_best": e04_best,
            "e05_best": e05_best,
            "out_config": str(args.out_config),
            "protocol_version": PROTOCOL_VERSION,
        })
        print(f"[cal] finalize_config -> {args.out_config}", flush=True)
        return

    # Grid evaluation stages need WRS.
    if args.stage in ("e04_select", "e04_finalize", "e05_select", "e05_finalize"):
        env = None
    else:
        env = load_wrs_env(cfg, need_grasp_only=False)

    if args.stage == "e04_screen":
        tasks = _select_tasks(pos_blob, split["e04"]["screen_task_ids"])
        if args.max_tasks is not None:
            tasks = tasks[: int(args.max_tasks)]
        indexed = list(enumerate(E04_GRID))
        c0, c1 = int(args.config_start), int(args.config_end) if args.config_end is not None else len(indexed)
        grid = indexed[c0:c1]
        results = _eval_e04_grid(
            env, cfg, shared, grid, tasks, [0], out_dir, "screen",
            scale_hash, cohort_hash, bool(args.resume), bh,
        )
        merged = _merge_cfg_summaries(out_dir, "e04", "screen")
        write_json(out_dir / "e04" / "screen_summary.json", {"results": merged, "stage": "screen"})
        print(f"[cal] e04_screen shard={len(results)} merged={len(merged)}", flush=True)
        return

    if args.stage == "e04_select":
        ranked = _merge_cfg_summaries(out_dir, "e04", "screen")
        if len(ranked) != len(E04_GRID):
            raise RuntimeError(f"e04 screen incomplete: {len(ranked)}/{len(E04_GRID)}")
        write_json(out_dir / "e04" / "screen_summary.json", {"results": ranked, "stage": "screen"})
        top = ranked[:2]
        write_json(out_dir / "e04" / "screen_top2.json", {"top": top})
        print(f"[cal] e04_select top={[t['config_idx'] for t in top]}", flush=True)
        return

    if args.stage == "e04_validate":
        top = load_json(out_dir / "e04" / "screen_top2.json")["top"]
        top_ids = {int(t["config_idx"]) for t in top}
        indexed = [(int(t["config_idx"]), E04CalKnobs(**t["knobs"])) for t in top]
        c0, c1 = int(args.config_start), int(args.config_end) if args.config_end is not None else len(indexed)
        grid = indexed[c0:c1]
        tasks = _select_tasks(pos_blob, split["e04"]["validate_task_ids"])
        results = _eval_e04_grid(
            env, cfg, shared, grid, tasks, [0, 1, 2], out_dir, "validate",
            scale_hash, cohort_hash, bool(args.resume), bh,
        )
        merged = [
            r for r in _merge_cfg_summaries(out_dir, "e04", "validate")
            if int(r["config_idx"]) in top_ids
        ]
        write_json(out_dir / "e04" / "validate_summary.json", {"results": merged, "stage": "validate"})
        print(f"[cal] e04_validate shard={len(results)} merged={len(merged)}", flush=True)
        return

    if args.stage == "e04_finalize":
        top = load_json(out_dir / "e04" / "screen_top2.json")["top"]
        top_ids = {int(t["config_idx"]) for t in top}
        ranked = [
            r for r in _merge_cfg_summaries(out_dir, "e04", "validate")
            if int(r["config_idx"]) in top_ids
        ]
        if len(ranked) != 2:
            raise RuntimeError(f"e04 validate incomplete: {len(ranked)}/2")
        write_json(out_dir / "e04" / "validate_summary.json", {"results": ranked, "stage": "validate"})
        best = ranked[0]
        write_json(out_dir / "e04" / "best.json", best)
        print(f"[cal] e04_finalize cfg={best['config_idx']} R0={best['metrics']['R0_trial']}", flush=True)
        return

    if args.stage == "e05_screen":
        tasks = _select_tasks(fail_blob, split["e05"]["screen_task_ids"])
        if args.max_tasks is not None:
            tasks = tasks[: int(args.max_tasks)]
        indexed = list(enumerate(E05_GRID))
        c0, c1 = int(args.config_start), int(args.config_end) if args.config_end is not None else len(indexed)
        grid = [
            (i, E05CalKnobs(
                step_size=float(E05_GRID[i].step_size),
                noise_std=float(E05_GRID[i].noise_std),
                scales_plan=E05_GRID[i].scales_plan,
            ))
            for i, _ in indexed[c0:c1]
        ]
        results = _eval_e05_grid(
            env, cfg, shared, grid, tasks, [0], out_dir, "screen",
            scale_hash, cohort_hash, bool(args.resume), seed0, bh,
        )
        merged = _merge_cfg_summaries(out_dir, "e05", "screen")
        write_json(out_dir / "e05" / "screen_summary.json", {"results": merged, "stage": "screen"})
        print(f"[cal] e05_screen shard={len(results)} merged={len(merged)}", flush=True)
        return

    if args.stage == "e05_select":
        ranked = _merge_cfg_summaries(out_dir, "e05", "screen")
        if len(ranked) != len(E05_GRID):
            raise RuntimeError(f"e05 screen incomplete: {len(ranked)}/{len(E05_GRID)}")
        write_json(out_dir / "e05" / "screen_summary.json", {"results": ranked, "stage": "screen"})
        top = ranked[:2]
        write_json(out_dir / "e05" / "screen_top2.json", {"top": top})
        print(f"[cal] e05_select top={[t['config_idx'] for t in top]}", flush=True)
        return

    if args.stage == "e05_validate":
        top = load_json(out_dir / "e05" / "screen_top2.json")["top"]
        top_ids = {int(t["config_idx"]) for t in top}
        indexed = []
        for t in top:
            kn = t["knobs"]
            indexed.append((
                int(t["config_idx"]),
                E05CalKnobs(
                    step_size=float(kn["step_size"]),
                    noise_std=float(kn["noise_std"]),
                    scales_plan=tuple((float(a), int(b)) for a, b in kn["scales_plan"]),
                ),
            ))
        c0, c1 = int(args.config_start), int(args.config_end) if args.config_end is not None else len(indexed)
        grid = indexed[c0:c1]
        tasks = _select_tasks(fail_blob, split["e05"]["validate_task_ids"])
        results = _eval_e05_grid(
            env, cfg, shared, grid, tasks, [0, 1, 2], out_dir, "validate",
            scale_hash, cohort_hash, bool(args.resume), seed0, bh,
        )
        merged = [
            r for r in _merge_cfg_summaries(out_dir, "e05", "validate")
            if int(r["config_idx"]) in top_ids
        ]
        write_json(out_dir / "e05" / "validate_summary.json", {"results": merged, "stage": "validate"})
        print(f"[cal] e05_validate shard={len(results)} merged={len(merged)}", flush=True)
        return

    if args.stage == "e05_finalize":
        top = load_json(out_dir / "e05" / "screen_top2.json")["top"]
        top_ids = {int(t["config_idx"]) for t in top}
        ranked = [
            r for r in _merge_cfg_summaries(out_dir, "e05", "validate")
            if int(r["config_idx"]) in top_ids
        ]
        if len(ranked) != 2:
            raise RuntimeError(f"e05 validate incomplete: {len(ranked)}/2")
        write_json(out_dir / "e05" / "validate_summary.json", {"results": ranked, "stage": "validate"})
        best = ranked[0]
        write_json(out_dir / "e05" / "best.json", best)
        print(f"[cal] e05_finalize cfg={best['config_idx']} R_trial={best['metrics']['R_trial']}", flush=True)
        return

    raise ValueError(args.stage)


if __name__ == "__main__":
    main()
