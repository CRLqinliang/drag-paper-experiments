"""Isolated checks and ablations for the connectivity paper (2026-11-23).

No existing experiment result or manuscript is modified. All new artifacts live
in ral_v2/connectivity_supplement_20261123.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import socket
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "ral_v2" / "connectivity_supplement_20261123"
OBJECTS = ("bottle", "bunny", "big_screwer", "mug", "pitcher", "long_bench", "big_box")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def graph_metrics(valid, drag, lam=0.25):
    """Exact counts (Python integers), minimum releases, and reference mass.

    A segment mode must pass its two endpoint nodes and its transfer. Internal
    transits connect every pair of admissible modes, including stay. Therefore
    the total count is the product of the numbers of admissible segment modes.
    A min-plus/count recursion retains the multiplicity of optimal paths.
    """
    valid = np.asarray(valid, dtype=bool)
    drag = np.asarray(drag, dtype=bool)
    if valid.ndim != 2 or valid.shape[0] < 2 or drag.shape != (valid.shape[0] - 1, valid.shape[1]):
        raise ValueError("invalid graph mask shapes")
    active = valid[:-1] & valid[1:] & drag
    nseg, nmodes = active.shape
    if nmodes < 2:
        raise ValueError("reference release prior needs at least two modes")
    sizes = active.sum(axis=1)
    if not sizes.all():
        return {"c_star": None, "log_w_total": None, "log_w_min": None,
                "w_total": "0", "w_min": "0", "j_hgdp": None}
    total = math.prod(int(n) for n in sizes)
    costs = np.where(active[0], 0, nseg + 1)
    counts = [int(a) for a in active[0]]
    mass = active[0].astype(float) / nmodes
    scale = float(mass.sum())
    log_mass = math.log(scale)
    mass /= scale
    if nseg > 1:
        pst = math.exp(-lam / (nseg - 1))
        other = -math.expm1(-lam / (nseg - 1)) / (nmodes - 1)
    for layer in range(1, nseg):
        by_cost = defaultdict(int)
        for c, w in zip(costs, counts):
            if w:
                by_cost[int(c)] += w
        levels = sorted(by_cost)
        c0 = levels[0]
        next_costs = np.full(nmodes, nseg + 1, dtype=int)
        next_counts = [0] * nmodes
        for v in np.flatnonzero(active[layer]):
            same_c, same_w = int(costs[v]), counts[v]
            other_c = c0
            other_w = by_cost[c0] - (same_w if same_c == c0 else 0)
            if not other_w:
                other_c = levels[1] if len(levels) > 1 else nseg + 1
                other_w = by_cost.get(other_c, 0)
            best = min(same_c if same_w else nseg + 1, other_c + 1 if other_w else nseg + 1)
            next_costs[v] = best
            next_counts[v] = (same_w if same_w and same_c == best else 0) + (other_w if other_w and other_c + 1 == best else 0)
        costs, counts = next_costs, next_counts
        mass = active[layer] * ((pst - other) * mass + other * mass.sum())
        scale = float(mass.sum())
        log_mass += math.log(scale)
        mass /= scale
    cmin = int(min(c for c, w in zip(costs, counts) if w))
    wmin = sum(w for c, w in zip(costs, counts) if c == cmin)
    return {"c_star": cmin, "log_w_total": math.log(total), "log_w_min": math.log(wmin),
            "w_total": str(total), "w_min": str(wmin), "j_hgdp": -log_mass}


def self_test():
    rng = np.random.default_rng(20261123)
    n = 0
    for nmodes in (2, 3, 4):
        for nseg in (1, 2, 3, 4):
            for _ in range(30):
                valid = rng.random((nseg + 1, nmodes)) > 0.25
                drag = rng.random((nseg, nmodes)) > 0.3
                active = valid[:-1] & valid[1:] & drag
                paths = [z for z in itertools.product(range(nmodes), repeat=nseg)
                         if all(active[l, u] for l, u in enumerate(z))]
                got = graph_metrics(valid, drag)
                assert int(got["w_total"]) == len(paths)
                if paths:
                    releases = [sum(a != b for a, b in zip(z, z[1:])) for z in paths]
                    assert got["c_star"] == min(releases)
                    assert int(got["w_min"]) == releases.count(min(releases))
                    pst = math.exp(-0.25 / (nseg - 1)) if nseg > 1 else 1.0
                    po = (1 - pst) / (nmodes - 1)
                    prob = sum((1 / nmodes) * pst ** (nseg - 1 - r) * po ** r for r in releases)
                    assert math.isclose(got["j_hgdp"], -math.log(prob), abs_tol=1e-10)
                n += 1
    save(OUT / "metric_validation.json", {"exhaustive_tiny_graph_cases": n, "passed": True})
    print("exact count/prior recursion validated against", n, "exhaustively enumerated graphs", flush=True)


def hard_audit():
    """Replay all saved hard generations and prefix selections without new IK."""
    all_out = {}
    examples = []
    for oid in OBJECTS:
        for kind in ("refinement", "repair"):
            base = ROOT / "ral_v2" / oid / "results" / f"RAL_paired_paired_flat_v1_G20_{kind}"
            source = rows(base / "trials.jsonl")
            hard = [r for r in source if r.get("method") in ("cma_hard", "cma_hard_lex")]
            stats = Counter()
            budget_stats = {k: Counter() for k in (10, 30, 60, 110)}
            tasks = set()
            for r in hard:
                p = base / r["candidate_json"]
                if not p.is_file():
                    stats["missing_candidate_files"] += 1
                    continue
                b = json.loads(p.read_text())
                gs = defaultdict(list)
                for c in b["hard"]:
                    gs[int(c["generation"])].append(c)
                stats["trials"] += 1
                tasks.add(r["task_id"])
                for gen, cs in gs.items():
                    stats["generations"] += 1
                    good = [c for c in cs if c["hard_pass"]]
                    if not good:
                        stats["all_infinite_generations"] += 1
                        continue
                    a = sorted(good, key=lambda c: float(c["j_shgdp"]))
                    z = sorted(good, key=lambda c: (float(c["c_star"]), float(c["j_shgdp"])))
                    if [c["candidate_id"] for c in a] != [c["candidate_id"] for c in z]:
                        stats["different_J_vs_lex_order_generations"] += 1
                        if len(examples) < 20:
                            examples.append({"object": oid, "kind": kind, "task": r["task_id"], "seed": r["seed"], "generation": gen,
                                             "j_order": [(c["c_star"], c["j_shgdp"]) for c in a],
                                             "lex_order": [(c["c_star"], c["j_shgdp"]) for c in z]})
                verified = b.get("verified_anytime") or b["verified"]
                for k in budget_stats:
                    candidates = [c for c in verified[:k + 1] if c["hard_pass"]]
                    d = budget_stats[k]
                    d["trials"] += 1
                    if candidates:
                        best = min(candidates, key=lambda c: (float(c["c_star"]), float(c["j_shgdp"])))
                        d["pass"] += 1
                        d["zero"] += float(best["c_star"]) == 0
                        d["decreased"] += float(best["c_star"]) < float(r["initial_c_star"])
                        if k == 110 and not math.isclose(float(best["c_star"]), float(r["final_c_star"])):
                            stats["final_c_mismatch"] += 1
            stats["tasks"] = len(tasks)
            all_out[f"{oid}:{kind}"] = {"source": str(base.relative_to(ROOT)), "stats": dict(stats),
                "budgets": {str(k): {**dict(d), "R_pass": d["pass"] / d["trials"] if d["trials"] else None,
                              "R0": d["zero"] / d["trials"] if d["trials"] else None,
                              "R_dec": d["decreased"] / d["trials"] if d["trials"] else None} for k, d in budget_stats.items()}}
            print(oid, kind, dict(stats), flush=True)
    save(OUT / "hard_search_audit.json", {"objects": all_out, "order_difference_examples": examples,
         "implementation": "run_cmaes_hard_oracle_rank calls es.tell(xs, rank_lex_fitness(fitness))",
         "limitation": "Saved rows do not embed historical source; audit separates current code and replayed saved decisions."})


def replay_hard():
    """Discriminate historical lex/J updates by regenerating saved controls."""
    import cma
    from new_experiment.common.workspace_bounds import EBM_HARD_BOUNDS, project_control_xy
    from new_experiment.core.cmaes_baseline import rank_j_shgdp_fitness, rank_lex_fitness
    audit = json.loads((OUT / "hard_search_audit.json").read_text())
    cases = {(e["object"], e["kind"], e["task"], int(e["seed"]))
             for e in audit["order_difference_examples"] if int(e["seed"]) != 0}
    out = []
    for oid, kind, tid, seed in sorted(cases):
        p = ROOT / "ral_v2" / oid / "results" / f"RAL_paired_paired_flat_v1_G20_{kind}" / "candidates" / f"{kind}_test" / tid / f"cma_hard_seed{seed}.json"
        b = json.loads(p.read_text())
        z = np.load(p.with_suffix(".npz"))
        result = {"object_id": oid, "kind": kind, "task_id": tid, "seed": seed}
        for method in ("lex", "j"):
            es = cma.CMAEvolutionStrategy(9 * [0.0], 0.5, {"seed": seed, "popsize": 10, "verbose": -9, "verb_log": 0, "verb_disp": 0})
            errors = []
            for gen in range(11):
                xs = es.ask()
                ctrls = []
                for x in xs:
                    ctrl = z["ctrl0"].copy()
                    ctrl[1:-1] += np.asarray(x).reshape(3, 3) * [0.05, 0.05, 0.3]
                    ctrls.append(project_control_xy(ctrl, free_mask=np.array([False, True, True, True, False]), bounds=EBM_HARD_BOUNDS))
                err = float(np.max(np.abs(np.asarray(ctrls) - z["hard_ctrl"][gen * 10:(gen + 1) * 10])))
                errors.append(err)
                if err > 1e-8:
                    break
                cs = b["hard"][gen * 10:(gen + 1) * 10]
                keys = [(float(c["c_star"]), float(c["j_shgdp"])) if c["hard_pass"] else (float("inf"), float("inf")) for c in cs]
                if any(math.isfinite(k[0]) and math.isfinite(k[1]) for k in keys):
                    es.tell(xs, rank_lex_fitness(keys) if method == "lex" else rank_j_shgdp_fitness([k[1] for k in keys]))
            result[method] = {"matched_generations": sum(e <= 1e-8 for e in errors), "max_control_error": max(errors), "errors_by_generation": errors}
        out.append(result)
        print(oid, kind, tid, seed, "lex matches", result["lex"]["matched_generations"], "J matches", result["j"]["matched_generations"], flush=True)
    save(OUT / "hard_control_replay.json", {"cases": out, "cma_version": cma.__version__,
         "case_selection": "All saved nonzero-seed trials having a generation where J and lex orders differ.",
         "seed_zero_limitation": "pycma seed=0 uses a generated seed absent from historical artifacts; these trials cannot be deterministically regenerated."})


def compare_hard():
    audit = json.loads((OUT / "hard_search_audit.json").read_text())
    objects = {}
    for oid in OBJECTS:
        obj = {}
        camp = "paired_flat_v1_famgap" if oid in ("big_box", "long_bench") else "paired_flat_v1"
        for kind in ("refinement", "repair"):
            base = ROOT / "ral_v2" / oid / "results" / f"RAL_paired_{camp}_G20_{kind}"
            source = [r for r in rows(base / "trials.jsonl") if r.get("method") == "cma_j_esdp"]
            unique = {(r["task_id"], int(r["seed"])): r for r in source}
            if len(unique) != len(source):
                raise RuntimeError(f"duplicate ESDP trials in {base}")
            counts = Counter()
            for r in source:
                b = json.loads((base / r["candidate_json"]).read_text())
                verified = b.get("verified_anytime") or b["verified"]
                good = [c for c in verified[:11] if c["hard_pass"]]
                counts["trials"] += 1
                if good:
                    best = min(good, key=lambda c: (float(c["c_star"]), float(c["j_shgdp"])))
                    counts["pass"] += 1
                    counts["zero"] += float(best["c_star"]) == 0
                    counts["decreased"] += float(best["c_star"]) < float(r["initial_c_star"])
            esdp = {"N_ver": 10, "n_tasks": len({r["task_id"] for r in source}), "n_trials": counts["trials"],
                    "R_pass": counts["pass"] / counts["trials"], "R0": counts["zero"] / counts["trials"],
                    "R_dec": counts["decreased"] / counts["trials"], "source": str(base.relative_to(ROOT))}
            obj[kind] = {"ESDP": esdp, "hard_lex": audit["objects"][f"{oid}:{kind}"]["budgets"]}
        objects[oid] = obj
    macro = {}
    for kind in ("refinement", "repair"):
        macro[kind] = {"ESDP_10": {m: float(np.mean([o[kind]["ESDP"][m] for o in objects.values()])) for m in ("R0", "R_dec", "R_pass")}}
        for k in (10, 30, 60, 110):
            macro[kind][f"hard_lex_{k}"] = {m: float(np.mean([o[kind]["hard_lex"][str(k)][m] for o in objects.values()])) for m in ("R0", "R_dec", "R_pass")}
    save(OUT / "hard_lex_comparison.json", {"objects": objects, "macro": macro,
         "source": "All 60 tasks x 3 seeds per object and input kind; hard candidates replayed at verification-budget prefixes.",
         "timing": "No new speed claim: verification-budget analysis only. Existing cross-host saved runtimes are not mixed into this table."})
    print(json.dumps(macro, indent=2), flush=True)


def prepare():
    """Freeze task IDs, candidate choices, and portable inputs before planning."""
    from new_experiment.common.config import load_config
    from new_experiment.common.pool_utils import make_repair_config
    from new_experiment.core.bspline import resample_once
    from new_experiment.ral_v2.grasp_manifest import load_grasp_manifest, subset_indices
    from new_experiment.ral_v2.straight_bank import slice_mode_masks

    records, jobs, metrics = [], {}, []

    def add_job(study, oid, tid, cand, se2, pos0, rot0, subset, expected_c, masks=None):
        jid = digest([study, oid, tid, cand])[:24]
        rel = f"inputs/{oid}/{jid}.npz"
        arrays = dict(se2=np.asarray(se2), pos0=np.asarray(pos0), rot0=np.asarray(rot0))
        if masks is not None:
            arrays.update(valid=np.asarray(masks[0], dtype=bool), drag_valid=np.asarray(masks[1], dtype=bool))
        p = OUT / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p, **arrays)
        jobs[jid] = {"job_id": jid, "study": study, "object_id": oid, "task_id": tid,
                     "candidate_id": cand, "input": rel, "grasp_subset": subset,
                     "expected_c_star": expected_c, "sequence_budget": 10 if study == "score" else 50,
                     "input_sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
        return jid

    for oid in OBJECTS:
        camp = "paired_flat_v1_famgap" if oid in ("big_box", "long_bench") else "paired_flat_v1"
        root = ROOT / "ral_v2" / oid
        man = load_grasp_manifest(oid)
        pool_path = root / f"e08_g10gate_pool_{camp}" / "tasks.json"
        tasks = json.loads(pool_path.read_text())["tasks"]
        # Use test split only. Do not select tasks using downstream outcomes.
        eligible = [t for t in tasks if t["split"] == "e08_test" and any(
            float(c.get("subset_scores", {}).get("G10", {}).get("c_star", "inf")) == 1
            for c in t["candidates"])]
        chosen = sorted(eligible, key=lambda t: digest(["score_tasks", oid, t["task_id"]]))[:30]
        max_delta = 0.0
        for t in chosen:
            tid = t["task_id"]
            candidates, mask_cache = [], {}
            for c in t["candidates"]:
                ss = c.get("subset_scores", {}).get("G10", {})
                if float(ss.get("c_star", "inf")) != 1:
                    continue
                path = Path(t["mask_npz"] if c["traj_type"] == "straight" else c["mask_npz"])
                z = np.load(path)
                masks = slice_mode_masks(z["valid"], z["drag_valid"], man["master_indices"], subset_indices(man, "G10"))
                m = graph_metrics(*masks)
                if m["c_star"] != 1:
                    raise RuntimeError(f"cached C* mismatch: {oid}:{tid}:{c['candidate_id']}")
                delta = abs(m["j_hgdp"] - float(ss["j_shgdp"]))
                max_delta = max(max_delta, delta)
                if delta > 1e-6:
                    raise RuntimeError(f"cached J mismatch {delta}: {oid}:{tid}:{c['candidate_id']}")
                entry = {"candidate_id": c["candidate_id"], **m}
                candidates.append(entry)
                mask_cache[c["candidate_id"]] = (c, masks)
            tie = lambda c: digest(["independent_tie", oid, tid, c["candidate_id"]])
            picks = {"min_j": min(candidates, key=lambda c: (c["j_hgdp"], tie(c))),
                     "max_w_total": min(candidates, key=lambda c: (-int(c["w_total"]), tie(c))),
                     "max_w_min": min(candidates, key=lambda c: (-int(c["w_min"]), tie(c)))}
            ordered = sorted(candidates, key=lambda c: c["candidate_id"])
            for rep in range(3):
                rng = np.random.default_rng(int(digest(["random_choice", "score", oid, tid, rep])[:8], 16))
                picks[f"random_{rep}"] = ordered[int(rng.integers(len(ordered)))]
            assignments = {}
            for name, pick in picks.items():
                c, masks = mask_cache[pick["candidate_id"]]
                assignments[name] = add_job("score", oid, tid, c["candidate_id"], c["se2"], t["pos0"], t["rot0"], "G10", 1, masks)
            records.append({"study": "score", "object_id": oid, "task_id": tid, "split": "e08_test",
                            "n_candidates": len(candidates), "assignments": assignments})
            metrics.append({"object_id": oid, "task_id": tid, "candidates": candidates})
        print(oid, "score test tasks", len(chosen), "max cached J error", max_delta, flush=True)

        cfg = load_config(ROOT / "new_experiment" / "configs" / f"experiment_ral_v2_{oid}.yaml", data_mode="full")
        rcfg = make_repair_config(cfg)
        policy_path = root / "results" / f"RAL_full_plan_policies_{camp}" / "full_plan_policy_tasks.json"
        pm = json.loads(policy_path.read_text())
        n_shortlist = 0
        for cell, tids in pm["selected"].items():
            kind = "refinement" if cell.startswith("Rf") else "repair"
            base = root / "results" / f"RAL_paired_{camp}_G20_{kind}"
            for tid in tids:
                bases = [root / "results" / f"RAL_full_plan_policies_{camp}_hybrid", base]
                paths = [q / "candidates" / split / tid / "cma_j_esdp_seed0.json"
                         for q in bases for split in (f"{kind}_test", kind)]
                p = next((q for q in paths if q.is_file()), None)
                if p is None:
                    raise FileNotFoundError(f"no saved shortlist for {oid}:{kind}:{tid}")
                b = json.loads(p.read_text())
                z = np.load(p.with_suffix(".npz"))
                verified = b.get("verified_anytime") or b["verified"]
                # Original input plus exactly the top-10 verified ESDP proposals.
                good = [c for c in verified[:11] if c["hard_pass"]]
                if not good:
                    records.append({"study": "shortlist", "object_id": oid, "task_id": tid, "cell": cell,
                                    "kind": kind, "c_star": None, "n_candidates": 0,
                                    "assignments": {k: None for k in ("min_j", "random_0", "random_1", "random_2")}})
                    n_shortlist += 1
                    continue
                cmin = min(float(c["c_star"]) for c in good)
                good = [c for c in good if float(c["c_star"]) == cmin]
                tie = lambda c: digest(["independent_tie", oid, tid, c["candidate_id"]])
                picks = {"min_j": min(good, key=lambda c: (float(c["j_shgdp"]), tie(c)))}
                ordered = sorted(good, key=lambda c: c["candidate_id"])
                for rep in range(3):
                    rng = np.random.default_rng(int(digest(["random_choice", "shortlist", oid, tid, rep])[:8], 16))
                    picks[f"random_{rep}"] = ordered[int(rng.integers(len(ordered)))]
                bank = np.load(root / "paired_straight_bank_v1" / f"{tid}.npz")
                soft_idx = {c["candidate_id"]: i for i, c in enumerate(b["soft"])}
                assignments = {}
                for name, pick in picks.items():
                    cid = pick["candidate_id"]
                    if cid == "tau0":
                        se2 = z["initial_se2"]
                    else:
                        ctrl = z["soft_ctrl"][soft_idx[cid]]
                        se2 = resample_once(ctrl, **rcfg.resample_kwargs, degree=rcfg.degree).se2
                    assignments[name] = add_job("shortlist", oid, tid, cid, se2, bank["pos0"], bank["rot0"], "G20", int(cmin))
                records.append({"study": "shortlist", "object_id": oid, "task_id": tid, "cell": cell,
                                "kind": kind, "c_star": int(cmin), "n_candidates": len(good),
                                "source_candidate_json": str(p.relative_to(ROOT)),
                                "assignments": assignments,
                                "min_c_candidates": [{k: c[k] for k in ("candidate_id", "c_star", "j_shgdp")} for c in good]})
                n_shortlist += 1
        print(oid, "shortlist tasks", n_shortlist, flush=True)
    protocol = {"version": "connectivity_supplement_20261123_v1", "objects": list(OBJECTS),
                "Lambda": 0.25, "random_choice_replicates": 3, "planner_replicates": 1,
                "rrt_max_time_s": 30, "departure_approach_m": 0.07,
                "score_study": {"subset": "G10", "c_star": 1, "tasks": "e08_test only, at most 30 per object, SHA256 order",
                                "sequence_budget": 10, "sequence_order": "candidate-specific deterministic random permutation"},
                "shortlist_study": {"subset": "G20", "tasks": "original 40 policy tasks per object", "optimizer_seed": 0,
                                    "shortlist_k": 10, "sequence_budget": 50, "release_cap": 2,
                                    "include_ties_and_graph_invalid": True},
                "notes": ["G10 score study matches existing downstream code; manuscript general setup says G20. This discrepancy is reported explicitly.",
                          "All policies selecting the same candidate reuse exactly the same new planning outcome.",
                          "No witness trajectory is passed to optimization or planning.",
                          "Planner randomness is seeded per candidate; random-choice replicates are not independent tasks.",
                          "Previous downstream outcomes are not reused or used to select tasks."]}
    manifest = {"protocol": protocol, "records": records, "jobs": list(jobs.values())}
    manifest["manifest_hash"] = digest(manifest)
    save(OUT / "manifest.json", manifest)
    save(OUT / "score_candidate_metrics.json", metrics)
    print("frozen", len(records), "task records and", len(jobs), "unique planning jobs", flush=True)


_ENV = {}


def plan_job(job):
    """A new planning evaluation, shared by all policies choosing this candidate."""
    import torch
    from new_experiment.common.config import load_config
    from new_experiment.common.pool_utils import make_repair_config
    from new_experiment.core.cstar1_skeletons import enumerate_cstar1_skeletons
    from new_experiment.core.cstar2_skeletons import enumerate_cstar2_skeletons
    from new_experiment.core.mode_index import ModeIndex
    from new_experiment.core.release_planner import check_dense_drag_segment, resolve_mode_joint
    from new_experiment.core.repair_v2 import verify_se2_with_inputs
    from new_experiment.experiments.e08_downstream_robot.run import (
        _load_robot_env, _pose_seq_from_task, plan_release_skeleton, plan_cstar2_skeleton,
    )
    from new_experiment.ral_v2.grasp_manifest import load_grasp_manifest, subset_indices

    torch.set_num_threads(1)
    oid, subset = job["object_id"], job["grasp_subset"]
    if _ENV.get("object_id") != oid:
        _ENV.clear()
        robot, planner, obj, grasp_all, rm = _load_robot_env(oid)
        cfg = load_config(ROOT / "new_experiment" / "configs" / f"experiment_ral_v2_{oid}.yaml", data_mode="full")
        _ENV.update(object_id=oid, robot=robot, planner=planner, obj=obj,
                    grasp_all=grasp_all, rm=rm, rcfg=make_repair_config(cfg))
    robot, planner, obj, rcfg = (_ENV[k] for k in ("robot", "planner", "obj", "rcfg"))
    idxs = subset_indices(load_grasp_manifest(oid), subset)
    gmap = {i: _ENV["grasp_all"][g] for i, g in enumerate(idxs)}
    gids = list(range(len(idxs)))
    mi = ModeIndex(len(idxs), 8)
    p = OUT / job["input"]
    if hashlib.sha256(p.read_bytes()).hexdigest() != job["input_sha256"]:
        raise RuntimeError("frozen input hash mismatch")
    z = np.load(p)
    t0 = time.perf_counter()
    seed = int(digest(["planner", job["study"], oid, job["task_id"], job["candidate_id"]])[:8], 16)
    np.random.seed(seed)
    random.seed(seed)
    robot.goto_given_conf(jnt_values=robot._drag_home.copy())
    if "valid" in z:
        valid, drag = z["valid"], z["drag_valid"]
    else:
        _, inputs = verify_se2_with_inputs(
            robot, obj, gmap, gids, z["se2"], torch.as_tensor(z["pos0"], dtype=torch.float32),
            torch.as_tensor(z["rot0"], dtype=torch.float32), mi, rcfg,
        )
        valid = inputs.valid.cpu().numpy()
        drag = inputs.drag_valid.cpu().numpy()
    gm = graph_metrics(valid, drag)
    base = {"job_id": job["job_id"], "host": socket.gethostname(), "planner_seed": seed,
            "study": job["study"], "object_id": oid, "task_id": job["task_id"],
            "candidate_id": job["candidate_id"], "graph_metrics": gm,
            "expected_c_star": job["expected_c_star"], "graph_mismatch": gm["c_star"] != job["expected_c_star"],
            "sequence_budget": job["sequence_budget"], "attempts": [],
            "plan_ok": False, "success_rank": None, "status": "graph_fail"}
    cstar = gm["c_star"]
    if cstar is None or cstar > 2:
        base.update(status="graph_fail" if cstar is None else "release_cap_exceeded", runtime_s=time.perf_counter() - t0)
        return base
    pos, rot = _pose_seq_from_task({"pos0": z["pos0"], "rot0": z["rot0"]}, z["se2"], _ENV["rm"])
    rng = np.random.default_rng(job.get("sequence_seed", seed))
    if cstar == 0:
        active = valid[:-1] & valid[1:] & drag
        skeletons = list(np.flatnonzero(np.all(active, axis=0)))
    elif cstar == 1:
        skeletons = enumerate_cstar1_skeletons(valid, drag, mi)
    else:
        skeletons = enumerate_cstar2_skeletons(valid, drag, mi, kinds=("regrasp", "ik_switch"), max_skeletons=300)
    base["n_graph_sequences"] = len(skeletons)
    base["cstar2_enumeration_cap"] = 300 if cstar == 2 else None
    order = rng.permutation(len(skeletons))[:job["sequence_budget"]]
    for rank, idx in enumerate(order, 1):
        sk = skeletons[int(idx)]
        signature = int(sk) if cstar == 0 else sk.signature
        attempt_seed = int(digest([seed, signature])[:8], 16)
        np.random.seed(attempt_seed)
        random.seed(attempt_seed)
        robot.goto_given_conf(jnt_values=robot._drag_home.copy())
        ta = time.perf_counter()
        if cstar == 0:
            g, fam = mi.grasp_of(int(sk)), mi.family_of(int(sk))
            j0 = resolve_mode_joint(robot, obj, gmap[g], pos[0], rot[0], fam)
            if j0 is None:
                result = {"success": False, "failure_stage": "initial_ik"}
            else:
                result = check_dense_drag_segment(robot, obj, gmap[g], pos, rot, j0, tau_joint=rcfg.tau_joint)
        else:
            fn = plan_release_skeleton if cstar == 1 else plan_cstar2_skeleton
            result = fn(robot=robot, planner=planner, obj_cmodel=obj, grasp_by_id=gmap, grasp_ids=gids,
                        pos_seq=pos, rot_seq=rot, skeleton=sk, mode_index=mi,
                        rrt_max_time=30.0, tau_joint=rcfg.tau_joint, lin_distance=0.07, with_home=False)
        ok = bool(result.get("success"))
        base["attempts"].append({"rank": rank, "signature": signature, "seed": attempt_seed,
                                 "success": ok, "failure_stage": result.get("failure_stage"),
                                 "failure_type": result.get("failure_type"),
                                 "completed_releases": result.get("completed_releases"),
                                 "runtime_s": time.perf_counter() - ta})
        if ok:
            base.update(plan_ok=True, success_rank=rank, status="full_plan_ok")
            base["success_metrics"] = {
                k: result[k] for k in ("L_drag", "L_rel", "L_rel_lb", "L_depart", "L_approach",
                                       "L_rrt", "L_full", "rrt_direct", "t_drag", "t_rel",
                                       "t_rel_lb", "t_arm", "t_arm_lb", "n_grip", "completed_releases")
                if k in result
            }
            break
    if not base["plan_ok"]:
        base["status"] = "graph_pass_but_plan_fail"
    base["runtime_s"] = time.perf_counter() - t0
    return base


def run_jobs(args):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    import multiprocessing as mp
    manifest = json.loads((OUT / "manifest.json").read_text())
    check = dict(manifest)
    check.pop("manifest_hash")
    if digest(check) != manifest["manifest_hash"]:
        raise RuntimeError("manifest changed after freeze")
    jobs = [j for j in manifest["jobs"] if int(j["job_id"], 16) % args.shards == args.shard]
    if args.study:
        jobs = [j for j in jobs if j["study"] == args.study]
    if args.object_id:
        jobs = [j for j in jobs if j["object_id"] == args.object_id]
    result_dir = OUT / "planning"
    result_dir.mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs if not (result_dir / f"{j['job_id']}.json").is_file()]
    todo.sort(key=lambda j: (j["object_id"], j["study"], j["task_id"], j["job_id"]))
    if args.max_jobs:
        todo = todo[:args.max_jobs]
    print("shard", args.shard, "expected", len(jobs), "pending", len(todo), "workers", args.workers, flush=True)
    n_error, n = 0, 0
    # Recreate whole pools at explicit checkpoints. Python 3.11's automatic
    # max_tasks_per_child replacement can stall after all initial workers exit.
    for start in range(0, len(todo), args.workers * 20):
        batch = todo[start:start + args.workers * 20]
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as ex:
            futures = {ex.submit(plan_job, j): j for j in batch}
            for future in as_completed(futures):
                n += 1
                job = futures[future]
                try:
                    result = future.result()
                    result["manifest_hash"] = manifest["manifest_hash"]
                    save(result_dir / f"{job['job_id']}.json", result)
                    print(n, "/", len(todo), job["object_id"], job["study"], result["status"],
                          "mismatch", result["graph_mismatch"], "sec", round(result["runtime_s"], 2), flush=True)
                except Exception as e:
                    import traceback
                    n_error += 1
                    save(OUT / "errors" / f"{job['job_id']}.json", {"job": job, "error": repr(e), "traceback": traceback.format_exc()})
                    print("ERROR", job["job_id"], repr(e), flush=True)
                save(OUT / f"progress_shard{args.shard}.json", {"expected": len(jobs), "new_completed": n - n_error,
                     "errors": n_error, "pending_at_start": len(todo), "host": socket.gethostname(),
                     "completed_total": sum((result_dir / f"{j['job_id']}.json").is_file() for j in jobs)})
    if n_error:
        raise SystemExit(1)


def summarize():
    manifest = json.loads((OUT / "manifest.json").read_text())
    planned = {}
    for p in (OUT / "planning").glob("*.json"):
        r = json.loads(p.read_text())
        if r["manifest_hash"] != manifest["manifest_hash"]:
            raise RuntimeError(f"mixed manifest in {p}")
        planned[r["job_id"]] = r
    pending = [j["job_id"] for j in manifest["jobs"] if j["job_id"] not in planned]
    if pending:
        print("incomplete:", len(planned), "/", len(manifest["jobs"]), "jobs; refusing final summary")
        return

    rng = np.random.default_rng(20261123)

    def success(jid, budget):
        if jid is None:
            return 0.0
        r = planned[jid]
        return float(r["success_rank"] is not None and int(r["success_rank"]) <= budget)

    def block(records, names, budget):
        data = {}
        for oid in OBJECTS:
            rs = [r for r in records if r["object_id"] == oid]
            if not rs:
                continue
            vals = []
            for r in rs:
                a = r["assignments"]
                vals.append([np.mean([success(a[f"random_{rep}"], budget) for rep in range(3)])
                             if name == "random" else success(a[name], budget) for name in names])
            data[oid] = np.asarray(vals, dtype=float)
        rates = np.mean([v.mean(axis=0) for v in data.values()], axis=0)
        boots = np.zeros((5000, len(names)))
        for v in data.values():
            ix = rng.integers(0, len(v), size=(len(boots), len(v)))
            boots += v[ix].mean(axis=1) / len(data)
        effects = {}
        for i, name in enumerate(names[1:], 1):
            d = boots[:, 0] - boots[:, i]
            effects[f"min_j_minus_{name}"] = {"difference": float(rates[0] - rates[i]),
                "ci95": np.quantile(d, [.025, .975]).tolist()}
        return {"n_tasks": sum(len(v) for v in data.values()), "n_objects": len(data),
                "sequence_budget": budget, "macro_rates": dict(zip(names, rates.tolist())),
                "macro_ci95": {name: np.quantile(boots[:, i], [.025, .975]).tolist() for i, name in enumerate(names)},
                "paired_effects": effects,
                "objects": {oid: {"n_tasks": len(v), "rates": dict(zip(names, v.mean(axis=0).tolist()))} for oid, v in data.items()}}

    score = [r for r in manifest["records"] if r["study"] == "score"]
    shortlist = [r for r in manifest["records"] if r["study"] == "shortlist"]
    mismatch_tasks = {(r["object_id"], r["task_id"]) for r in planned.values()
                      if r["study"] == "shortlist" and r["graph_mismatch"]}
    stats = {
        "complete": True, "manifest_hash": manifest["manifest_hash"],
        "n_jobs": len(planned), "hosts": dict(Counter(r["host"] for r in planned.values())),
        "graph_mismatches": [{"job_id": r["job_id"], "expected": r["expected_c_star"], "actual": r["graph_metrics"]["c_star"]}
                             for r in planned.values() if r["graph_mismatch"]],
        "score": block(score, ["min_j", "max_w_total", "max_w_min", "random"], 10),
        "shortlist": block(shortlist, ["min_j", "random"], 50),
        "shortlist_success_at10": block(shortlist, ["min_j", "random"], 10),
        "shortlist_release_required": block([r for r in shortlist if r["c_star"] is not None and r["c_star"] > 0], ["min_j", "random"], 50),
        "shortlist_refinement": block([r for r in shortlist if r["kind"] == "refinement"], ["min_j", "random"], 50),
        "shortlist_repair": block([r for r in shortlist if r["kind"] == "repair"], ["min_j", "random"], 50),
        "shortlist_consistent_graph_sensitivity": block([r for r in shortlist if (r["object_id"], r["task_id"]) not in mismatch_tasks], ["min_j", "random"], 50),
        "graph_mismatch_tasks": sorted(mismatch_tasks),
        "uncertainty": "5000 paired bootstrap resamples of task IDs within each object; macro mean over the seven fixed objects. Three random choices averaged within task, not treated as independent tasks.",
        "limitations": manifest["protocol"]["notes"],
    }
    for study, records in (("score", score), ("shortlist", shortlist)):
        same = [np.mean([r["assignments"]["min_j"] == r["assignments"][f"random_{rep}"] for rep in range(3)]) for r in records]
        stats[study]["random_same_candidate_fraction"] = float(np.mean(same))
    metrics = json.loads((OUT / "score_candidate_metrics.json").read_text())
    stats["score"]["total_candidates"] = sum(len(r["candidates"]) for r in metrics)
    stats["shortlist"]["n_graph_invalid_inputs_after_selection"] = sum(r["c_star"] is None for r in shortlist)
    stats["shortlist"]["selected_c_star_counts"] = dict(Counter(str(r["c_star"]) for r in shortlist))
    save(OUT / "summary.json", stats)

    hard = json.loads((OUT / "hard_search_audit.json").read_text())
    replay = json.loads((OUT / "hard_control_replay.json").read_text())
    comparison = json.loads((OUT / "hard_lex_comparison.json").read_text())
    hard_totals = Counter()
    for obj in hard["objects"].values():
        hard_totals.update(obj["stats"])
    lines = ["Connectivity supplement — completed experiments", "", f"Manifest: {manifest['manifest_hash']}",
             f"Unique planning jobs: {len(planned)}; hosts: {stats['hosts']}",
             f"Graph C* mismatches against frozen candidates: {len(stats['graph_mismatches'])}", "",
             "Experiment 1: score versus raw total/minimum-release sequence counts",
             "Frozen E08 test tasks only; G10 (matching existing downstream implementation); C*=1; Success@10.",
             "Object                 N     min-J   max-W-all  max-W-min   random"]
    for oid, obj in stats["score"]["objects"].items():
        rr = obj["rates"]
        lines.append(f"{oid:20} {obj['n_tasks']:3} " + " ".join(f"{100 * rr[n]:9.2f}" for n in ("min_j", "max_w_total", "max_w_min", "random")))
    for name, effect in stats["score"]["paired_effects"].items():
        lines.append(f"{name}: {100 * effect['difference']:+.2f} percentage points; paired 95% CI [{100 * effect['ci95'][0]:+.2f}, {100 * effect['ci95'][1]:+.2f}]")
    lines += ["", "Experiment 2: same-shortlist final-selection ablation",
              "Original 40 policy tasks/object; G20; original input + top-10 ESDP proposals; select only minimum-C* candidates; Success@50.",
              "Object                 N     min-J     random"]
    for oid, obj in stats["shortlist"]["objects"].items():
        lines.append(f"{oid:20} {obj['n_tasks']:3} {100 * obj['rates']['min_j']:9.2f} {100 * obj['rates']['random']:9.2f}")
    for name in ("shortlist", "shortlist_release_required", "shortlist_refinement", "shortlist_repair", "shortlist_consistent_graph_sensitivity"):
        e = stats[name]["paired_effects"]["min_j_minus_random"]
        lines.append(f"{name}: N={stats[name]['n_tasks']}; difference {100 * e['difference']:+.2f} pp; paired 95% CI [{100 * e['ci95'][0]:+.2f}, {100 * e['ci95'][1]:+.2f}]")
    lines += ["", "Experiment 3: lexicographic hard-search audit and deterministic control replay",
              json.dumps(dict(hard_totals), sort_keys=True),
              f"Discriminating nonzero-seed cases: {len(replay['cases'])}; all 11 generations reproduced under lex: {all(c['lex']['matched_generations'] == 11 for c in replay['cases'])}.",
              "The saved hard baseline already uses lexicographic (C*, J) CMA updates. A duplicate run is unnecessary.",
              "Seed=0 historical pycma random seeds were not saved; only nonzero seeds can be regenerated exactly.", "",
              "Verification-budget comparison (macro mean over seven objects):",
              json.dumps(comparison["macro"], indent=2), "",
              stats["uncertainty"], "", "Protocol notes:", *stats["limitations"],
              "Primary shortlist selection controls C* on the frozen original checked graphs. Fresh downstream verification changed C* for the explicitly listed mismatch jobs; none are removed from the primary analysis. The sensitivity analysis omits entire affected tasks only as an additional robustness check; the source of the discrepancy has not been diagnosed.",
              "Planning follows the existing per-object environments: first five objects use the no-wall wrapper; Big box and Long bench use the wall wrapper. The manuscript's general wall description needs clarification.",
              "Planning outcomes were newly evaluated. Timings are diagnostic only because jobs ran on two different hosts.",
              "Graphs and downstream plans are geometric simulations; this is not a physical-robot execution study."]
    (OUT / "report.txt").write_text("\n".join(lines) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), constrained_layout=True)
    colors = ["#236B8E", "#D79236", "#719E4B", "#929292"]
    for ax, name, keys, labels, title in (
        (axes[0], "score", ["min_j", "max_w_total", "max_w_min", "random"], ["Min J", "Max total\ncount", "Max min-release\ncount", "Random"], f"Score selection: {len(score)} tasks, G10, C*=1"),
        (axes[1], "shortlist", ["min_j", "random"], ["Min J", "Random"], "Same shortlist: 280 tasks, G20"),
    ):
        b = stats[name]
        ys = [b["macro_rates"][k] for k in keys]
        err = np.array([[ys[i] - b["macro_ci95"][k][0] for i, k in enumerate(keys)],
                        [b["macro_ci95"][k][1] - ys[i] for i, k in enumerate(keys)]])
        ax.bar(range(len(keys)), ys, yerr=err, color=colors[:len(keys)], width=.62, capsize=4)
        ax.set_xticks(range(len(keys)), labels)
        ax.set_ylim(0, 1)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel(f"Macro Success@{b['sequence_budget']}")
        ax.spines[["top", "right"]].set_visible(False)
        ax.yaxis.grid(alpha=.2)
        ax.set_axisbelow(True)
        for i, y in enumerate(ys):
            ax.text(i, min(.96, y + err[1, i] + .025), f"{100 * y:.1f}%", ha="center", fontsize=10)
    fig.savefig(OUT / "supplement_results.png", dpi=180)
    plt.close(fig)
    print("\n".join(lines[:18]), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("self-test", "hard-audit", "replay-hard", "compare-hard", "prepare", "run", "summarize"))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=2)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-jobs", type=int, default=0)
    ap.add_argument("--study", choices=("score", "shortlist"))
    ap.add_argument("--object-id", choices=OBJECTS)
    args = ap.parse_args()
    if args.mode == "self-test":
        self_test()
    elif args.mode == "hard-audit":
        hard_audit()
    elif args.mode == "prepare":
        prepare()
    elif args.mode == "replay-hard":
        replay_hard()
    elif args.mode == "summarize":
        summarize()
    elif args.mode == "compare-hard":
        compare_hard()
    else:
        run_jobs(args)


if __name__ == "__main__":
    main()
