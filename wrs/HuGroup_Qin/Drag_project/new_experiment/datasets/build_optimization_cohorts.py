"""Build parent-disjoint e04 / e05 cohorts from collected opt parents.

Stages (for per-parent process isolation + resume):
  partition       — freeze parent_partition.json
  pending         — print parent_ids still missing a bank file
  prefilter       — one reference HG-DP screen; mark/replace dead parents
  bank-one        — build exactly one parent bank then exit
  replace-parent  — swap an HG-DP-unusable parent with a spare (exit 0)
  assemble        — harvest cohorts from completed banks

bank-one exit codes:
  0  ok / reused
  3  parent unusable (no hard-pass reference / costly / fail); wrote *.unusable.json
"""
from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

import numpy as np
import torch

from new_experiment.common.cal_hash import cohort_hash_from_tasks, stable_hash
from new_experiment.common.config import load_config
from new_experiment.common.endpoint_identity import endpoint_hash_from_se2
from new_experiment.common.results_io import load_json, write_json
from new_experiment.common.workspace_bounds import bounds_hash, se2_in_bounds
from new_experiment.common.wrs_env import load_wrs_env
from new_experiment.datasets.optimization_cohort_utils import (
    DEFAULT_BANK,
    DEFAULT_OPT_PARENTS,
    DEFAULT_PARTITION,
    assert_cohort_integrity,
    build_candidate_bank_for_parent,
    count_costly,
    e04_entry_from_cand,
    e05_entry_from_cand,
    partition_parents,
    select_e04_tasks,
    select_e05_tasks,
    synthesize_hard_fail_from_witness,
    verify_parent_reference_hard_pass,
    write_parent_partition,
)
from new_experiment.paths import NEW_EXPERIMENT_ROOT, ensure_pythonpath

EXIT_UNUSABLE = 3
SLOT_KEYS = (
    "e04_calibration_parents",
    "e04_test_parents",
    "e05_calibration_parents",
    "e05_test_parents",
)


def _parse():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(NEW_EXPERIMENT_ROOT / "configs" / "experiment_opt.yaml"))
    p.add_argument("--parents", default=str(DEFAULT_OPT_PARENTS))
    p.add_argument("--partition", default=str(DEFAULT_PARTITION))
    p.add_argument("--bank-dir", default=str(DEFAULT_BANK))
    p.add_argument("--n-cal-parents", type=int, default=10)
    p.add_argument("--n-test-parents", type=int, default=40)
    p.add_argument("--feasible-out", default=str(NEW_EXPERIMENT_ROOT / "datasets" / "cache" / "feasible_costly.json"))
    p.add_argument("--infeasible-out", default=str(NEW_EXPERIMENT_ROOT / "datasets" / "cache" / "infeasible_repair.json"))
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--reuse-bank", action="store_true")
    p.add_argument(
        "--stage",
        choices=("partition", "pending", "prefilter", "bank-one", "replace-parent", "assemble", "all"),
        default="all",
    )
    p.add_argument("--parent-id", default=None, help="required for bank-one / replace-parent")
    p.add_argument("--parent-index", type=int, default=None, help="index in frozen parent list (seed offset)")
    return p.parse_args()


def _parts_from_partition(partition: dict) -> dict[str, list[str]]:
    return {k: list(partition[k]) for k in SLOT_KEYS}


def _parent_geometry_hash(parent: dict) -> str:
    return stable_hash({
        "parent_id": parent["parent_id"],
        "control_points": parent.get("control_points"),
        "se2": parent.get("se2"),
    })


def _parents_hash(parents: list[dict]) -> str:
    return stable_hash(sorted(
        (_parent_geometry_hash(parent) for parent in parents),
    ))


def _partition_ok(
    partition: dict,
    *,
    parents_blob: dict,
    config_hash: str,
    excluded: set[str],
    n_cal_tasks: int,
    n_test_tasks: int,
    n_cal_parents: int,
    n_test_parents: int,
) -> bool:
    if partition.get("bounds_hash") != bounds_hash("ebm"):
        return False
    if partition.get("config_hash") != config_hash:
        return False
    if partition.get("parents_hash") != _parents_hash(parents_blob["parents"]):
        return False
    if set(partition.get("excluded_common_pool_parents") or []) != excluded:
        return False
    if int(partition.get("n_calibration") or -1) != n_cal_tasks:
        return False
    if int(partition.get("n_test") or -1) != n_test_tasks:
        return False
    if not all(k in partition for k in SLOT_KEYS):
        return False
    parts = _parts_from_partition(partition)
    expected_sizes = (n_cal_parents, n_test_parents, n_cal_parents, n_test_parents)
    if tuple(len(parts[k]) for k in SLOT_KEYS) != expected_sizes:
        return False
    used = [pid for k in SLOT_KEYS for pid in parts[k]]
    available = {parent["parent_id"] for parent in parents_blob["parents"]}
    return len(used) == len(set(used)) and set(used) <= available and not (set(used) & excluded)


def _load_or_make_partition(args, parents_blob, seed, n_cal_tasks, n_test_tasks):
    path = Path(args.partition)
    excluded = set(parents_blob.get("excluded_common_pool_parents") or [])
    if path.is_file():
        prev = load_json(path)
        if _partition_ok(
            prev,
            parents_blob=parents_blob,
            config_hash=args.config_hash,
            excluded=excluded,
            n_cal_tasks=n_cal_tasks,
            n_test_tasks=n_test_tasks,
            n_cal_parents=int(args.n_cal_parents),
            n_test_parents=int(args.n_test_parents),
        ):
            print(
                f"[opt-cohort] reuse partition cohort_hash={prev.get('cohort_hash')}",
                flush=True, file=sys.stderr,
            )
            return prev, _parts_from_partition(prev)
    parent_ids = [p["parent_id"] for p in parents_blob["parents"]]
    parts = partition_parents(
        parent_ids,
        n_e04_cal=int(args.n_cal_parents),
        n_e04_test=int(args.n_test_parents),
        n_e05_cal=int(args.n_cal_parents),
        n_e05_test=int(args.n_test_parents),
        seed=seed,
    )
    partition = write_parent_partition(
        path, parts, excluded=excluded, n_cal=n_cal_tasks, n_test=n_test_tasks,
        config_hash=args.config_hash,
        parents_hash=_parents_hash(parents_blob["parents"]),
    )
    print(
        f"[opt-cohort] wrote partition cohort_hash={partition['cohort_hash']}",
        flush=True, file=sys.stderr,
    )
    return partition, parts


def _all_parent_ids(parts: dict) -> list[str]:
    out = []
    for k in SLOT_KEYS:
        out.extend(parts[k])
    return out


def _eligible_fails(fails: list) -> list:
    out = []
    for f in fails or []:
        if f.get("hard_pass"):
            continue
        if int(f.get("n_broken_segments") or 0) < 1:
            continue
        if float(f.get("pose_feasible_ratio") or 1.0) > 0.85:
            continue
        if float(f.get("broken_window_ratio") or 0.0) < 0.05:
            continue
        if f.get("known_ctrl0") is None:
            continue
        out.append(f)
    return out


def _e04_rich(cands: list) -> bool:
    n_mid_high = 0
    n_costly = 0
    for c in cands or []:
        if not c.get("hard_pass"):
            continue
        cs = float(c["c_star"])
        if not (0.0 < cs < float("inf")):
            continue
        n_costly += 1
        if cs >= 2.0:
            n_mid_high += 1
    return n_costly >= 3 and n_mid_high >= 1


def _candidate_geometry_ok(candidate: dict) -> bool:
    want = bounds_hash("ebm")
    if candidate.get("bounds_hash") != want:
        return False
    if candidate.get("se2") is None:
        return False
    if not se2_in_bounds(np.asarray(candidate["se2"], dtype=np.float64)):
        return False
    known = candidate.get("known_feasible_se2")
    return known is None or se2_in_bounds(np.asarray(known, dtype=np.float64))


def _bank_ok(
    path: Path,
    *,
    config_hash: str,
    parent_hash: str,
    need_fail: bool = False,
    need_costly: bool = False,
) -> bool:
    if not path.is_file():
        return False
    blob = load_json(path)
    if blob.get("bounds_hash") != bounds_hash("ebm"):
        return False
    if blob.get("config_hash") != config_hash or blob.get("parent_hash") != parent_hash:
        return False
    if not isinstance(blob.get("candidates"), list) or "fails" not in blob:
        return False
    if not all(_candidate_geometry_ok(c) for c in blob["candidates"]):
        return False
    if not all(_candidate_geometry_ok(c) for c in blob["fails"]):
        return False
    if need_fail and not _eligible_fails(blob.get("fails") or []):
        return False
    if need_costly and not _e04_rich(blob.get("candidates") or []):
        return False
    return True


def _pending(parts: dict, bank_dir: Path, by_id: dict, config_hash: str) -> list[tuple[int, str]]:
    e05 = set(parts["e05_calibration_parents"]) | set(parts["e05_test_parents"])
    e04 = set(parts["e04_calibration_parents"]) | set(parts["e04_test_parents"])
    out = []
    for i, pid in enumerate(_all_parent_ids(parts)):
        ok = _bank_ok(
            bank_dir / f"{pid}.json",
            config_hash=config_hash,
            parent_hash=_parent_geometry_hash(by_id[pid]),
            need_fail=(pid in e05),
            need_costly=(pid in e04),
        )
        if not ok:
            out.append((i, pid))
    return out


def _replace_unusable_parent(args, parents_blob, partition: dict, bad_pid: str) -> dict:
    """Swap bad_pid with an unused spare; rewrite partition (new cohort_hash)."""
    used = set(_all_parent_ids(_parts_from_partition(partition)))
    # Never re-introduce parents that already failed HG-DP witness checks.
    blacklisted = {bad_pid}
    for r in partition.get("replacements") or []:
        blacklisted.add(str(r.get("bad")))
    bank_dir = Path(args.bank_dir)
    by_id = {p["parent_id"]: p for p in parents_blob["parents"]}
    for p in bank_dir.glob("*.unusable.json"):
        marker = load_json(p)
        pid = p.name.replace(".unusable.json", "")
        if (
            pid in by_id
            and marker.get("bounds_hash") == bounds_hash("ebm")
            and marker.get("config_hash") == args.config_hash
            and marker.get("parent_hash") == _parent_geometry_hash(by_id[pid])
        ):
            blacklisted.add(pid)
    all_ids = [p["parent_id"] for p in parents_blob["parents"]]
    spares = [pid for pid in all_ids if pid not in used and pid not in blacklisted]
    if not spares:
        raise RuntimeError(
            f"no spare parents left to replace {bad_pid} "
            f"(used={len(used)} blacklisted={len(blacklisted)})"
        )
    spare = spares[0]
    slot = None
    parts = _parts_from_partition(partition)
    for k in SLOT_KEYS:
        if bad_pid in parts[k]:
            parts[k] = [spare if x == bad_pid else x for x in parts[k]]
            slot = k
            break
    if slot is None:
        # Concurrent replace may have already swapped this parent.
        print(f"[opt-cohort] replace skip {bad_pid}: already absent from partition", flush=True)
        return partition
    excluded = set(partition.get("excluded_common_pool_parents") or [])
    # Keep replacement history for provenance.
    reason = "no_hgdp_hard_pass_witness"
    u = bank_dir / f"{bad_pid}.unusable.json"
    if u.is_file():
        reason = str(load_json(u).get("reason") or reason)
    hist = list(partition.get("replacements") or [])
    hist.append({"bad": bad_pid, "spare": spare, "slot": slot, "reason": reason})
    new_part = write_parent_partition(
        Path(args.partition),
        parts,
        excluded=excluded,
        n_cal=int(partition["n_calibration"]),
        n_test=int(partition["n_test"]),
        config_hash=str(partition["config_hash"]),
        parents_hash=str(partition["parents_hash"]),
    )
    new_part["replacements"] = hist
    new_part["blacklisted_parents"] = sorted(blacklisted | {bad_pid})
    write_json(Path(args.partition), new_part)
    # Keep *.unusable.json for blacklist; drop incomplete bank json only.
    bank_json = bank_dir / f"{bad_pid}.json"
    if bank_json.is_file():
        bank_json.unlink()
    for p in bank_dir.glob(f"{bad_pid}.tmp.json"):
        p.unlink()
    print(
        f"[opt-cohort] replace {bad_pid} -> {spare} in {slot} "
        f"cohort_hash={new_part['cohort_hash']} spares_left={len(spares)-1} "
        f"blacklisted={len(new_part['blacklisted_parents'])}",
        flush=True,
    )
    return new_part


def _mark_unusable(
    bank_dir: Path,
    pid: str,
    reason: str,
    *,
    config_hash: str,
    parent_hash: str,
    **extra,
) -> None:
    write_json(bank_dir / f"{pid}.unusable.json", {
        "parent_id": pid,
        "reason": reason,
        "bounds_hash": bounds_hash("ebm"),
        "config_hash": config_hash,
        "parent_hash": parent_hash,
        **extra,
    })
    bank_path = bank_dir / f"{pid}.json"
    if bank_path.is_file():
        bank_path.unlink()


def _build_one(args, cfg, seed, parts, by_id, pid: str, index: int) -> int:
    bank_dir = Path(args.bank_dir)
    bank_dir.mkdir(parents=True, exist_ok=True)
    bank_path = bank_dir / f"{pid}.json"
    need_fail = pid in parts["e05_calibration_parents"] or pid in parts["e05_test_parents"]
    need_costly = pid in parts["e04_calibration_parents"] or pid in parts["e04_test_parents"]
    parent = by_id[pid]
    parent_hash = _parent_geometry_hash(parent)
    unusable_path = bank_dir / f"{pid}.unusable.json"
    if unusable_path.is_file():
        unusable = load_json(unusable_path)
        if (
            unusable.get("bounds_hash") == bounds_hash("ebm")
            and unusable.get("config_hash") == cfg.config_hash
            and unusable.get("parent_hash") == parent_hash
        ):
            print(f"[opt-cohort] UNUSABLE (cached) {pid}; exit {EXIT_UNUSABLE}", flush=True)
            return EXIT_UNUSABLE
    se2_hash = endpoint_hash_from_se2(parent["se2"])
    if se2_hash != pid:
        _mark_unusable(
            bank_dir, pid, "endpoint_hash_mismatch",
            config_hash=cfg.config_hash, parent_hash=parent_hash,
            se2_endpoint_hash=se2_hash,
        )
        print(
            f"[opt-cohort] UNUSABLE {pid}: endpoint_hash_mismatch "
            f"(se2={se2_hash}); exit {EXIT_UNUSABLE}",
            flush=True,
        )
        return EXIT_UNUSABLE
    bank_compatible = _bank_ok(
        bank_path,
        config_hash=cfg.config_hash,
        parent_hash=parent_hash,
        need_fail=False,
        need_costly=False,
    )
    if args.reuse_bank and bank_compatible and _bank_ok(
        bank_path,
        config_hash=cfg.config_hash,
        parent_hash=parent_hash,
        need_fail=need_fail,
        need_costly=need_costly,
    ):
        print(f"[opt-cohort] reuse bank {pid}", flush=True)
        return 0
    # Existing bank that fails e04 richness gate → replace (seed is deterministic,
    # so rebuilding the same parent cannot enrich mid/high bins).
    if args.reuse_bank and bank_compatible and need_costly:
        prev = load_json(bank_path)
        prev_cands = prev.get("candidates") or []
        if not _e04_rich(prev_cands):
            reason = "no_hgdp_costly" if count_costly(prev_cands) < 1 else "e04_not_rich"
            _mark_unusable(
                bank_dir, pid, reason,
                config_hash=cfg.config_hash, parent_hash=parent_hash,
                n_candidates=len(prev_cands),
                n_hard_pass=sum(1 for c in prev_cands if c.get("hard_pass")),
                n_costly=count_costly(prev_cands),
            )
            print(f"[opt-cohort] UNUSABLE {pid}: {reason}; exit {EXIT_UNUSABLE}", flush=True)
            return EXIT_UNUSABLE

    # Reuse candidate list when only e05 fails are missing (bump redo).
    reuse_cands = None
    if args.reuse_bank and bank_compatible and need_fail and not need_costly:
        prev = load_json(bank_path)
        if isinstance(prev.get("candidates"), list) and prev["candidates"]:
            reuse_cands = prev["candidates"]
            print(f"[opt-cohort] redo fails only {pid} (reuse {len(reuse_cands)} cands)", flush=True)

    print(
        f"[opt-cohort] bank-one {pid} idx={index} need_fail={need_fail} need_costly={need_costly}",
        flush=True,
    )
    env = load_wrs_env(cfg, need_grasp_only=False)
    if reuse_cands is not None:
        cands = reuse_cands
    else:
        cands = build_candidate_bank_for_parent(
            env, cfg, parent, seed=seed + 1000 + index,
            min_costly=(3 if need_costly else 0),
            max_extra=(48 if need_costly else 0),
            require_hard_pass_ref=bool(need_costly or need_fail),
        )
        if (need_costly or need_fail) and (not cands or not cands[0].get("hard_pass")):
            _mark_unusable(
                bank_dir, pid, "reference_not_hard_pass",
                config_hash=cfg.config_hash, parent_hash=parent_hash,
                n_candidates=len(cands),
                n_hard_pass=sum(1 for c in cands if c.get("hard_pass")),
                c_star=(None if not cands else cands[0].get("c_star")),
            )
            print(
                f"[opt-cohort] UNUSABLE {pid}: reference_not_hard_pass "
                f"(n_cand={len(cands)}); exit {EXIT_UNUSABLE}",
                flush=True,
            )
            return EXIT_UNUSABLE
    witnesses = [c for c in cands if c.get("hard_pass") and float(c["c_star"]) == 0.0]
    if not witnesses:
        witnesses = [c for c in cands if c.get("hard_pass")]
    fails = []
    if need_fail and not witnesses:
        n_hp = sum(1 for c in cands if c.get("hard_pass"))
        _mark_unusable(
            bank_dir, pid, "no_hgdp_hard_pass_witness",
            config_hash=cfg.config_hash, parent_hash=parent_hash,
            n_candidates=len(cands), n_hard_pass=n_hp,
        )
        print(
            f"[opt-cohort] UNUSABLE {pid}: no HG-DP hard-pass witness "
            f"(n_cand={len(cands)} n_hp={n_hp}); exit {EXIT_UNUSABLE}",
            flush=True,
        )
        return EXIT_UNUSABLE
    if need_costly and not _e04_rich(cands):
        reason = "no_hgdp_costly" if count_costly(cands) < 1 else "e04_not_rich"
        _mark_unusable(
            bank_dir, pid, reason,
            config_hash=cfg.config_hash, parent_hash=parent_hash,
            n_candidates=len(cands),
            n_hard_pass=sum(1 for c in cands if c.get("hard_pass")),
            n_costly=count_costly(cands),
        )
        print(f"[opt-cohort] UNUSABLE {pid}: {reason}; exit {EXIT_UNUSABLE}", flush=True)
        return EXIT_UNUSABLE
    if need_fail:
        fails = synthesize_hard_fail_from_witness(
            env, cfg, parent, witnesses[0], seed=seed + 5000 + index,
        )
        # Keep fails that pass default e05 difficulty gate.
        fails = [
            f for f in fails
            if int(f.get("n_broken_segments") or 0) >= 1
            and float(f.get("pose_feasible_ratio") or 1.0) <= 0.85
            and float(f.get("broken_window_ratio") or 0.0) >= 0.05
        ]
        if not fails:
            _mark_unusable(
                bank_dir, pid, "no_bump_hard_fail",
                config_hash=cfg.config_hash, parent_hash=parent_hash,
                n_candidates=len(cands), n_hard_pass=len(witnesses),
            )
            print(
                f"[opt-cohort] UNUSABLE {pid}: bump produced 0 eligible hard-fails; exit {EXIT_UNUSABLE}",
                flush=True,
            )
            return EXIT_UNUSABLE
    tmp = bank_path.with_suffix(".tmp.json")
    write_json(tmp, {
        "parent_id": pid,
        "bounds_hash": bounds_hash("ebm"),
        "config_hash": cfg.config_hash,
        "parent_hash": parent_hash,
        "candidates": cands,
        "fails": fails,
        "n_costly": count_costly(cands),
    })
    tmp.replace(bank_path)
    if unusable_path.is_file():
        unusable_path.unlink()
    print(
        f"[opt-cohort] wrote {bank_path.name} n_cand={len(cands)} "
        f"n_costly={count_costly(cands)} n_fail={len(fails)}",
        flush=True,
    )
    del env, cands, fails, witnesses
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 0


def _prefilter_marker_ok(bank_dir: Path, pid: str, *, config_hash: str, parent_hash: str) -> bool:
    path = bank_dir / f"{pid}.prefilter_ok.json"
    if not path.is_file():
        return False
    blob = load_json(path)
    return (
        blob.get("bounds_hash") == bounds_hash("ebm")
        and blob.get("config_hash") == config_hash
        and blob.get("parent_hash") == parent_hash
    )


def _prefilter_pending(args, cfg, parents_blob, partition: dict, by_id: dict) -> dict:
    """Screen pending parents with one reference HG-DP; replace dead ones.

    Loads WRS env once. Returns updated partition.
    """
    bank_dir = Path(args.bank_dir)
    env = None
    n_fail = 0
    n_ok = 0
    n_skip = 0
    # Bound rounds: each replace introduces one new pending parent to screen.
    for _round in range(400):
        partition = load_json(Path(args.partition))
        parts = _parts_from_partition(partition)
        pending = _pending(parts, bank_dir, by_id, cfg.config_hash)
        todo = []
        for _, pid in pending:
            need_fail = pid in parts["e05_calibration_parents"] or pid in parts["e05_test_parents"]
            need_costly = pid in parts["e04_calibration_parents"] or pid in parts["e04_test_parents"]
            if not (need_fail or need_costly):
                continue
            parent_hash = _parent_geometry_hash(by_id[pid])
            u = bank_dir / f"{pid}.unusable.json"
            if u.is_file():
                unusable = load_json(u)
                if (
                    unusable.get("bounds_hash") == bounds_hash("ebm")
                    and unusable.get("config_hash") == cfg.config_hash
                    and unusable.get("parent_hash") == parent_hash
                ):
                    partition = _replace_unusable_parent(args, parents_blob, partition, pid)
                    n_fail += 1
                    break  # partition changed; restart scan
            if _prefilter_marker_ok(
                bank_dir, pid, config_hash=cfg.config_hash, parent_hash=parent_hash,
            ):
                n_skip += 1
                continue
            todo.append(pid)
        else:
            # no break from replace
            if not todo:
                break
            if env is None:
                print(
                    f"[opt-cohort] prefilter: pending={len(pending)} to_screen≈{len(todo)}",
                    flush=True,
                )
                env = load_wrs_env(cfg, need_grasp_only=False)
            pid = todo[0]
            parent = by_id[pid]
            parent_hash = _parent_geometry_hash(parent)
            ref = verify_parent_reference_hard_pass(env, cfg, parent)
            if ref.get("hard_pass"):
                n_ok += 1
                write_json(bank_dir / f"{pid}.prefilter_ok.json", {
                    "parent_id": pid,
                    "bounds_hash": bounds_hash("ebm"),
                    "config_hash": cfg.config_hash,
                    "parent_hash": parent_hash,
                    "c_star": ref.get("c_star"),
                })
                print(
                    f"[opt-cohort] prefilter OK {pid} c_star={ref.get('c_star')} "
                    f"(ok={n_ok} fail={n_fail})",
                    flush=True,
                )
                continue
            _mark_unusable(
                bank_dir, pid, "reference_not_hard_pass",
                config_hash=cfg.config_hash, parent_hash=parent_hash,
                c_star=ref.get("c_star"), in_bounds=ref.get("in_bounds"),
            )
            print(
                f"[opt-cohort] prefilter UNUSABLE {pid}: reference_not_hard_pass "
                f"c_star={ref.get('c_star')}",
                flush=True,
            )
            partition = _replace_unusable_parent(args, parents_blob, partition, pid)
            n_fail += 1
            continue
        # broke due to replace of cached unusable
        continue

    if env is not None:
        del env
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    print(
        f"[opt-cohort] prefilter done ok={n_ok} replaced={n_fail} skipped_ok={n_skip}",
        flush=True,
    )
    return load_json(Path(args.partition))


def _assemble(args, cfg, parts, partition, by_id) -> None:
    bank_dir = Path(args.bank_dir)
    pending = _pending(parts, bank_dir, by_id, cfg.config_hash)
    if pending:
        raise RuntimeError(f"assemble blocked: {len(pending)} banks missing, e.g. {pending[:3]}")
    bank_by_parent = {}
    fail_by_parent = {}
    for pid in _all_parent_ids(parts):
        blob = load_json(bank_dir / f"{pid}.json")
        bank_by_parent[pid] = blob["candidates"]
        fail_by_parent[pid] = blob.get("fails") or []
    n_cal_tasks = int(partition["n_calibration"])
    n_test_tasks = int(partition["n_test"])
    e04_cal = select_e04_tasks(
        {p: bank_by_parent[p] for p in parts["e04_calibration_parents"]},
        parts["e04_calibration_parents"], n=n_cal_tasks,
    )
    e04_test = select_e04_tasks(
        {p: bank_by_parent[p] for p in parts["e04_test_parents"]},
        parts["e04_test_parents"], n=n_test_tasks,
    )
    thr_path = NEW_EXPERIMENT_ROOT / "datasets" / "cache" / "difficulty_thresholds.json"
    e05_kw = {}
    if thr_path.is_file():
        thr = load_json(thr_path)
        e05_kw = {
            "min_broken_segments": int(thr.get("min_broken_segments", 1)),
            "max_pose_feasible_ratio": float(thr.get("max_pose_feasible_ratio", 0.85)),
            "min_broken_window_ratio": float(thr.get("min_broken_window_ratio", 0.05)),
        }
    e05_cal = select_e05_tasks(
        {p: fail_by_parent[p] for p in parts["e05_calibration_parents"]},
        parts["e05_calibration_parents"], n=n_cal_tasks, **e05_kw,
    )
    e05_test = select_e05_tasks(
        {p: fail_by_parent[p] for p in parts["e05_test_parents"]},
        parts["e05_test_parents"], n=n_test_tasks, **e05_kw,
    )
    partition_hash = partition.get("partition_hash") or partition.get("cohort_hash")
    from new_experiment.common.workspace_bounds import bounds_meta

    bm = bounds_meta()
    feasible = {
        "calibration": [e04_entry_from_cand(c) for c in e04_cal],
        "test": [e04_entry_from_cand(c) for c in e04_test],
        "n_calibration": n_cal_tasks,
        "n_test": n_test_tasks,
        "config_hash": cfg.config_hash,
        "partition_hash": partition_hash,
        "parent_partition": args.partition,
        "source": "opt_cohort",
        "protocol": "opt_cohort_v2",
        "disjoint_policy": partition["disjoint_policy"],
        "replacements": partition.get("replacements") or [],
        **bm,
    }
    infeasible = {
        "calibration": [e05_entry_from_cand(c) for c in e05_cal],
        "test": [e05_entry_from_cand(c) for c in e05_test],
        "n_calibration": n_cal_tasks,
        "n_test": n_test_tasks,
        "config_hash": cfg.config_hash,
        "partition_hash": partition_hash,
        "parent_partition": args.partition,
        "source": "opt_cohort",
        "protocol": "opt_cohort_v2",
        "disjoint_policy": partition["disjoint_policy"],
        "replacements": partition.get("replacements") or [],
        **bm,
    }
    ch = cohort_hash_from_tasks(feasible, infeasible, partition_hash=partition_hash)
    feasible["cohort_hash"] = ch
    infeasible["cohort_hash"] = ch
    assert_cohort_integrity(feasible, infeasible, partition)
    write_json(Path(args.feasible_out), feasible)
    write_json(Path(args.infeasible_out), infeasible)
    print(
        f"[opt-cohort] wrote e04 cal/test={n_cal_tasks}/{n_test_tasks} "
        f"e05 cal/test={n_cal_tasks}/{n_test_tasks} "
        f"partition_hash={partition_hash} cohort_hash={ch}",
        flush=True,
    )


def main():
    ensure_pythonpath()
    args = _parse()
    cfg = load_config(args.config)
    args.config_hash = cfg.config_hash
    seed = int(cfg.seed if args.seed is None else args.seed)
    n_cal_tasks = int(cfg.data.calibration_tasks_per_cohort)
    n_test_tasks = int(cfg.data.test_tasks_per_cohort)
    parents_blob = load_json(Path(args.parents))
    by_id = {p["parent_id"]: p for p in parents_blob["parents"]}
    partition, parts = _load_or_make_partition(args, parents_blob, seed, n_cal_tasks, n_test_tasks)
    bank_dir = Path(args.bank_dir)
    bank_dir.mkdir(parents=True, exist_ok=True)

    if args.stage == "partition":
        return

    if args.stage == "pending":
        for i, pid in _pending(parts, bank_dir, by_id, cfg.config_hash):
            print(f"{i} {pid}")
        return

    if args.stage == "prefilter":
        _prefilter_pending(args, cfg, parents_blob, partition, by_id)
        return

    if args.stage == "replace-parent":
        assert args.parent_id, "--parent-id required for replace-parent"
        _replace_unusable_parent(args, parents_blob, partition, args.parent_id)
        return

    if args.stage == "bank-one":
        assert args.parent_id, "--parent-id required for bank-one"
        all_ids = _all_parent_ids(parts)
        if args.parent_index is None:
            index = all_ids.index(args.parent_id)
        else:
            index = int(args.parent_index)
            assert all_ids[index] == args.parent_id, "parent-index/parent-id mismatch"
        rc = _build_one(args, cfg, seed, parts, by_id, args.parent_id, index)
        raise SystemExit(rc)

    if args.stage == "assemble":
        _assemble(args, cfg, parts, partition, by_id)
        return

    # stage=all: sequential in one process (legacy; prefer watchdog script).
    args.reuse_bank = True
    partition = _prefilter_pending(args, cfg, parents_blob, partition, by_id)
    parts = _parts_from_partition(partition)
    for i, pid in enumerate(_all_parent_ids(parts)):
        rc = _build_one(args, cfg, seed, parts, by_id, pid, i)
        if rc == EXIT_UNUSABLE:
            partition = _replace_unusable_parent(args, parents_blob, partition, pid)
            parts = _parts_from_partition(partition)
            # Rebuild the replacement (now at same slot index after rewrite).
            all_ids = _all_parent_ids(parts)
            new_pid = all_ids[i]
            rc2 = _build_one(args, cfg, seed, parts, by_id, new_pid, i)
            if rc2 != 0:
                raise RuntimeError(f"replacement {new_pid} also failed rc={rc2}")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    _assemble(args, cfg, parts, partition, by_id)


if __name__ == "__main__":
    main()
