"""Build grasp-mask derived cache for n_rg binning experiments.

Reuses existing trajectory cache (pos/rotmat/Q already computed) and
constructs (trajectory, active_grasp_ids) samples that have Full-DP
n_rg in target bins {0, 1, 2, 3, 4}.  Does NOT re-run IK.

Usage:
    python -m experiment.trajectory_cache.build_grasp_mask_cache \\
        --base_cache trajectory_cache/data/benchmark_repairable100_bottle_57_manifest.json \\
        --out trajectory_cache/data/grasp_mask_nrg_bins_bottle_57.pkl \\
        --target_per_bin 100 \\
        --subset_sizes 8,12,16,20,24,32 \\
        --trials_per_size 30 \\
        --seed 42
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

MASK_CACHE_VERSION = 1
# Smaller subsets produce higher n_rg more easily and are faster (O(K^2) DP).
# Search harder bins (n_rg > 0) with small subsets first.
DEFAULT_SUBSET_SIZES = [4, 6, 8, 10, 12, 16, 20]
# Subset sizes tried only when searching for n_rg=0 (larger subsets needed).
SUBSET_SIZES_NRG0 = [20, 24, 28, 32]
DEFAULT_TRIALS = 30
DEFAULT_TARGET = 100
MAX_BINS = {0, 1, 2, 3, 4}


# ---------------------------------------------------------------------------
# Cache loading helpers (inline to avoid circular imports at module load time)
# ---------------------------------------------------------------------------

def _load_raw(path: Path) -> Any:
    s = str(path).lower()
    if s.endswith((".pkl", ".pickle")):
        with open(path, "rb") as f:
            return pickle.load(f)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _load_trajectories(path: Path) -> list[dict]:
    blob = _load_raw(path)
    if isinstance(blob, dict) and blob.get("format") == "trajectory_cache_v2_parts":
        parts = blob.get("parts", [])
        trs: list[dict] = []
        for ent in sorted(parts, key=lambda e: int(e.get("part_index", 0))):
            sub = _load_raw(Path(str(ent["path"])))
            trs.extend(sub.get("trajectories", []))
        return trs
    return list(blob.get("trajectories", []))


# ---------------------------------------------------------------------------
# Full-DP under restricted grasp pool
# ---------------------------------------------------------------------------

def _run_full_dp_masked(
    tr: dict,
    active_gids: list[int],
    *,
    tau_joint: float,
    family_joints: tuple[int, ...],
) -> dict[str, Any]:
    """Run Full-DP using only active_gids IK lists from the cached Q."""
    from experiment.lib.core.schemas import Trajectory
    from experiment.pipelines.core.full_dp import hard_verify_full_dp

    pos = np.asarray(tr["pos"], dtype=np.float64)
    rotmat = np.asarray(tr["rotmat"], dtype=np.float64)
    se2 = np.asarray(tr.get("se2", []), dtype=np.float64)
    if se2.ndim != 2 or se2.shape[0] != pos.shape[0]:
        from experiment.lib.trajectory.se2_utils import pose_to_se2
        se2 = np.stack([pose_to_se2(pos[i], rotmat[i]) for i in range(pos.shape[0])])

    tau = Trajectory(
        se2=se2,
        pos=pos,
        rotmat=rotmat,
        trajectory_id=str(tr.get("trajectory_id", "")),
        meta=dict(tr.get("meta") or {}),
    )

    gmap = tr.get("grasps", {})
    ql_map: dict[int, Any] = {}
    for gid in active_gids:
        gdata = gmap.get(gid) or gmap.get(str(gid))
        if gdata is None:
            continue
        Q = gdata.get("Q")
        if Q is not None and len(Q) == pos.shape[0]:
            ql_map[gid] = Q

    pool_sorted = sorted(ql_map.keys())
    if not pool_sorted:
        return {"success": False, "n_rg": int(1e9), "n_sw": float("inf"),
                "failed_windows": [], "high_cost_windows": [], "runtime": 0.0}

    t0 = time.perf_counter()
    raw = hard_verify_full_dp(tau, ql_map, pool_sorted,
                               tau_joint=tau_joint,
                               family_joints=family_joints)
    dt = time.perf_counter() - t0
    return {
        "success": bool(raw.get("success", raw.get("hard_success", False))),
        "n_rg": int(raw.get("n_rg", raw.get("N_rg_hard", int(1e9)))),
        "n_sw": float(raw.get("n_sw", raw.get("N_sw_hard", float("inf")))),
        "failed_windows": list(raw.get("failed_windows", [])),
        "high_cost_windows": list(raw.get("high_cost_windows", [])),
        "J_q": float(raw.get("J_q", float("inf"))),
        "runtime": dt,
    }


# ---------------------------------------------------------------------------
# Subset generation
# ---------------------------------------------------------------------------

def _all_gids_with_nonempty_Q(tr: dict) -> list[int]:
    """Return grasp IDs that have at least one non-empty IK list."""
    gmap = tr.get("grasps", {})
    result = []
    for k, gdata in gmap.items():
        Q = gdata.get("Q")
        if Q is not None and any(len(q) > 0 for q in Q):
            result.append(int(k))
    return sorted(result)


def _sample_subset(gids: list[int], size: int, rng: np.random.Generator) -> list[int]:
    size = min(size, len(gids))
    return sorted(rng.choice(gids, size=size, replace=False).tolist())


# ---------------------------------------------------------------------------
# Main builder
# ---------------------------------------------------------------------------

def build_grasp_mask_cache(
    base_cache_path: str,
    out_path: str,
    *,
    target_per_bin: int = DEFAULT_TARGET,
    target_bins: set[int] | None = None,
    subset_sizes: list[int] | None = None,
    trials_per_size: int = DEFAULT_TRIALS,
    tau_joint: float = 0.3,
    family_joints: tuple[int, ...] = (0, 2, 4),
    seed: int = 42,
    base_traj_class_filter: str = "full_dp_success",
    stats_out: str | None = None,
) -> str:
    """Generate grasp-mask samples binned by Full-DP n_rg.

    Args:
        base_cache_path: Path to existing trajectory cache (manifest or pkl).
        out_path: Output pkl path.
        target_per_bin: Number of samples per n_rg bin.
        target_bins: Set of n_rg values to collect. Defaults to {0,1,2,3,4}.
        subset_sizes: Grasp subset sizes to try. Defaults to [8,12,16,20,24,32].
        trials_per_size: Random subsets to try per (trajectory, subset_size).
        tau_joint: Joint displacement threshold for Full-DP.
        family_joints: Joint indices defining IK family.
        seed: Random seed.
        base_traj_class_filter: Only use trajectories with this traj_class.
        stats_out: Optional path to write stats JSON.

    Returns:
        Absolute path to written output file.
    """
    if target_bins is None:
        target_bins = {0, 1, 2, 3, 4}
    if subset_sizes is None:
        subset_sizes = DEFAULT_SUBSET_SIZES

    # n_rg=0 needs larger subsets (more grasps -> more likely one covers full trajectory).
    # n_rg>0 is produced by smaller subsets (restricting grasps forces regrasp).
    # Ordering subset sizes smartly per bin halves total Full-DP calls.
    nrg0_sizes = SUBSET_SIZES_NRG0 if 0 in target_bins else []
    nrg_high_sizes = subset_sizes  # small sizes first for n_rg>0

    rng = np.random.default_rng(seed)

    print(f"Loading base cache from {base_cache_path} ...", file=sys.stderr)
    trajs = _load_trajectories(Path(base_cache_path))

    if base_traj_class_filter:
        trajs = [t for t in trajs if t.get("traj_class") == base_traj_class_filter]
    print(f"  {len(trajs)} trajectories after filter ({base_traj_class_filter!r})", file=sys.stderr)

    # bins: n_rg -> list of mask samples
    bins: dict[int, list[dict]] = {b: [] for b in target_bins}
    bin_targets: dict[int, int] = {b: target_per_bin for b in target_bins}

    def _done() -> bool:
        return all(len(bins[b]) >= bin_targets[b] for b in target_bins)

    total_full_dp_calls = 0
    total_trials = 0

    with tqdm(
        total=sum(bin_targets.values()),
        desc="mask_samples",
        unit="sample",
        file=sys.stderr,
    ) as bar:
        bar.n = 0
        bar.refresh()

        for tr in trajs:
            if _done():
                break

            tid = str(tr.get("trajectory_id", ""))
            gids_avail = _all_gids_with_nonempty_Q(tr)
            if len(gids_avail) < 2:
                continue

            # Determine which subset_size lists to try for each bin.
            # - n_rg=0: try larger subsets (many grasps = lower regrasp count)
            # - n_rg>0: try smaller subsets first (fewer grasps -> forced regrasp)
            still_need = {b for b in target_bins if len(bins[b]) < bin_targets[b]}
            need_nrg0 = 0 in still_need
            need_nrg_high = bool(still_need - {0})

            sizes_to_try: list[int] = []
            if need_nrg_high:
                sizes_to_try.extend(s for s in nrg_high_sizes if s <= len(gids_avail))
            if need_nrg0:
                sizes_to_try.extend(s for s in nrg0_sizes if s <= len(gids_avail))
            if not sizes_to_try:
                continue

            for subset_size in sizes_to_try:
                if _done():
                    break

                for trial in range(trials_per_size):
                    if _done():
                        break

                    # check if any bin still needs samples
                    still_need = [b for b in target_bins if len(bins[b]) < bin_targets[b]]
                    if not still_need:
                        break

                    active = _sample_subset(gids_avail, subset_size, rng)
                    dp = _run_full_dp_masked(tr, active,
                                             tau_joint=tau_joint,
                                             family_joints=family_joints)
                    total_full_dp_calls += 1
                    total_trials += 1

                    if not dp["success"]:
                        continue

                    nrg = dp["n_rg"]
                    if nrg not in target_bins:
                        continue
                    if len(bins[nrg]) >= bin_targets[nrg]:
                        continue

                    sample_id = f"{tid}_mask_{len(bins[nrg]):04d}_s{subset_size}_t{trial}"
                    record: dict[str, Any] = {
                        "sample_id": sample_id,
                        "trajectory_id": tid,
                        "base_cache_path": str(Path(base_cache_path).resolve()),
                        "active_grasp_ids": active,
                        "mask_strategy": "random_subset",
                        "subset_size": subset_size,
                        "trial_idx": trial,
                        "full_dp": dp,
                        "traj_type": tr.get("traj_type"),
                        "traj_class": tr.get("traj_class"),
                        "start_goal_id": tr.get("start_goal_id") or (tr.get("meta") or {}).get("start_goal_id"),
                        # embed trajectory data so the sample is self-contained
                        "pos": tr["pos"],
                        "rotmat": tr["rotmat"],
                        "se2": tr.get("se2"),
                        "n_pos": tr.get("n_pos", tr["pos"].shape[0]),
                        # store only active grasp Q to save memory
                        "grasps": {
                            gid: {
                                k: v for k, v in (tr.get("grasps") or {}).get(gid, {}).items()
                            }
                            for gid in active
                            if gid in (tr.get("grasps") or {})
                        },
                    }
                    prev_bar_n = bar.n
                    bins[nrg].append(record)
                    bar.n = sum(len(bins[b]) for b in target_bins)
                    if bar.n > prev_bar_n:
                        bar.set_postfix(
                            **{f"n_rg={b}": len(bins[b]) for b in sorted(target_bins)},
                            calls=total_full_dp_calls,
                        )
                        bar.refresh()

    # flatten
    all_samples: list[dict] = []
    for b in sorted(target_bins):
        all_samples.extend(bins[b])

    n_rg_hist = {b: len(bins[b]) for b in sorted(target_bins)}
    print(f"\nCollected {len(all_samples)} samples. n_rg dist: {n_rg_hist}", file=sys.stderr)
    print(f"Total Full-DP calls: {total_full_dp_calls}, trials: {total_trials}", file=sys.stderr)

    out = Path(out_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    blob = {
        "version": MASK_CACHE_VERSION,
        "format": "grasp_mask_nrg_bins",
        "meta": {
            "base_cache_path": str(Path(base_cache_path).resolve()),
            "target_bins": sorted(target_bins),
            "target_per_bin": target_per_bin,
            "subset_sizes": subset_sizes,
            "trials_per_size": trials_per_size,
            "tau_joint": tau_joint,
            "family_joints": list(family_joints),
            "seed": seed,
            "base_traj_class_filter": base_traj_class_filter,
            "n_samples": len(all_samples),
            "n_rg_histogram": n_rg_hist,
            "total_full_dp_calls": total_full_dp_calls,
        },
        "samples": all_samples,
    }
    with open(out, "wb") as f:
        pickle.dump(blob, f)
    print(f"Wrote {out}", file=sys.stderr)

    if stats_out:
        sp = Path(stats_out).expanduser().resolve()
        sp.parent.mkdir(parents=True, exist_ok=True)
        with open(sp, "w", encoding="utf-8") as f:
            json.dump({
                "n_samples": len(all_samples),
                "n_rg_histogram": n_rg_hist,
                "total_full_dp_calls": total_full_dp_calls,
                "total_trials": total_trials,
                "subset_size_hist": dict(Counter(s["subset_size"] for s in all_samples)),
                "traj_type_hist": dict(Counter(s.get("traj_type") for s in all_samples)),
            }, f, indent=2, ensure_ascii=False)
        print(f"Stats written to {sp}", file=sys.stderr)

    return str(out)


def load_grasp_mask_cache(path: str | Path) -> dict:
    """Load a grasp-mask cache pkl into a v2-compatible blob for Exp1/Exp3.

    Converts mask samples to the trajectory record format used by
    ``load_v2_cache``, injecting ``active_grasp_ids`` into each record's meta
    so that Exp1/Exp3 can read and apply the grasp mask.
    """
    p = Path(path).expanduser().resolve()
    with open(p, "rb") as f:
        blob = pickle.load(f)

    if blob.get("format") != "grasp_mask_nrg_bins":
        raise ValueError(f"Expected format=grasp_mask_nrg_bins, got {blob.get('format')!r}")

    samples = blob.get("samples", [])
    trajectories: list[dict] = []
    for s in samples:
        rec: dict[str, Any] = {
            "trajectory_id": s["sample_id"],
            "start_goal_id": s.get("start_goal_id", s["trajectory_id"]),
            "traj_type": s.get("traj_type"),
            "traj_class": s.get("traj_class"),
            "pos": s["pos"],
            "rotmat": s["rotmat"],
            "n_pos": s.get("n_pos"),
            "grasps": s.get("grasps", {}),
            "full_dp": s.get("full_dp"),
            "meta": {
                "trajectory_id": s["sample_id"],
                "base_trajectory_id": s["trajectory_id"],
                "start_goal_id": s.get("start_goal_id"),
                "traj_type": s.get("traj_type"),
                "traj_class": s.get("traj_class"),
                # key field: downstream reads this to restrict grasp pool
                "active_grasp_ids": s.get("active_grasp_ids"),
                "mask_strategy": s.get("mask_strategy"),
                "subset_size": s.get("subset_size"),
            },
        }
        if s.get("se2") is not None:
            rec["se2"] = s["se2"]
        trajectories.append(rec)

    meta = dict(blob.get("meta", {}))
    meta["n_trajectories"] = len(trajectories)
    return {"version": 2, "meta": meta, "trajectories": trajectories}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _cli() -> None:
    ap = argparse.ArgumentParser(description="Build grasp-mask n_rg-binned cache from existing trajectory cache.")
    ap.add_argument("--base_cache", required=True, help="Path to existing cache manifest or pkl")
    ap.add_argument("--out", required=True, help="Output pkl path")
    ap.add_argument("--stats_out", default=None, help="Optional stats JSON output path")
    ap.add_argument("--target_per_bin", type=int, default=DEFAULT_TARGET)
    ap.add_argument("--target_bins", default="0,1,2,3,4",
                    help="Comma-separated n_rg bin values, e.g. 0,1,2,3,4")
    ap.add_argument("--subset_sizes", default=",".join(str(s) for s in DEFAULT_SUBSET_SIZES),
                    help="Comma-separated grasp subset sizes")
    ap.add_argument("--trials_per_size", type=int, default=DEFAULT_TRIALS)
    ap.add_argument("--tau_joint", type=float, default=0.3)
    ap.add_argument("--family_joints", default="0,2,4",
                    help="Comma-separated joint indices for IK family")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--traj_class_filter", default="full_dp_success",
                    help="Only use trajectories with this traj_class ('all' for no filter)")
    args = ap.parse_args()

    bins = {int(x) for x in args.target_bins.split(",") if x.strip()}
    sizes = [int(x) for x in args.subset_sizes.split(",") if x.strip()]
    fam = tuple(int(x) for x in args.family_joints.split(",") if x.strip())
    filt = args.traj_class_filter if args.traj_class_filter != "all" else ""

    build_grasp_mask_cache(
        base_cache_path=args.base_cache,
        out_path=args.out,
        target_per_bin=args.target_per_bin,
        target_bins=bins,
        subset_sizes=sizes,
        trials_per_size=args.trials_per_size,
        tau_joint=args.tau_joint,
        family_joints=fam,
        seed=args.seed,
        base_traj_class_filter=filt,
        stats_out=args.stats_out,
    )


if __name__ == "__main__":
    _cli()
