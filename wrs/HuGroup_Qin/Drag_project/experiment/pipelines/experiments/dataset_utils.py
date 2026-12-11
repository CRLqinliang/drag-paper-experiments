"""Shared dataset / eval-set helpers for paper experiments."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

DEFAULT_DATASET_DIR = "experiment/results/paper/dataset"
DEFAULT_DATASET_SMOKE_DIR = "experiment/results/paper/dataset_smoke"
FULL_CACHE_PATH = (
    "experiment/trajectory_cache/data/bspline_near_infeasible_full_bottle_57.pkl"
)
INDEX_FILENAME = "initial_feasibility_index.json"
EVAL_SET_FILENAME = "eval_set.json"
QUALITATIVE_IDS_FILENAME = "qualitative_ids.json"


def resolve_dataset_dir(dataset_dir: str | Path | None = None, *, smoke: bool = False) -> Path:
    if dataset_dir:
        return Path(dataset_dir).expanduser().resolve()
    return Path(DEFAULT_DATASET_SMOKE_DIR if smoke else DEFAULT_DATASET_DIR).resolve()


def dataset_paths(dataset_dir: str | Path) -> dict[str, Path]:
    root = Path(dataset_dir).expanduser().resolve()
    return {
        "root": root,
        "index_path": root / INDEX_FILENAME,
        "eval_set_path": root / EVAL_SET_FILENAME,
        "qualitative_ids_path": root / QUALITATIVE_IDS_FILENAME,
    }


def load_eval_set(path: str | Path) -> dict[str, list[str]]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return {
        "feasible": list(data.get("feasible") or []),
        "infeasible": list(data.get("infeasible") or []),
    }


def load_qualitative_ids(
    dataset_dir: str | Path,
    *,
    n_per_group: int = 5,
    avail: set[str] | None = None,
) -> dict[str, list[str]]:
    """Load pinned qualitative trajectory ids, or fall back to first N from eval_set."""
    paths = dataset_paths(dataset_dir)
    if paths["qualitative_ids_path"].exists():
        with open(paths["qualitative_ids_path"], encoding="utf-8") as f:
            data = json.load(f)
        out = {
            "feasible": list(data.get("feasible") or []),
            "infeasible": list(data.get("infeasible") or []),
        }
    elif paths["eval_set_path"].exists():
        vset = load_eval_set(paths["eval_set_path"])
        out = {
            "feasible": list(vset["feasible"][:n_per_group]),
            "infeasible": list(vset["infeasible"][:n_per_group]),
        }
    else:
        raise SystemExit(
            f"[dataset] qualitative ids: need {paths['qualitative_ids_path']} "
            f"or {paths['eval_set_path']}"
        )
    if avail is not None:
        for group in ("feasible", "infeasible"):
            out[group] = [t for t in out[group] if t in avail]
    return out


def build_eval_set_from_index(
    index: dict[str, dict[str, Any]],
    *,
    smoke: bool = False,
    smoke_per_group: int = 2,
) -> dict[str, list[str]]:
    """Split the full cache by ``initial_feasible`` (100+100 full, 2+2 smoke)."""
    feasible = sorted(tid for tid, v in index.items() if v.get("initial_feasible"))
    infeasible = sorted(tid for tid, v in index.items() if not v.get("initial_feasible"))
    if smoke:
        feasible = feasible[: int(smoke_per_group)]
        infeasible = infeasible[: int(smoke_per_group)]
    return {"feasible": feasible, "infeasible": infeasible}


def require_cache_intersection(
    tids: list[str],
    avail: set[str],
    *,
    label: str,
    requested: int | None = None,
) -> list[str]:
    """Return ``tids ∩ avail``; raise ``SystemExit`` if the intersection is empty."""
    kept = [t for t in tids if t in avail]
    dropped = len(tids) - len(kept)
    if dropped > 0:
        print(
            f"[dataset] warning: {label} dropped {dropped}/{len(tids)} ids not in cache",
            file=sys.stderr,
        )
    if not kept:
        req = f" (requested {requested})" if requested is not None else ""
        raise SystemExit(
            f"[dataset] FATAL: {label} has zero trajectories after cache intersection{req}. "
            f"cache has {len(avail)} ids; validation had {len(tids)}. "
            "Rebuild eval_set via build_dataset.py or pass --dataset_dir with a matching cache."
        )
    return kept


def filter_eval_set_to_cache(
    vset: dict[str, list[str]],
    avail: set[str],
    *,
    label: str = "eval_set",
    allow_empty_group: bool = False,
) -> dict[str, list[str]]:
    """Filter both groups; optionally allow one group empty (smoke edge cases)."""
    out: dict[str, list[str]] = {}
    for group in ("feasible", "infeasible"):
        kept = [t for t in vset.get(group, []) if t in avail]
        dropped = len(vset.get(group, [])) - len(kept)
        if dropped > 0:
            print(
                f"[dataset] warning: {label}/{group} dropped {dropped} ids not in cache",
                file=sys.stderr,
            )
        if not kept and not allow_empty_group:
            raise SystemExit(
                f"[dataset] FATAL: {label}/{group} is empty after cache intersection. "
                "Rebuild eval_set via build_dataset.py."
            )
        out[group] = kept
    if not out.get("feasible") and not out.get("infeasible"):
        raise SystemExit(f"[dataset] FATAL: {label} has no trajectories in cache.")
    return out


def assert_full_cache_ready(cache_path: str | Path | None = None) -> Path:
    """Phase-B gate: stop if the full 100+100 cache is not on disk."""
    p = Path(cache_path or FULL_CACHE_PATH).expanduser().resolve()
    if not p.is_file():
        raise SystemExit(
            f"[dataset] Full cache not found: {p}\n"
            "Generate it with:\n"
            "  PYTHONPATH=. python3 -m experiment.trajectory_cache --job-index 1\n"
            "Then rerun build_dataset.py. Do not fallback to smoke cache."
        )
    return p
