"""Parquet + CSV result I/O with config/git provenance."""
from __future__ import annotations

import csv
import json
import os
import subprocess
from pathlib import Path
from typing import Any, Iterable, Sequence

from new_experiment.common.schema import RESULT_COLUMNS, empty_result_row
from new_experiment.paths import DRAG_PROJECT_ROOT


def git_commit_hash() -> str:
    out = subprocess.check_output(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=str(DRAG_PROJECT_ROOT),
        stderr=subprocess.DEVNULL,
    )
    return out.decode("utf-8").strip()


def annotate_row(
    row: dict[str, Any],
    *,
    config_hash: str,
    protocol_version: str = "drag_v8",
) -> dict[str, Any]:
    out = empty_result_row(**row)
    out["config_hash"] = config_hash
    out["git_commit"] = git_commit_hash()
    out["protocol_version"] = protocol_version
    return out


def write_csv(path: Path, rows: Sequence[dict[str, Any]], columns: Sequence[str] = RESULT_COLUMNS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(columns), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c) for c in columns})


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True, default=str)


def write_json_atomic(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True, default=str)
    tmp.replace(path)


def write_parquet(path: Path, rows: Sequence[dict[str, Any]], columns: Sequence[str] = RESULT_COLUMNS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        # Fallback: CSV with .parquet stem renamed to .csv sidecar
        write_csv(path.with_suffix(".csv"), rows, columns)
        write_json(path.with_suffix(".json"), list(rows))
        return
    table = pa.Table.from_pylist([{c: r.get(c) for c in columns} for r in rows])
    pq.write_table(table, path)


def append_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")
        f.flush()
        os.fsync(f.fileno())
        fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_pool_tasks(pool_dir: Path) -> list[dict[str, Any]]:
    """Common-pool task blobs, in the frozen ``task_ids.json`` order.

    Falling back to a directory scan would also pick up ``summary.json`` and
    task files left over from an earlier config, so the frozen list is
    preferred whenever the pool builder wrote one.
    """
    list_path = pool_dir / "task_ids.json"
    if list_path.is_file():
        tids = load_json(list_path)["task_ids"]
        paths = [pool_dir / f"{tid}.json" for tid in tids]
        return [load_json(p) for p in paths if p.is_file()]
    skip = {"summary.json", "task_ids.json"}
    tasks = []
    for p in sorted(pool_dir.glob("*.json")):
        if p.name in skip:
            continue
        blob = load_json(p)
        if "task_id" in blob and "candidates" in blob:
            tasks.append(blob)
    return tasks
