"""JSONL checkpoint / resume helpers for long experiment runs."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Sequence

from new_experiment.common.results_io import append_jsonl


def make_key(parts: Sequence[Any]) -> tuple[str, ...]:
    return tuple("" if p is None else str(p) for p in parts)


def key_from_row(row: dict[str, Any], fields: Sequence[str]) -> tuple[str, ...]:
    return make_key(row.get(f) for f in fields)


def load_jsonl_rows(
    path: Path,
    *,
    config_hash: str | None = None,
    cohort_hash: str | None = None,
    cal_knobs_hash: str | None = None,
    e02_scale_hash: str | None = None,
    bounds_hash: str | None = None,
) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if config_hash is not None and obj.get("config_hash") != config_hash:
                continue
            if cohort_hash is not None and obj.get("cohort_hash") != cohort_hash:
                continue
            if cal_knobs_hash is not None and obj.get("cal_knobs_hash") != cal_knobs_hash:
                continue
            if e02_scale_hash is not None and obj.get("e02_scale_hash") != e02_scale_hash:
                continue
            if bounds_hash is not None and obj.get("bounds_hash") != bounds_hash:
                continue
            rows.append(obj)
    return rows


class JsonlResume:
    """Append-only row checkpoint keyed by a subset of columns.

    Fresh run (``resume=False``): truncate the jsonl if present.
    Resume: load rows matching ``config_hash`` (and optional cohort / cal
    fingerprints) and skip those keys.
    """

    def __init__(
        self,
        path: Path,
        key_fields: Sequence[str],
        *,
        config_hash: str | None,
        resume: bool = True,
        cohort_hash: str | None = None,
        cal_knobs_hash: str | None = None,
        e02_scale_hash: str | None = None,
        bounds_hash: str | None = None,
    ):
        self.path = Path(path)
        self.key_fields = tuple(key_fields)
        self.config_hash = config_hash
        self.cohort_hash = cohort_hash
        self.cal_knobs_hash = cal_knobs_hash
        self.e02_scale_hash = e02_scale_hash
        self.bounds_hash = bounds_hash
        self.rows: list[dict[str, Any]] = []
        self.done: set[tuple[str, ...]] = set()
        if resume and self.path.is_file():
            self.rows = load_jsonl_rows(
                self.path,
                config_hash=config_hash,
                cohort_hash=cohort_hash,
                cal_knobs_hash=cal_knobs_hash,
                e02_scale_hash=e02_scale_hash,
                bounds_hash=bounds_hash,
            )
            self.done = {key_from_row(r, self.key_fields) for r in self.rows}
            print(
                f"[resume] {self.path.name}: loaded={len(self.rows)} done_keys={len(self.done)}",
                flush=True,
            )
        else:
            if self.path.is_file():
                self.path.unlink()

    def has(self, *parts: Any) -> bool:
        return make_key(parts) in self.done

    def has_row(self, row: dict[str, Any]) -> bool:
        return key_from_row(row, self.key_fields) in self.done

    def commit(self, row: dict[str, Any]) -> None:
        append_jsonl(self.path, [row])
        self.rows.append(row)
        self.done.add(key_from_row(row, self.key_fields))

    def commit_many(self, rows: Iterable[dict[str, Any]]) -> None:
        batch = list(rows)
        if not batch:
            return
        append_jsonl(self.path, batch)
        for r in batch:
            self.rows.append(r)
            self.done.add(key_from_row(r, self.key_fields))
