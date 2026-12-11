"""Hash-safe resume for paired_flat_v1. No WRS."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from new_experiment.ral_v2.campaign import (
    CAMPAIGN,
    assert_jsonl_current,
    matching_rows,
    prior_spec,
)


def test_hash_mismatch_raises(tmp_path: Path):
    p = tmp_path / "trials.jsonl"
    p.write_text(json.dumps({
        "config_hash": "oldhash",
        "campaign": CAMPAIGN,
        "prior_spec": prior_spec(),
        "task_id": "t1",
    }) + "\n")
    try:
        assert_jsonl_current(p, config_hash="newhash")
    except RuntimeError as e:
        assert "hash mismatch" in str(e)
    else:
        raise AssertionError("expected hash mismatch")


def test_legacy_rows_not_matched(tmp_path: Path):
    p = tmp_path / "trials.jsonl"
    rows = [{"config_hash": "x", "campaign": "paired_v1", "task_id": f"t{i}"} for i in range(8)]
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert matching_rows(p, config_hash="x") == []
    try:
        assert_jsonl_current(p, config_hash="x")
    except RuntimeError as e:
        assert "campaign mismatch" in str(e)
    else:
        raise AssertionError("expected campaign mismatch")


if __name__ == "__main__":
    import tempfile
    td = Path(tempfile.mkdtemp())
    test_hash_mismatch_raises(td)
    test_legacy_rows_not_matched(td)
    print("ok")
