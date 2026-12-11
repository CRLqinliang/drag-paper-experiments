"""Kill/restart resume: hash-matched rows stay, old dirs never count as done."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from new_experiment.ral_v2.campaign import CAMPAIGN, assert_jsonl_current, matching_rows, prior_spec

PY = sys.executable


def test_kill_and_resume(tmp_path: Path):
    p = tmp_path / "trials.jsonl"
    spec = prior_spec()
    row = {
        "object_id": "bottle", "split": "refinement_test", "task_id": "t0",
        "method": "cma_j_esdp", "seed": 0, "config_hash": "h1",
        "campaign": CAMPAIGN, "prior_spec": spec,
    }
    p.write_text(json.dumps(row) + "\n")
    hb = tmp_path / "hb.txt"
    script = tmp_path / "worker.py"
    script.write_text(
        "import sys,time\n"
        "open(sys.argv[1],'w').write('1')\n"
        "time.sleep(30)\n"
    )
    proc = subprocess.Popen([PY, str(script), str(hb)])
    time.sleep(0.4)
    proc.terminate()
    proc.wait(timeout=5)
    assert_jsonl_current(p, config_hash="h1")
    got = matching_rows(p, config_hash="h1")
    assert len(got) == 1
    assert got[0]["task_id"] == "t0"


def test_old_dir_never_current(tmp_path: Path):
    old = tmp_path / "RAL_E02_paired_G20" / "e02_candidates.jsonl"
    old.parent.mkdir(parents=True)
    old.write_text(json.dumps({"endpoint_id": "x", "campaign": "paired_v1"}) + "\n" * 60)
    assert matching_rows(old) == []


if __name__ == "__main__":
    import tempfile
    td = Path(tempfile.mkdtemp())
    test_kill_and_resume(td)
    test_old_dir_never_current(td / "old")
    print("ok")
