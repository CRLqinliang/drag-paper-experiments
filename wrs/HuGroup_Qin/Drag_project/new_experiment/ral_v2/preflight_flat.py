"""Unit tests, prior equivalence, and hash-safe resume smoke."""
from __future__ import annotations

import subprocess
import sys
import os
from pathlib import Path

from new_experiment.paths import DRAG_PROJECT_ROOT, NEW_EXPERIMENT_ROOT
from new_experiment.ral_v2.campaign import CAMPAIGN, with_prior
from new_experiment.ral_v2.atomic_io import write_json_atomic
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT

PY = sys.executable
TESTS = (
    "tests/test_prior_and_spectrum.py",
    "tests/test_flat_campaign_resume.py",
    "tests/test_scheduler_flat.py",
    "tests/test_imports_and_config.py",
    "tests/test_surrogate_gap_validation.py",
)


def main() -> None:
    root = NEW_EXPERIMENT_ROOT
    env = os.environ.copy()
    env["PYTHONPATH"] = ":".join(
        p for p in (str(DRAG_PROJECT_ROOT.parent.parent.parent), str(DRAG_PROJECT_ROOT))
        if p
    )
    for rel in TESTS:
        p = root / rel
        print(f"[preflight] {rel}", flush=True)
        subprocess.run([PY, str(p)], cwd=str(DRAG_PROJECT_ROOT), env=env, check=True)
    dest = RAL_V2_ROOT / "logs" / CAMPAIGN / "preflight.done.json"
    write_json_atomic(dest, with_prior({"job": "preflight_flat_prior", "ok": True}))
    print("preflight ok", dest)


if __name__ == "__main__":
    main()
