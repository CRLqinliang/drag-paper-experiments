"""Offline ranking and discretization sensitivity on diagnostic splines."""
from __future__ import annotations

import argparse
import subprocess
import sys

from new_experiment.paths import DRAG_PROJECT_ROOT
from new_experiment.ral_v2.objects import OBJECT_IDS


def _run(argv):
    rc = subprocess.run(argv, cwd=str(DRAG_PROJECT_ROOT)).returncode
    if rc not in (0, 75):
        raise SystemExit(rc)
    return rc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--object-id", choices=OBJECT_IDS, default="bottle")
    args = ap.parse_args()
    py = sys.executable
    rc = _run([py, "-m", "new_experiment.ral_v2.run_lambda_ranking", "--object-id", args.object_id])
    if rc == 75:
        raise SystemExit(75)
    rc = _run([py, "-m", "new_experiment.ral_v2.run_e07_ral", "--object-id", args.object_id])
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
