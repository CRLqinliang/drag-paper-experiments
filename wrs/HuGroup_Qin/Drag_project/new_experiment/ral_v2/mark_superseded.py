"""Mark independent-subset collectors as superseded."""
from __future__ import annotations

from pathlib import Path

from new_experiment.ral_v2.atomic_io import write_json_atomic
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT
from new_experiment.ral_v2.objects import OBJECT_IDS

NAMES = (
    "known_connected_tasks_v5_G10",
    "known_connected_tasks_v5_G20",
    "known_connected_tasks_v5_G40",
    "known_feasible_tasks_v4",
    "known_feasible_tasks_v3",
)


def main():
    for oid in OBJECT_IDS:
        for name in NAMES:
            d = RAL_V2_ROOT / oid / name
            if d.is_dir():
                write_json_atomic(d / "SUPERSEDED.json", {
                    "status": "superseded_independent_subset",
                    "replacement": "known_connected_paired_v1",
                })
    print("marked superseded")


if __name__ == "__main__":
    main()
