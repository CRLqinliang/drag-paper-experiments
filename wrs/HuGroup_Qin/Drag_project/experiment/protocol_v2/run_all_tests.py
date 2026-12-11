"""Run every protocol_v2 toy/unit test file in one command.

    PYTHONPATH=. python3 -m experiment.protocol_v2.run_all_tests

This is the "toy tests must all pass before any large-scale experiment is
run" gate from the paper-method-alignment plan Sec. 1 / verification
checklist. It does NOT require WRS, a live EBM checkpoint, or a GPU --
every test here uses synthetic data.
"""
from __future__ import annotations

import sys

from experiment.protocol_v2 import (
    test_bspline_v2,
    test_exp1_metrics,
    test_exp2_metrics,
    test_ic_bo,
    test_proposal_v2,
    test_protocol_v2,
)

_MODULES = [
    test_protocol_v2,
    test_bspline_v2,
    test_proposal_v2,
    test_exp1_metrics,
    test_exp2_metrics,
    test_ic_bo,
]


def main() -> int:
    total_passed, total_failed = 0, 0
    for mod in _MODULES:
        print(f"\n=== {mod.__name__} ===")
        for fn in mod._ALL_TESTS:
            try:
                fn()
                total_passed += 1
            except Exception as e:  # noqa: BLE001
                print(f"FAIL  {fn.__name__}: {e}")
                import traceback

                traceback.print_exc()
                total_failed += 1
    print(f"\n{'=' * 50}")
    print(f"TOTAL Passed: {total_passed}/{total_passed + total_failed}")
    return 1 if total_failed else 0


if __name__ == "__main__":
    sys.exit(main())
