"""Versioned local repair overlay for the two-waypoint diagnostic boundary.

The v1 driver and its frozen inputs stay unchanged. For a two-waypoint graph
there is no release layer, hence finite paths have exactly zero expected
release counts. All longer graphs use the original implementation verbatim.
"""
from pathlib import Path
import subprocess
import sys

import repair_local_fig8_wall as base
from new_experiment.ral_v2.analytic_rerun.common import read, save, sha

ORIGINAL_INITIALIZE = base.initialize
ORIGINAL_COUNTS = None


def release_counts(valid, drag_valid, mode_index, log_transition, log_init):
    if valid.shape[0] == 2:
        import torch
        from new_experiment.core.hgdp import log_s_h
        value = log_s_h(valid, drag_valid, log_transition, log_init)
        return (0.0, 0.0) if torch.isfinite(value) else (None, None)
    return ORIGINAL_COUNTS(valid, drag_valid, mode_index, log_transition, log_init)


def install_boundary_fix():
    global ORIGINAL_COUNTS
    from new_experiment.core import hgdp
    if hgdp.soft_expected_release_counts is not release_counts:
        ORIGINAL_COUNTS = hgdp.soft_expected_release_counts
        hgdp.soft_expected_release_counts = release_counts


def initialize(oid):
    ORIGINAL_INITIALIZE(oid)
    install_boundary_fix()


def run_child(oid, phase):
    out = base.BASE/oid
    out.mkdir(parents=True, exist_ok=True)
    with (out/'driver_v2.log').open('a') as log:
        result = subprocess.run([sys.executable, '-u', str(Path(__file__)), '--object', oid, '--phase', phase],
                                cwd=base.PROJECT, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(oid+' repair failed; see '+str(out/'driver_v2.log'))
    return read(out/('ACTIVATED.json' if phase == 'collect' else 'COMPLETE.json'))


def main():
    amendment = read(base.BASE/'recovery_v2.json')
    assert amendment['base_code_sha256'] == sha(Path(base.__file__))
    assert amendment['overlay_code_sha256'] == sha(Path(__file__))
    for oid, expected in amendment['frozen_input_sha256'].items():
        assert sha(base.BASE/oid/'input.json') == expected
    base.initialize = initialize
    base.run_child = run_child
    base.main()


if __name__ == '__main__':
    main()
