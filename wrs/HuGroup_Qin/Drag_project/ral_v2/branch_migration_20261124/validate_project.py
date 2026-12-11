"""Replay the independent root audit against the shared production classifier."""
import argparse
import concurrent.futures
import json
import multiprocessing
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'branch_root_validation_20261124'))
import validate as audit
from experiment.ik_branch import branch_ids_from_q
from experiment.hard_check.branch_dp import family_indexed_Q

audit.OUT = HERE / 'validation'
audit.OUT.mkdir(exist_ok=True)
original_measure = audit.measure


def measure(*args, **kwargs):
    c, qs, target_ids, truth, values = original_measure(*args, **kwargs)
    labels = branch_ids_from_q(qs)
    c['production_regular_solutions'] = int(np.sum(labels >= 0))
    c['production_root_mismatches'] = int(np.sum((labels >= 0) & (labels != truth)))
    c['production_target_formula_disagreements'] = int(np.sum(labels != target_ids))
    try:
        slots = family_indexed_Q(qs)
        count = int(np.isfinite(slots).all(axis=1).sum())
        c['production_slot_failures'] = int(count != len(set(labels[labels >= 0].tolist())))
    except ValueError:
        c['production_slot_failures'] = 1
    return c, qs, target_ids, truth, values


audit.measure = measure


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['broad', 'live', 'summary'])
    a = ap.parse_args()
    if a.mode == 'broad':
        audit.broad(20000)
    elif a.mode == 'live':
        with concurrent.futures.ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context('spawn')) as pool:
            for r in pool.map(audit.live, audit.OIDS):
                print('DONE', r['object_id'], r['counts'], flush=True)
    else:
        rs = [json.loads((audit.OUT / f'live_{oid}.json').read_text()) for oid in audit.OIDS]
        from collections import Counter
        counts = Counter()
        for r in rs:
            counts.update(r['counts'])
        broad = json.loads((audit.OUT / 'broad.json').read_text())
        checks = [counts, broad['counts'], broad['frame_counts']]
        for c in checks:
            assert c['production_root_mismatches'] == 0, c
            assert c['production_target_formula_disagreements'] == 0, c
            assert c['production_slot_failures'] == 0, c
        assert counts['old_collision_free_pairs'] == counts['old_pairs_resolved_by_new_labels'] == 4841
        result = {'all_passed': True, 'live': dict(counts), 'random': broad['counts'], 'frame': broad['frame_counts']}
        (audit.OUT / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result, indent=2))
