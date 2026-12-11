"""Relabel saved poses with Nova2 analytic roots without resampling poses.

Use a new output directory. --reuse-empty is valid only when IK, grasps and
collision geometry are unchanged. It checks a sample of skipped negatives
and fails if any have become positive. Existing positive pairs are always
recomputed (unless their full collision-free Q0 is available).
"""
from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import json
import pickle
import time
from pathlib import Path

import numpy as np

from experiment.ik_branch import BRANCH_CONVENTION, BRANCH_POLICY, branch_ids_from_q
from data_collection.d_path_pickle import iter_d_path_records


def relabel(object_id, source, output, *, max_records=0, reuse_empty=False, negative_checks=64,
            diagnostic=False):
    from new_experiment.ral_v2.attach_full40_masks import _load_robot_and_object
    from data_collection.feasiblegrasp4drag_family_aware import collect_branches_at_pose
    source, output = Path(source).resolve(), Path(output).resolve()
    if reuse_empty and not diagnostic:
        raise ValueError('Historical empty labels are not certified under the current checker. --reuse-empty is diagnostic-only. Recompute all pairs for training.')
    if source == output or source in output.parents:
        raise ValueError('Use a separate output directory outside the source collection')
    if (output / 'summary.json').exists():
        raise FileExistsError(output / 'summary.json')
    files = sorted((source / 'chunks').glob('*.pkl')) if source.is_dir() else [source]
    if not files:
        raise FileNotFoundError(source)
    robot, obj, grasps, *_ = _load_robot_and_object(object_id)
    counters = collections.Counter()
    t0 = time.perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    for path in files:
        batch = []
        for record in iter_d_path_records(str(path)):
            if max_records and counters['poses'] >= max_records:
                break
            new = copy.deepcopy(record)
            pos = np.asarray(record['p0_pos'], dtype=float)
            rot = np.asarray(record['p0_rotmat'], dtype=float)
            for gid, old in record['grasps'].items():
                gid = int(gid)
                if gid not in grasps:
                    raise ValueError(f'{object_id}: unknown grasp {gid}, refusing partial relabel')
                before = set(int(x) for x in old.get('Q0_family', []))
                counters['pairs'] += 1
                counters['old_positive_pairs'] += bool(before)
                if 'Q0' in old:
                    qs = np.asarray(old['Q0'], dtype=float).reshape(-1, 6)
                    counters['reused_raw_Q0_pairs'] += 1
                elif reuse_empty and not before:
                    qs = np.empty((0, 6))
                    counters['reused_empty_pairs'] += 1
                    if counters['negative_checks'] < negative_checks:
                        check = collect_branches_at_pose(robot, grasps[gid], pos, rot, obj)
                        counters['negative_checks'] += 1
                        if len(check):
                            raise ValueError('A reused negative has IK solutions. Recompute all pairs under the current geometry.')
                else:
                    qs = collect_branches_at_pose(robot, grasps[gid], pos, rot, obj)
                    counters['fresh_ik_pairs'] += 1
                ids = branch_ids_from_q(qs)
                labels = np.unique(ids[ids >= 0])
                counters['ambiguous_solutions'] += int(np.sum(ids < 0))
                counters['changed_label_pairs'] += before != set(labels.tolist())
                counters['binary_presence_changes'] += bool(before) != bool(len(qs))
                if reuse_empty and not diagnostic and bool(before) != bool(len(qs)):
                    raise ValueError('IK existence changed on a positive pair. Verify the original environment or rerun without --reuse-empty.')
                new['grasps'][gid] = {**old, 'Q0': qs, 'Q0_family': labels,
                                      'Q0_branch_unknown': bool(np.any(ids < 0))}
                if str(gid) in new['grasps'] and gid != str(gid):
                    new['grasps'].pop(str(gid), None)
            new['meta'] = {**record.get('meta', {}), 'branch_convention': BRANCH_CONVENTION,
                           'branch_policy': BRANCH_POLICY, 'relabel_source': str(path),
                           'diagnostic_only': bool(diagnostic)}
            batch.append(new)
            counters['poses'] += 1
        if batch:
            dest = output / 'chunks' / path.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                raise FileExistsError(dest)
            tmp = dest.with_suffix('.pkl.tmp')
            with tmp.open('wb') as stream:
                pickle.dump(batch, stream, protocol=pickle.HIGHEST_PROTOCOL)
            tmp.replace(dest)
            info = {'sha1': hashlib.sha1(dest.read_bytes()).hexdigest(), 'source_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                    'records': len(batch), 'branch_convention': BRANCH_CONVENTION}
            dest.with_suffix('.done.json').write_text(json.dumps(info, indent=2) + '\n')
        if max_records and counters['poses'] >= max_records:
            break
    result = {'object_id': object_id, 'branch_convention': BRANCH_CONVENTION, 'branch_policy': BRANCH_POLICY,
              'source': str(source), 'output': str(output), 'reuse_empty': reuse_empty,
              'diagnostic_only': bool(diagnostic),
              'empty_reuse_consistency_passed': counters['binary_presence_changes'] == 0,
              'counts': dict(counters), 'elapsed_s': time.perf_counter() - t0}
    (output / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)
    return result


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--object-id', required=True)
    ap.add_argument('--source', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--max-records', type=int, default=0)
    ap.add_argument('--reuse-empty', action='store_true')
    ap.add_argument('--negative-checks', type=int, default=64)
    ap.add_argument('--diagnostic', action='store_true', help='Measure changes without approving negative reuse for training')
    a = ap.parse_args()
    relabel(a.object_id, a.source, a.output, max_records=a.max_records,
            reuse_empty=a.reuse_empty, negative_checks=a.negative_checks, diagnostic=a.diagnostic)
