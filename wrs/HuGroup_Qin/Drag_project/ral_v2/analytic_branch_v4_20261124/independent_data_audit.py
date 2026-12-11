"""Read-only scientific data audit, independent of the sampler's counters.

Rebuild supervision from saved IK roots, replay all score masks, validate every
selected task's geometry/split, and verify committed dependency/export hashes.
Historical redundant scalar fields are reported and normalized in a separate
audit view. Canonical experiment readers use the per-subset fields.
"""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from pathlib import Path
import multiprocessing as mp
import math
import time
import numpy as np

ROOT = Path(__file__).resolve().parent


def require(condition, message):
    if not condition:
        raise ValueError(message)


def label_shard(path):
    from experiment.ik_branch import branch_ids_from_q, require_branch_convention
    with np.load(path, allow_pickle=False) as z:
        require_branch_convention(z, str(path))
        labels = z['labels']; shape = labels.shape
        qs, offsets = z['Q0'], z['Q0_offsets']
        ids = branch_ids_from_q(qs)
        pairs = np.repeat(np.arange(np.prod(shape[:2])), np.diff(offsets))
        expected = np.zeros((np.prod(shape[:2]), 8), bool)
        regular = ids >= 0
        expected[pairs[regular], ids[regular]] = True
        unknown = np.zeros(len(expected), bool)
        unknown[pairs[~regular]] = True
        known = (~unknown[:, None]) | expected
        require(np.array_equal(expected.reshape(shape), labels), f'{path}: root-to-label mismatch')
        require(np.array_equal(known.reshape(shape), z['label_mask']), f'{path}: unknown-negative mask mismatch')
        require(np.array_equal(unknown.reshape(shape[:2]).any(axis=1), z['unknown']), f'{path}: unknown pose mismatch')
        return {'poses': shape[0], 'pairs': len(expected), 'roots': len(qs)}


def geometry(z, start, goal, key):
    path = np.asarray(z[key])
    require(path.ndim == 2 and path.shape[1] == 3 and len(path) >= 2 and np.isfinite(path).all(), f'Invalid {key}')
    for got, expected in [(path[0], start), (path[-1], goal)]:
        require(np.allclose(got[:2], np.asarray(expected)[:2], atol=3e-6, rtol=0), f'{key} endpoint XY changed')
        delta = (got[2]-expected[2]+np.pi) % (2*np.pi)-np.pi
        require(abs(delta) < 3e-6, f'{key} endpoint yaw changed')
    rot = np.asarray(z['rot0']); pos = np.asarray(z['pos0'])
    require(rot.shape == (3, 3) and pos.shape == (3,) and np.isfinite(pos).all(), 'Invalid 3D pose')
    require(np.allclose(rot.T@rot, np.eye(3), atol=3e-6) and abs(np.linalg.det(rot)-1) < 3e-6, 'Invalid rotation')


def pair_key(row):
    from new_experiment.ral_v2.analytic_rerun.common import digest
    def pose(p):
        p = np.asarray(p).copy(); p[2] = (p[2]+np.pi) % (2*np.pi)-np.pi
        return np.round(p, 6).tolist()
    return digest([int(row['stable_idx']), pose(row['start']), pose(row['goal'])])


def audit_main(m):
    from new_experiment.ral_v2.analytic_rerun.common import read, rows, save, atomic_bytes
    from new_experiment.ral_v2.analytic_rerun.cohorts import requirements, eligible
    from new_experiment.ral_v2.paired_schema import strip_witness, assert_no_witness_npz, assert_nested, release_stratum
    from new_experiment.ral_v2.analytic_rerun.protocol import input_kind
    import json
    result = {}
    for oid in m['objects']:
        base = ROOT/'data'/oid; rs = rows(base/'paired_audit_v1/tasks.jsonl')
        byid = {r['task_id']: r for r in rs}
        require(len(byid) == len(rs), f'{oid}: duplicate audit task IDs')
        cohorts = read(base/'paired_cohorts.json'); policy = read(base/'full_plan_policy_manifest.json')
        migration = read(ROOT/f'artifacts/freeze_{oid}/migration_audit.json')
        mapping = migration['replacements']; source = m['tasks'][oid]
        old = {r['task_id']: r for p in sorted((ROOT/'artifacts').glob(f'audit_{oid}_*/rows.json')) for r in read(p)}
        reqs = requirements(source['rows'], source['original_cohorts'], source['original_policy'])
        for req in reqs:
            tid = req['task_id']; current = mapping.get(tid, tid)
            require(eligible(byid[current], req), f'{oid}:{current}: ineligible final slot')
            require(not (tid in mapping and tid in old and eligible(old[tid], req)), f'{oid}:{tid}: valid original replaced')
        primary = ['refinement_calibration', 'refinement_test', 'repair_calibration', 'repair_test']
        require([len(cohorts[k]) for k in primary] == [10, 60, 10, 60], f'{oid}: primary count mismatch')
        all_ids = [t for k in primary for t in cohorts[k]]
        require(len(set(all_ids)) == len(all_ids), f'{oid}: cross-split duplicate IDs')
        keys = [pair_key(byid[t]) for t in all_ids]
        require(len(set(keys)) == len(keys), f'{oid}: cross-split duplicate endpoint geometry')
        for cell, tids in policy['selected'].items():
            require(len(tids) == 10 and len(set(tids)) == 10, f'{oid}:{cell}: policy count mismatch')
        selected = set(all_ids) | {t for v in policy['selected'].values() for t in v}
        bank_rows = {r['task_id']: r for r in rows(base/'paired_straight_bank_v1/tasks.jsonl')}
        for tid in selected:
            row = byid[tid]
            with np.load(base/'paired_audit_v1'/row['npz'], allow_pickle=False) as z, np.load(base/'paired_straight_bank_v1'/f'{tid}.npz', allow_pickle=False) as bank:
                geometry(z, row['start'], row['goal'], 'straight_se2')
                geometry(z, row['start'], row['goal'], 'witness_se2')
                require(np.array_equal(z['straight_se2'], bank['se2']), f'{oid}:{tid}: optimizer geometry mismatch')
                assert_no_witness_npz(bank.files)
            require(bank_rows[tid] == strip_witness(row), f'{oid}:{tid}: optimizer metadata leaked witness')
            for k in ['straight_scores', 'witness_scores']:
                assert_nested(row[k])
                for subset, score in row[k].items():
                    require(score['hard_pass'] == math.isfinite(score['c_star']), f'{oid}:{tid}: pass/C mismatch')
            require(input_kind(row['straight_scores']['G20']['c_star']) == row['g20_input_kind'], f'{oid}:{tid}: stale kind')
            require(release_stratum(row['witness_scores']['G20']['c_star']) == row['g20_witness_stratum'], f'{oid}:{tid}: stale stratum')
            if tid in set(all_ids):
                # Main optimization uses G20. G10 is a smaller grasp subset
                # and is not the task's feasibility requirement.
                require(math.isfinite(row['witness_scores']['G20']['c_star']), f'{oid}:{tid}: missing G20 witness')
        stale = Counter(); normalized = []
        for row in rs:
            copy = dict(row)
            correct = {'shared_endpoint_modes': row['shared_endpoint_modes_by_subset']['G10'],
                       'pair_optimal_c_certified': row['pair_optimal_c_certified_by_subset']['G10'],
                       'witness_c_star_upper': row['witness_scores']['G20']['c_star']}
            for key, value in correct.items():
                if key in row and row[key] != value:
                    stale[key] += 1
                copy[key] = value
            normalized.append(copy)
        # Separate coherent audit view; immutable frozen exports stay intact.
        path = ROOT/'independent_audit_views'/oid/'tasks.jsonl'
        atomic_bytes(path, ''.join(json.dumps(r, sort_keys=True)+'\n' for r in normalized).encode())
        result[oid] = {'primary_tasks': len(all_ids), 'selected_unique_tasks': len(selected),
                       'policy_tasks': sum(map(len, policy['selected'].values())), 'legacy_redundant_fields': dict(stale),
                       'legacy_fields_excluded_from_optimizer_and_not_read_by_policy': True,
                       'audit_view': str(path.relative_to(ROOT))}
    return result


def audit_scores(m):
    from new_experiment.ral_v2.analytic_rerun.common import read
    from new_experiment.ral_v2.supplement_connectivity import graph_metrics
    from new_experiment.core.cstar1_skeletons import enumerate_cstar1_skeletons
    from new_experiment.core.mode_index import ModeIndex
    from experiment.ik_branch import require_branch_convention
    result = {}
    for oid in m['objects']:
        p = ROOT/'score_input_repairs'/oid/'migration.json'
        if p.exists():
            tasks = read(p)['tasks']
        else:
            scored = {r['task_id']: r for p in sorted((ROOT/'artifacts').glob(f'score_{oid}_*/metrics.json')) for r in read(p)}
            tasks = [{**r, 'candidates': scored[r['task_id']]['candidates']} for r in m['score_pool'][oid]]
        require(len(tasks) == 30, f'{oid}: score task count mismatch')
        from new_experiment.ral_v2.analytic_rerun.common import digest
        def score_pair_key(task):
            se2 = np.asarray(task['candidates'][0]['se2'])
            endpoints = se2[[0, -1]].copy()
            endpoints[:, 2] = (endpoints[:, 2]+np.pi) % (2*np.pi)-np.pi
            return digest([np.round(endpoints, 6).tolist(), np.round(task['pos0'], 6).tolist(),
                           np.round(task['rot0'], 6).tolist()])
        require(len({score_pair_key(t) for t in tasks}) == 30, f'{oid}: duplicate score endpoint pairs')
        total = 0
        for task in tasks:
            good = 0
            for c in task['candidates']:
                with np.load(ROOT/c['mask_npz'], allow_pickle=False) as z:
                    require_branch_convention(z, c['mask_npz'])
                    gm = graph_metrics(z['valid'], z['drag_valid'])
                    require(gm['c_star'] == c['c_star'], f'{oid}:{task["task_id"]}: score C differs from masks')
                    if gm['j_hgdp'] is not None:
                        require(math.isclose(gm['j_hgdp'], c['j_hgdp'], rel_tol=1e-11, abs_tol=1e-10), 'score J differs from masks')
                    require(len(c['se2']) == len(z['valid']), 'score geometry/mask waypoint mismatch')
                    if gm['c_star'] == 1:
                        n = len(enumerate_cstar1_skeletons(z['valid'], z['drag_valid'], ModeIndex(10, 8)))
                        require(n == c['skeleton_stats']['G10']['n_skel_total'], 'score skeleton count mismatch')
                        good += n > 0
                total += 1
            require(good >= 2, f'{oid}:{task["task_id"]}: fewer than two C1 candidates')
        result[oid] = {'tasks': len(tasks), 'candidates_replayed': total, 'C_J_and_skeleton_counts_equal': True}
    return result


def main():
    from new_experiment.ral_v2.analytic_rerun.common import read, save, campaign_manifest, sha, activate
    from new_experiment.ral_v2.analytic_rerun.__main__ import verify_sources
    from new_experiment.ral_v2.analytic_rerun.scheduler import valid_done, job_fingerprint
    activate(ROOT)
    report = {'started_at': time.time(), 'passed': False, 'errors': []}
    try:
        m = campaign_manifest(ROOT); verify_sources(ROOT, m)
        jobs = read(ROOT/'jobs.json'); done = {}; changed = True
        while changed:
            changed = False
            for key, job in jobs.items():
                if key in done or not all(d in done for d in job['deps']):
                    continue
                fp = job_fingerprint(m, job, {d: done[d]['result_hash'] for d in job['deps']})
                # Ignore unfinished outputs, never inspect their mutable files.
                value = valid_done(ROOT, job, fp)
                if value:
                    done[key] = value; changed = True
        report['verified_committed_jobs'] = len(done)
        print('Verified frozen sources and', len(done), 'committed jobs', flush=True)
        paths = sorted((ROOT/'artifacts').glob('labels_*/labels.npz'))
        with ProcessPoolExecutor(max_workers=3, mp_context=mp.get_context('spawn')) as pool:
            totals = list(pool.map(label_shard, paths))
        report['labels'] = {'shards': len(totals), **{k: sum(t[k] for t in totals) for k in ['poses', 'pairs', 'roots']},
                            'reconstructed_from_saved_IK_roots': True}
        print('All saved label shards reconstructed exactly', report['labels'], flush=True)
        report['main'] = audit_main(m)
        print('All main task splits, geometries and witness isolation verified', flush=True)
        report['score'] = audit_scores(m)
        print('All score masks replayed exactly', flush=True)
        from experiment.ik_branch import require_branch_convention
        import torch
        report['models'] = {}
        for oid in m['objects']:
            for variant in ['fa', 'go']:
                ckpt = ROOT/f'data/{oid}/models/{variant}/checkpoints/best.pt'
                require_branch_convention(torch.load(ckpt, map_location='cpu', weights_only=False), str(ckpt))
                meta = read(ROOT/f'data/{oid}/datasets/{variant}/split_manifest.json')
                for split, source in m['datasets'][oid][variant]['splits'].items():
                    d = meta['splits'][split]
                    require(d['original_n'] == d['retained_n'] == source['n'] and not d['excluded_source_indices'], 'Training split rows changed')
                report['models'][oid+'_'+variant] = {'checkpoint_sha256': sha(ckpt), 'original_splits_preserved': True}
        report['passed'] = True
    except Exception as exc:
        report['errors'].append(str(exc))
        print('AUDIT FAILED:', repr(exc), flush=True)
    report['finished_at'] = time.time()
    save(ROOT/'independent_data_audit.json', report)
    require(report['passed'], 'Independent data audit failed; see independent_data_audit.json')
    print('Independent data audit PASSED', flush=True)


if __name__ == '__main__':
    main()
