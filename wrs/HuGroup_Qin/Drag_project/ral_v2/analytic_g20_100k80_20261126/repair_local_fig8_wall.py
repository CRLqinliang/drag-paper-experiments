"""Local Fig.8(a) input repair, with fixed splits and no planning-based selection.

Two objects run concurrently. Each owns one recyclable CPU verifier, followed
by its unchanged canonical downstream comparison. Frozen main-study inputs,
models, budgets and the running campaign coordinator are not edited.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
BASE = ROOT/'score_wall_repairs/local_four_v1'
OBJECTS = ('big_screwer', 'bottle', 'bunny', 'mug')
sys.path.insert(0, str(PROJECT))
from new_experiment.ral_v2.analytic_rerun.common import activate, digest, locked, read, save, sha
from repair_score_inputs import allocate, curve_task, qualified

W = {}


def prepare(oid):
    """Freeze the pre-repair cohort, exclusion list and sampling rules."""
    out = BASE/oid
    path = out/'input.json'
    if path.exists():
        payload = read(path)
        assert payload['repair_code_sha256'] == sha(Path(__file__))
        return payload
    activate(ROOT)
    m = read(ROOT/'manifest.json')
    previous = ROOT/'score_input_repairs'/oid
    migration = read(previous/'migration.json') if (previous/'migration.json').exists() else None
    current = migration['tasks'] if migration else m['score_pool'][oid]
    wall = read(ROOT/f'artifacts/score_select_{oid}/wall_score_metrics.json')
    assert {t['task_id'] for t in current} == {t['task_id'] for t in wall}
    assert len(current) == 30
    source_ref = m['score_protocol'][oid]['geometry_sources'][0]
    historical = PROJECT/source_ref['pool']
    assert sha(historical) == source_ref['sha256']
    pool = read(historical)['tasks']
    accepted = read(previous/'accepted.json') if (previous/'accepted.json').exists() else []
    metadata = {t['task_id']: t for t in [*pool, *accepted]}
    current = [{**{k: metadata[t['task_id']][k] for k in ('stable_idx', 'start', 'goal')}, **t}
               for t in current]
    used = {t['task_id'] for t in current}
    reserves = [t for t in pool if t['task_id'] not in used]
    seen = used | {t['task_id'] for t in reserves}
    for t in accepted:
        if t['task_id'] not in seen:
            reserves.append(t)
            seen.add(t['task_id'])
    from new_experiment.ral_v2.run_e08_g10gate import _forbidden
    from new_experiment.ral_v2.straight_bank import pair_key
    blocked = _forbidden(oid)
    for t in [*pool, *current, *accepted, *m['tasks'][oid]['rows']]:
        blocked.add(pair_key(t['start'], t['goal'], t['stable_idx']))
    old_source = read(previous/'source.json') if (previous/'source.json').exists() else None
    if old_source:
        for stable, start, goal in old_source['forbidden_pairs']:
            blocked.add(pair_key(start, goal, stable))
    state_path = previous/'collection_state.json'
    attempt_start = read(state_path)['completed_attempts'] if state_path.exists() else 0
    protocol = read(ROOT/'data_repair_protocol.json')
    payload = {
        'object_id': oid, 'manifest_hash': m['manifest_hash'],
        'current_tasks': current, 'historical_reserves': reserves,
        'forbidden_pairs': [[stable, list(start), list(goal)] for stable, start, goal in sorted(blocked)],
        'previous_migration': migration,
        'previous_migration_sha256': sha(previous/'migration.json') if migration else None,
        'previous_source_sha256': sha(previous/'source.json') if old_source else None,
        'historical_source': source_ref,
        'wall_metrics_sha256': sha(ROOT/f'artifacts/score_select_{oid}/wall_score_metrics.json'),
        'invalid_task_ids': [t['task_id'] for t in wall if not qualified(t)],
        'attempt_start': attempt_start, 'attempt_cap': protocol['score_endpoint_attempt_cap'],
        'workers': 1, 'batch_size': 1,
        'destination_split_assigned_before_verification': True,
        'planning_results_used_for_selection': False,
        'authorization': 'User requested continuing Fig.8(a) fixes on the local machine; replace only ineligible slots, same count/split/sampler/budgets',
        'repair_code_sha256': sha(Path(__file__)),
        'created_at': time.time(),
    }
    save(path, payload)
    return payload


def initialize(oid):
    os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    activate(ROOT)
    from native_memory_policy import configure
    configure()
    from wall_scene import install_factory, SCENE
    install_factory()
    from new_experiment.ral_v2.analytic_rerun.steps import config
    from new_experiment.ral_v2.attach_full40_masks import _load_robot_and_object
    m = read(ROOT/'manifest.json')
    m['manifest_hash'] = digest([m['manifest_hash'], SCENE, sha(ROOT/'downstream_wall_amendment.json')])
    _, _, _, _, stables, rm = _load_robot_and_object(oid)
    W.update(oid=oid, out=BASE/oid, manifest=m, cfg=config(oid), stables=stables, rm=rm)


def work(item):
    import numpy as np
    from new_experiment.ral_v2.analytic_rerun.steps import graph
    from new_experiment.ral_v2.analytic_rerun.studies import score
    from new_experiment.ral_v2.attach_full40_masks import _pos0_rot0_for_start
    from new_experiment.ral_v2.straight_bank import build_straight_trajectory
    from new_experiment.ral_v2.objects import get_object
    from new_experiment.ral_v2.generate_paired_endpoints import _release_heap
    oid, out, kind = W['oid'], W['out'], item['kind']
    if kind == 'metadata':
        return {'stable_count': len(W['stables'])}
    if kind in ('reserve', 'diagnose'):
        task = item['task']
        tid = task['task_id']
        se2 = np.asarray(task['candidates'][0]['se2'])
        pos, rot = np.asarray(task['pos0']), np.asarray(task['rot0'])
        directory = out/('diagnosis' if kind == 'diagnose' else 'reserves')/tid
    else:
        ep = item['endpoint']
        tid = ep['endpoint_id']
        directory = out/'attempts'/f"{item['attempt']:06}_{tid}"
        pos, rot = _pos0_rot0_for_start(ep['start'], *W['stables'][ep['stable_idx']][:2], W['rm'])
        se2 = build_straight_trajectory(ep['start'], ep['goal'], object_radius=get_object(oid).object_radius)['se2']
    marker = directory/'result.json'
    if marker.exists():
        return read(marker)
    directory.mkdir(parents=True, exist_ok=True)
    try:
        _, ends = graph(ROOT, W['manifest'], oid, se2[[0, -1]], pos, rot,
                        subset='G10', downstream=True, cache=kind != 'diagnose')
        counts = [int(ends['valid'][i].sum()) for i in (0, 1)]
        result = {'task_id': tid, 'kind': kind, 'endpoint_mode_counts': counts, 'qualified': False}
        if min(counts) == 0:
            result['reason'] = 'endpoint_invalid'
            if kind == 'diagnose':
                result['independently_confirmed_endpoint_invalid'] = True
        elif kind == 'diagnose':
            # A nonempty endpoint is not enough: independently check every
            # original curve before replacing a slot with lost C1 contrast.
            from new_experiment.core.cstar1_skeletons import enumerate_cstar1_skeletons
            from new_experiment.core.mode_index import ModeIndex
            c1 = 0
            for c in task['candidates']:
                gm, masks = graph(ROOT, W['manifest'], oid, c['se2'], pos, rot,
                                  subset='G10', downstream=True, cache=False)
                if gm['c_star'] == 1 and enumerate_cstar1_skeletons(masks['valid'], masks['drag_valid'], ModeIndex(10, 8)):
                    c1 += 1
            assert c1 < 2, 'Previously ineligible task independently reproduced as eligible'
            result.update(reason='trajectory_C1_contrast_loss', independent_C1_candidate_count=c1)
        else:
            if kind == 'new':
                gm, _ = graph(ROOT, W['manifest'], oid, se2, pos, rot, subset='G10', downstream=True)
                if gm['c_star'] != 1:
                    result['reason'] = 'straight_not_C1'
                    save(marker, result)
                    return result
                task = curve_task(oid, ep, se2, pos, rot, item['split'], W['cfg'])
                task['collection_attempt'] = item['attempt']
            local = deepcopy(W['manifest'])
            local['score_pool'] = {oid: [task]}
            save(directory/'geometry.json', task)
            score(ROOT, local, {'object_id': oid, 'start': 0, 'end': 1}, directory)
            measured = read(directory/'metrics.json')[0]
            result.update(qualified=qualified(measured), reason='measured')
            if result['qualified']:
                result['task'] = {**task, 'candidates': measured['candidates']}
        save(marker, result)
        return result
    finally:
        _release_heap()


def collect(payload):
    oid = payload['object_id']
    out = BASE/oid
    if (out/'READY.json').exists():
        return read(out/'READY.json')
    from new_experiment.ral_v2.straight_bank import pair_key, sample_endpoints
    from new_experiment.ral_v2.objects import get_object
    current = payload['current_tasks']
    scored_path = out/'current_wall_scored.json'
    if scored_path.exists():
        scored = read(scored_path)
    else:
        records_path = ROOT/f'artifacts/score_select_{oid}/wall_score_metrics.json'
        assert sha(records_path) == payload['wall_metrics_sha256']
        scored = {}
        for record in read(records_path):
            record = deepcopy(record)
            for c in record['candidates']:
                src = ROOT/c['mask_npz']
                dest = out/'retained_masks'/src.name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dest)
                c['mask_npz'] = str(dest.relative_to(ROOT))
            scored[record['task_id']] = record
        save(scored_path, scored)
    bad = [t for t in current if not qualified(scored[t['task_id']])]
    assert [t['task_id'] for t in bad] == payload['invalid_task_ids']
    state = read(out/'collection_state.json') if (out/'collection_state.json').exists() else {
        'next_attempt': payload['attempt_start'], 'accepted': [], 'counts': {}}
    with mp.get_context('spawn').Pool(1, initializer=initialize, initargs=(oid,), maxtasksperchild=24) as pool:
        save(out/'progress.json', {'phase': 'independent_diagnosis', 'invalid_slots': len(bad), 'updated_at': time.time()})
        diagnosis = pool.map(work, [{'kind': 'diagnose', 'task': t} for t in bad], chunksize=1)
        save(out/'endpoint_diagnosis.json', diagnosis)
        reserves = pool.map(work, [{'kind': 'reserve', 'task': t} for t in payload['historical_reserves']], chunksize=1)
        available = [r['task'] for r in reserves if r['qualified']] + state['accepted']
        stable_count = pool.apply(work, ({'kind': 'metadata'},))['stable_count']
        forbidden = {pair_key(start, goal, stable) for stable, start, goal in payload['forbidden_pairs']}
        for t in state['accepted']:
            forbidden.add(pair_key(t['start'], t['goal'], t['stable_idx']))
        while True:
            tasks, mapping, missing = allocate(current, scored, available)
            save(out/'progress.json', {'phase': 'collection', 'invalid_slots': len(bad),
                'replacements_ready': len(mapping), 'remaining': len(missing),
                'next_attempt': state['next_attempt'], 'retained_current_tasks': len(current)-len(bad),
                'workers': 1, 'updated_at': time.time()})
            if not missing:
                break
            if state['next_attempt'] >= payload['attempt_cap']:
                raise RuntimeError('Original score endpoint attempt cap reached: '+oid)
            attempt = state['next_attempt']
            split = missing[0]['split']
            ep = sample_endpoints(oid, 1, seed=get_object(oid).seed+31000+attempt, n_stable=stable_count)[0]
            state['next_attempt'] += 1
            if pair_key(ep['start'], ep['goal'], ep['stable_idx']) in forbidden:
                reason = 'duplicate'
            else:
                result = pool.apply(work, ({'kind': 'new', 'endpoint': ep, 'attempt': attempt, 'split': split},))
                reason = result['reason']
                if result['qualified']:
                    task = result['task']
                    state['accepted'].append(task)
                    available.append(task)
                    forbidden.add(pair_key(task['start'], task['goal'], task['stable_idx']))
                    print(oid, 'ACCEPT', task['task_id'], split, 'attempt', attempt, flush=True)
            state['counts'][reason] = state['counts'].get(reason, 0)+1
            save(out/'collection_state.json', state)
    assert len(tasks) == 30 and len({t['task_id'] for t in tasks}) == 30
    assert Counter(t['split'] for t in tasks) == Counter(t['split'] for t in current)
    assert len(mapping) == len(bad) and all(qualified(t) for t in tasks)
    assert len({pair_key(t['start'], t['goal'], t['stable_idx']) for t in tasks}) == 30
    for old, new in zip(current, tasks):
        if qualified(scored[old['task_id']]):
            assert old['task_id'] == new['task_id']
            assert [c['se2'] for c in old['candidates']] == [c['se2'] for c in new['candidates']]
    source = {'manifest_hash': payload['manifest_hash'], 'original': current, 'scored': scored,
        'reserves': available, 'forbidden_pairs': payload['forbidden_pairs'],
        'historical_source': payload['historical_source'], 'wall_scene': True,
        'repair_input_sha256': sha(out/'input.json'), 'planning_results_used': False}
    save(out/'source.json', source)
    parent = (payload['previous_migration'] or {}).get('replacements', {})
    composed = {}
    for old in read(ROOT/'manifest.json')['score_pool'][oid]:
        tid = old['task_id']
        middle = parent.get(tid, tid)
        final = mapping.get(middle, middle)
        if final != tid:
            composed[tid] = final
    save(out/'migration.json', {'manifest_hash': payload['manifest_hash'], 'object_id': oid,
        'complete': True, 'original_n': 30, 'retained_original_n': 30-len(mapping),
        'replacements': mapping, 'missing_slots': [], 'tasks': tasks, 'planning_results_used': False,
        'source_sha256': sha(out/'source.json'), 'parent_migration_sha256': payload['previous_migration_sha256'],
        'composed_replacements': composed, 'repair_input_sha256': sha(out/'input.json'),
        'rule': 'Only independently confirmed ineligible slots; unused historical reserves, then original sampler; same splits/count',
        'updated_at': time.time()})
    hashes = {c['mask_npz']: sha(ROOT/c['mask_npz']) for t in tasks for c in t['candidates']}
    save(out/'mask_hashes.json', hashes)
    ready = {'completed_at': time.time(), 'tasks': 30, 'retained': 30-len(mapping),
        'replaced': len(mapping), 'splits': dict(Counter(t['split'] for t in tasks)),
        'source_sha256': sha(out/'source.json'), 'migration_sha256': sha(out/'migration.json'),
        'mask_hashes_sha256': sha(out/'mask_hashes.json'), 'planning_results_used_for_selection': False}
    save(out/'READY.json', ready)
    return ready


def ensure_idle(oid):
    status = read(ROOT/'status.json')
    key = 'score_select_'+oid
    assert key not in status['running'], 'Canonical Fig.8(a) job is already running'
    assert key in status['failed'], 'Only explicitly failed Fig.8(a) jobs may be repaired here'
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit() or int(proc.name) == os.getpid():
            continue
        try:
            cmd = (proc/'cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace')
        except (PermissionError, FileNotFoundError, ProcessLookupError):
            continue
        if 'worker_launcher.py' in cmd and ('requests/score_select_'+oid+'.json') in cmd:
            raise RuntimeError('Existing canonical worker for '+oid+': '+proc.name)


def sync_to_ssh(oid, *, complete=False):
    from new_experiment.ral_v2.analytic_rerun.scheduler import transfer, remote_root
    host = read(ROOT/'hosts.json')['a6000']
    remote = remote_root(ROOT, host)
    out = BASE/oid
    files = [str(p.relative_to(ROOT)) for p in out.rglob('*') if p.is_file()]
    files += [f'score_input_repairs/{oid}/source.json', f'score_input_repairs/{oid}/migration.json']
    if complete:
        done = read(ROOT/f'artifacts/score_select_{oid}/done.json')
        files += [*done['exports'], f'artifacts/score_select_{oid}/done.json']
    transfer(host, ROOT, remote, files)
    print(oid, 'synced', 'COMPLETE' if complete else 'validated inputs', 'to SSH', flush=True)


def repair_one(oid, phase):
    out = BASE/oid
    with locked(out/'driver.lock', blocking=False):
        if (out/'COMPLETE.json').exists():
            return read(out/'COMPLETE.json')
        ensure_idle(oid)
        payload = prepare(oid)
        assert payload['repair_code_sha256'] == sha(Path(__file__))
        ready = collect(payload)
        target = ROOT/'score_input_repairs'/oid
        target.mkdir(parents=True, exist_ok=True)
        for name in ('source.json', 'migration.json'):
            backup = out/('previous_'+name)
            if (target/name).exists() and not backup.exists():
                shutil.copy2(target/name, backup)
            shutil.copy2(out/name, target/name)
        source = read(target/'source.json')
        generated = read(target/'accepted.json') if (target/'accepted.json').exists() else []
        tasks, mapping, missing = allocate(source['original'], source['scored'], source['reserves']+generated)
        assert not missing and mapping == read(target/'migration.json')['replacements']
        for path, h in read(out/'mask_hashes.json').items():
            assert sha(ROOT/path) == h
        save(out/'ACTIVATED.json', dict(ready, activated_at=time.time()))
        sync_to_ssh(oid)
        if phase == 'collect':
            print(oid, 'DATA READY', ready['tasks'], 'replaced', ready['replaced'], flush=True)
            return ready
        job_out = ROOT/f'artifacts/score_select_{oid}'
        # Old no-wall mask copies must not share a destination with the newly
        # validated wall masks. Archive once; never bypass a hash conflict.
        if not (out/'planning_retry_started.json').exists():
            assert not (job_out/'done.json').exists()
            assert not (job_out/'planning/e08_fixed_m_trials.jsonl').exists()
            masks = job_out/'repair_masks'
            if masks.exists():
                assert not (out/'previous_adapter_masks').exists()
                masks.rename(out/'previous_adapter_masks')
            save(out/'planning_retry_started.json', {'started_at': time.time(), 'host': 'local',
                'migration_sha256': sha(target/'migration.json'), 'old_mask_copies_archived': (out/'previous_adapter_masks').exists()})
        request = read(ROOT/f'requests/score_select_{oid}.json')
        assert request['job'] == read(ROOT/'jobs.json')['score_select_'+oid]
        request['host'] = 'local'
        rel = f'requests/local_wall_score_select_{oid}.json'
        save(ROOT/rel, request)
        save(out/'progress.json', dict(ready, phase='planning_retry', updated_at=time.time()))
        with (out/'planning_retry.log').open('a') as log:
            subprocess.run([sys.executable, str(ROOT/'worker_launcher.py'), '-m',
                'new_experiment.ral_v2.analytic_rerun', 'worker', '--root', str(ROOT), '--request', rel],
                cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT, check=True)
        done = read(job_out/'done.json')
        assert done['fingerprint'] == request['fingerprint']
        for path, h in done['exports'].items():
            assert sha(ROOT/path) == h
        cohort = read(job_out/'cohort.json')
        assert cohort['n_tasks'] == 30 and len(cohort['task_ids']) == 30
        assert set(cohort['task_ids']) == {t['task_id'] for t in tasks}
        complete = dict(ready, completed_at=time.time(), host='local',
            figure_job_result_hash=done['result_hash'], all_exports_verified=True,
            coordinator_note='v3 failed set is in memory: collect with a safe later resume; do not edit status or restart concurrent workers')
        save(out/'RESULT_VERIFIED.json', complete)
        sync_to_ssh(oid, complete=True)
        save(out/'COMPLETE.json', complete)
        save(out/'progress.json', dict(complete, phase='complete'))
        print(oid, 'COMPLETE local repair and Fig.8(a) comparison', flush=True)
        return complete


def run_child(oid, phase):
    out = BASE/oid
    out.mkdir(parents=True, exist_ok=True)
    with (out/'driver.log').open('a') as log:
        result = subprocess.run([sys.executable, '-u', str(Path(__file__)), '--object', oid, '--phase', phase],
                                cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(oid+' repair failed; see '+str(out/'driver.log'))
    return read(out/('ACTIVATED.json' if phase == 'collect' else 'COMPLETE.json'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--object', choices=OBJECTS)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--phase', choices=('collect', 'plan'), default='plan')
    args = parser.parse_args()
    activate(ROOT)
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    assert socket.gethostname() != 'WRS-A6000', 'This repair is authorized on the local machine'
    if args.prepare:
        for oid in OBJECTS:
            p = prepare(oid)
            print(oid, 'invalid', len(p['invalid_task_ids']), 'reserves', len(p['historical_reserves']), flush=True)
        return
    if args.object:
        repair_one(args.object, args.phase)
        return
    with locked(BASE/'supervisor.lock', blocking=False):
        errors = {}
        # Fill all four data cohorts before spending CPU on downstream RRT.
        for phase in ('collect', 'plan'):
            with ThreadPoolExecutor(max_workers=2) as executor:
                futures = {executor.submit(run_child, oid, phase): oid for oid in OBJECTS if oid not in errors}
                for future in as_completed(futures):
                    oid = futures[future]
                    try:
                        future.result()
                        print(phase, oid, 'verified', flush=True)
                    except Exception as exc:
                        errors[oid] = str(exc)
                        print('FAILED', phase, oid, str(exc), flush=True)
        if errors:
            save(BASE/'FAILED.json', {'updated_at': time.time(), 'errors': errors})
            raise RuntimeError(str(errors))
        save(BASE/'COMPLETE.json', {'completed_at': time.time(), 'objects': list(OBJECTS),
            'tasks': 120, 'replaced': sum(read(BASE/oid/'COMPLETE.json')['replaced'] for oid in OBJECTS),
            'all_exports_verified': True})


if __name__ == '__main__':
    main()
