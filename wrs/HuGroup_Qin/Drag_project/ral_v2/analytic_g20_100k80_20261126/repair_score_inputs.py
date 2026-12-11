"""Repair score-study inputs only. Never run downstream planning here.

Historical eligible tasks keep their geometry and split. Unused historical
tasks are consumed in file order within the same split. New tasks use the
original endpoint sampler and fallback eight-curve generator. The destination
split is fixed before graph verification, and selection never reads planning.
"""
import argparse
from copy import deepcopy
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parent


def qualified(row):
    return sum(c['c_star'] == 1 and c['skeleton_stats']['G10']['n_skel_total'] > 0
               for c in row['candidates']) >= 2


def allocate(original, scored, reserve):
    """Return original-slot order, preserving valid IDs and split membership."""
    available = list(reserve)
    tasks, mapping, missing = [], {}, []
    used = {t['task_id'] for t in original}
    for old in original:
        tid = old['task_id']
        if qualified(scored[tid]):
            tasks.append({**old, 'candidates': scored[tid]['candidates']})
            continue
        replacement = next((t for t in available if t['split'] == old['split']
                            and t['task_id'] not in used and qualified(t)), None)
        if replacement is None:
            missing.append({'task_id': tid, 'split': old['split']})
        else:
            available.remove(replacement)
            used.add(replacement['task_id'])
            mapping[tid] = replacement['task_id']
            tasks.append(replacement)
    return tasks, mapping, missing


def assemble(root, oid, *, prepare=False):
    from new_experiment.ral_v2.analytic_rerun.common import read, save, sha, PROJECT
    m = read(root/'manifest.json')
    out = root/'score_input_repairs'/oid
    out.mkdir(parents=True, exist_ok=True)
    path = out/'source.json'
    if prepare:
        source = m['score_protocol'][oid]['geometry_sources'][0]
        historical = PROJECT/source['pool']
        if sha(historical) != source['sha256']:
            raise RuntimeError('Historical score pool changed')
        pool = read(historical)['tasks']
        forbidden = [[t['stable_idx'], t['start'], t['goal']] for t in pool]
        # Read the original exclusion banks before any new endpoint is drawn.
        # This also carries their identities to the isolated SSH checkout.
        for name in ('e01_paired_v1_n100', 'e01_paired_v1', 'e02_diagnostic_bank_v1',
                     'g10gate_bank_v1', 'e08_paired_bank_v1'):
            bank = PROJECT/'ral_v2'/oid/name/'endpoints.json'
            if bank.exists():
                forbidden.extend([[t['stable_idx'], t['start'], t['goal']] for t in read(bank)])
        reserve_metrics = {t['task_id']: t for t in read(root/'blocker_score_reserve'/oid/'metrics.json')}
        # All metrics carry fresh masks. Combine their complete original task
        # metadata without mutating historical tasks or completed score shards.
        reserves = [{**t, 'candidates': reserve_metrics[t['task_id']]['candidates']}
                    for t in pool if t['task_id'] in reserve_metrics]
        scored = {t['task_id']: t for p in sorted((root/'artifacts').glob(f'score_{oid}_*/metrics.json'))
                  for t in read(p)}
        save(path, {'manifest_hash': m['manifest_hash'], 'original': m['score_pool'][oid],
                    'scored': scored, 'reserves': reserves,
                    'forbidden_pairs': forbidden,
                    'historical_source': source})
    source = read(path)
    if source['manifest_hash'] != m['manifest_hash']:
        raise RuntimeError('Score repair inputs belong to another campaign')
    generated = read(out/'accepted.json') if (out/'accepted.json').exists() else []
    tasks, mapping, missing = allocate(source['original'], source['scored'], source['reserves']+generated)
    records = {t['task_id']: t for t in tasks}
    # Restore original slot order after replacement, never sort by score.
    ordered = [records[mapping.get(t['task_id'], t['task_id'])] for t in source['original']
               if mapping.get(t['task_id'], t['task_id']) in records]
    manifest = {'manifest_hash': m['manifest_hash'], 'object_id': oid,
                'complete': not missing, 'original_n': len(source['original']),
                'retained_original_n': len(ordered)-len(mapping), 'replacements': mapping,
                'missing_slots': missing, 'tasks': ordered, 'planning_results_used': False,
                'rule': 'Only invalid slots, unused reserves then original sampler; same split and count',
                'source_sha256': sha(path), 'updated_at': time.time()}
    save(out/'migration.json', manifest)
    return manifest


def curve_task(oid, ep, se2, pos0, rot0, split, cfg):
    import numpy as np
    from new_experiment.common.pool_utils import generate_multiscale_candidates
    from new_experiment.core.bspline import path_self_intersects_xy
    from new_experiment.ral_v2.hash_utils import stable_hash
    from new_experiment.ral_v2.objects import get_object
    from new_experiment.ral_v2.stretch import stretch_ratio
    spec = get_object(oid)
    tid = ep['endpoint_id']
    # Same seed rule as the historical additional C*=1 endpoint pool.
    seed = spec.seed+31000+int(stable_hash(tid, n=8), 16) % 10000
    bundle = generate_multiscale_candidates(se2, cfg, seed=seed)
    candidates = [{'candidate_id': tid+'_straight', 'traj_type': 'straight',
                   'se2': se2.tolist(), 'stretch': 1.}]
    for i, (curve, delta, meta) in enumerate(zip(bundle.se2_list[1:], bundle.deltas[1:], bundle.meta[1:])):
        if len(candidates) == 9:
            break
        stretch = float(stretch_ratio(curve, se2, spec.object_radius))
        if path_self_intersects_xy(curve) or stretch > float(cfg.stretch_max)+1e-12:
            continue
        candidates.append({'candidate_id': f'{tid}_c{i+1}', 'traj_type': 'curve',
                           'se2': np.asarray(curve, dtype=float).tolist(),
                           'ctrl0': bundle.ctrl0.detach().cpu().numpy().tolist(),
                           'delta': delta.detach().cpu().numpy().tolist(), 'meta': dict(meta),
                           'stretch': stretch, 'live_verified': False})
    return {'task_id': tid, 'endpoint_id': tid, 'object_id': oid, 'split': split,
            'stable_idx': ep['stable_idx'], 'start': ep['start'], 'goal': ep['goal'],
            'pos0': np.asarray(pos0).tolist(), 'rot0': np.asarray(rot0).tolist(),
            'candidates': candidates, 'repair_candidate_seed': seed}


def collect(root, oid):
    import numpy as np
    from new_experiment.ral_v2.analytic_rerun.common import read, save, digest, locked
    from new_experiment.ral_v2.analytic_rerun.steps import geometry_env, graph, config
    from new_experiment.ral_v2.analytic_rerun.studies import score
    from new_experiment.ral_v2.attach_full40_masks import _load_robot_and_object, _pos0_rot0_for_start
    from new_experiment.ral_v2.run_e08_g10gate import _forbidden
    from new_experiment.ral_v2.straight_bank import sample_endpoints, pair_key, build_straight_trajectory
    from new_experiment.ral_v2.objects import get_object
    out = root/'score_input_repairs'/oid
    with locked(out/'collector.lock', blocking=False):
        report = assemble(root, oid)
        if report['complete']:
            return
        m = read(root/'manifest.json'); protocol = read(root/'data_repair_protocol.json')
        if protocol['manifest_hash'] != m['manifest_hash']:
            raise RuntimeError('Score collection protocol mismatch')
        source = read(out/'source.json')
        blocked = _forbidden(oid)
        # Include all frozen training/main-study endpoint pairs as well.
        for t in m['tasks'][oid]['rows']:
            blocked.add(pair_key(t['start'], t['goal'], t['stable_idx']))
        for stable, start, goal in source['forbidden_pairs']:
            blocked.add(pair_key(start, goal, stable))
        accepted = read(out/'accepted.json') if (out/'accepted.json').exists() else []
        for t in accepted:
            blocked.add(pair_key(t['start'], t['goal'], t['stable_idx']))
        checkpoint = out/'collection_state.json'
        state = read(checkpoint) if checkpoint.exists() else {'completed_attempts': 0, 'counts': {}}
        attempts = state['completed_attempts']; counts = state['counts']
        spec = get_object(oid); cfg = config(oid)
        _, _, _, _, stables, rm = _load_robot_and_object(oid)
        while report['missing_slots'] and attempts < protocol['score_endpoint_attempt_cap']:
            slot = report['missing_slots'][0]
            seed = spec.seed+31000+attempts
            ep = sample_endpoints(oid, 1, seed=seed)[0]
            tid = ep['endpoint_id']; directory = out/'attempts'/tid
            # Crash replay uses the same endpoint and preassigned split.
            save(out/'progress.json', {'attempt': attempts, 'endpoint_id': tid,
                                      'destination_slot': slot, 'phase': 'straight_gate', 'updated_at': time.time()})
            reason = 'duplicate'
            if pair_key(ep['start'], ep['goal'], ep['stable_idx']) not in blocked:
                pos0, rot0 = _pos0_rot0_for_start(ep['start'], *stables[ep['stable_idx']][:2], rm)
                se2 = build_straight_trajectory(ep['start'], ep['goal'], object_radius=spec.object_radius)['se2']
                gm, _ = graph(root, m, oid, se2, pos0, rot0, subset='G10', downstream=True)
                reason = 'straight_not_C1'
                if gm['c_star'] == 1:
                    task = curve_task(oid, ep, se2, pos0, rot0, slot['split'], cfg)
                    save(directory/'geometry.json', task)
                    local = deepcopy(m); local['score_pool'] = {oid: [task]}
                    score(root, local, {'object_id': oid, 'start': 0, 'end': 1}, directory)
                    measured = read(directory/'metrics.json')[0]
                    reason = 'insufficient_C1_candidates'
                    if qualified(measured):
                        accepted.append({**task, 'candidates': measured['candidates']})
                        save(out/'accepted.json', accepted)
                        blocked.add(pair_key(ep['start'], ep['goal'], ep['stable_idx']))
                        report = assemble(root, oid)
                        reason = 'accepted'
                        print(oid, tid, 'accepted', 'remaining', len(report['missing_slots']), flush=True)
            attempts += 1
            counts[reason] = counts.get(reason, 0)+1
            save(checkpoint, {'completed_attempts': attempts, 'counts': counts,
                             'missing': len(report['missing_slots']), 'updated_at': time.time(),
                             'manifest_hash': m['manifest_hash'], 'protocol_hash': digest(protocol)})
            # Verification already uses the headless Panda reference-count
            # policy. Trim Python/native temporary allocations between pairs.
            from new_experiment.ral_v2.generate_paired_endpoints import _release_heap
            _release_heap()
            if attempts % 100 == 0:
                print(oid, 'attempts', attempts, 'remaining', len(report['missing_slots']), counts, flush=True)
        if report['missing_slots']:
            raise RuntimeError(f'{oid}: score inputs still incomplete at collection cap')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['prepare', 'collect', 'assemble'])
    parser.add_argument('objects', nargs='+')
    args = parser.parse_args()
    from new_experiment.ral_v2.analytic_rerun.common import activate
    activate(ROOT)
    from native_memory_policy import configure
    configure()
    for oid in args.objects:
        if args.command == 'collect':
            collect(ROOT, oid)
        else:
            r = assemble(ROOT, oid, prepare=args.command == 'prepare')
            print(oid, 'replacements', len(r['replacements']), 'missing', len(r['missing_slots']), flush=True)


if __name__ == '__main__':
    main()
