"""Correct P1 routing while retaining the frozen cohort eligibility rules."""
from collections import Counter
from pathlib import Path
import shutil
import time

import numpy as np

from new_experiment.ral_v2.analytic_rerun.common import read, rows, save, atomic_bytes

P1_CELLS = {'Rf-P1', 'Rp-P1'}


def routes(missing):
    p1 = [r for r in missing if r.get('policy_cell') in P1_CELLS]
    ordinary = [r for r in missing if r.get('policy_cell') not in P1_CELLS
                and r['stratum'] is not None]
    return p1, ordinary


def pending(root, manifest, oid, pool):
    from new_experiment.ral_v2.analytic_rerun.cohorts import reconcile
    source = manifest['tasks'][oid]
    audited = [r for path in sorted((root/'artifacts').glob(f'audit_{oid}_*/rows.json')) for r in read(path)]
    original_ids = {r['task_id'] for r in source['rows']}
    audited.extend(r for r in rows(pool/'tasks.jsonl') if r['task_id'] not in original_ids)
    return reconcile(source['rows'], audited, source['original_cohorts'], source['original_policy'])[1]


def collect_p1(root, manifest, oid, pool, accept_task, *, max_attempts=None):
    """Use the existing uniform P1 proposal and existing finite-witness search.

    Zero endpoint overlap is essential for P1. It must never be rejected by the
    positive-overlap gate used for ordinary paired endpoint proposals.
    """
    from new_experiment.ral_v2 import generate_paired_endpoints as g
    from new_experiment.common.config import load_config
    from new_experiment.common.pool_utils import make_repair_config
    from new_experiment.ral_v2.objects import get_object
    from new_experiment.ral_v2.grasp_manifest import load_grasp_manifest, subset_indices
    from new_experiment.ral_v2.paired_schema import PROTOCOL, input_kind, release_stratum, score_payload, assert_nested
    from new_experiment.ral_v2.straight_bank import build_straight_trajectory
    from new_experiment.ral_v2.hash_utils import stable_hash
    from new_experiment.ral_v2.stretch import se2_path_length, stretch_ratio
    from new_experiment.ral_v2.atomic_io import write_npz_atomic
    settings = manifest['task_migration'][oid]
    limit = settings['max_attempts'] if max_attempts is None else max_attempts
    state_path = pool/'p1_route_state.json'
    state = read(state_path) if state_path.exists() else None
    rng = np.random.default_rng(settings['p1_seed'])
    attempts = 0
    if state:
        rng.bit_generator.state = state['rng_state']
        attempts = state['completed_attempts']
    counts = Counter(state.get('counts', {})) if state else Counter()
    cfg = load_config(root/'configs'/f'experiment_ral_v2_{oid}.yaml', data_mode='full')
    rcfg = make_repair_config(cfg)
    spec = get_object(oid)
    grasp_manifest = load_grasp_manifest(oid)
    subsets = {name:subset_indices(grasp_manifest, name) for name in g.GRASP_SUBSETS}
    robot, obj, grasps, stables, rm = g._load_env(oid)
    current = rows(pool/'tasks.jsonl')
    ids = {r['task_id'] for r in current} | {r['task_id'] for r in manifest['tasks'][oid]['rows']}

    def reject(reason):
        counts[reason] += 1
        return None

    def attempt(requirements):
        sampled = g._sample_pair(rng, stables, rm)
        if sampled is None:
            return reject('no_pair')
        start, goal, stable_idx, pos0, rot0 = sampled
        gate, _ = g._g10_gate(robot, obj, grasps, subsets['G10'], start, goal, pos0, rot0, rcfg.family_joints)
        if gate == 'env':
            return reject('environment')
        shared = g._shared_endpoint_mode_counts(robot, obj, grasps, subsets, start, goal,
                                                pos0, rot0, rcfg.family_joints)
        if shared['G20'] != 0:
            return reject('shared_G20')
        straight = build_straight_trajectory(start, goal,
            step_xy=float(cfg.straight_sampling.step_xy), step_theta=float(cfg.straight_sampling.step_theta),
            object_radius=spec.object_radius)['se2']
        h20 = g._score(robot, obj, grasps, subsets['G20'], straight, pos0, rot0, rcfg)
        kind = input_kind(h20.c_star)
        matching = [r for r in requirements if r['kind'] == kind]
        if not matching:
            return reject('unneeded_kind')
        h10 = g._score(robot, obj, grasps, subsets['G10'], straight, pos0, rot0, rcfg)
        # Finite-witness P1 slots remain finite-witness slots. An invalid
        # straight trajectory cannot stand in for their successful witness.
        finite = any(r['stratum'] is not None for r in matching)
        if finite:
            wit, _ = g._witness(rng, robot, obj, grasps, subsets['G10'], subsets['G20'],
                start, goal, pos0, rot0, rcfg, straight, h10, h20, 'cge1',
                settings['max_iters'], settings['n_modes'], settings['n_candidates'])
            if wit is None:
                return reject('no_finite_witness')
        else:
            wit = {'se2':straight, 'source':'straight', 'h':h10, 'h20':h20}
        straight_scores = {'G10':score_payload(h10),'G20':score_payload(h20),
            'G40':score_payload(g._score(robot,obj,grasps,subsets['G40'],straight,pos0,rot0,rcfg))}
        witness_scores = {'G10':score_payload(wit['h']),'G20':score_payload(wit['h20']),
            'G40':score_payload(g._score(robot,obj,grasps,subsets['G40'],wit['se2'],pos0,rot0,rcfg))}
        assert_nested(straight_scores)
        assert_nested(witness_scores)
        tid = stable_hash({'protocol':PROTOCOL,'object_id':oid,'stable_idx':stable_idx,
                          'start':np.round(start,6).tolist(),'goal':np.round(goal,6).tolist()})
        if tid in ids:
            return reject('duplicate')
        cost = float(wit['h20'].c_star)
        task = {'protocol':PROTOCOL,'task_id':tid,'object_id':oid,'stable_idx':stable_idx,
            'start':start.tolist(),'goal':goal.tolist(),'g20_input_kind':kind,'input_kind':kind,
            'g20_witness_stratum':release_stratum(cost),'straight_scores':straight_scores,
            'witness_scores':witness_scores,'witness_source':wit['source'],
            'sampling_proposal':'unshared_g20','proposal_parent_task_id':None,
            'witness_c_star_upper':cost,'shared_endpoint_modes':0,
            'shared_endpoint_modes_by_subset':shared,
            'pair_optimal_c_certified_by_subset':g._exact_by_subset(witness_scores,shared),
            'pair_optimal_c_certified':g._exact_by_subset(witness_scores,shared)['G10'],
            'certificate_scope':'HG-DP graph-valid; release motions not planned',
            'witness_search_budget':{'same_mode_rrt_modes':settings['n_modes'],
                'same_mode_rrt_iterations':settings['max_iters'],'hard_bspline_candidates':settings['n_candidates']},
            'witness_stretch':float(stretch_ratio(wit['se2'],straight,spec.object_radius)),
            'witness_length':float(se2_path_length(wit['se2'],spec.object_radius)),
            'straight_length':float(se2_path_length(straight,spec.object_radius)),
            'witness_waypoints':len(wit['se2']),'npz':tid+'.npz'}
        if not accept_task(task):
            return reject('eligibility')
        write_npz_atomic(pool/task['npz'],straight_se2=straight,witness_se2=wit['se2'],
                         pos0=np.asarray(pos0),rot0=np.asarray(rot0),start=start,goal=goal)
        current.append(task)
        ids.add(tid)
        import json
        atomic_bytes(pool/'tasks.jsonl', ''.join(json.dumps(r,sort_keys=True)+'\n' for r in current).encode())
        print(f'[route-fix] {oid}: accepted {kind}/P1 {tid} witness_C={cost}',flush=True)
        counts['accepted'] += 1
        return task

    while attempts < limit:
        needed, _ = routes(pending(root, manifest, oid, pool))
        if not needed:
            break
        # Persist the state of the next attempt. Interrupted attempts replay
        # from the same RNG state and accepted task files remain atomic.
        save(state_path, {'completed_attempts':attempts,'rng_state':rng.bit_generator.state,
                          'seed':settings['p1_seed'],'remaining':len(needed),'updated_at':time.time(), 'counts':dict(counts)})
        attempt(needed)
        attempts += 1
        g._release_heap()
        save(state_path, {'completed_attempts':attempts,'rng_state':rng.bit_generator.state,
                          'seed':settings['p1_seed'],'remaining':len(routes(pending(root,manifest,oid,pool))[0]),
                          'updated_at':time.time(), 'counts':dict(counts)})
        if attempts % 25 == 0:
            print(f'[route-fix] {oid}: P1 attempts={attempts} remaining={len(routes(pending(root,manifest,oid,pool))[0])} counts={dict(counts)}',flush=True)


def install(root, manifest, oid):
    """Intercept only the misrouted collection call made by the frozen worker."""
    from new_experiment.ral_v2 import generate_paired_endpoints as g
    original = g.generate
    control = root/'data_repair_protocol.json'
    limit = manifest['task_migration'][oid]['max_attempts']
    if control.exists():
        protocol = read(control)
        if protocol['manifest_hash'] != manifest['manifest_hash']:
            raise RuntimeError('Repair collection control belongs to another campaign')
        limit = protocol['main_collection_attempt_cap']
        if limit < manifest['task_migration'][oid]['max_attempts']:
            raise RuntimeError('Repair collection may not truncate the original stream')

    def prepare(pool):
        # Old failed attempts included impossible P1 targets. Retain every
        # accepted row/NPZ and archive their counters; start one corrected
        # pass with the same sampler seeds and same per-collector attempt cap.
        marker = pool/'route_fix_protocol.json'
        if not marker.exists():
            archived = {}
            for name in ('summary.json','heartbeat.json'):
                f = pool/name
                if f.exists():
                    archived[name] = read(f)
                    f.rename(pool/(name+'.before_route_fix'))
            save(marker, {'reason':'finite P1 slots were sent to a positive G10-overlap gate',
                'accepted_samples_retained':True,'original_counters':archived,
                'per_corrected_collector_attempt_cap':manifest['task_migration'][oid]['max_attempts'],
                'evaluation_and_witness_budgets_changed':False})

    def collect_unshared(*args, **kwargs):
        pool = Path(kwargs['out_dir'])
        prepare(pool)
        collect_p1(root,manifest,oid,pool,kwargs['accept_task'],max_attempts=limit)
        return not routes(pending(root,manifest,oid,pool))[0]

    def generate(*args, **kwargs):
        import inspect
        bound = inspect.signature(original).bind(*args, **kwargs)
        pool = Path(bound.arguments['out_dir'])
        prepare(pool)
        p1, _ = routes(pending(root,manifest,oid,pool))
        if p1:
            collect_p1(root,manifest,oid,pool,kwargs['accept_task'],max_attempts=limit)
        _, ordinary = routes(pending(root,manifest,oid,pool))
        if not ordinary:
            return True
        counts = Counter((r['g20_input_kind'],r['g20_witness_stratum']) for r in rows(pool/'tasks.jsonl'))
        targets = {k:{s:counts[k,s] for s in ('c0','cge1')} for k in ('refinement','repair')}
        for req in ordinary:
            targets[req['kind']][req['stratum']] += 1
        bound.arguments['cell_targets'] = targets
        bound.arguments['max_attempts'] = limit
        # Preserve positional arguments and any legacy **kwargs signature.
        if 'kwargs' in bound.arguments:
            bound.arguments['kwargs']['cell_targets'] = targets
            bound.arguments.pop('cell_targets', None)
        return original(*bound.args, **bound.kwargs)

    g.generate = generate
    g.collect_unshared = collect_unshared
