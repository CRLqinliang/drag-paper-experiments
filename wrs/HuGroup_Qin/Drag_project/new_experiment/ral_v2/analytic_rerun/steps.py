"""Numerical stages. Imports of WRS/CUDA happen only inside workers."""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

from .common import PROJECT, digest, read, rows, save, savez, sha, resolve_tokens
from .protocol import input_kind, cohort_changes


def arrays(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def raw_features(z, key):
    a = np.asarray(z[key], dtype=np.float64)
    if bool(z.get('inputs_normalized', False)):
        prefix = 'p' if key == 'p' else 'grasp'
        a = a * z[prefix + '_std'] + z[prefix + '_mean']
    return a


def pose_from_9(p):
    """Undo the exporter's row-major first-two-columns encoding."""
    p = np.asarray(p, dtype=np.float64)
    c = p[3:].reshape(3, 2)
    a = c[:, 0] / np.linalg.norm(c[:, 0])
    b = c[:, 1] - a * np.dot(a, c[:, 1])
    b /= np.linalg.norm(b)
    return p[:3], np.column_stack([a, b, np.cross(a, b)])


def labels(root, m, args, out):
    from experiment.ik_branch import BRANCH_CONVENTION, BRANCH_POLICY, branch_ids_from_q
    from data_collection.feasiblegrasp4drag_family_aware import collect_branches_at_pose, object_hits_environment
    from new_experiment.ral_v2.attach_full40_masks import _load_robot_and_object
    from family_aware_ebm.data.export_from_dpath import _load_grasp_features
    from new_experiment.ral_v2.objects import get_object
    oid, source = args['object_id'], args['source']
    path = root / source['input']
    if sha(path) != source['sha256']:
        raise RuntimeError('Frozen training input changed')
    z = arrays(path)
    poses = raw_features(z, 'p')[args['start']:args['end']]
    grasps_feat = raw_features(z, 'grasps')
    expected = _load_grasp_features(str(get_object(oid).grasp_fps40_path))
    if grasps_feat.shape != expected.shape or not np.allclose(grasps_feat, expected, atol=2e-6, rtol=0):
        raise RuntimeError('Training grasp IDs/features do not match the collision checker')
    robot, obj, gs, *_ = _load_robot_and_object(oid)
    from experiment.branch_supervision import regular_root_supervision, SUPERVISION_POLICY
    lab = np.zeros((len(poses), len(gs), 8), bool)
    known = np.ones_like(lab)
    unknown = np.zeros(len(poses), bool)
    qvals, offsets = [], [0]
    t0 = time.perf_counter()
    for i, pose in enumerate(poses):
        pos, rot = pose_from_9(pose)
        obj.pos, obj.rotmat = pos.copy(), rot.copy()
        blocked = object_hits_environment(robot, obj)
        for gid, grasp in gs.items():
            q = (np.empty((0, 6)) if blocked else
                 collect_branches_at_pose(robot, grasp, pos, rot, obj, env_free=True))
            lab[i,gid],known[i,gid],ambiguous = regular_root_supervision(q)
            unknown[i] |= ambiguous
            qvals.extend(q)
            offsets.append(len(qvals))
    old = z['labels'][args['start']:args['end']]
    savez(out / 'labels.npz', labels=lab, label_mask=known, unknown=unknown,
          supervision_policy=np.array(SUPERVISION_POLICY),
          source_indices=np.arange(args['start'], args['end']),
          Q0=np.asarray(qvals, dtype=np.float64).reshape(-1, 6),
          Q0_offsets=np.asarray(offsets, dtype=np.int64),
          branch_convention=np.array(BRANCH_CONVENTION), branch_policy=np.array(BRANCH_POLICY))
    save(out / 'metrics.json', {'poses': len(poses), 'pairs': int(np.prod(lab.shape[:2])),
         'label_pair_changes': int(np.any(old != lab, axis=2).sum()),
         'binary_presence_changes': int(np.any(old, axis=2).__ne__(np.any(lab, axis=2)).sum()),
         'undefined_branch_poses': int(unknown.sum()),
         'masked_mode_labels':int((~known).sum()),
         'unknown_only_grasp_pairs':int((~known.any(axis=2)).sum()), 'elapsed_s': time.perf_counter()-t0})
    return []


def dataset(root, m, args, out):
    import yaml
    from experiment.branch_supervision import SUPERVISION_POLICY
    from experiment.ik_branch import BRANCH_CONVENTION, BRANCH_POLICY
    oid, variant = args['object_id'], args['variant']
    model = m['datasets'][oid][variant]
    dest = root / 'data' / oid / 'datasets' / variant
    dest.mkdir(parents=True, exist_ok=True)
    metadata = {'branch_convention': BRANCH_CONVENTION, 'branch_policy': BRANCH_POLICY,
                'manifest_hash': m['manifest_hash'], 'split_policy': 'preserve every original split membership',
                'normalization': 'original feature arrays and statistics retained', 'splits': {}}
    for split, ids in args['split_jobs'].items():
        source = model['splits'][split]
        z = arrays(root / source['input'])
        shards = [arrays(root / f'artifacts/{j}/labels.npz') for j in ids]
        indices = np.concatenate([s['source_indices'] for s in shards])
        if not np.array_equal(indices, np.arange(source['n'])):
            raise RuntimeError(f'{oid}:{variant}:{split}: missing/overlapping label shards')
        lab = np.concatenate([s['labels'] for s in shards])
        unknown = np.concatenate([s['unknown'] for s in shards])
        known = np.concatenate([s['label_mask'] for s in shards])
        # Keep the original rows. Singular roots have no regular graph slot,
        # while any other regular roots at the same pose remain valid labels.
        keep = np.ones(len(unknown), dtype=bool)
        for k in ('p', 'labels', 'has_positive'):
            z.pop(k, None)
        original = arrays(root / source['input'])
        z.update(p=original['p'][keep], labels=lab[keep], has_positive=lab[keep].any(axis=(1, 2)),
                 label_mask=known,supervision_policy=np.array(SUPERVISION_POLICY),
                 source_index=np.flatnonzero(keep), undefined_branch_pose=unknown, branch_convention=np.array(BRANCH_CONVENTION),
                 branch_policy=np.array(BRANCH_POLICY))
        savez(dest / f'{split}.npz', **z)
        metadata['splits'][split] = {'source_sha256': source['sha256'], 'original_n': len(keep),
                                    'retained_n': int(keep.sum()), 'excluded_source_indices': [],
                                    'undefined_branch_source_indices': np.flatnonzero(unknown).tolist(),
                                    'masked_mode_labels':int((~known).sum())}
    metadata['split_assignment_hash']=digest(metadata['splits'])
    save(dest / 'split_manifest.json', metadata)
    return [dest]


def train(root, m, args, out):
    import yaml
    from experiment.ik_branch import require_branch_convention
    oid, variant = args['object_id'], args['variant']
    cfg = resolve_tokens(m['datasets'][oid][variant]['train_config'], root)
    ds = root / 'data' / oid / 'datasets' / variant
    dest = root / 'data' / oid / 'models' / variant
    dest.mkdir(parents=True, exist_ok=True)
    cfg['data'].update(train_path=str(ds/'train.npz'), val_path=str(ds/'val.npz'), num_workers=0)
    cfg['checkpoint']['save_dir'] = str(dest / 'checkpoints')
    cfg.setdefault('wandb', {})['enabled'] = False
    config_path = dest / 'train.yaml'
    config_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    subprocess.run([sys.executable, str(PROJECT/'family_aware_ebm/train.py'),
                    '--config', str(config_path), '--no_wandb'], cwd=PROJECT, check=True)
    ckpt = dest / 'checkpoints/best.pt'
    subprocess.run([sys.executable, str(PROJECT/'family_aware_ebm/calibrate.py'), '--checkpoint', str(ckpt),
                    '--val', str(ds/'cal.npz'), '--split_manifest', str(ds/'split_manifest.json'),
                    '--out_report', str(dest/'calibration_report.json'), '--attach_to_checkpoint',
                    '--device', 'cuda'], cwd=PROJECT, check=True)
    import torch
    require_branch_convention(torch.load(ckpt, map_location='cpu', weights_only=False), str(ckpt))
    return [dest]


_ENV = {}


def config(oid):
    from new_experiment.common.config import load_config
    return load_config(PROJECT/'new_experiment/configs'/f'experiment_ral_v2_{oid}.yaml', data_mode='full')


def geometry_env(oid, subset='G20', downstream=False):
    from new_experiment.ral_v2.attach_full40_masks import _load_robot_and_object
    from new_experiment.ral_v2.grasp_manifest import load_grasp_manifest, subset_indices
    from new_experiment.common.pool_utils import make_repair_config
    from new_experiment.core.mode_index import ModeIndex
    key = (oid, subset, downstream)
    if _ENV.get('active_key') != key:
        from new_experiment.core.repair_v2 import _pose_qlist_cache
        _pose_qlist_cache.clear()
        _ENV['active_key'] = key
    if key not in _ENV:
        if downstream:
            from new_experiment.experiments.e08_downstream_robot.run import _load_robot_env
            robot, planner, obj, all_g, _ = _load_robot_env(oid)
        else:
            robot, obj, all_g, *_ = _load_robot_and_object(oid)
            planner = None
        idxs = subset_indices(load_grasp_manifest(oid), subset)
        _ENV[key] = (robot, obj, {i: all_g[g] for i, g in enumerate(idxs)},
                     ModeIndex(len(idxs), 8), make_repair_config(config(oid)), planner)
    return _ENV[key]


def graph(root, m, oid, se2, pos0, rot0, *, subset='G20', downstream=False, tau=None, cache=True):
    import torch
    from new_experiment.core.repair_v2 import verify_se2_with_inputs
    from new_experiment.ral_v2.supplement_connectivity import graph_metrics
    from .common import locked
    robot, obj, gmap, mi, rcfg, _ = geometry_env(oid, subset, downstream)
    if tau is not None:
        rcfg = replace(rcfg, tau_joint=float(tau))
    key = digest([m['manifest_hash'], oid, subset, downstream, float(rcfg.tau_joint),
                  np.asarray(se2).tolist(), np.asarray(pos0).tolist(), np.asarray(rot0).tolist()])
    target = root / 'cache/graphs' / (key + '.npz')
    def evaluate():
        t0 = time.perf_counter()
        _, inp = verify_se2_with_inputs(robot, obj, gmap, list(gmap), np.asarray(se2),
            torch.as_tensor(pos0, dtype=torch.float32), torch.as_tensor(rot0, dtype=torch.float32), mi, rcfg)
        v, d = inp.valid.cpu().numpy(), inp.drag_valid.cpu().numpy()
        return {'valid': v, 'drag_valid': d, 'verification_s': np.array(time.perf_counter()-t0)}
    if cache:
        with locked(target.with_suffix('.lock')):
            if target.exists():
                z = arrays(target)
            else:
                z = evaluate()
                savez(target, **z)
    else:
        z = evaluate()
    return graph_metrics(z['valid'], z['drag_valid']), z


def audit(root, m, args, out):
    from new_experiment.core.mode_index import ModeIndex, action_matrix
    from new_experiment.core.hgdp import hgdp_verify
    from new_experiment.ral_v2.straight_bank import slice_mode_masks
    from new_experiment.ral_v2.grasp_manifest import load_grasp_manifest
    from new_experiment.ral_v2.paired_schema import score_payload
    import torch
    oid = args['object_id']
    man = load_grasp_manifest(oid)
    source_rows = {r['task_id']: r for r in m['tasks'][oid]['rows']}
    result = []
    for tid in args['task_ids']:
        r = dict(source_rows[tid])
        z = arrays(root / 'inputs' / oid / 'audit' / r['npz'])
        scores, overlap = {}, {}
        full_subset = 'G40' if len(man['G40_indices']) == 40 else 'G20'
        for label, key in [('straight', 'straight_se2'), ('witness', 'witness_se2')]:
            _, g = graph(root, m, oid, z[key], z['pos0'], z['rot0'], subset=full_subset)
            scores[label] = {}
            for subset in ('G10', 'G20', 'G40'):
                source_ids, dest_ids = man[full_subset+'_indices'], man[subset+'_indices']
                v, d = slice_mode_masks(g['valid'], g['drag_valid'], source_ids, dest_ids)
                mi = ModeIndex(len(dest_ids), 8)
                h = hgdp_verify(torch.as_tensor(v), torch.as_tensor(d), mi,
                    lambda a,b: action_matrix(mi,a,b,dtype=torch.float64),
                    mu_rg=1., mu_sw=1., lambda_rg=.125, lambda_sw=.125)
                scores[label][subset] = score_payload(h)
                overlap[subset] = int((v[0] & v[-1]).sum())
        initial, witness = scores['straight']['G20']['c_star'], scores['witness']['G20']['c_star']
        kind = input_kind(initial)
        r.update(straight_scores=scores['straight'], witness_scores=scores['witness'],
                 g20_input_kind=kind, input_kind=kind,
                 g20_witness_stratum='c0' if witness == 0 else ('cge1' if math.isfinite(witness) else None),
                 shared_endpoint_modes_by_subset=overlap,
                 pair_optimal_c_certified_by_subset={s: (0. if x['c_star']==0 else
                         1. if x['c_star']==1 and overlap[s]==0 else None) for s,x in scores['witness'].items()})
        result.append(r)
    save(out / 'rows.json', result)
    return []


def freeze(root, m, args, out):
    """Refresh labels only. Preserve every original ID and split, or stop."""
    from new_experiment.ral_v2.paired_schema import strip_witness
    oid = args['object_id']
    dest = root/'data'/oid
    rs = [r for j in args['audits'] for r in read(root/f'artifacts/{j}/rows.json')]
    source = m['tasks'][oid]
    cohorts, policy = source['original_cohorts'], source['original_policy']
    from .cohorts import reconcile,eligible,apply_replacements,requirements
    mapping,missing = reconcile(source['rows'],rs,cohorts,policy)
    original_ids={r['task_id'] for r in source['rows']}
    sampler_dir=out/'replacement_pool'
    if missing:
        from new_experiment.ral_v2.generate_paired_endpoints import generate
        from new_experiment.ral_v2.objects import get_object
        from collections import Counter
        sampler_dir.mkdir(exist_ok=True)
        path=sampler_dir/'tasks.jsonl'
        if not path.exists():
            valid=[r for r in rs if r.get('g20_input_kind')]
            for r in valid:shutil.copy2(root/'inputs'/oid/'audit'/r['npz'],sampler_dir/r['npz'])
            path.write_text(''.join(json.dumps(r)+'\n' for r in valid))
        existing=rows(path)
        added=[r for r in existing if r['task_id'] not in original_ids]
        rs.extend(added)
        mapping,missing=reconcile(source['rows'],rs,cohorts,policy)
        def accept(row):
            nonlocal mapping,missing
            if not any(eligible(row,req) for req in missing):return False
            rs.append(row)
            mapping,missing=reconcile(source['rows'],rs,cohorts,policy)
            return True
        settings=m['task_migration'][oid]
        p1_missing=[req for req in missing if req['stratum'] is None and req['policy_cell']]
        if p1_missing:
            from new_experiment.ral_v2.generate_paired_endpoints import collect_unshared
            from new_experiment.ral_v2.connectivity_policies import cell_of
            targets={cell:sum(cell_of(r)==cell for r in rows(path)) for cell in ('Rf-P1','Rp-P1')}
            for req in p1_missing:targets[req['policy_cell']]+=1
            collect_unshared(oid,10,settings['p1_seed'],settings['max_attempts'],out_dir=sampler_dir,
                targets=targets,excluded_ids=original_ids,accept_task=accept)
        finite_missing=[req for req in missing if req['stratum'] is not None]
        if finite_missing:
            counts=Counter((r['g20_input_kind'],r['g20_witness_stratum']) for r in rows(path))
            targets={k:{st:counts[k,st] for st in ('c0','cge1')} for k in ('refinement','repair')}
            for req in finite_missing:targets[req['kind']][req['stratum']]+=1
            generate(oid,70,70,settings['seed'],settings['max_attempts'],0,
                     settings['max_iters'],settings['n_modes'],settings['n_candidates'],
                     settings['local_proposal_prob'],sampler_dir,
                     cell_targets=targets,excluded_ids=original_ids,accept_task=accept)
        # Persisted rows are the source of truth after interruption/resume.
        added=[r for r in rows(path) if r['task_id'] not in original_ids]
        rs=[r for r in rs if r['task_id'] in original_ids]+added
        mapping,missing=reconcile(source['rows'],rs,cohorts,policy)
    main_ids=set(cohorts['refinement_test']+cohorts['repair_test'])
    policy_ids={t for ids in policy['selected'].values() for t in ids}
    save(out/'migration_audit.json',{'all':len(rs),'replacements':mapping,'unfilled_slots':missing,
        'retained_original_required_ids':sorted({r['task_id'] for r in requirements(source['rows'],cohorts,policy)}-set(mapping)-{r['task_id'] for r in missing}),
        'replacement_rule':'Only invalid slots, same original kind/stratum/policy cell; unused revalidated pool first, then original sampler. No method outcomes.',
        'preexisting_policy_main_overlap':sorted(main_ids&policy_ids),
        'original_cohorts_hash':digest(cohorts),'original_policy_hash':digest(policy)})
    if missing:
        raise RuntimeError(f'{oid}: {len(missing)} original task slots could not be filled within the original sampling budget. See migration_audit.json.')
    cohorts,policy=apply_replacements(cohorts,policy,mapping,rs)
    audit_dir = dest/'paired_audit_v1'
    bank = dest/'paired_straight_bank_v1'
    audit_dir.mkdir(parents=True,exist_ok=True);bank.mkdir(exist_ok=True)
    hidden = []
    for r in rs:
        src = (root/'inputs'/oid/'audit'/r['npz']) if r['task_id'] in original_ids else sampler_dir/r['npz']
        shutil.copy2(src,audit_dir/r['npz'])
        z = arrays(src)
        savez(bank/f"{r['task_id']}.npz",se2=z['straight_se2'],
              **{k:z[k] for k in ('pos0','rot0','start','goal')})
        hidden.append(strip_witness(r))
    (audit_dir/'tasks.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rs))
    (bank/'tasks.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in hidden))
    save(bank/'endpoints.json',hidden)
    save(dest/'paired_cohorts.json',cohorts)
    save(dest/'full_plan_policy_manifest.json',policy)
    return [audit_dir,bank,dest/'paired_cohorts.json',dest/'full_plan_policy_manifest.json']


def optimize(root, m, args, out, *, timing=False):
    from new_experiment.ral_v2.refinement_run import run_object
    oid, kind = args['object_id'], args['kind']
    cohorts = read(root/'data'/oid/'paired_cohorts.json')
    ids = cohorts[kind+'_test']
    methods = [args['method']]
    if timing:
        from .protocol import timing_samples
        samples = timing_samples(root,m,oid,kind)
        ids = list(dict.fromkeys(r['task_id'] for r in samples if r['method']=='cma_j_esdp'))
        methods = ['cma_j_esdp']
    else:
        ids = ids[args['start']:args['end']]
    if methods==['random_hgdp']:
        from new_experiment.ral_v2.anytime_pool import AnytimePool
        from new_experiment.ral_v2.run_random_hgdp_budget import _one_trial_n
        from new_experiment.common.pool_utils import make_repair_config
        rcfg=make_repair_config(config(oid))
        pool=AnytimePool(oid,'G20',6)
        result=[]
        try:
            for tid in ids:
                for seed in (0,1,2):
                    src={'task_id':tid,'seed':seed,'kind':kind,'split':kind+'_test'}
                    row=_one_trial_n(oid,rcfg,root/'data'/oid/'paired_straight_bank_v1',src,pool,10)
                    row.update(campaign=m['campaign'],manifest_hash=m['manifest_hash'])
                    result.append(row)
        finally:
            pool.close()
        p=out/'results';p.mkdir(exist_ok=True)
        (p/'trials.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in result))
        return []
    os.environ['ANYTIME_WORKERS'] = '10' if timing else '6'
    result = run_object(oid, split='test', cohort_kind=kind, methods=methods,
        task_ids=ids, task_cohort_key=kind+'_test', out_dir=out/'results',
        bank_dir=root/'data'/oid/'paired_straight_bank_v1',
        cohorts_path=root/'data'/oid/'paired_cohorts.json', grasp_subset='G20',
        campaign=m['campaign'], hard_cap=10, parallel_shortlist=True, cold_timing=timing)
    rr = rows(out/'results/trials.jsonl')
    if len(rr) != len(ids)*3*len(methods):
        raise RuntimeError('Incomplete optimization shard')
    save(out/'timing_protocol.json', {'reportable_timing': timing,
        'workers': 10 if timing else 6, 'task_ids': ids, 'methods': methods,
        'cache': 'cleared per trial' if timing else 'within-worker pose cache',
        'measured_wall_time': True})
    return []


def expand(root, m, args, out):
    from new_experiment.core.bspline import resample_once
    from new_experiment.common.pool_utils import make_repair_config
    jobroot = root/f'artifacts/{args["optimization_job"]}/results'
    updates = []
    for r in rows(jobroot/'trials.jsonl'):
        oid = r['object_id']
        blob = read(jobroot/r['candidate_json'])
        z = arrays(jobroot/r['candidate_npz'])
        bank = arrays(root/'data'/oid/'paired_straight_bank_v1'/f"{r['task_id']}.npz")
        rcfg = make_repair_config(config(oid))
        byid = {v['candidate_id']:v for v in blob['verified']}
        byindex = {c['candidate_id']:i for i,c in enumerate(blob['soft'])}
        ranked = sorted((c for c in blob['soft'] if c['eligible']), key=lambda c:(c['j_pr'], c['candidate_id']))
        verified = [byid['tau0']]
        for rank,c in enumerate(ranked[:110],1):
            cid = c['candidate_id']
            if cid in byid:
                v = dict(byid[cid])
            else:
                se2 = resample_once(z['soft_ctrl'][byindex[cid]], **rcfg.resample_kwargs, degree=rcfg.degree).se2
                gm,g = graph(root,m,oid,se2,bank['pos0'],bank['rot0'])
                v = {'candidate_id':cid,'j_pr':c['j_pr'],'j_dev':c['j_dev'],
                     'c_star':float('inf') if gm['c_star'] is None else gm['c_star'],
                     'j_shgdp':float('inf') if gm['j_hgdp'] is None else gm['j_hgdp'],
                     'hard_pass':gm['c_star'] is not None, 'hard_runtime_s':float(g['verification_s'])}
            v.update(H_index=rank,shortlist=rank<=10)
            verified.append(v)
        updates.append({'task_id':r['task_id'],'seed':r['seed'],'verified_anytime':verified})
    save(out/'expanded.json', updates)
    return []


def merge(root, m, args, out):
    from new_experiment.ral_v2.refinement_run import _curve_vs_h
    oid, kind = args['object_id'],args['kind']
    dest = root/'data'/oid/'results'/f"RAL_paired_{m['campaign']}_G20_{kind}"
    dest.mkdir(parents=True,exist_ok=True)
    allrows, keys = [],set()
    expanded = {(r['task_id'],r['seed']):r for job in args['expansion_jobs']
                for r in read(root/f'artifacts/{job}/expanded.json')}
    for job in args['optimization_jobs']:
        src = root/f'artifacts/{job}/results'
        for r in rows(src/'trials.jsonl'):
            key=(r['task_id'],r['method'],r['seed'])
            if key in keys:
                raise RuntimeError(f'Duplicate result {key}')
            keys.add(key)
            for col in ('candidate_json','candidate_npz','trajectory_npz'):
                if col not in r:continue
                path=dest/r[col];path.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(src/r[col],path)
            if r['method']=='cma_j_esdp':
                b=read(dest/r['candidate_json'])
                b['verified_anytime']=expanded[(r['task_id'],r['seed'])]['verified_anytime']
                b['anytime_H']=len(b['verified_anytime'])-1
                b['curve_h']=_curve_vs_h(lambda h:b['verified_anytime'][:1+h],r['initial_c_star'],r['initial_j_shgdp'])
                save(dest/r['candidate_json'],b)
            allrows.append(r)
    if len(allrows)!=60*3*6:
        raise RuntimeError(f'Expected 1080 trials, got {len(allrows)}')
    (dest/'trials.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in sorted(allrows,key=lambda r:(r['task_id'],r['method'],r['seed']))))
    return [dest]
