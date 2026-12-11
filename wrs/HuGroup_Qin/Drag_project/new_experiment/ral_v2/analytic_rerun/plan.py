"""Freeze inputs and build a resource-aware DAG. No experiment is launched here."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import shutil

from .common import PROJECT, OBJECTS, METHODS, VERSION, SEED_ZERO, digest, read, rows, save, sha, portable
from .protocol import original_timing_available

DEFAULT_HOSTS = {
    'local': {'project': str(PROJECT), 'python': '/home/lqin/miniconda3/envs/wrs/bin/python',
              'cpu': 12, 'gpu': 1, 'memory_gb': 28, 'speed': 1.0},
    'a6000': {'ssh': 'wrs-a6000',
              'project': '/home/lqin/Desktop/qinl/wrs/wrs/HuGroup_Qin/Drag_project',
              'python': '/home/lqin/miniconda3/envs/wrs/bin/python',
              'cpu': 18, 'gpu': 2, 'memory_gb': 96, 'speed': 1.3},
}


def model_sources(oid):
    import yaml
    cfg = yaml.safe_load((PROJECT / 'new_experiment/configs' / f'experiment_ral_v2_{oid}.yaml').read_text())
    return {name: Path(cfg['paths'][key]).parents[1] for name, key in
            [('fa', 'family_aware_checkpoint'), ('go', 'grasp_only_checkpoint')]}


def initialize(root, objects=OBJECTS, *, chunk_size=5000, task_batch=5):
    import numpy as np
    import yaml
    from experiment.ik_branch import BRANCH_CONVENTION, BRANCH_POLICY
    root = Path(root).resolve()
    if (root / 'manifest.json').exists():
        raise FileExistsError('Use the existing campaign with run/status, or choose a new directory')
    if root == PROJECT / 'ral_v2' or PROJECT / 'ral_v2' not in root.parents:
        raise ValueError('Campaign must be a new subdirectory of project/ral_v2')
    objects = tuple(objects)
    if not objects or set(objects) - set(OBJECTS):
        raise ValueError(objects)
    if min(chunk_size, task_batch) < 1:
        raise ValueError('Invalid shard size')
    root.mkdir(parents=True, exist_ok=True)
    frozen = {}

    def snapshot(src, rel):
        src, dst = Path(src), root / rel
        if not src.is_file():
            raise FileNotFoundError(src)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)  # Never hard-link mutable historical inputs.
        frozen[str(rel)] = sha(dst)
        return str(rel)

    m = {'version': VERSION, 'campaign': root.name, 'objects': list(objects),
         'branch_convention': BRANCH_CONVENTION, 'branch_policy': BRANCH_POLICY,
         'supervision_policy': 'regular_roots_mask_unknown_negatives_v1',
         'seed_zero': SEED_ZERO, 'optimizer_seeds': [0, 1, 2],
         'chunk_size': chunk_size, 'task_batch': task_batch,
         'timing': {'host': 'local', 'workers': 10,
                    'selection': 'original figure timing identities, frozen from historical rows',
                    'parallel_unit': 'grasp slice, live optimization scene',
                    'measurement': 'local_end_to_end_v1',
                    'same_local_candidates_for_rates_and_times': True,
                    'exclusive': True, 'records': {}},
         'budgets': {'proposals': 110, 'shortlist': 10, 'release_cap': 2,
                     'sequence_cap': 300, 'sequence_attempts': 50,
                     'Lambda': .25, 'alpha_e': 32},
         'datasets': {}, 'tasks': {}, 'ranking': {}, 'score_pool': {}, 'score_protocol': {}, 'task_migration': {},
         'frozen_files': frozen, 'unresolved_inputs': []}
    for oid in objects:
        base = PROJECT / 'ral_v2' / oid
        snapshot(base / 'grasp_manifest.json', Path('data') / oid / 'grasp_manifest.json')
        if (base / 's_max.json').exists():
            snapshot(base / 's_max.json', Path('data') / oid / 's_max.json')
        sources = model_sources(oid)
        m['datasets'][oid] = {}
        for variant, source in sources.items():
            train_config = yaml.safe_load((source / 'train.yaml').read_text())
            data_train = Path(train_config['data']['train_path'])
            data_val = Path(train_config['data']['val_path'])
            paths = {'train': data_train, 'val': data_val}
            for split in ('cal', 'test'):
                p = data_train.parent / f'{split}.npz'
                if not p.is_file():
                    # Lb's mined FA set adds train/val only. Calibration and
                    # test remain the original wallsharp spatial holdouts.
                    p = base / 'ebm_wallsharp_v1' / f'{split}.npz'
                paths[split] = p
            model = {'source': str(source.relative_to(PROJECT)), 'splits': {},
                     'train_config': portable(train_config)}
            for split, src in paths.items():
                rel = Path('inputs') / oid / variant / f'{split}.npz'
                snapshot(src, rel)
                with np.load(root / rel, allow_pickle=False) as z:
                    n = int(z['p'].shape[0])
                    if z['p'].shape[1] != 9 or z['labels'].shape[2] != 8:
                        raise ValueError(f'Unsupported dataset: {src}')
                model['splits'][split] = {'input': str(rel), 'n': n, 'sha256': frozen[str(rel)]}
            m['datasets'][oid][variant] = model
        cfg = yaml.safe_load((PROJECT / 'new_experiment/configs' / f'experiment_ral_v2_{oid}.yaml').read_text())
        cfg = portable(cfg)
        cfg['paths'].update(family_aware_checkpoint=f'@RAL@/{oid}/models/fa/checkpoints/best.pt',
                            grasp_only_checkpoint=f'@RAL@/{oid}/models/go/checkpoints/best.pt',
                            mask_cache_dir=f'@RAL@/{oid}/cache',
                            master_grasp_manifest=f'@RAL@/{oid}/grasp_manifest.json')
        cfg_path = root / 'configs' / f'experiment_ral_v2_{oid}.yaml'
        cfg_path.parent.mkdir(exist_ok=True)
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        frozen[str(cfg_path.relative_to(root))] = sha(cfg_path)
        audit = base / 'paired_audit_v1'
        task_rows = rows(audit / 'tasks.jsonl')
        cohorts=read(base/'paired_cohorts.json')
        policy=read(base/'full_plan_policy_manifest.json')
        required={tid for key,ids in cohorts.items() if isinstance(ids,list) and key!='optimizer_seeds' for tid in ids}
        required.update(tid for ids in policy['selected'].values() for tid in ids)
        task_sources={r['task_id']:audit/r['npz'] for r in task_rows}
        missing=required-set(task_sources)
        # P1 additions store endpoint certificates separately. Their original
        # reference is the saved straight path, not a successful repair witness.
        for index in sorted(base.glob('*/tasks.jsonl')):
            if index.parent==audit:continue
            recover_pool=index.parent.name.startswith('p1_fill')
            if not missing and not recover_pool:continue
            for r in rows(index):
                tid=r.get('task_id')
                if tid in task_sources:continue
                if tid not in missing and not recover_pool:continue
                if 'witness_scores' in r:
                    path=index.parent/r.get('npz','')
                    if not path.is_file():continue
                elif recover_pool and 'straight_type' in r and r.get('endpoint_mode_overlap')==0:
                    path=base/'paired_straight_bank_v1'/f'{tid}.npz'
                    if not path.is_file():continue
                    cw=r.get('witness_release_cost')
                    cost=float('inf') if cw is None else float(cw)
                    r={**r,'object_id':oid,'npz':f'{tid}.npz','g20_input_kind':r['straight_type'],
                       'g20_witness_stratum':None if cw is None else ('c0' if cost==0 else 'cge1'),
                       'witness_scores':{'G20':{'c_star':cost}},
                       'witness_source':'straight_reference','reference_from_straight_bank':True,
                       'shared_endpoint_modes_by_subset':{'G20':0}}
                else:continue
                task_rows.append(r);task_sources[tid]=path;missing.discard(tid)
        if missing:
            m['unresolved_inputs'].append({'study':'freeze','object_id':oid,
                'reason':'Missing original task/witness provenance','task_ids':sorted(missing)})
        m['tasks'][oid] = {'rows': task_rows, 'original_cohorts': read(base / 'paired_cohorts.json'),
                           'original_policy': policy,
                           'geometry_sources':{tid:str(p.relative_to(PROJECT)) for tid,p in task_sources.items()}}
        for r in task_rows:
            rel=Path('inputs')/oid/'audit'/r['npz']
            if r.get('reference_from_straight_bank'):
                from .common import savez
                with np.load(task_sources[r['task_id']],allow_pickle=False) as z:
                    savez(root/rel,straight_se2=z['se2'],witness_se2=z['se2'],
                          **{k:z[k] for k in ('pos0','rot0','start','goal')})
                frozen[str(rel)]=sha(root/rel)
            else:snapshot(task_sources[r['task_id']],rel)
        camp = 'paired_flat_v1_famgap' if oid in ('big_box', 'long_bench') else 'paired_flat_v1'
        ranking_dir = base / 'results' / f'RAL_E02_g10gate_s2_{camp}_G20'
        ranking_rows = rows(ranking_dir / 'e02_candidates.jsonl')
        from new_experiment.ral_v2.run_e02_surrogate import _ordered_task_ids
        rank_cohorts = read(base / 'e02_g10gate_s2_cohorts.json')
        ordering = _ordered_task_ids(rank_cohorts,
                                    ('diagnostic_calibration', 'diagnostic_test'))
        tids = [t for t in rank_cohorts['diagnostic_test'][:40]
                if t in {r['endpoint_id'] for r in ranking_rows}]
        m['ranking'][oid] = [{'task_id': tid, 'seed': int(cfg['seed']) + 1000 * ordering.index(tid),
                              'candidate_hashes': [r['candidate_hash'] for r in
                                                   sorted((r for r in ranking_rows if r['endpoint_id'] == tid),
                                                          key=lambda r: r['candidate_i'])]}
                             for tid in tids]
        for tid in tids:
            snapshot(base / 'g10gate_bank_v1' / f'{tid}.npz',
                     Path('inputs') / oid / 'ranking' / f'{tid}.npz')
        from .provenance import recover_score_inputs
        m['score_pool'][oid],m['score_protocol'][oid]=recover_score_inputs(oid)
        from new_experiment.ral_v2.objects import get_object
        m['task_migration'][oid]={'seed':get_object(oid).seed+9000,'max_attempts':8000,
            'p1_seed':get_object(oid).seed+9100,'max_iters':80,'n_modes':4,'n_candidates':24,'local_proposal_prob':.9,
            'rule':'Original endpoint/witness sampler, only missing kind/stratum/policy slots'}
        # Freeze exactly the samples consumed by the original Fig.6 plot.
        from new_experiment.ral_v2.campaign import matching_rows, opt_dir
        history = {r['key']: r for r in rows(PROJECT/'ral_v2/fig6_ks10_time.jsonl')}
        m['timing']['records'][oid] = {}
        for kind in ('refinement', 'repair'):
            samples = []
            for method in ('cma_j_esdp', 'cma_hard'):
                source_camp = camp if method == 'cma_j_esdp' else 'paired_flat_v1'
                src = opt_dir(oid, 'G20', kind, source_camp)/'trials.jsonl'
                for r in matching_rows(src, campaign=source_camp):
                    if r['method'] != method:
                        continue
                    key = f"{oid}:{kind}:{method}:{r['task_id']}:{int(r['seed'])}"
                    h=history.get(key,{})
                    if oid in ('long_bench','big_box') and h.get('wall_y')!=.88:continue
                    if original_timing_available(h,method):
                        samples.append({'task_id': r['task_id'], 'seed': int(r['seed']), 'method': method})
            if len({(r['task_id'],r['seed'],r['method']) for r in samples}) != len(samples):
                raise RuntimeError('Duplicate historical timing identities')
            m['timing']['records'][oid][kind] = samples
        if oid == 'bottle':
            provenance_path=Path(__file__).with_name('fig3_sources.json')
            source=read(provenance_path)
            m['illustrations']={'Lambda':source['Lambda'],'cases':[],
                'provenance':'Original count/M fingerprints, all matching geometries rechecked. Ambiguous geometry is not asserted unique.',
                'ambiguity_policy':'Require equality of every reported quantity, otherwise fail the job.'}
            snapshot(provenance_path,Path('inputs/illustrations/provenance.json'))
            snapshot(PROJECT/source['reference_notebook'],Path('inputs/illustrations/reference_notebook.ipynb'))
            for case in source['cases']:
                options=[]
                for i,candidate in enumerate(case['candidates']):
                    src=PROJECT/candidate['source']
                    if sha(src)!=candidate['source_sha256']:
                        raise RuntimeError('Historical Fig.3 candidate changed: '+str(src))
                    rel=Path('inputs/illustrations')/f"case_{case['case_index']}_{i}.npz"
                    snapshot(src,rel)
                    options.append(dict(candidate,input=str(rel)))
                m['illustrations']['cases'].append(dict(case,candidates=options))
    # The exact 30 continuous curves used in Fig.9 are frozen separately.
    if 'bottle' in objects:
        p = PROJECT / 'experiment/results/paper/discretization_v2_grid30'
        panel_a_ids = read(p / 'task_ids.json')
        tids = read(p / 'discretization_v2_summary_with_00034.json')['task_ids']
        if len(tids) != 30 or len(panel_a_ids) != 29 or not set(panel_a_ids) < set(tids):
            raise RuntimeError('Original Fig.9 sample/denominator manifests changed')
        m['sensitivity'] = {'task_ids': tids, 'panel_a_task_ids': panel_a_ids,
                            'panel_a_excluded_ids': sorted(set(tids)-set(panel_a_ids)),
                            'alpha': [.5, .75, 1., 1.25, 1.5],
                            'tau_deg': [10., 12.5, 15., 17.5, 20.]}
        from experiment.lib.io.exp1_precomputed import load_any_cache
        cache = PROJECT / 'experiment/trajectory_cache/data/bspline_near_infeasible_full_bottle_57.pkl'
        blob = load_any_cache(cache)
        byid = {t['trajectory_id']: t for t in blob['trajectories']}
        from experiment.pipelines.experiments.repair_common import trajectory_row_to_trajectory
        from .common import savez
        for tid in tids:
            tr = trajectory_row_to_trajectory(byid[tid])
            snapshot(p / 'controls' / f'{tid}.json', Path('inputs/sensitivity') / f'{tid}.json')
            target = root / 'inputs/sensitivity' / f'{tid}.npz'
            savez(target, pos0=tr.pos[0], rot0=tr.rotmat[0])
            frozen[str(target.relative_to(root))] = sha(target)
    # Hash source code and collision/grasp assets once. A resumed campaign
    # rejects edited code or changed scenes instead of silently mixing rows.
    code = {}
    for folder in ('new_experiment', 'experiment', 'data_collection', 'family_aware_ebm'):
        for p in sorted((PROJECT / folder).rglob('*.py')):
            code[str(p.relative_to(PROJECT))] = sha(p)
    assets = {}
    from new_experiment.ral_v2.objects import get_object
    for oid in objects:
        spec = get_object(oid)
        for p in (spec.mesh_path, spec.grasp_fps40_path, spec.grasp_fps160_path):
            assets[str(p.relative_to(PROJECT.parent))] = sha(p)
    for p in sorted((PROJECT.parent / 'robot_sim').glob('*.py')):
        assets[str(p.relative_to(PROJECT.parent))] = sha(p)
    for p in sorted((PROJECT.parent / 'robot_sim/meshes').rglob('*')):
        if p.is_file():assets[str(p.relative_to(PROJECT.parent))] = sha(p)
    m['code_sha256'], m['asset_sha256'] = code, assets
    runtime = {}
    wrs = PROJECT.parents[1]
    for directory in ('basis','modeling','robot_sim','motion','manipulation','grasping'):
        for p in sorted((wrs/directory).rglob('*')):
            if p.is_file() and p.suffix.lower() in ('.py','.stl','.obj','.dae','.egg'):
                runtime[str(p.relative_to(PROJECT.parents[2]))] = sha(p)
    m['runtime_sha256'] = runtime
    m['jobs_hash'] = digest(build_jobs(m))
    m['manifest_hash'] = digest(m)
    save(root / 'manifest.json', m)
    hosts = {name: dict(h) for name,h in DEFAULT_HOSTS.items()}
    hosts['a6000']['project'] = f'/home/lqin/drag_analytic_runs/{root.name}/wrs/wrs/HuGroup_Qin/Drag_project'
    save(root / 'hosts.json', hosts)
    save(root / 'input_audit.json', {'unresolved': m['unresolved_inputs'],
         'policy': 'Preserve valid original slots. Replace only invalid slots by the original rule; recheck Fig.9 exclusion. No new study inputs.'})
    save(root / 'jobs.json', build_jobs(m))
    return m


def build_jobs(m):
    """Independent per-output shards, with aggregate stages behind exact gates."""
    jobs = {}

    def add(key, stage, args, deps=(), cpu=1, gpu=0, memory=2, seconds=60,
            host=None, exclusive=False, priority=0):
        jobs[key] = {'id': key, 'stage': stage, 'args': args, 'deps': sorted(set(deps)),
                     'cpu': cpu, 'gpu': gpu, 'memory_gb': memory, 'seconds': seconds,
                     'host': host, 'exclusive': exclusive, 'priority': priority,
                     'output': f'artifacts/{key}'}
        return key

    for oid in m['objects']:
        trained = []
        # GO duplicates of FA source files can share the label shard jobs.
        label_by_hash = {}
        for variant, model in m['datasets'][oid].items():
            split_jobs = {}
            for split, source in model['splits'].items():
                ids = []
                for start in range(0, source['n'], m['chunk_size']):
                    end = min(start + m['chunk_size'], source['n'])
                    cachekey = (source['sha256'], start, end)
                    if cachekey not in label_by_hash:
                        key = f'labels_{oid}_{source["sha256"][:10]}_{start:06}'
                        label_by_hash[cachekey] = add(key, 'labels',
                            {'object_id': oid, 'source': source, 'start': start, 'end': end},
                            seconds=(end-start)*.04, priority=80)
                    ids.append(label_by_hash[cachekey])
                split_jobs[split] = ids
            assemble = add(f'dataset_{oid}_{variant}', 'dataset',
                           {'object_id': oid, 'variant': variant, 'split_jobs': split_jobs},
                           [j for ids in split_jobs.values() for j in ids], memory=6, priority=70)
            trained.append(add(f'train_{oid}_{variant}', 'train',
                               {'object_id': oid, 'variant': variant}, [assemble],
                               cpu=2, gpu=1, memory=10, host='a6000', seconds=3600, priority=65))
        audited = []
        for i in range(0, len(m['tasks'][oid]['rows']), 8):
            audited.append(add(f'audit_{oid}_{i:04}', 'audit',
                           {'object_id': oid, 'task_ids': [r['task_id'] for r in m['tasks'][oid]['rows'][i:i+8]]},
                           seconds=100, priority=60))
        frozen = add(f'freeze_{oid}', 'freeze', {'object_id': oid, 'audits': audited}, audited,
                     seconds=600, priority=55)
        ranking = []
        for i, task in enumerate(m['ranking'][oid]):
            ranking.append(add(f'rank_{oid}_{i:03}', 'ranking', {'object_id': oid, 'task': task}, trained,
                           gpu=1, host='a6000', seconds=150, priority=10))
        for kind in ('refinement', 'repair'):
            optjobs, expansions = [], []
            for method in METHODS:
                for start in range(0, 60, m['task_batch']):
                    key = f'opt_{oid}_{kind}_{method}_{start:02}'
                    job = add(key, 'optimize', {'object_id': oid, 'kind': kind, 'method': method,
                              'start': start, 'end': min(60, start+m['task_batch'])},
                              [frozen] if method=='random_hgdp' else [frozen,*trained],
                              cpu=7, gpu=0 if method=='random_hgdp' else 1, memory=6,
                              seconds=1200 if method == 'cma_hard' else 400,
                              host=None if method=='random_hgdp' else 'a6000', priority=35)
                    optjobs.append(job)
                    if method == 'cma_j_esdp':
                        # Remaining 100 candidates are unrelated to optimization
                        # feedback, and are sent to spare CPU slots on either host.
                        expansions.append(add(f'expand_{key}', 'expand', {'optimization_job': key},
                                              [job], cpu=1, seconds=4000, priority=25))
            aggregate = add(f'merge_{oid}_{kind}', 'merge',
                            {'object_id': oid, 'kind': kind, 'optimization_jobs': optjobs,
                             'expansion_jobs': expansions}, [*optjobs, *expansions], memory=4, priority=20)
            add(f'timing_{oid}_{kind}', 'timing', {'object_id': oid, 'kind': kind},
                [frozen,*trained], cpu=11, gpu=1, memory=8, seconds=4500,
                host=m['timing']['host'], exclusive=True, priority=-10)
        for i in range(0, len(m['score_pool'][oid]), 5):
            add(f'score_{oid}_{i:03}', 'score', {'object_id': oid, 'start': i, 'end': i+5},
                seconds=150, priority=15)
        add(f'downstream_{oid}', 'downstream', {'object_id': oid},
            [f'freeze_{oid}', f'merge_{oid}_refinement', f'merge_{oid}_repair'],
            cpu=7, gpu=1, memory=6, seconds=1800, host='a6000', priority=5)
        add(f'score_select_{oid}', 'score_select', {'object_id': oid},
            [k for k in jobs if k.startswith(f'score_{oid}_')], seconds=600, priority=5)
        for start in range(0,180,15):
            add(f'fig7_{oid}_{start:03}', 'fig7', {'object_id':oid,'start':start,'end':start+15},
                [f'timing_{oid}_refinement'],cpu=11,
                host='local',exclusive=True,seconds=600,priority=0)
    if m.get('sensitivity'):
        for i, tid in enumerate(m['sensitivity']['task_ids']):
            add(f'sensitivity_{i:02}', 'sensitivity', {'object_id': 'bottle', 'task_id': tid},
                seconds=180, priority=10)
    if 'bottle' in m['objects']:
        add('illustrations', 'illustrations', {}, seconds=30, priority=120)
    add('summary', 'summary', {}, list(jobs), memory=6, priority=-100)
    return jobs


def describe(root):
    jobs = read(Path(root) / 'jobs.json')
    m=read(Path(root)/'manifest.json')
    timing={k:v for k,v in m['timing'].items() if k!='records'}
    timing['samples']={oid:{kind:dict(Counter(r['method'] for r in rs)) for kind,rs in ks.items()}
                       for oid,ks in m['timing']['records'].items()}
    return {'jobs': len(jobs), 'stages': dict(Counter(j['stage'] for j in jobs.values())),
            'resources': read(Path(root) / 'hosts.json'),
            'timing': timing,'unresolved_inputs':m.get('unresolved_inputs',[])}
