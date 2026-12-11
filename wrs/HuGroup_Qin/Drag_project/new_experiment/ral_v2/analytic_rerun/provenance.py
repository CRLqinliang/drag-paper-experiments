"""Recover historical figure identities without choosing by new outcomes."""
import numpy as np

from .common import PROJECT,read,rows,sha,digest


def recover_score_inputs(oid):
    baseline=read(PROJECT/'paper/imgs_program/downstream_summary.json')['panel_a'][oid]
    source=PROJECT/baseline['source']
    original=rows(source)
    ids=list(dict.fromkeys(r['task_id'] for r in original))[:30]
    if len(ids)!=30:raise ValueError(f'{oid}: original Fig.8(a) prefix does not contain 30 tasks')
    variants={tid:[] for tid in ids}
    for index in sorted((PROJECT/'ral_v2'/oid).glob('e08*/tasks.json')):
        blob=read(index)
        for t in blob.get('tasks',[]) if isinstance(blob,dict) else blob:
            if t.get('task_id') in variants and 'candidates' in t:
                variants[t['task_id']].append((index,t))
    camp='paired_flat_v1_famgap' if oid in ('long_bench','big_box') else 'paired_flat_v1'
    preferred=f'e08_g10gate_pool_{camp}'
    tasks=[];origins=[]
    for tid in ids:
        expected={r['candidate_id'] for r in original if r['task_id']==tid}
        candidates=[(p,t) for p,t in variants[tid] if expected<={c['candidate_id'] for c in t['candidates']}]
        if not candidates:raise ValueError(f'{oid}:{tid}: cannot recover historical candidate geometry')
        candidates.sort(key=lambda pt:(pt[0].parent.name!=preferred,str(pt[0])))
        path,t=candidates[0]
        # Conflicting geometry for a historically selected ID is a real
        # provenance ambiguity, not permission to pick an arbitrary version.
        for cid in expected:
            geoms={digest(c['se2']) for _,v in candidates for c in v['candidates'] if c['candidate_id']==cid}
            if len(geoms)!=1:raise ValueError(f'{oid}:{tid}:{cid}: conflicting historical geometries')
        tasks.append({k:t[k] for k in ('task_id','split','pos0','rot0')}|
            {'endpoint_id':t.get('endpoint_id',tid),'object_id':oid,
             'candidates':[{k:c[k] for k in ('candidate_id','se2','traj_type','stretch') if k in c}
                           for c in t['candidates']]})
        origins.append({'task_id':tid,'pool':str(path.relative_to(PROJECT)),'sha256':sha(path)})
    from new_experiment.experiments.e08_downstream_robot.analyze_quality import candidate_rows,aggregate_task_method
    historical=[r for r in original if r['task_id'] in ids]
    metrics=aggregate_task_method(candidate_rows(historical,(10,),n_mc=256,seed=20260921),(10,))
    bars={}
    for name,b in baseline['methods'].items():
        values=[r['success_at_10'] for r in metrics if r['method']==name and r['success_at_10'] is not None]
        value=float(np.mean(values)) if values else None
        bars[name]={'replayed':value,'published':b['success_at_10'],'n_finite':len(values),
                    'matches':value is not None and bool(np.isclose(value,b['success_at_10'],atol=1e-12,rtol=0))}
    return tasks,{'source':str(source.relative_to(PROJECT)),'source_sha256':sha(source),
        'identity_rule':'First 30 task IDs in historical file order, before branch rerun outcomes',
        'task_ids':ids,'geometry_sources':origins,'historical_bar_replay':bars,
        'evaluation_objective':baseline['evaluation_objective'],
        'n_replicates':max(int(r.get('replicate') or 0) for r in historical)+1,
        'report_metric':'actual_random_graph_sequence_prefix_v1',
        'report_sequence_budget':10,'ik_failures_count':True,'missing_results':'error',
        'seed':int(historical[0]['seed']),'skeleton_budget':0,'scan_cap':256,'mc_resamples':256,'mc_seed':20260921}
