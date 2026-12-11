"""Ranking, downstream policies, shared planning, and fixed-curve studies."""
from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path
import random
import time

import numpy as np

from .common import digest, read, rows, save, savez, sha, locked
from .steps import arrays, config, geometry_env, graph


def ranking(root, m, args, out):
    import torch
    from new_experiment.ral_v2.e02_candidates import generate_compact_candidates
    from new_experiment.ral_v2.run_e02_surrogate import _soft_scores, _task_metrics
    from new_experiment.core.ebm_bridge import load_calibrated_runtime, load_grasp_features, make_local_cost_fn
    from new_experiment.ral_v2.objects import get_object
    from new_experiment.ral_v2.grasp_manifest import load_grasp_manifest
    from new_experiment.common.pool_utils import make_repair_config
    oid, task = args['object_id'],args['task']
    cfg = replace(config(oid), stretch_max=2.)
    rcfg = make_repair_config(cfg)
    z = arrays(root/'inputs'/oid/'ranking'/f"{task['task_id']}.npz")
    spec = get_object(oid)
    bundle = generate_compact_candidates(z['se2'],cfg,object_radius=spec.object_radius,seed=task['seed'],strict=True)
    if [r['candidate_hash'] for r in bundle.meta] != task['candidate_hashes']:
        raise RuntimeError('Ranking geometry no longer reproduces the frozen candidate hashes')
    subset = load_grasp_manifest(oid)['G20_indices']
    features = torch.as_tensor(load_grasp_features(str(spec.grasp_fps40_path)),dtype=torch.float32)[subset]
    _,_,gmap,mi,_,_ = geometry_env(oid)
    device = torch.device(cfg.device)
    funcs = {}
    for variant, checkpoint in [('fa',cfg.paths.family_aware_checkpoint),('go',cfg.paths.grasp_only_checkpoint)]:
        runtime,h,t = load_calibrated_runtime(checkpoint,device)
        funcs[variant] = make_local_cost_fn(runtime,features,list(gmap),torch.as_tensor(z['pos0']),
                                           torch.as_tensor(z['rot0']),h,t,gamma_e=cfg.surrogate.gamma_e)
    result = []
    for i,se2 in enumerate(bundle.se2_list):
        soft = _soft_scores(se2,bundle.s_values[i],funcs['fa'],mi,rcfg)
        soft['j_esdp_without_beta'] = _soft_scores(se2,bundle.s_values[i],funcs['go'],mi,rcfg)['j_esdp']
        gm,_ = graph(root,m,oid,se2,z['pos0'],z['rot0'])
        result.append({'endpoint_id':task['task_id'],'candidate_i':i,'candidate_hash':task['candidate_hashes'][i],
            **soft,'hard_pass':gm['c_star'] is not None,
            'c_star':float('inf') if gm['c_star'] is None else gm['c_star'],
            'j_shgdp':float('inf') if gm['j_hgdp'] is None else gm['j_hgdp'],
            'stretch':float(bundle.meta[i].get('stretch',1.))})
    save(out/'rows.json',result)
    save(out/'metrics.json',_task_metrics(result))
    return []


def score(root,m,args,out):
    oid=args['object_id']
    result=[]
    for task in m['score_pool'][oid][args['start']:args['end']]:
        candidates_geometry=task['candidates']
        candidates=[]
        for c in candidates_geometry:
            gm,g=graph(root,m,oid,c['se2'],task['pos0'],task['rot0'],subset='G10',downstream=True)
            from new_experiment.core.cstar1_skeletons import enumerate_cstar1_skeletons
            from new_experiment.core.mode_index import ModeIndex
            from experiment.ik_branch import BRANCH_CONVENTION
            skeletons=enumerate_cstar1_skeletons(g['valid'],g['drag_valid'],ModeIndex(10,8)) if gm['c_star']==1 else []
            mask=out/'masks'/f"{digest([task['task_id'],c['candidate_id']])[:24]}.npz"
            savez(mask,valid=g['valid'],drag_valid=g['drag_valid'],branch_convention=np.array(BRANCH_CONVENTION))
            candidates.append({**c,**gm,'mask_npz':str(mask.relative_to(root)),
                'subset_scores':{'G10':{'c_star':float('inf') if gm['c_star'] is None else gm['c_star'],
                    'j_shgdp':float('inf') if gm['j_hgdp'] is None else gm['j_hgdp']}},
                'skeleton_stats':{'G10':{'n_skel_total':len(skeletons)}}})
        result.append({'task_id':task['task_id'],'split':task['split'],'candidates':candidates})
    save(out/'metrics.json',result)
    return []


def plan_shared(root,m,oid,tid,se2,pos0,rot0,*,study,candidate_id,subset='G20',
                sequence_seed=None,replicate=0,budget=50,cache=True):
    """Common geometry/scene/seed => same planning result for every policy.

    The full @50 trace also supplies @10 by taking its attempt prefix. Graphs
    are always revalidated in the downstream scene, not copied from the wall
    optimization scene.
    """
    from new_experiment.ral_v2 import supplement_connectivity as planner
    gm,g=graph(root,m,oid,se2,pos0,rot0,subset=subset,downstream=True,cache=cache)
    geom=digest([np.asarray(se2).tolist(),np.asarray(pos0).tolist(),np.asarray(rot0).tolist()])
    key=digest([m['manifest_hash'],oid,tid,geom,subset,study,candidate_id,sequence_seed,replicate,budget])
    target=root/'cache/planning'/f'{key}.json'
    with locked(target.with_suffix('.lock')):
        if cache and target.exists():
            return read(target)
        path=root/'planning_inputs'/f'{key}.npz'
        savez(path,se2=np.asarray(se2),pos0=np.asarray(pos0),rot0=np.asarray(rot0),
              valid=g['valid'],drag_valid=g['drag_valid'])
        # Preserve the legacy study/candidate seed. Geometry belongs in the
        # cache key, never in place of the original randomization identity.
        job={'job_id':key,'object_id':oid,'task_id':tid,'candidate_id':candidate_id,
             'input':str(path.relative_to(root)),'input_sha256':sha(path),'study':study,
             'grasp_subset':subset,'expected_c_star':gm['c_star'],'sequence_budget':budget}
        if sequence_seed is not None:job['sequence_seed']=sequence_seed
        planner.OUT=root
        result=planner.plan_job(job)
        result['graph_verification_s']=float(g['verification_s'])
        result['geometry_hash']=geom
        result['replicate']=replicate
        if cache:
            save(target,result)
        return result


def prefix_success(result,budget):
    return bool(result['plan_ok'] and result['success_rank'] is not None and result['success_rank']<=budget)


def picks(pool,oid,tid,label):
    if not pool:
        return {'min_j':None,'max_j':None,**{f'random_{i}':None for i in range(3)}}
    ordered=sorted(pool,key=lambda c:str(c['candidate_id']))
    tie=lambda c:digest(['independent_tie',oid,tid,c['candidate_id']])
    chosen={'min_j':min(ordered,key=lambda c:(c['j_shgdp'],tie(c))),
            'max_j':max(ordered,key=lambda c:(c['j_shgdp'],tie(c)))}
    for i in range(3):
        rng=np.random.default_rng(int(digest(['random_choice',label,oid,tid,i])[:8],16))
        chosen[f'random_{i}']=ordered[int(rng.integers(len(ordered)))]
    return chosen


def score_select(root,m,args,out):
    """Same original candidates and random order, one actual ten-sequence prefix."""
    import argparse
    from new_experiment.experiments.e08_downstream_robot import run_fixed_m as legacy
    from .protocol import score_prefix_metrics
    oid=args['object_id'];protocol=m['score_protocol'][oid]
    scored={r['task_id']:r for p in sorted((root/'artifacts').glob(f'score_{oid}_*/metrics.json')) for r in read(p)}
    tasks=[];shortfall=[]
    for original in m['score_pool'][oid]:
        tid=original['task_id'];r=scored[tid]
        if sum(c['c_star']==1 and c['skeleton_stats']['G10']['n_skel_total']>0 for c in r['candidates'])<2:
            shortfall.append(tid)
        tasks.append({**original,'candidates':r['candidates']})
    save(out/'input_audit.json',{'recovered_protocol':protocol,'branch_induced_c1_shortfalls':shortfall})
    if shortfall:
        raise RuntimeError(f'{oid}: original score pools lost the required C*=1 contrast in {len(shortfall)} tasks. See input_audit.json; no tasks silently omitted.')
    pool=out/'pool';save(pool/'tasks.json',{'tasks':tasks})
    def masks(task,candidate,master,idxs):
        from experiment.ik_branch import require_branch_convention
        z=arrays(root/candidate['mask_npz']);require_branch_convention(z,'fresh score-study masks')
        return z['valid'],z['drag_valid']
    old_masks=legacy._candidate_masks
    legacy._candidate_masks=masks
    try:
        options=argparse.Namespace(config=str(root/'configs'/f'experiment_ral_v2_{oid}.yaml'),
            pool=str(pool),output=str(out/'planning'),object_id=oid,seed=protocol['seed'],
            grasp_subsets='G10',action_types='release',groups='Min-J-C1,Random-C1,Max-J-C1',c_star=1.,
            evaluation_objective='existence',skeleton_budget=10,
            scan_cap=10,count_all_sequences=True,skel_order='random',min_j_spread=0.,rrt_max_time=30.,
            lin_distance=.07,with_home=False,skip_dense_drag=False,max_tasks=None,resume=True,
            max_new_tasks=0,max_skeletons=120,n_replicates=protocol['n_replicates'])
        legacy.run(options)
    finally:
        legacy._candidate_masks=old_masks
    raw=rows(out/'planning/e08_fixed_m_trials.jsonl')
    metrics=score_prefix_metrics(raw,protocol['task_ids'],n_replicates=protocol['n_replicates'])
    save(out/'rows.json',metrics)
    save(out/'cohort.json',{'task_ids':protocol['task_ids'],'n_tasks':len(tasks),
         'metric':'actual_random_graph_sequence_prefix_v1','sequence_budget':10,
         'ik_failures_count':True,'missing_results':'error',
         'finite_by_method':{name:sum(r['method']==name and r['success_at_10'] is not None for r in metrics)
                            for name in ('Min-J-C1','Random-C1','Max-J-C1')}})
    return []


def trial_candidates(root,m,oid,kind,tid,seed=0,*,override=None,split=None):
    from new_experiment.core.bspline import resample_once
    from new_experiment.common.pool_utils import make_repair_config
    base=override or root/'data'/oid/'results'/f"RAL_paired_{m['campaign']}_G20_{kind}"
    split=split or f'{kind}_test'
    b=read(base/'candidates'/split/tid/f'cma_j_esdp_seed{seed}.json')
    z=arrays(base/'candidates'/split/tid/f'cma_j_esdp_seed{seed}.npz')
    byindex={c['candidate_id']:i for i,c in enumerate(b['soft'])}
    rcfg=make_repair_config(config(oid))
    def geometry(cid):
        if cid=='tau0':return z['initial_se2']
        return np.asarray(resample_once(z['soft_ctrl'][byindex[cid]],**rcfg.resample_kwargs,degree=rcfg.degree).se2)
    return b,z,geometry


def downstream(root,m,args,out):
    from new_experiment.ral_v2.refinement_run import run_object
    oid=args['object_id']
    man=read(root/'data'/oid/'full_plan_policy_manifest.json')
    path_ids=[tid for tids in man['selected'].values() for tid in tids]
    os=__import__('os');os.environ['ANYTIME_WORKERS']='6'
    run_object(oid,methods=['cma_j_esdp_stay'],task_ids=path_ids,n_seeds=1,
        task_cohort_key='policy',out_dir=out/'path_only',bank_dir=root/'data'/oid/'paired_straight_bank_v1',
        cohorts_path=root/'data'/oid/'paired_cohorts.json',grasp_subset='G20',campaign=m['campaign'],
        hard_cap=10,parallel_shortlist=True)
    path_rows={r['task_id']:r for r in rows(out/'path_only/trials.jsonl')}
    extra=[]
    for cell,tids in man['selected'].items():
        kind='refinement' if cell.startswith('Rf') else 'repair'
        base=root/'data'/oid/'results'/f"RAL_paired_{m['campaign']}_G20_{kind}"
        extra.extend(tid for tid in tids if not (base/'candidates'/f'{kind}_test'/tid/'cma_j_esdp_seed0.json').exists())
    if extra:
        run_object(oid,methods=['cma_j_esdp'],task_ids=extra,n_seeds=1,
            task_cohort_key='policy',out_dir=out/'hybrid_extra',bank_dir=root/'data'/oid/'paired_straight_bank_v1',
            cohorts_path=root/'data'/oid/'paired_cohorts.json',grasp_subset='G20',campaign=m['campaign'],
            hard_cap=10,parallel_shortlist=True)
    records=[]
    for cell,tids in man['selected'].items():
        kind='refinement' if cell.startswith('Rf') else 'repair'
        for tid in tids:
            bank=arrays(root/'data'/oid/'paired_straight_bank_v1'/f'{tid}.npz')
            b,z,geometry=trial_candidates(root,m,oid,kind,tid,override=out/'hybrid_extra',split='policy') if tid in extra else trial_candidates(root,m,oid,kind,tid)
            good=[c for c in b['verified'] if c['hard_pass']]
            cmin=min((c['c_star'] for c in good),default=float('inf'))
            pool=[c for c in good if c['c_star']==cmin]
            selected=picks(pool,oid,tid,'shortlist')
            pathrow=path_rows[tid]
            pathz=arrays(out/'path_only'/pathrow['trajectory_npz'])
            evaluations={};assignments={}
            def assign(name,se2,study,cid,sequence_seed=None):
                key=digest([study,cid,sequence_seed])
                assignments[name]=key
                evaluations[key]=(se2,study,cid,sequence_seed)
            for name,c in selected.items():
                if c is None:assignments[name]=None
                else:assign(name,geometry(c['candidate_id']),'shortlist',c['candidate_id'])
            for pol,se2 in [('fixed_mode',bank['se2']),('path_only',pathz['final_se2'])]:
                if pol=='path_only' and (not pathrow['final_hard_pass'] or pathrow['final_c_star']!=0):
                    assignments[pol]=None
                else:assign(pol,se2,'policy',f'policy_{pol}',0)
            hybrid=min(pool,key=lambda c:(c['c_star'],c['j_shgdp'],str(c['candidate_id']))) if pool else None
            if hybrid is None:assignments['hybrid']=None
            else:assign('hybrid',geometry(hybrid['candidate_id']),'policy','policy_hybrid',0)
            outcomes={key:plan_shared(root,m,oid,tid,se2,bank['pos0'],bank['rot0'],
                      study=study,candidate_id=cid,sequence_seed=seq)
                      for key,(se2,study,cid,seq) in evaluations.items()}
            records.append({'task_id':tid,'cell':cell,'kind':kind,'saved_c_star':None if not pool else cmin,
                'assignments':assignments,'outcomes':outcomes,'n_min_c_candidates':len(pool),
                'path_only_graph_valid':bool(pathrow['final_hard_pass']),
                'path_only_optimization_s':pathrow['runtime_s']})
    if len(records)!=40:
        raise RuntimeError('Downstream cells must have exactly 40 tasks per object')
    save(out/'rows.json',records)
    return []


def sensitivity(root,m,args,out):
    """One IK enumeration + seeded solve per edge, then cheap threshold masks."""
    import torch
    from experiment.pipelines.core.shared import real_pose_seq_from_se2_torch
    from new_experiment.core.bspline import resample_once
    from new_experiment.core.hgdp_from_qlists import build_family_q_tensor
    from new_experiment.core.hgdp_seeded_continuation import seeded_drag_edge_valid
    from new_experiment.core.repair_v2 import _collect_qlists
    from experiment.hard_check.branch_dp import joint_linf_dist_periodic
    from new_experiment.ral_v2.supplement_connectivity import graph_metrics
    oid,tid=args['object_id'],args['task_id']
    base=root/'inputs/sensitivity'
    ctrl=np.asarray(read(base/f'{tid}.json')['controls'][0])
    z=arrays(base/f'{tid}.npz')
    robot,obj,gmap,mi,rcfg,_=geometry_env(oid)
    results=[]
    for alpha in m['sensitivity']['alpha']:
        kw=dict(rcfg.resample_kwargs)
        kw.update(target_step_xy=.01*alpha,target_step_theta=.05*alpha)
        se2=resample_once(ctrl,**kw,degree=3).se2
        p,r=real_pose_seq_from_se2_torch(torch.as_tensor(se2),torch.as_tensor(z['pos0']),torch.as_tensor(z['rot0']))
        p,r=p.cpu().numpy(),r.cpu().numpy()
        qs=_collect_qlists(robot,obj,gmap,list(gmap),p,r)
        fq=build_family_q_tensor(qs,list(gmap),len(p))
        valid=np.isfinite(fq).all(axis=2)
        distances=np.full((len(p)-1,mi.num_modes),np.inf)
        for layer in range(len(p)-1):
            for mode in np.flatnonzero(valid[layer]&valid[layer+1]):
                grasp=gmap[mi.grasp_of(int(mode))]
                ok,q,_=seeded_drag_edge_valid(robot,obj,grasp,p[layer+1],r[layer+1],fq[layer,mode],fq[layer+1,mode],
                    family_joints=rcfg.family_joints,tau_joint=float('inf'),epsilon_q=.05)
                if ok:distances[layer,mode]=joint_linf_dist_periodic(fq[layer,mode],q)
        savez(out/f'alpha_{alpha:g}.npz',se2=se2,valid=valid,edge_joint_distance=distances)
        for tau in m['sensitivity']['tau_deg']:
            gm=graph_metrics(valid,distances<=math.radians(tau))
            results.append({'task_id':tid,'alpha':alpha,'tau_joint_deg':tau,**gm})
    save(out/'rows.json',results)
    return []


def illustrations(root,m,args,out):
    from .illustrations import quantities, require_invariant, preview
    records=[];checks=[]
    for case in m['illustrations']['cases']:
        options=[]
        for i,candidate in enumerate(case['candidates']):
            z=arrays(root/candidate['input'])
            _,g=graph(root,m,'bottle',z['se2'],z['pos0'],z['rot0'])
            values=quantities(g['valid'],g['drag_valid'],m['illustrations']['Lambda'])
            options.append(values)
            savez(out/f"case_{case['case_index']}_{i}.npz",valid=g['valid'],drag_valid=g['drag_valid'])
            checks.append({'case_index':case['case_index'],'source':candidate['source'],**values})
        save(out/'all_candidate_quantities.json',checks)
        try:
            shared=require_invariant(options)
        except ValueError:
            save(out/'input_audit.json',{'status':'ambiguous_results','case_index':case['case_index'],
                'replacement_examples':False,'candidates':case['candidates']})
            raise
        records.append({'case_index':case['case_index'],'original_M':case['original_M'],
            'original_W':case['original_W'],'unique_geometry':len(options)==1,
            'all_provenance_candidates_checked':True,'candidate_sources':[c['source'] for c in case['candidates']],
            **shared})
    save(out/'rows.json',records)
    save(out/'input_audit.json',{'status':'all_reported_quantities_invariant',
        'historically_ambiguous_cases':[r['case_index'] for r in records if not r['unique_geometry']],
        'replacement_examples':False,'unique_geometry_claimed_for_ambiguous_cases':False})
    preview(records,out/'fig3_preview.png')
    return []


def fig7(root,m,args,out):
    """Use the original KS=3 selection, planning draws, fallback and timings."""
    import multiprocessing as mp
    from new_experiment.ral_v2 import run_fig7_cd as f7
    oid=args['object_id']
    base=root/f'artifacts/timing_{oid}_refinement/results'
    tids=read(root/'data'/oid/'paired_cohorts.json')['refinement_test']
    cases={(tid,seed) for tid,seed in
           [(t,s) for t in tids for s in (0,1,2)][args['start']:args['end']]}
    local=rows(base/'trials.jsonl')
    proposal={(r['task_id'],r['seed']):r for r in local if r['method']=='cma_j_esdp'}
    timing={(r['task_id'],r['seed']):r for r in rows(root/f'artifacts/timing_{oid}_refinement/timing_rows.json')
            if r['method']=='cma_j_esdp'}
    source=[]
    for r in rows(base/'trials.jsonl'):
        if r['method']!='cma_j_esdp' or (r['task_id'],r['seed']) not in cases:continue
        timed=proposal[(r['task_id'],r['seed'])]
        clock=timing[(r['task_id'],r['seed'])]
        source.append(dict(r,proposal_runtime_s=timed['proposal_runtime_s'],
                           shortlist_runtime_s=timed['shortlist_runtime_s'],
                           optimization_runtime_s=clock['ks_runtime']['3'],
                           optimization_preverification_s=timed['preverification_runtime_s']))
    f7.KS=3;f7.WORKERS=10;f7.OUT=out/'rows.jsonl'
    f7._base=lambda obj:base
    f7._rows=lambda obj:source
    ctx=mp.get_context('spawn')
    for seed in (0,1,2):
        if not f7.run_object(oid,seed,ctx):
            raise RuntimeError('Fig.7 interrupted for memory. Resume the same frozen job.')
    result=rows(f7.OUT) if f7.OUT.exists() else []
    if {(r['task_id'],r['seed']) for r in result}!=cases:
        raise RuntimeError('Fig.7 missing original trial identities')
    save(out/'rows.json',result)
    return []


def timing(root,m,args,out):
    """Run both optimizers locally, in the same wall scene, with complete timing.

    Rate/time pairs and Fig.7 geometries come from these local executions.
    Remote candidates are not spliced into local timing measurements.
    """
    import os
    from new_experiment.ral_v2.refinement_run import run_object, _select_j_shgdp
    from new_experiment.common.pool_utils import make_repair_config
    from .protocol import timing_samples
    from .timing import GraspSlicePool, replay_shortlists
    oid,kind=args['object_id'],args['kind']
    samples=timing_samples(root,m,oid,kind)
    wanted={(r['task_id'],r['method'],r['seed']) for r in samples}
    ids=list(dict.fromkeys(r['task_id'] for r in samples))
    os.environ['ANYTIME_WORKERS']='10'
    base=out/'results'
    run_object(oid,split='test',cohort_kind=kind,methods=['cma_j_esdp','cma_hard'],
        task_ids=ids,task_cohort_key=kind+'_test',out_dir=base,
        bank_dir=root/'data'/oid/'paired_straight_bank_v1',
        cohorts_path=root/'data'/oid/'paired_cohorts.json',grasp_subset='G20',
        campaign=m['campaign'],hard_cap=10,parallel_shortlist=True,cold_timing=True,
        trial_keys=wanted,verification_parallelism='grasp_slice')
    local=rows(base/'trials.jsonl')
    if len(local)!=len(wanted) or {(r['task_id'],r['method'],r['seed']) for r in local}!=wanted:
        raise RuntimeError('Incomplete or duplicate original local timing identities')
    by={(r['task_id'],r['method'],r['seed']):r for r in local}
    rcfg=make_repair_config(config(oid))
    pool=None
    records=read(out/'timing_rows.json') if (out/'timing_rows.json').exists() else []
    completed={(r['task_id'],r['method'],r['seed']):r for r in records}
    if len(completed)!=len(records) or set(completed)-wanted:
        raise RuntimeError('Unexpected partial timing records')
    try:
        for sample in samples:
            tid,seed,method=sample['task_id'],sample['seed'],sample['method']
            row=by[(tid,method,seed)]
            blob=read(base/row['candidate_json']);z=arrays(base/row['candidate_npz'])
            source_hash=digest([sha(base/row['candidate_json']),sha(base/row['candidate_npz']),row])
            previous=completed.get((tid,method,seed))
            if previous is not None:
                if previous.get('source_hash')!=source_hash or previous.get('measurement')!='local_end_to_end_v1':
                    raise RuntimeError('Partial timing artifacts changed')
                continue
            bank=arrays(root/'data'/oid/'paired_straight_bank_v1'/f'{tid}.npz')
            if method=='cma_j_esdp':
                if pool is None:pool=GraspSlicePool(oid,'G20',10)
                times,counts,selections=replay_shortlists(pool,blob,z,bank['pos0'],bank['rot0'],rcfg,row)
                proposal=float(row['preverification_runtime_s'])
                # All replayed prefixes are retained for paired rate/time plots.
                # Other-K results are written by the replay helper, not inferred
                # from the independent SSH numerical campaign.
                outcomes=dict(pool.shortlist_outcomes)
            else:
                times={str(k):float(v) for k,v in zip(blob['curve_runtime']['H'],blob['curve_runtime']['runtime_s'])}
                counts={str(k):min(k,len(blob['hard'])) for k in (10,30,60,110)}
                selections={};outcomes={}
                for k in (10,30,60,110):
                    selected=_select_j_shgdp(blob['verified'][:1+k])
                    selections[str(k)]=None if selected is None else selected['candidate_id']
                    outcomes[str(k)]=None if selected is None else {key:selected[key] for key in ('candidate_id','c_star','j_shgdp','hard_pass')}
                # These cumulative measurements include ask/decode/resample,
                # all live graph checks, and tell, in actual generation order.
                proposal=None
            records.append({**sample,'object_id':oid,'kind':kind,'proposal_s':proposal,
                'ks_runtime':times,'ks_n':counts,'ks_selected_id':selections,'ks_outcomes':outcomes,
                'initial_c_star':row['initial_c_star'],'initial_j_shgdp':row['initial_j_shgdp'],
                'runtime_s':row['runtime_s'],'c_mismatch':[],
                'host':'local','parallel_unit':'grasp_slice','workers':10,'env':'optimization_wall',
                'measurement':'local_end_to_end_v1','includes_cma_updates':True,
                'source_hash':source_hash,
                'initial_graph_included':False,'candidate_json':str((base/row['candidate_json']).relative_to(root))})
            save(out/'timing_rows.json',records)
    finally:
        if pool is not None:pool.close()
    save(out/'timing_protocol.json',{'host':'local','scene':'optimization_wall','workers':10,
        'measurement':'local_end_to_end_v1','initial_graph_included':False,
        'same_local_candidates_for_rates_and_times':True,'missing_results':'error'})
    return []
