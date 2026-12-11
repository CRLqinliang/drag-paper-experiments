"""Local, resumable C0-conditioned Fig.9 amendment. No EBM inference or SSH use."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import argparse
import hashlib
import math
import os
import subprocess
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
PARENT = ROOT.parent/'analytic_g20_100k80_20261126'
sys.path.insert(0, str(PARENT))
from new_experiment.ral_v2.analytic_rerun.common import read, rows, save, savez, sha, digest, locked, activate


def status(phase, **kw):
    save(ROOT/'status.json', {'updated_at':time.time(),'phase':phase,**kw})


def prepare():
    if (ROOT/'protocol.json').exists():
        check_protocol()
        return
    from new_experiment.core.bspline import fit_initial_spline
    parent=read(PARENT/'manifest.json')
    audit=rows(PARENT/'data/bottle/paired_audit_v1/tasks.jsonl')
    seed=20261127
    # Nominal cached labels only prioritize screening. Admission is freshly checked.
    audit.sort(key=lambda x:(x['witness_scores']['G20']['c_star']!=0,
                             digest([seed,x['task_id']])))
    candidates=[]
    for x in audit:
        source=PARENT/'data/bottle/paired_audit_v1'/x['npz']
        with np.load(source,allow_pickle=False) as z:
            ctrl=fit_initial_spline(z['witness_se2'],8,degree=3)
            pos0=z['pos0'].copy();rot0=z['rot0'].copy()
        path=ROOT/'inputs'/f"{x['task_id']}.npz"
        savez(path,controls=ctrl,pos0=pos0,rot0=rot0)
        geometry=digest({'controls':ctrl.tolist(),'pos0':pos0.tolist(),'rot0':rot0.tolist()})
        candidates.append({'task_id':x['task_id'],'source':str(source),
            'source_sha256':sha(source),'input':str(path.relative_to(ROOT)),
            'input_sha256':sha(path),'geometry_hash':geometry,
            'cached_witness_c_star':x['witness_scores']['G20']['c_star']})
    assert len({x['task_id'] for x in candidates})==len(candidates)
    codepaths=['experiment/ik_branch.py','experiment/hard_check/branch_dp.py',
        'new_experiment/core/bspline.py','new_experiment/core/repair_v2.py',
        'new_experiment/core/hgdp_seeded_continuation.py','new_experiment/core/hgdp_from_qlists.py',
        'new_experiment/ral_v2/supplement_connectivity.py',
        'new_experiment/ral_v2/analytic_rerun/steps.py',
        'new_experiment/ral_v2/attach_full40_masks.py',
        'data_collection/feasiblegrasp4drag_family_aware.py']
    protocol={'version':'fig9_c0_local_v1','parent_campaign':str(PARENT),
        'parent_manifest_hash':parent['manifest_hash'],'parent_manifest_sha256':sha(PARENT/'manifest.json'),
        'authorization':'User requested 30 C*=0 trajectories, original 25 settings, on local machine.',
        'object_id':'bottle','grasp_subset':'G20','environment':'wall',
        'branch_convention':parent['branch_convention'],'branch_policy':parent['branch_policy'],
        'seed':seed,'n_tasks':30,'n_controls':8,'degree':3,
        'baseline':{'alpha':1.,'tau_joint_rad':.3},
        'alpha':[.5,.75,1.,1.25,1.5],'tau_deg':[10.,12.5,15.,17.5,20.],
        'resampling':{'target_step_xy':.01,'target_step_theta':.05,'min_waypoints':20,'max_waypoints':300},
        'epsilon_q_rad':.05,'workers':4,'gpu_used':False,'ebm_used':False,
        'sampling':'Witness curves from the existing geometric audit pool, fitted once with eight cubic controls. Cached C0 witnesses first, then SHA256(seed,task_id). First 30 unique endpoint tasks passing fresh default C0 verification. Freeze all 30 before any grid evaluation.',
        'denominator':'All 30 selected trajectories at every grid setting. Invalid graphs fail R0. Mean C* is conditional on finite graphs; failure counts are exported separately.',
        'threshold_reuse':'At each alpha solve seeded continuation once with infinite joint limit, store actual periodic joint distances, then apply each threshold. Native processes recycled per task.',
        'code_sha256':{p:sha(PROJECT/p) for p in codepaths},
        'runner_sha256':sha(Path(__file__)),'native_memory_policy_sha256':sha(PARENT/'native_memory_policy.py'),
        'grasp_manifest_sha256':sha(PARENT/'data/bottle/grasp_manifest.json'),
        'candidates':candidates}
    save(ROOT/'protocol.json',protocol)
    status('prepared',candidate_count=len(candidates),n_selected=0)
    print('Prepared',len(candidates),'fixed candidate curves',flush=True)


def check_protocol():
    p=read(ROOT/'protocol.json')
    assert p['runner_sha256']==sha(Path(__file__)),'Runner changed after freezing'
    assert p['parent_manifest_sha256']==sha(PARENT/'manifest.json')
    assert p['native_memory_policy_sha256']==sha(PARENT/'native_memory_policy.py')
    assert p['grasp_manifest_sha256']==sha(PARENT/'data/bottle/grasp_manifest.json')
    for name,h in p['code_sha256'].items():assert sha(PROJECT/name)==h,name
    return p


def valid_done(out, expected):
    if not (out/'done.json').exists():return False
    d=read(out/'done.json')
    assert d['input_fingerprint']==expected,str(out)
    for rel,h in d['exports'].items():assert sha(out/rel)==h,str(out/rel)
    return True


def hard_masks(ctrl,pos0,rot0,alpha,protocol,out,baseline_only=False):
    from new_experiment.ral_v2.analytic_rerun.steps import geometry_env
    from new_experiment.core.bspline import resample_once
    from new_experiment.core.repair_v2 import _collect_qlists, _pose_qlist_cache
    from new_experiment.core.hgdp_from_qlists import build_family_q_tensor
    from new_experiment.core.hgdp_seeded_continuation import seeded_drag_edge_valid
    from experiment.hard_check.branch_dp import joint_linf_dist_periodic
    from experiment.pipelines.core.shared import real_pose_seq_from_se2_torch
    from new_experiment.ral_v2.supplement_connectivity import graph_metrics
    import torch
    robot,obj,gmap,mi,rcfg,_=geometry_env('bottle','G20')
    _pose_qlist_cache.clear()
    kw=dict(protocol['resampling']);kw['target_step_xy']*=alpha;kw['target_step_theta']*=alpha
    se2=np.asarray(resample_once(ctrl,**kw,degree=3).se2,float)
    pos,rot=real_pose_seq_from_se2_torch(torch.as_tensor(se2,dtype=torch.float64),torch.as_tensor(pos0,dtype=torch.float64),torch.as_tensor(rot0,dtype=torch.float64))
    pos,rot=pos.cpu().numpy(),rot.cpu().numpy()
    qs=_collect_qlists(robot,obj,gmap,list(gmap),pos,rot)
    fq=build_family_q_tensor(qs,list(gmap),len(pos));valid=np.isfinite(fq).all(axis=2)
    dist=np.full((len(pos)-1,mi.num_modes),np.inf)
    checks=[]
    for layer in range(len(pos)-1):
        for mode in np.flatnonzero(valid[layer]&valid[layer+1]):
            g=gmap[mi.grasp_of(int(mode))]
            ok,q,why=seeded_drag_edge_valid(robot,obj,g,pos[layer+1],rot[layer+1],fq[layer,mode],fq[layer+1,mode],
                family_joints=rcfg.family_joints,tau_joint=math.inf,epsilon_q=protocol['epsilon_q_rad'])
            if ok:dist[layer,mode]=joint_linf_dist_periodic(fq[layer,mode],q)
            # Direct finite-threshold calls validate the reused-distance shortcut.
            if len(checks)<8:
                for tau in (math.radians(10),.3,math.radians(20)):
                    direct,_,_=seeded_drag_edge_valid(robot,obj,g,pos[layer+1],rot[layer+1],fq[layer,mode],fq[layer+1,mode],
                        family_joints=rcfg.family_joints,tau_joint=tau,epsilon_q=protocol['epsilon_q_rad'])
                    assert direct==bool(dist[layer,mode]<=tau),'Threshold reuse mismatch'
                checks.append({'layer':layer,'mode':int(mode),'continuation_ok':bool(ok)})
        if layer%25==0:save(out/'progress.json',{'alpha':alpha,'edge_layer':layer,'layers':len(pos)-1,'updated_at':time.time()})
    path=out/f'alpha_{alpha:g}.npz'
    savez(path,se2=se2,valid=valid,edge_joint_distance=dist)
    result=[]
    for tau in ([] if baseline_only else protocol['tau_deg']):
        drag=dist<=math.radians(tau);gm=graph_metrics(valid,drag)
        zero=bool(np.all(valid[:-1]&valid[1:]&drag,axis=0).any())
        assert zero==(gm['c_star']==0)
        result.append({'alpha':alpha,'tau_joint_deg':tau,**gm})
    default=graph_metrics(valid,dist<=.3)
    return result,default,checks


def worker(tid,stage):
    protocol=check_protocol();activate(PARENT)
    from native_memory_policy import configure
    configure()
    from experiment.ik_branch import BRANCH_CONVENTION,BRANCH_POLICY
    assert (BRANCH_CONVENTION,BRANCH_POLICY)==(protocol['branch_convention'],protocol['branch_policy'])
    spec=next(c for c in protocol['candidates'] if c['task_id']==tid)
    inp=ROOT/spec['input'];assert sha(inp)==spec['input_sha256']
    out=ROOT/stage/tid;out.mkdir(exist_ok=True,parents=True)
    fp=digest([sha(ROOT/'protocol.json'),spec,stage])
    with locked(out/'worker.lock',blocking=False):
        if valid_done(out,fp):return
        with np.load(inp,allow_pickle=False) as z:ctrl,pos0,rot0=z['controls'],z['pos0'],z['rot0']
        started=time.time();allrows=[];checks=[]
        if stage=='screen':
            rr,default,cc=hard_masks(ctrl,pos0,rot0,1.,protocol,out,baseline_only=True)
            save(out/'nominal.json',{'task_id':tid,'alpha':1.,'tau_joint_rad':.3,**default})
            checks.extend(cc)
        else:
            assert (ROOT/'cohort.json').exists(),'Cannot sweep before cohort freeze'
            assert tid in read(ROOT/'cohort.json')['task_ids']
            source=ROOT/'screen'/tid
            assert read(source/'nominal.json')['c_star']==0
            z=np.load(source/'alpha_1.npz');v,d=z['valid'],z['edge_joint_distance']
            from new_experiment.ral_v2.supplement_connectivity import graph_metrics
            for tau in protocol['tau_deg']:
                allrows.append({'alpha':1.,'tau_joint_deg':tau,**graph_metrics(v,d<=math.radians(tau))})
            for alpha in protocol['alpha']:
                if alpha==1:continue
                rr,_,cc=hard_masks(ctrl,pos0,rot0,alpha,protocol,out)
                allrows.extend(rr);checks.extend(cc)
            allrows=[dict(r,task_id=tid) for r in allrows]
            assert len(allrows)==25
            save(out/'rows.json',allrows)
        save(out/'reuse_validation.json',{'direct_edge_checks':len(checks)*3,'all_matched':True,'samples':checks})
        files={p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file() and p.name not in ('done.json','stdout.log','worker.lock','progress.json')}
        save(out/'done.json',{'input_fingerprint':fp,'task_id':tid,'stage':stage,
            'elapsed_s':time.time()-started,'exports':files,'result_hash':digest(files)})
        print(stage,tid,'completed in',round(time.time()-started,1),'seconds',flush=True)


def execute(tid,stage):
    out=ROOT/stage/tid;out.mkdir(exist_ok=True,parents=True)
    with (out/'stdout.log').open('a') as stream:
        subprocess.run([sys.executable,str(Path(__file__)), 'worker','--task-id',tid,'--stage',stage],
            cwd=PROJECT,stdout=stream,stderr=subprocess.STDOUT,check=True)
    return tid


def summarize():
    p=check_protocol();c=read(ROOT/'cohort.json');rs=[]
    assert len(c['task_ids'])==len(set(c['task_ids']))==30
    for tid in c['task_ids']:
        spec=next(x for x in p['candidates'] if x['task_id']==tid)
        assert valid_done(ROOT/'screen'/tid,digest([sha(ROOT/'protocol.json'),spec,'screen']))
        assert valid_done(ROOT/'sweep'/tid,digest([sha(ROOT/'protocol.json'),spec,'sweep']))
        assert read(ROOT/'screen'/tid/'nominal.json')['c_star']==0
        rs.extend(read(ROOT/'sweep'/tid/'rows.json'))
    assert len(rs)==750
    grid=[]
    for tau in p['tau_deg']:
        for alpha in p['alpha']:
            cell=[r for r in rs if r['alpha']==alpha and r['tau_joint_deg']==tau]
            assert len(cell)==30 and {r['task_id'] for r in cell}==set(c['task_ids'])
            finite=[r['c_star'] for r in cell if r['c_star'] is not None and math.isfinite(r['c_star'])]
            grid.append({'alpha':alpha,'tau_joint_deg':tau,'n':30,
                'R0':sum(r['c_star']==0 for r in cell)/30,'graph_validity':len(finite)/30,
                'mean_c_star':float(np.mean(finite)) if finite else None,
                'graph_invalid_count':30-len(finite),
                'release_count_distribution':dict(Counter(str(r['c_star']) for r in cell))})
    save(ROOT/'all_rows.json',rs)
    save(ROOT/'summary.json',{'protocol_sha256':sha(ROOT/'protocol.json'),'cohort_sha256':sha(ROOT/'cohort.json'),
        'n_tasks':30,'n_settings':25,'n_evaluations':750,'grid':grid,
        'baseline_all_C0':True,'no_grid_outcome_used_for_admission':True})
    exports={str(f.relative_to(ROOT)):sha(f) for f in [ROOT/'protocol.json',ROOT/'cohort.json',ROOT/'all_rows.json',ROOT/'summary.json']}
    save(ROOT/'COMPLETE.json',{'completed_at':time.time(),'n_tasks':30,'n_evaluations':750,
        'screen_and_sweep_exports_verified':True,'baseline_all_C0':True,'exports':exports})
    status('complete',n_selected=30,n_grid_tasks_completed=30,n_evaluations=750)


def run():
    with locked(ROOT/'coordinator.lock',blocking=False):
        prepare();p=check_protocol();ids=[x['task_id'] for x in p['candidates']]
        if not (ROOT/'cohort.json').exists():
            selected=[];seen_geometry=set();inspected=[]
            with ThreadPoolExecutor(max_workers=p['workers']) as pool:
                for start in range(0,len(ids),p['workers']):
                    group=ids[start:start+p['workers']]
                    list(pool.map(lambda tid:execute(tid,'screen'),group))
                    for tid in group:
                        spec=next(c for c in p['candidates'] if c['task_id']==tid)
                        n=read(ROOT/'screen'/tid/'nominal.json');inspected.append(tid)
                        if n['c_star']==0 and spec['geometry_hash'] not in seen_geometry and len(selected)<30:
                            selected.append(tid);seen_geometry.add(spec['geometry_hash'])
                    status('screening',n_screened=len(inspected),n_selected=len(selected),target=30)
                    print('SCREEN',len(inspected),'selected',len(selected),flush=True)
                    if len(selected)==30:break
            if len(selected)!=30:raise RuntimeError(f'Only {len(selected)} eligible C0 splines in frozen source pool')
            save(ROOT/'cohort.json',{'frozen_at':time.time(),'protocol_sha256':sha(ROOT/'protocol.json'),
                'task_ids':selected,'screened_task_ids':inspected,'baseline_alpha':1.,'baseline_tau_rad':.3,
                'all_nominal_c_star_zero':True,'selected_before_grid':True,
                'geometry_hashes':{tid:next(x['geometry_hash'] for x in p['candidates'] if x['task_id']==tid) for tid in selected}})
        ids=read(ROOT/'cohort.json')['task_ids'];completed=0
        status('sweeping',n_selected=30,n_grid_tasks_completed=0)
        with ThreadPoolExecutor(max_workers=p['workers']) as pool:
            for tid in pool.map(lambda tid:execute(tid,'sweep'),ids):
                completed+=1;status('sweeping',n_selected=30,n_grid_tasks_completed=completed)
                print('SWEEP',completed,'/ 30',tid,flush=True)
        summarize()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','run','worker','summarize'])
    parser.add_argument('--task-id');parser.add_argument('--stage',choices=['screen','sweep']);a=parser.parse_args()
    if a.command=='prepare':prepare()
    elif a.command=='run':run()
    elif a.command=='worker':worker(a.task_id,a.stage)
    else:summarize()
