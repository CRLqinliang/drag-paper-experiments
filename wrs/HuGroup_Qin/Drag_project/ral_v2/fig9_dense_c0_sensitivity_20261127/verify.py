"""Audit selection, dense witnesses and 750 graph costs without the graph DP."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import math
import subprocess
import sys
import time
import numpy as np
import run as study
from new_experiment.ral_v2.analytic_rerun.common import read, save, sha, digest, activate

ROOT=Path(__file__).resolve().parent


def minimum_releases(v,d,t):
    active=v[:-1]&v[1:]&(d<=t)
    if not active.any(axis=1).all():return None
    unreachable=len(active)+1
    cost=np.where(active[0],0,unreachable)
    for row in active[1:]:cost=np.where(row,np.minimum(cost,int(cost.min())+1),unreachable)
    return int(cost.min())


def replay(tid):
    p=study.check_protocol();activate(study.PARENT)
    from native_memory_policy import configure
    configure()
    from new_experiment.ral_v2.analytic_rerun.steps import geometry_env
    from data_collection.feasiblegrasp4drag_family_aware import object_hits_environment
    robot,obj,gmap,_,_,_=geometry_env('bottle','G20')
    with np.load(ROOT/'screen'/tid/'witness.npz') as z:
        q,pos,rot=z['q'],z['pos'],z['rot'];gid,fam=int(z['grasp_id']),int(z['branch_id'])
    grasp=gmap[gid]
    for i,(qq,pp,rr) in enumerate(zip(q,pos,rot)):
        obj.pos,obj.rotmat=pp.copy(),rr.copy()
        robot.goto_given_conf(jnt_values=qq,ee_values=grasp.ee_values)
        assert not object_hits_environment(robot,obj),(tid,i,'object-environment')
        assert not robot.end_effector.is_mesh_collided(cmodel_list=[obj]),(tid,i,'gripper-object')
        assert not robot.is_collided(obstacle_list=[obj]),(tid,i,'robot collision')
    metrics,_=study.witness_metrics(robot,grasp,pos,rot,q,fam,p['reference'])
    assert metrics['passed'],(tid,metrics)
    save(ROOT/'witness_replay'/f'{tid}.json',dict(task_id=tid,passed=True,n_samples=len(q),
        all_sample_collisions_rechecked=True,metrics=metrics,
        witness_sha256=sha(ROOT/'screen'/tid/'witness.npz'),protocol_sha256=sha(ROOT/'protocol.json')))
    print('REPLAY',tid,len(q),'clear',flush=True)


def run_replay(tid):
    out=ROOT/'witness_replay'/f'{tid}.json'
    if out.exists():
        r=read(out)
        assert r['witness_sha256']==sha(ROOT/'screen'/tid/'witness.npz')
        assert r['protocol_sha256']==sha(ROOT/'protocol.json') and r['passed']
        return tid
    log=ROOT/'witness_replay'/f'{tid}.log';log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('a') as stream:
        subprocess.run([sys.executable,str(Path(__file__)),'--replay',tid],cwd=study.PROJECT,stdout=stream,stderr=subprocess.STDOUT,check=True)
    return tid


def main():
    study.status('verifying',n_selected=30,n_grid_tasks_completed=30)
    p=study.check_protocol();c=read(ROOT/'cohort.json');s=read(ROOT/'summary.json')
    assert c['protocol_sha256']==sha(ROOT/'protocol.json')==s['protocol_sha256']
    assert s['cohort_sha256']==sha(ROOT/'cohort.json')
    assert len(c['task_ids'])==len(set(c['task_ids']))==30
    inputs={x['task_id']:x for x in p['candidates']}
    prefix=[x['task_id'] for x in p['candidates']][:len(c['screened_task_ids'])]
    assert prefix==c['screened_task_ids']
    first=[];geometries=set();endpoints=set();exports={};reused=0
    for tid in c['screened_task_ids']:
        x=inputs[tid]
        assert sha(ROOT/x['input'])==x['input_sha256']
        assert sha(Path(x['source']))==x['source_sha256']
        with np.load(ROOT/x['input']) as z:
            ep=digest([z['controls'][0].tolist(),z['controls'][-1].tolist(),z['pos0'].tolist(),z['rot0'].tolist()])
        out=ROOT/'screen'/tid
        assert study.valid_done(out,digest([sha(ROOT/'protocol.json'),x,'screen']))
        r=read(out/'reference.json')
        if r['passed'] and x['geometry_hash'] not in geometries and ep not in endpoints:
            first.append(tid);geometries.add(x['geometry_hash']);endpoints.add(ep)
    assert first[:30]==c['task_ids'],'Dense-only first-pass admission order changed'
    rs=read(ROOT/'all_rows.json');assert len(rs)==750
    checks=0;total_reference_samples=0
    for tid in c['task_ids']:
        x=inputs[tid];r=read(ROOT/'screen'/tid/'reference.json')
        with np.load(ROOT/x['input']) as z:ctrl=z['controls']
        params,expected_se2,bounds=study.reference_grid(ctrl,p['reference'])
        with np.load(ROOT/'screen'/tid/'witness.npz') as z:
            assert np.array_equal(z['s'],params)
            assert np.allclose(z['se2'],expected_se2,atol=1e-13,rtol=0)
            assert np.max(np.abs((z['q'][::2]-z['coarse_q']+np.pi)%(2*np.pi)-np.pi))<1e-6
            assert len(z['q'])==2*len(z['coarse_q'])-1
            assert np.max(np.abs((np.diff(z['q'],axis=0)+np.pi)%(2*np.pi)-np.pi))<=.05+1e-12
            total_reference_samples+=len(z['q'])
        assert bounds['coarse_xy_arc_bound']<=.001+1e-15
        assert bounds['coarse_yaw_arc_bound']<=.005+1e-15
        assert bounds==r['bounds'] and r['coarse_metrics']['passed'] and r['fine_metrics']['passed']
        for stage in ('screen','sweep'):
            out=ROOT/stage/tid
            assert study.valid_done(out,digest([sha(ROOT/'protocol.json'),x,stage]))
            for rel,h in read(out/'done.json')['exports'].items():exports[str((out/rel).relative_to(ROOT))]=h
        audit=read(ROOT/'sweep'/tid/'reuse_audit.json')
        assert audit['cohort_sha256']==sha(ROOT/'cohort.json') and audit['no_graph_used_for_admission']
        for old in audit['reused_masks']:
            assert sha(Path(old['source']))==old['sha256']
            assert sha(Path(old['source']).parent/'done.json')==old['source_done_sha256']
            reused+=1
        for alpha in p['alpha']:
            with np.load(ROOT/'sweep'/tid/f'alpha_{alpha:g}.npz') as z:
                for deg in p['tau_deg']:
                    value=minimum_releases(z['valid'],z['edge_joint_distance'],math.radians(deg))
                    row=[r for r in rs if r['task_id']==tid and r['alpha']==alpha and r['tau_joint_deg']==deg]
                    assert len(row)==1 and row[0]['c_star']==value,(tid,alpha,deg)
                    checks+=1
    for g in s['grid']:
        cell=[r for r in rs if r['alpha']==g['alpha'] and r['tau_joint_deg']==g['tau_joint_deg']]
        assert len(cell)==30 and {r['task_id'] for r in cell}==set(c['task_ids'])
        assert g['R0']==sum(r['c_star']==0 for r in cell)/30
        finite=[r['c_star'] for r in cell if r['c_star'] is not None]
        assert g['graph_invalid_count']==30-len(finite)
        assert g['mean_c_star']==(float(np.mean(finite)) if finite else None)
    with ThreadPoolExecutor(max_workers=p['workers']) as pool:
        for i,tid in enumerate(pool.map(run_replay,c['task_ids']),1):
            study.status('verifying',n_selected=30,n_grid_tasks_completed=30,n_witnesses_replayed=i)
    output=dict(verified_at=time.time(),n_tasks=30,n_settings=25,independent_min_plus_checks=checks,
        reference_witness_samples_replayed=total_reference_samples,all_sample_collisions_rechecked=True,
        dense_only_first_30_verified=True,default_graph_not_an_admission_criterion=True,
        nested_reference_grids_verified=True,fixed_denominators_verified=True,reused_alpha_masks=reused,
        export_hashes_verified=len(exports),protocol_sha256=sha(ROOT/'protocol.json'),
        summary_sha256=sha(ROOT/'summary.json'),verifier_sha256=sha(Path(__file__)))
    save(ROOT/'VERIFIED.json',output)
    study.status('verified',n_selected=30,n_grid_tasks_completed=30,n_evaluations=750,n_witnesses_replayed=30)
    print('PASS',output,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--replay');a=parser.parse_args()
    if a.replay:replay(a.replay)
    else:main()
