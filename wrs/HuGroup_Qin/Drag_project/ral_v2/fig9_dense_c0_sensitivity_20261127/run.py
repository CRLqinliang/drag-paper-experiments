"""Fig.9: admit by a fixed dense drag witness, never by the tested graph."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from pathlib import Path
import argparse
import importlib.util
import math
import shutil
import subprocess
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
PARENT = ROOT.parent / 'analytic_g20_100k80_20261126'
PREVIOUS = ROOT.parent / 'fig9_c0_sensitivity_20261127'
sys.path.insert(0, str(PARENT))
from new_experiment.ral_v2.analytic_rerun.common import read, save, savez, sha, digest, locked, activate


def status(phase, **kw):
    save(ROOT/'status.json', dict(updated_at=time.time(), phase=phase, **kw))


def prepare():
    if (ROOT/'protocol.json').exists():
        return check_protocol()
    old = read(PREVIOUS/'protocol.json')
    candidates = []
    for x in old['candidates']:
        assert sha(PREVIOUS/x['input']) == x['input_sha256']
        dest = ROOT/x['input']
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(PREVIOUS/x['input'], dest)
        candidates.append(x)
    p = {k:v for k,v in old.items() if k not in ('baseline','execution_recovery','runner_sha256','sampling','version','candidates')}
    p.update(version='fig9_dense_reference_v1', candidates=candidates,
        authorization='User requested independent dense-drag C0 admission and authorized starting on the local machine.',
        previous_protocol_sha256=sha(PREVIOUS/'protocol.json'), previous_root=str(PREVIOUS),
        sampling='Preserve the pre-existing 202-candidate order and eight-control splines. Admit the first 30 unique curves/endpoints with a same-grasp, same-regular-branch drag witness on BOTH nested reference grids. No nominal or swept graph criterion. Freeze the cohort before assembling any sensitivity results.',
        reference={'coarse_step_xy_m':.001,'coarse_step_yaw_rad':.005,'fine_factor':2,
            'fixed_joint_step_rad':.05,'fk_position_tolerance_m':1e-5,'fk_rotation_tolerance_rad':1e-4,
            'curve':'Uniform-clamped cubic coefficients with yaw unwrapped exactly as the production resampler. Evaluate the original spline directly, not interpolation of graph waypoints.',
            'grid':'Uniform parameter grid bounded by the convex hull of spline derivative coefficients. Fine grid inserts every coarse midpoint. No 300-waypoint cap.',
            'criterion':'Same FPS20 grasp and analytic branch at every sample, collision-free IK, joint limits including the unwrapped witness, fixed joint-step bound and FK residuals. No release graph/DP and no EBM used for admission.'},
        sweep_reuse='After dense-only cohort freeze, reuse an old alpha mask only when its input, protocol, producing done and every export hash agree. Re-evaluate missing alphas using the unchanged canonical graph routine.',
        reference_code_sha256={name:sha(PROJECT/name) for name in [
            'new_experiment/core/release_planner.py','experiment/trajectory_cache/bspline_paths.py',
            'experiment/pipelines/core/shared.py']},
        previous_runner_sha256=sha(PREVIOUS/'run.py'), runner_sha256=sha(Path(__file__)))
    save(ROOT/'protocol.json', p)
    save(ROOT/'amendment.json', {'created_at':time.time(),'previous_results_preserved':str(PREVIOUS),
        'reason':'Default-graph C0 admission guarantees the default answer and is not an independent reference.',
        'main_campaign_modified':False,'ssh_used':False,'gpu_used':False,
        'protocol_sha256':sha(ROOT/'protocol.json')})
    status('prepared', candidates=len(candidates))
    return p


def check_protocol():
    p=read(ROOT/'protocol.json')
    assert p['runner_sha256']==sha(Path(__file__))
    assert p['previous_runner_sha256']==sha(PREVIOUS/'run.py')
    assert p['previous_protocol_sha256']==sha(PREVIOUS/'protocol.json')
    assert p['parent_manifest_sha256']==sha(PARENT/'manifest.json')
    assert p['grasp_manifest_sha256']==sha(PARENT/'data/bottle/grasp_manifest.json')
    assert p['native_memory_policy_sha256']==sha(PARENT/'native_memory_policy.py')
    for name,h in {**p['code_sha256'], **p['reference_code_sha256']}.items():
        assert sha(PROJECT/name)==h,name
    return p


def reference_grid(ctrl, ref):
    from scipy.interpolate import BSpline
    from experiment.trajectory_cache.bspline_paths import _clamped_knots
    coefficients=np.asarray(ctrl,float).copy()
    coefficients[:,2]=np.unwrap(coefficients[:,2])
    spline=BSpline(_clamped_knots(len(ctrl),3),coefficients,3,extrapolate=False)
    d=spline.derivative().c
    xy_bound=float(np.max(np.linalg.norm(d[:,:2],axis=1)))
    yaw_bound=float(np.max(np.abs(d[:,2])))
    intervals=max(20, math.ceil(xy_bound/ref['coarse_step_xy_m']), math.ceil(yaw_bound/ref['coarse_step_yaw_rad']))
    s=np.linspace(0,1,2*intervals+1)
    se2=spline(s)
    se2[:,2]=(se2[:,2]+np.pi)%(2*np.pi)-np.pi
    bounds={'coarse_intervals':intervals,'derivative_xy_bound':xy_bound,'derivative_yaw_bound':yaw_bound,
        'coarse_xy_arc_bound':xy_bound/intervals,'coarse_yaw_arc_bound':yaw_bound/intervals,
        'fine_xy_arc_bound':xy_bound/(2*intervals),'fine_yaw_arc_bound':yaw_bound/(2*intervals)}
    return s,se2,bounds


def witness_metrics(robot, grasp, pos, rot, q, family, ref):
    from experiment.ik_branch import branch_ids_from_q
    from scipy.spatial.transform import Rotation
    wrapped_steps=(np.diff(q,axis=0)+np.pi)%(2*np.pi)-np.pi
    unwrapped=np.vstack([q[0],q[0]+np.cumsum(wrapped_steps,axis=0)])
    limits=np.asarray(robot.jnt_ranges,float)
    within=bool(np.all(unwrapped>=limits[:,0]-1e-8) and np.all(unwrapped<=limits[:,1]+1e-8))
    position_error=0.;rotation_error=0.
    for pp,rr,qq in zip(pos,rot,q):
        actual_p,actual_r=robot.fk(jnt_values=qq,update=False)
        target_p=pp+rr@grasp.ac_pos
        target_r=rr@grasp.ac_rotmat
        position_error=max(position_error,float(np.linalg.norm(actual_p-target_p)))
        # Exported float32 rotations are not exactly orthogonal. Project the
        # relative matrix to SO(3) before measuring its geodesic angle.
        angle=Rotation.from_matrix(actual_r.T@target_r).magnitude()
        rotation_error=max(rotation_error,float(angle))
    max_step=float(np.max(np.abs(wrapped_steps)))
    regular=bool(np.all(branch_ids_from_q(q)==family))
    ok=within and regular and max_step<=ref['fixed_joint_step_rad']+1e-12 and position_error<=ref['fk_position_tolerance_m'] and rotation_error<=ref['fk_rotation_tolerance_rad']
    return {'passed':bool(ok),'joint_limits_passed':within,'same_regular_branch':regular,
        'max_joint_step_rad':max_step,'max_fk_position_error_m':position_error,
        'max_fk_rotation_error_rad':rotation_error},unwrapped


def dense_reference(ctrl,pos0,rot0,p,out):
    import torch
    from experiment.pipelines.core.shared import real_pose_seq_from_se2_torch
    from experiment.ik_branch import branch_ids_from_q
    from data_collection.feasiblegrasp4drag_family_aware import collect_branches_at_pose
    from new_experiment.core.release_planner import check_dense_drag_segment
    from new_experiment.ral_v2.analytic_rerun.steps import geometry_env
    ref=p['reference']
    s,se2,bounds=reference_grid(ctrl,ref)
    pos,rot=real_pose_seq_from_se2_torch(torch.as_tensor(se2,dtype=torch.float64),torch.as_tensor(pos0,dtype=torch.float64),torch.as_tensor(rot0,dtype=torch.float64))
    pos,rot=pos.numpy(),rot.numpy()
    coarse_pos,coarse_rot=pos[::2],rot[::2]
    robot,obj,gmap,mi,rcfg,_=geometry_env('bottle','G20')
    attempts=[]
    for gid,grasp in sorted(gmap.items()):
        q0=collect_branches_at_pose(robot,grasp,pos[0],rot[0],obj)
        ids=branch_ids_from_q(q0)
        paths={}
        for fam in sorted(set(ids[ids>=0].tolist())):
            roots=q0[ids==fam]
            # A regular analytic slot must denote a unique torus root.
            if len(roots)>1:
                assert np.max(np.abs((roots-roots[0]+np.pi)%(2*np.pi)-np.pi))<1e-6
            paths[int(fam)]=[roots[0].copy()]
        for i in range(1,len(coarse_pos)):
            if not paths:break
            qs=collect_branches_at_pose(robot,grasp,coarse_pos[i],coarse_rot[i],obj)
            labels=branch_ids_from_q(qs)
            for fam in list(paths):
                choices=qs[labels==fam]
                if not len(choices):
                    attempts.append({'grasp_id':gid,'branch':fam,'failure':'coarse_no_root','sample':i})
                    del paths[fam]
                    continue
                distances=np.max(np.abs((choices-paths[fam][-1]+np.pi)%(2*np.pi)-np.pi),axis=1)
                nearest=int(np.argmin(distances))
                if distances[nearest]>ref['fixed_joint_step_rad']:
                    attempts.append({'grasp_id':gid,'branch':fam,'failure':'coarse_joint_step','sample':i})
                    del paths[fam]
                else:paths[fam].append(choices[nearest].copy())
            if i%100==0:
                save(out/'progress.json',dict(updated_at=time.time(),grasp_id=gid,coarse_sample=i,coarse_samples=len(coarse_pos)))
        for fam,coarse in sorted(paths.items()):
            coarse=np.asarray(coarse,float)
            cm,cu=witness_metrics(robot,grasp,coarse_pos,coarse_rot,coarse,fam,ref)
            if not cm['passed']:
                attempts.append({'grasp_id':gid,'branch':fam,'failure':'coarse_metrics','metrics':cm})
                continue
            dense=check_dense_drag_segment(robot,obj,grasp,pos,rot,coarse[0],tau_joint=ref['fixed_joint_step_rad'],family_joints=rcfg.family_joints)
            if not dense['success']:
                attempts.append({'grasp_id':gid,'branch':fam,'failure':dense['failure_type']})
                continue
            fine=np.asarray(dense['jv_list'],float)
            fm,fu=witness_metrics(robot,grasp,pos,rot,fine,fam,ref)
            agreement=float(np.max(np.abs((fine[::2]-coarse+np.pi)%(2*np.pi)-np.pi)))
            if not fm['passed'] or agreement>1e-6:
                attempts.append({'grasp_id':gid,'branch':fam,'failure':'fine_metrics','metrics':fm,'nested_agreement':agreement})
                continue
            savez(out/'witness.npz',s=s,se2=se2,pos=pos,rot=rot,q=fine,q_unwrapped=fu,
                coarse_q=coarse,coarse_q_unwrapped=cu,grasp_id=np.array(gid),branch_id=np.array(fam))
            return {'passed':True,'grasp_id':gid,'branch_id':fam,'fine_samples':len(s),
                'coarse_samples':len(s[::2]),'coarse_metrics':cm,'fine_metrics':fm,
                'nested_joint_agreement_rad':agreement,'bounds':bounds,'failed_attempts':attempts}
    return {'passed':False,'fine_samples':len(s),'coarse_samples':len(s[::2]),'bounds':bounds,'failed_attempts':attempts}


def previous_module():
    spec=importlib.util.spec_from_file_location('previous_fig9',PREVIOUS/'run.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def valid_done(out,fp):
    if not (out/'done.json').exists():return False
    d=read(out/'done.json')
    assert d['input_fingerprint']==fp
    for rel,h in d['exports'].items():assert sha(out/rel)==h,str(out/rel)
    return True


def worker(tid,stage):
    p=check_protocol();activate(PARENT)
    from native_memory_policy import configure
    configure()
    x=next(x for x in p['candidates'] if x['task_id']==tid)
    assert sha(ROOT/x['input'])==x['input_sha256']
    out=ROOT/stage/tid;out.mkdir(parents=True,exist_ok=True)
    fp=digest([sha(ROOT/'protocol.json'),x,stage])
    with locked(out/'worker.lock',blocking=False):
        if valid_done(out,fp):return
        started=time.time()
        with np.load(ROOT/x['input']) as z:ctrl,pos0,rot0=z['controls'],z['pos0'],z['rot0']
        if stage=='screen':
            result=dense_reference(ctrl,pos0,rot0,p,out)
            save(out/'reference.json',dict(task_id=tid,**result))
        else:
            c=read(ROOT/'cohort.json');assert tid in c['task_ids']
            from new_experiment.ral_v2.supplement_connectivity import graph_metrics
            old=previous_module();result=[];reused=[];checked=[]
            for alpha in p['alpha']:
                source=PREVIOUS/('screen' if alpha==1 else 'sweep')/tid
                path=source/f'alpha_{alpha:g}.npz'
                if path.exists() and (source/'done.json').exists():
                    d=read(source/'done.json');oldstage='screen' if alpha==1 else 'sweep'
                    assert d['input_fingerprint']==digest([sha(PREVIOUS/'protocol.json'),x,oldstage])
                    for rel,h in d['exports'].items():assert sha(source/rel)==h
                    assert sha(PREVIOUS/x['input'])==x['input_sha256']
                    shutil.copy2(path,out/path.name)
                    reused.append({'alpha':alpha,'source':str(path),'sha256':sha(path),'source_done_sha256':sha(source/'done.json')})
                else:
                    _,_,cc=old.hard_masks(ctrl,pos0,rot0,alpha,p,out)
                    checked.extend(cc)
                with np.load(out/f'alpha_{alpha:g}.npz') as z:v,d=z['valid'],z['edge_joint_distance']
                for tau in p['tau_deg']:
                    result.append(dict(task_id=tid,alpha=alpha,tau_joint_deg=tau,**graph_metrics(v,d<=math.radians(tau))))
            save(out/'rows.json',result)
            save(out/'reuse_audit.json',{'reused_masks':reused,'new_direct_finite_threshold_checks':len(checked)*3,'new_direct_checks':checked,
                'cohort_sha256':sha(ROOT/'cohort.json'),'no_graph_used_for_admission':True})
        exports={f.name:sha(f) for f in sorted(out.iterdir()) if f.is_file() and f.name not in ('done.json','stdout.log','worker.lock','progress.json')}
        save(out/'done.json',{'task_id':tid,'stage':stage,'input_fingerprint':fp,'elapsed_s':time.time()-started,'exports':exports,'result_hash':digest(exports)})
        print(stage,tid,'done',round(time.time()-started,1),flush=True)


def execute(tid,stage):
    out=ROOT/stage/tid;out.mkdir(parents=True,exist_ok=True)
    with (out/'stdout.log').open('a') as stream:
        subprocess.run([sys.executable,str(Path(__file__)),'worker','--task-id',tid,'--stage',stage],cwd=PROJECT,stdout=stream,stderr=subprocess.STDOUT,check=True)
    return tid


def summarize():
    p=check_protocol();c=read(ROOT/'cohort.json');rs=[]
    for tid in c['task_ids']:
        x=next(x for x in p['candidates'] if x['task_id']==tid)
        for stage in ('screen','sweep'):
            assert valid_done(ROOT/stage/tid,digest([sha(ROOT/'protocol.json'),x,stage]))
        assert read(ROOT/'screen'/tid/'reference.json')['passed']
        rs.extend(read(ROOT/'sweep'/tid/'rows.json'))
    assert len(rs)==750
    grid=[]
    for tau in p['tau_deg']:
        for alpha in p['alpha']:
            cell=[r for r in rs if r['alpha']==alpha and r['tau_joint_deg']==tau]
            assert len(cell)==30 and {r['task_id'] for r in cell}==set(c['task_ids'])
            finite=[r['c_star'] for r in cell if r['c_star'] is not None and math.isfinite(r['c_star'])]
            grid.append(dict(alpha=alpha,tau_joint_deg=tau,n=30,R0=sum(r['c_star']==0 for r in cell)/30,
                graph_validity=len(finite)/30,mean_c_star=float(np.mean(finite)) if finite else None,
                graph_invalid_count=30-len(finite),release_count_distribution=dict(Counter(str(r['c_star']) for r in cell))))
    save(ROOT/'all_rows.json',rs)
    save(ROOT/'summary.json',dict(protocol_sha256=sha(ROOT/'protocol.json'),cohort_sha256=sha(ROOT/'cohort.json'),
        n_tasks=30,n_settings=25,n_evaluations=750,grid=grid,dense_reference_all_passed=True,
        nominal_graph_not_used_for_admission=True))
    exports={name:sha(ROOT/name) for name in ('protocol.json','cohort.json','all_rows.json','summary.json')}
    save(ROOT/'COMPLETE.json',dict(completed_at=time.time(),n_tasks=30,n_evaluations=750,exports=exports,dense_reference_all_passed=True))
    status('complete',n_selected=30,n_grid_tasks_completed=30,n_evaluations=750)


def run():
    with locked(ROOT/'coordinator.lock',blocking=False):
        p=prepare()
        if not (ROOT/'cohort.json').exists():
            selected=[];inspected=[];geometry=set();endpoints=set()
            ids=[x['task_id'] for x in p['candidates']]
            with ThreadPoolExecutor(max_workers=p['workers']) as pool:
                for start in range(0,len(ids),p['workers']):
                    group=ids[start:start+p['workers']]
                    list(pool.map(lambda tid:execute(tid,'screen'),group))
                    for tid in group:
                        x=next(x for x in p['candidates'] if x['task_id']==tid)
                        with np.load(ROOT/x['input']) as z:
                            ep=digest([z['controls'][0].tolist(),z['controls'][-1].tolist(),z['pos0'].tolist(),z['rot0'].tolist()])
                        r=read(ROOT/'screen'/tid/'reference.json');inspected.append(tid)
                        if r['passed'] and x['geometry_hash'] not in geometry and ep not in endpoints and len(selected)<30:
                            selected.append(tid);geometry.add(x['geometry_hash']);endpoints.add(ep)
                    status('dense_screening',n_screened=len(inspected),n_selected=len(selected),target=30)
                    print('SCREEN',len(inspected),'accepted',len(selected),flush=True)
                    if len(selected)==30:break
            if len(selected)!=30:raise RuntimeError(f'Only {len(selected)} dense-qualified curves in the frozen pool')
            save(ROOT/'cohort.json',dict(frozen_at=time.time(),protocol_sha256=sha(ROOT/'protocol.json'),
                task_ids=selected,screened_task_ids=inspected,selection='First 30 dense-reference passes only. No nominal graph criterion.',
                geometry_hashes={tid:next(x['geometry_hash'] for x in p['candidates'] if x['task_id']==tid) for tid in selected}))
        ids=read(ROOT/'cohort.json')['task_ids'];completed=0
        status('sweeping',n_selected=30,n_grid_tasks_completed=0)
        with ThreadPoolExecutor(max_workers=p['workers']) as pool:
            for tid in pool.map(lambda tid:execute(tid,'sweep'),ids):
                completed+=1;status('sweeping',n_selected=30,n_grid_tasks_completed=completed)
                print('SWEEP',completed,tid,flush=True)
        summarize()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','run','worker','summarize'])
    parser.add_argument('--task-id');parser.add_argument('--stage',choices=['screen','sweep']);a=parser.parse_args()
    if a.command=='prepare':prepare()
    elif a.command=='run':run()
    elif a.command=='worker':worker(a.task_id,a.stage)
    else:summarize()
