"""Local new-EBM alpha sweep on the exact current, frozen ranking pools."""
from concurrent.futures import ProcessPoolExecutor, as_completed, wait, FIRST_COMPLETED
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
import argparse
import math
import multiprocessing
import os
import shutil
import subprocess
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parents[1]
PARENT=ROOT.parent/'analytic_g20_100k80_20261126'
sys.path.insert(0,str(PARENT))
from new_experiment.ral_v2.analytic_rerun.common import read, save, savez, sha, digest, locked, activate


def status(phase,**kw):save(ROOT/'status.json',dict(updated_at=time.time(),phase=phase,**kw))


def prepare():
    if (ROOT/'protocol.json').exists():return protocol()
    m=read(PARENT/'manifest.json');binding=read(PARENT/'model_binding.json')
    from model_binding import validate
    validate(PARENT)
    jobs=read(PARENT/'jobs.json');jobs=list(jobs.values()) if isinstance(jobs,dict) else jobs
    tasks=[]
    for job in sorted((j for j in jobs if j['stage']=='ranking'),key=lambda j:j['id']):
        oid=job['args']['object_id'];task=job['args']['task'];source=PARENT/'inputs'/oid/'ranking'/f"{task['task_id']}.npz"
        out=PARENT/job['output'];d=read(out/'done.json')
        for name in ('rows.json','new_ebm_audit.json'):
            path=out/name;assert sha(path)==d['exports'][str(path.relative_to(PARENT))]
        audit=read(out/'new_ebm_audit.json');assert audit['policy_sha256']==sha(PARENT/'model_binding.json')
        hard=read(out/'rows.json')
        assert len(hard)==31 and [r['candidate_hash'] for r in hard]==task['candidate_hashes']
        inp=ROOT/'inputs'/oid/f"{task['task_id']}.npz";inp.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,inp)
        target=ROOT/'hard_labels'/f"{job['id']}.json";save(target,hard)
        tasks.append(dict(job_id=job['id'],object_id=oid,task=task,input=str(inp.relative_to(ROOT)),
            input_sha256=sha(inp),source_input=str(source),source_input_sha256=sha(source),
            hard_labels=str(target.relative_to(ROOT)),hard_labels_sha256=sha(target),
            source_rows=str(out/'rows.json'),source_done_sha256=sha(out/'done.json'),
            source_audit_sha256=sha(out/'new_ebm_audit.json'),config_sha256=sha(PARENT/'configs'/f'experiment_ral_v2_{oid}.yaml'),
            grasp_manifest_sha256=sha(PARENT/'data'/oid/'grasp_manifest.json')))
    code=['new_experiment/ral_v2/e02_candidates.py','new_experiment/ral_v2/analytic_rerun/steps.py',
        'new_experiment/core/softdp.py','new_experiment/core/transition_prior.py','new_experiment/core/ebm_bridge.py',
        'new_experiment/core/ebm_cost.py','experiment/pipelines/core/family_softdp.py',
        'experiment/lib/models/family_aware_adapter.py','experiment/ik_branch.py']
    p=dict(version='new_ebm_alpha_fixed_pools_v2_exact_replay',created_at=time.time(),objects=m['objects'],
        alphas=[4.,8.,16.,32.,64.,128.,256.],reference_alpha=32.,lambda_eval=.25,
        n_tasks=len(tasks),candidates_per_task=31,n_candidate_alpha_scores=len(tasks)*31*7,
        environment='wall',grasp_subset='G20',branch_convention=m['branch_convention'],
        checkpoint_policy='Use the bound new 80-epoch FA checkpoint, embedded normalization and calibration. No old hseq margin offset, no fallback, no retuning.',
        model_binding=binding,model_binding_sha256=sha(PARENT/'model_binding.json'),
        parent_manifest_sha256=sha(PARENT/'manifest.json'),parent_manifest_hash=m['manifest_hash'],
        ranking_replay_sha256=sha(PARENT/'ranking_replay.py'),
        ranking_metadata_sha256=sha(PARENT/'historical_ranking_metadata.json'),
        runner_sha256=sha(Path(__file__)),code_sha256={x:sha(PROJECT/x) for x in code},
        study='Fixed geometry rescoring only; this is not a new CMA optimization success-rate study.',
        selection='All existing 261 ranking pools, unchanged task identities, seeds, candidates and hard oracle. No selection by new scores.',
        metrics='Within-task Spearman vs J_hgdp (infinite hard scores tied at 1e6), AP, Top10 graph-valid hit S10, Top10 best finite J_hgdp G10, and Top10 C0 hit Z10. AP/rho/G10 undefined cases remain explicit and counts are reported; S10/Z10 retain every task.',
        tie_policy='Stable ascending score, then original candidate index.',
        aggregation='Equal-object means. 5000 paired within-object task bootstrap replicates, same sampled identities for all alphas.',
        resources={'host':'local','gpu_inference_workers':1,'cpu_workers':4,'ssh_used':False,'max_pending_score_tasks':4},
        reference_reproduction={'atol':5e-5,'rtol':2e-6,'all_alpha32_candidates_checked':True},tasks=tasks)
    save(ROOT/'protocol.json',p);status('prepared',n_tasks=len(tasks))
    return p


@lru_cache(None)
def protocol():
    p=read(ROOT/'protocol.json');assert p['runner_sha256']==sha(Path(__file__))
    assert p['model_binding_sha256']==sha(PARENT/'model_binding.json')
    assert p['parent_manifest_sha256']==sha(PARENT/'manifest.json')
    assert p['ranking_replay_sha256']==sha(PARENT/'ranking_replay.py')
    assert p['ranking_metadata_sha256']==sha(PARENT/'historical_ranking_metadata.json')
    for path,h in p['code_sha256'].items():assert sha(PROJECT/path)==h,path
    return p


def task_spec(job_id):return next(x for x in protocol()['tasks'] if x['job_id']==job_id)


@lru_cache(None)
def ranking_metadata():return read(PARENT/'historical_ranking_metadata.json')


def marker_valid(out,stage,spec):
    f=out/'done.json'
    if not f.exists():return False
    d=read(f);assert d['fingerprint']==digest([sha(ROOT/'protocol.json'),stage,spec])
    for rel,h in d['exports'].items():assert sha(out/rel)==h,str(out/rel)
    return True


def finish(out,stage,spec,started):
    exports={f.name:sha(f) for f in out.iterdir() if f.is_file() and f.name not in ('done.json','worker.lock')}
    save(out/'done.json',dict(fingerprint=digest([sha(ROOT/'protocol.json'),stage,spec]),
        exports=exports,elapsed_s=time.time()-started))


def cpu_init():
    os.environ['CUDA_VISIBLE_DEVICES']=''
    import torch
    torch.set_num_threads(1)


def geometry(job_id):
    p=protocol();x=task_spec(job_id);activate(PARENT)
    from new_experiment.ral_v2.analytic_rerun.steps import config
    from ranking_replay import replay
    from new_experiment.ral_v2.objects import get_object
    out=ROOT/'geometry'/job_id;out.mkdir(parents=True,exist_ok=True)
    with locked(out/'worker.lock',blocking=False):
        if marker_valid(out,'geometry',x):return job_id
        start=time.time();assert sha(ROOT/x['input'])==x['input_sha256']
        assert sha(PARENT/'configs'/f"experiment_ral_v2_{x['object_id']}.yaml")==x['config_sha256']
        with np.load(ROOT/x['input']) as z:se2=z['se2']
        cfg=replace(config(x['object_id']),stretch_max=2.)
        metadata=ranking_metadata();oid=x['object_id'];tid=x['task']['task_id']
        recorded=metadata['objects'][oid]['tasks'][tid]
        seed=metadata.get('recovered_seeds',{}).get(oid,{}).get(tid,x['task']['seed'])
        bundle=replay(se2,cfg,object_radius=get_object(oid).object_radius,seed=seed,
            recorded=recorded,expected=x['task']['candidate_hashes'])
        assert [r['candidate_hash'] for r in bundle.meta]==x['task']['candidate_hashes']
        arrays={f'se2_{i}':a for i,a in enumerate(bundle.se2_list)}
        arrays.update({f's_{i}':a for i,a in enumerate(bundle.s_values)})
        savez(out/'curves.npz',**arrays)
        save(out/'geometry.json',dict(candidate_hashes=x['task']['candidate_hashes'],metadata=bundle.meta,
            original_input_sha256=x['input_sha256'],no_ik_or_collision_recomputed=True))
        finish(out,'geometry',x,start)
    return job_id


def independent_score(c,lam):
    """Flat-prior log sum-product, using prefix/suffix leave-one-out sums."""
    from scipy.special import logsumexp
    # c is [alpha, waypoint, mode], already length normalized.
    n=c.shape[-1];M=c.shape[-2]-2
    logp=-c[:,0]-c[:,1]-math.log(n)
    logstay=-lam/M;logrel=math.log(-math.expm1(logstay))-math.log(n-1)
    for layer in range(1,c.shape[-2]-1):
        prefix=np.logaddexp.accumulate(logp,axis=-1)
        suffix=np.logaddexp.accumulate(logp[:,::-1],axis=-1)[:,::-1]
        left=np.full_like(logp,-np.inf);right=left.copy()
        left[:,1:]=prefix[:,:-1];right[:,:-1]=suffix[:,1:]
        loo=np.logaddexp(left,right)
        logp=np.logaddexp(logstay+logp,logrel+loo-c[:,layer])-c[:,layer+1]
    return -logsumexp(logp,axis=-1)


def metrics(hard,soft):
    from scipy.stats import spearmanr
    hardj=np.asarray([r['j_shgdp'] if math.isfinite(r['j_shgdp']) else 1e6 for r in hard])
    valid=np.asarray([bool(r['hard_pass']) for r in hard]);c0=np.asarray([r['hard_pass'] and r['c_star']==0 for r in hard])
    order=np.argsort(soft,kind='stable');top=order[:10]
    rho=float(spearmanr(soft,hardj).statistic) if np.unique(hardj).size>1 and np.unique(soft).size>1 else float('nan')
    ranked=valid[order];hits=np.cumsum(ranked)
    ap=float(np.mean((hits/np.arange(1,len(hits)+1))[ranked])) if ranked.any() else float('nan')
    finite=[hard[i]['j_shgdp'] for i in top if valid[i] and math.isfinite(hard[i]['j_shgdp'])]
    return dict(rho_j=rho,ap=ap,g10=min(finite) if finite else float('nan'),s10=float(valid[top].any()),
        z10=float(c0[top].any()),n_hard_valid=int(valid.sum()),n_c0_available=int(c0.sum()),top10_indices=top.tolist())


def score_task(job_id,costs,canonical_check):
    import torch
    from new_experiment.core.softdp import two_stage_softdp_fast
    from new_experiment.core.mode_index import ModeIndex
    p=protocol();x=task_spec(job_id);out=ROOT/'scores'/job_id;out.mkdir(parents=True,exist_ok=True)
    with locked(out/'worker.lock',blocking=False):
        if marker_valid(out,'scores',x):return job_id
        start=time.time();hard=read(ROOT/x['hard_labels'])
        assert sha(ROOT/x['hard_labels'])==x['hard_labels_sha256']
        allscores=[];independent_error=0.
        for i,c in enumerate(costs):
            c=np.asarray(c,float)/c.shape[-2]
            value,_=two_stage_softdp_fast(torch.as_tensor(c),ModeIndex(20,8),.125,.125,1.)
            values=value.numpy();allscores.append(values)
            if i==0:
                oracle=independent_score(c,.25);independent_error=float(np.max(np.abs(oracle-values)))
                assert np.allclose(oracle,values,atol=1e-10,rtol=1e-11)
        matrix=np.asarray(allscores).T
        previous=np.asarray([r['j_esdp'] for r in hard]);current=matrix[p['alphas'].index(32.)]
        reproduction_error=float(np.max(np.abs(current-previous)))
        assert np.allclose(current,previous,**{k:p['reference_reproduction'][k] for k in ['atol','rtol']}),(job_id,reproduction_error)
        if canonical_check is not None:
            assert abs(current[0]-canonical_check)<1e-9,(job_id,current[0],canonical_check)
        values=[dict(alpha_e=alpha,**metrics(hard,matrix[i])) for i,alpha in enumerate(p['alphas'])]
        savez(out/'scores.npz',alphas=np.array(p['alphas']),scores=matrix)
        save(out/'metrics.json',dict(job_id=job_id,object_id=x['object_id'],task_id=x['task']['task_id'],by_alpha=values))
        save(out/'verification.json',dict(alpha32_max_error=reproduction_error,independent_dp_max_error=independent_error,
            independent_alpha_checks=7,alpha32_candidate_checks=31,canonical_scalar_check=canonical_check,
            energy_done_sha256=sha(ROOT/'energy'/job_id/'done.json'),geometry_done_sha256=sha(ROOT/'geometry'/job_id/'done.json')))
        finish(out,'scores',x,start)
    return job_id


def score_object(oid):
    import torch
    from new_experiment.core.ebm_bridge import load_calibrated_runtime,load_grasp_features,make_local_cost_fn
    from experiment.pipelines.core.family_softdp import compute_family_aware_energy_matrix
    from new_experiment.ral_v2.analytic_rerun.steps import config
    from new_experiment.common.pool_utils import make_repair_config
    from new_experiment.ral_v2.run_e02_surrogate import _soft_scores
    from new_experiment.ral_v2.objects import get_object
    p=protocol();activate(PARENT);torch.set_num_threads(1)
    assert torch.cuda.is_available(),'Local GPU unavailable; do not silently change inference device'
    torch.cuda.set_per_process_memory_fraction(.3)
    torch.backends.cuda.matmul.allow_tf32=False
    record=p['model_binding']['objects'][oid]['fa'];checkpoint=PARENT/record['checkpoint']
    assert sha(checkpoint)==record['sha256']
    cfg=config(oid);assert Path(cfg.paths.family_aware_checkpoint).resolve()==checkpoint.resolve()
    runtime,h,t=load_calibrated_runtime(str(checkpoint),torch.device('cuda'))
    assert math.isclose(h,record['h_e'],abs_tol=1e-12) and math.isclose(t,record['t_e'],abs_tol=1e-12)
    manifest=read(PARENT/'data'/oid/'grasp_manifest.json');subset=manifest['G20_indices']
    features=torch.as_tensor(load_grasp_features(str(get_object(oid).grasp_fps40_path)),dtype=torch.float32)[subset]
    gids=list(range(20));normalized=runtime.normalize_grasps_raw(features)
    alpha=torch.tensor(p['alphas'],device='cuda',dtype=torch.float32)[:,None,None]
    selected=[x for x in p['tasks'] if x['object_id']==oid]
    ctx=multiprocessing.get_context('spawn');pending=set();completed=0
    with ProcessPoolExecutor(max_workers=4,mp_context=ctx,initializer=cpu_init) as pool:
        for x in selected:
            job=x['job_id'];out=ROOT/'scores'/job
            if marker_valid(out,'scores',x):
                completed+=1;continue
            assert marker_valid(ROOT/'geometry'/job,'geometry',x)
            assert sha(PARENT/'data'/oid/'grasp_manifest.json')==x['grasp_manifest_sha256']
            with np.load(ROOT/x['input']) as z:pos0=torch.as_tensor(z['pos0'],dtype=torch.float32);rot0=torch.as_tensor(z['rot0'],dtype=torch.float32)
            with np.load(ROOT/'geometry'/job/'curves.npz') as z:curves=[z[f'se2_{i}'] for i in range(31)];s0=z['s_0']
            energy_out=ROOT/'energy'/job;energy_out.mkdir(parents=True,exist_ok=True)
            energies=[]
            if marker_valid(energy_out,'energy',x):
                with np.load(energy_out/'energies.npz') as z:energies=[z[f'E_{i}'] for i in range(31)]
            else:
                start=time.time()
                with torch.inference_mode():
                    for curve in curves:
                        se2=torch.as_tensor(curve,dtype=torch.float32)
                        E=compute_family_aware_energy_matrix(runtime,se2,list(range(len(curve))),features,gids,pos0,rot0,
                            grasps_precomputed=normalized,grasps_already_normalized=True)
                        energies.append(E.reshape(len(curve),160).cpu().numpy())
                savez(energy_out/'energies.npz',**{f'E_{i}':e for i,e in enumerate(energies)})
                save(energy_out/'model_audit.json',dict(checkpoint=str(checkpoint),checkpoint_sha256=record['sha256'],
                    h_e=h,t_e=t,normalization='embedded new checkpoint',model_binding_sha256=p['model_binding_sha256'],device=str(torch.cuda.get_device_name()),
                    no_old_hseq_margin_offset=True,geometry_done_sha256=sha(ROOT/'geometry'/job/'done.json')))
                finish(energy_out,'energy',x,start)
            with torch.inference_mode():
                costs=[]
                for e in energies:
                    eg=torch.as_tensor(e,device='cuda')
                    c=torch.nn.functional.softplus(alpha*(eg[None,:,:]-h)/t)
                    costs.append(c.to(device='cpu',dtype=torch.float64).numpy())
                canonical=None
                if completed==0:
                    fn=make_local_cost_fn(runtime,features,gids,pos0,rot0,h,t,gamma_e=32.)
                    canonical=_soft_scores(curves[0],s0,fn,__import__('new_experiment.core.mode_index',fromlist=['ModeIndex']).ModeIndex(20,8),make_repair_config(cfg))['j_esdp']
            pending.add(pool.submit(score_task,job,costs,canonical))
            if len(pending)>=p['resources']['max_pending_score_tasks']:
                done,pending=wait(pending,return_when=FIRST_COMPLETED)
                for future in done:future.result();completed+=1
            status('scoring',object_id=oid,object_tasks_completed=completed,object_tasks_total=len(selected),
                overall_tasks_completed=len(list((ROOT/'scores').glob('*/done.json'))))
            print('SCORE',oid,completed,'/',len(selected),flush=True)
        for future in as_completed(pending):future.result();completed+=1
    print('OBJECT COMPLETE',oid,completed,flush=True)


def run():
    with locked(ROOT/'coordinator.lock',blocking=False):
        p=prepare();ctx=multiprocessing.get_context('spawn')
        status('geometry',n_tasks=p['n_tasks'],completed=0)
        with ProcessPoolExecutor(max_workers=4,mp_context=ctx,initializer=cpu_init) as pool:
            futures=[pool.submit(geometry,x['job_id']) for x in p['tasks']]
            for i,future in enumerate(as_completed(futures),1):
                future.result();status('geometry',n_tasks=p['n_tasks'],completed=i)
                print('GEOMETRY',i,'/',p['n_tasks'],flush=True)
        for oid in p['objects']:
            subprocess.run([sys.executable,str(Path(__file__)),'score-object','--object-id',oid],cwd=PROJECT,check=True)
        status('scores_complete',n_tasks=p['n_tasks'])
        subprocess.run([sys.executable,str(ROOT/'report.py')],cwd=PROJECT,check=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','run','score-object']);parser.add_argument('--object-id');a=parser.parse_args()
    if a.command=='prepare':prepare()
    elif a.command=='run':run()
    else:score_object(a.object_id)
