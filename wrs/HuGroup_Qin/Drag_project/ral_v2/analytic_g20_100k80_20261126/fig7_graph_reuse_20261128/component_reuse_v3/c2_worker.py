"""Fresh K3 optimization and paired downstream planning for one frozen C2 task.

Runs only on the authorized SSH host. Graphs pass directly from the actual
Top3 check to the original dense-drag/release planner. Initial preparation is
common to both methods, as in the original experiment. No outcomes select
the cohort and no original campaign output is overwritten.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import os
import socket
import sys
import time
import zlib

HERE=Path(__file__).resolve().parent
OLD=HERE.parent
ROOT=OLD.parent
PROJECT=ROOT.parents[1]
COHORT=HERE/'c2_supplement'
sys.path[:0]=[str(ROOT),str(PROJECT)]
os.environ.update(DRAG_RAL_ROOT=str(ROOT/'data'),DRAG_CONFIG_DIR=str(ROOT/'configs'),
    DRAG_CMA_SEED_ZERO='20261124',ANYTIME_WORKERS='10',OMP_NUM_THREADS='1',
    OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',MPLBACKEND='Agg')

def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.tmp')
    q.write_text(json.dumps(x,indent=2,allow_nan=True)+'\n');q.replace(p)


def main(oid,tid,out):
    import numpy as np
    import torch
    spec=importlib.util.spec_from_file_location('c2_live_graph_handoff',OLD/'experiment.py')
    old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old);f=old.setup()
    from new_experiment.ral_v2 import refinement_run as rr
    from new_experiment.ral_v2.analytic_rerun.__main__ import verify_sources
    from new_experiment.ral_v2.analytic_rerun.common import campaign_manifest
    from new_experiment.core.verified_graph import VerifiedGraph
    from new_experiment.core.mode_index import action_matrix
    from model_binding import install
    from isolated_provenance import install as provenance
    verify_sources(ROOT,campaign_manifest(ROOT));provenance(ROOT)
    assert socket.gethostname()==read(ROOT/'deadline_policy.json')['timing_hostname']
    ready=read(COHORT/'READY.json')
    assert sha(COHORT/'INPUTS.json')==ready['inputs_sha256']
    assert sha(COHORT/'cohorts.json')==ready['cohorts_sha256']
    record=next(r for r in ready['frozen_accepted_records'][oid] if r['task_id']==tid)
    assert sha(ROOT/record['input'])==record['sha256']
    assert sha(ROOT/record['graph_npz'])==record['graph_sha256']
    out.mkdir(parents=True,exist_ok=False)
    audit=install(ROOT,dict(stage='c2_supplement',args=dict(object_id=oid),
        output=str(out.relative_to(ROOT))))
    with np.load(ROOT/record['graph_npz'],allow_pickle=False) as z:
        frozen={k:z[k].copy() for k in z.files}
    raw=ROOT/record['input']
    with np.load(raw,allow_pickle=False) as z:
        pos0,rot0=z['pos0'].copy(),z['rot0'].copy()
    rr.SHORTLIST_K=3
    rcfg=f._rcfg(oid)
    template_robot,template_cm,template_grasps,_,template_cfg=f._robot(oid)
    ctx_plan=old.context(oid,template_robot,template_grasps,template_cfg)
    del template_robot,template_cm,template_grasps
    original_trial=rr.run_trial
    original_save=rr._save_trial_artifacts
    runtime_context={}
    planning_rows=[]

    def run_trial(env,prepared,method,seed):
        assert method=='cma_j_esdp' and int(seed) in (0,1,2)
        assert prepared['h0'].hard_pass and prepared['c_star0']==2
        assert np.array_equal(prepared['tau0'].se2,frozen['initial_se2'])
        assert np.array_equal(prepared['inputs0'].valid.numpy(),frozen['valid'])
        assert np.array_equal(prepared['inputs0'].drag_valid.numpy(),frozen['drag'])
        # Objective-only fields (reference spline/scales) may differ. Every
        # hard-graph parameter must match the fixed oracle/planning config.
        for key in ('tau_joint','mu_rg','mu_sw','lambda_rg','lambda_sw'):
            assert getattr(prepared['rcfg'],key)==getattr(rcfg,key),key
        ctx=old.context(oid,env['robot'],env['grasp_by_id'],rcfg)
        assert ctx==ctx_plan,'Actual verifier and planner scene/context differ'
        runtime_context.update(ctx=ctx,initial=prepared['inputs0'])
        return original_trial(env,prepared,method,seed)

    def save_trial(path,split,eid,method,seed,trial):
        assert eid==tid
        # A fresh parent robot/planner for each task-seed, matching Fig7.
        robot,planner,cm,gmap,mi,planner_cfg=f._load_parent(oid)
        assert old.context(oid,robot,gmap,planner_cfg)==ctx_plan
        ctx=runtime_context['ctx'];h0=trial['h0'];h=trial['hres']
        a0=runtime_context['initial'];a1=trial['final_inputs']
        initial=VerifiedGraph.capture(ctx,trial['initial_se2'],pos0,rot0,
            a0.valid.numpy(),a0.drag_valid.numpy(),h0.c_star,h0.j_shgdp,h0.hard_pass)
        # Charge actual immutable retention to the optimized method once.
        t=time.perf_counter()
        selected=VerifiedGraph.capture(ctx,trial['final_se2'],pos0,rot0,
            a1.valid.numpy(),a1.drag_valid.numpy(),h.c_star,h.j_shgdp,h.hard_pass)
        retention_s=time.perf_counter()-t
        trial['runtime']+=retention_s
        trial['hard_runtime_s']+=retention_s
        in_stratum=trial['selected_id']!='tau0' and float(h.c_star)==1.
        tau_plan=None
        winner=None;fallback=False;handoff_s=0.;executed_id='tau0';executed_c=2.
        if in_stratum:
            # The supplementary question is specifically C2->C1 timing.
            # Freeze this semantic stratum before either plan is attempted.
            # Other transitions retain optimization data, without unnecessary
            # release planning or any claim about their planning outcomes.
            rng=np.random.default_rng(zlib.adler32(f'{oid}:{tid}:{seed}'.encode()) & 0xffffffff)
            cost=action_matrix(mi,planner_cfg.mu_rg,planner_cfg.mu_sw).cpu().numpy()
            graph=initial.require(ctx_plan,trial['initial_se2'],pos0,rot0)
            pos,rot=f._poses(trial['initial_se2'],pos0,rot0)
            tau_plan=f._plan_graph(robot,planner,cm,gmap,mi,pos,rot,float(planner_cfg.tau_joint),
                graph.valid,graph.drag,cost,rng,reuse=False)
            t=time.perf_counter()
            graph=selected.require(ctx_plan,trial['final_se2'],pos0,rot0)
            handoff_s=time.perf_counter()-t
            pos,rot=f._poses(trial['final_se2'],pos0,rot0)
            winner=f._plan_graph(robot,planner,cm,gmap,mi,pos,rot,float(planner_cfg.tau_joint),
                graph.valid,graph.drag,cost,rng,reuse=graph.c_star==0)
            if f._draws_ok(winner['draws']):
                executed_id=trial['selected_id'];executed_c=float(h.c_star)
            else:fallback=True
        graph_file=out/f'graph_seed{seed}.npz'
        np.savez_compressed(graph_file,initial_se2=trial['initial_se2'],final_se2=trial['final_se2'],
            pos0=pos0,rot0=rot0,tau0_valid=initial.valid,tau0_drag=initial.drag,
            selected_valid=selected.valid,selected_drag=selected.drag)
        row=dict(key=f'{oid}:{tid}:{seed}',object_id=oid,task_id=tid,seed=int(seed),ks=3,
            skip=None if in_stratum else 'outside_prespecified_C2_to_C1_timing_stratum',
            planning_performed=in_stratum,timing_admission='selected_Cstar_1_before_either_plan',
            tau0_c=2.,tau0_c_saved=2.,tau0_j=float(h0.j_shgdp),
            selected_id=trial['selected_id'],selected_c=float(h.c_star),executed_id=executed_id,
            executed_c=executed_c,fallback=fallback,tau0=tau_plan,winner=winner,
            t_opt=float(trial['runtime']),optimization_preverification_s=float(trial['preverification_runtime_s']),
            downstream_verification_s=handoff_s,graph_retention_s=retention_s,
            graph_recomputed_downstream=False,graph_context_sha256=hashlib.sha256(
                json.dumps(ctx,sort_keys=True).encode()).hexdigest(),
            tau0_graph_input_key=initial.input_key,selected_graph_input_key=selected.input_key,
            graph_file=str(graph_file.relative_to(ROOT)),graph_sha256=sha(graph_file),
            measurement_hostname=socket.gethostname(),new_ebm_policy_sha256=audit['policy_sha256'],
            cohort_ready_sha256=sha(COHORT/'READY.json'))
        planning_rows.append(row)
        save(out/'planning_rows.json',planning_rows)
        with (out/'planning_rows.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')
        save(out/'progress.json',dict(completed=len(planning_rows),total=3,last_key=row['key'],
            initial_c=2,selected_c=row['selected_c'],updated_at=time.time()))
        print('PAIRED',row['key'],'C2->',h.c_star,'fresh Topt',round(trial['runtime'],4),
              'winner_ok',winner is not None and f._draws_ok(winner['draws']),flush=True)
        return original_save(path,split,eid,method,seed,trial)

    rr.run_trial=run_trial;rr._save_trial_artifacts=save_trial
    # Keep canonical split schema while giving supplementary tasks their own
    # explicit cohort identity. Original cohort files remain untouched.
    cohort=read(ROOT/f'data/{oid}/paired_cohorts.json')
    cohort['supplement_c2']=[tid]
    cohort['split_hash']=hashlib.sha256((sha(COHORT/'READY.json')+oid).encode()).hexdigest()
    cohort_path=out/'cohort.json';save(cohort_path,cohort)
    rr.run_object(oid,methods=['cma_j_esdp'],out_dir=out/'optimization',
        bank_dir=raw.parent,cohorts_path=cohort_path,task_ids=[tid],task_cohort_key='supplement_c2',
        grasp_subset='G20',n_seeds=3,hard_cap=3,parallel_shortlist=True,cold_timing=True,
        verification_parallelism='grasp_slice',lambda_opt=.25,alpha_e_opt=32.,resume=False)
    assert {r['seed'] for r in planning_rows}=={0,1,2} and len(planning_rows)==3
    exports={str(p.relative_to(ROOT)):sha(p) for p in out.rglob('*') if p.is_file()}
    save(out/'done.json',dict(object_id=oid,task_id=tid,n_trials=3,all_fresh=True,
        sources='original frozen code/config + explicit supplementary cohort and graph handoff',
        cohort_ready_sha256=sha(COHORT/'READY.json'),worker_sha256=sha(Path(__file__)),
        exports=exports,finished_at=time.time()))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--object',required=True)
    ap.add_argument('--task',required=True);ap.add_argument('--out',required=True)
    a=ap.parse_args();main(a.object,a.task,Path(a.out))
