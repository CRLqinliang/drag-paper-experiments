"""Reuse audited unchanged planning clocks, measure only new graph bookkeeping.

All primary old components use one uniform source policy. Fresh full reruns are
validation data, never selectively substituted according to their runtime.
Only the original paired-success timing cohort needs graph handoff clocks.
"""
from pathlib import Path
from collections import defaultdict
import argparse
import hashlib
import importlib.util
import json
import os
import socket
import sys
import time

HERE=Path(__file__).resolve().parent
OLD=HERE.parent
ROOT=OLD.parent
PROJECT=ROOT.parents[1]
sys.path[:0]=[str(PROJECT),str(ROOT)]
os.environ.update(DRAG_RAL_ROOT=str(ROOT/'data'),DRAG_CONFIG_DIR=str(ROOT/'configs'),
                  OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.tmp')
    q.write_text(json.dumps(x,indent=2,allow_nan=True,default=lambda v:v.tolist())+'\n');q.replace(p)
def load_old():
    spec=importlib.util.spec_from_file_location('frozen_live_graph_handoff',OLD/'experiment.py')
    old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    return old
def ok(r,side):
    return any(d.get('ok') for g in (r.get(side) or {}).get('draws',[]) for d in g)
def paired(r):
    return not r.get('skip') and r.get('executed_id') not in (None,'tau0') and ok(r,'tau0') and ok(r,'winner')


def prepare():
    import numpy as np
    import torch
    from new_experiment.core.mode_index import ModeIndex,action_matrix
    from new_experiment.core.hgdp import hgdp_verify
    from new_experiment.core.verified_graph import graph_input_key
    from new_experiment.ral_v2.analytic_rerun.timing import GraspSlicePool
    if (HERE/'PREPARED.json').exists():return
    drained=read(HERE/'DRAINED.json');assert not drained['planning_outcome_changes']
    old=load_old();f=old.setup();prot=read(OLD/'protocol.json')
    from new_experiment.ral_v2.analytic_rerun.__main__ import verify_sources
    from new_experiment.ral_v2.analytic_rerun.common import campaign_manifest
    from model_binding import validate
    verify_sources(ROOT,campaign_manifest(ROOT));validate(ROOT)
    cases=[c for j in prot['jobs'].values() for c in j['cases'] if paired(c['previous'])]
    assert len(cases)==343 and len({c['key'] for c in cases})==343
    fresh={}
    for job in drained['completed_group_tickets']:
        if job=='equivalence':continue
        ticket=read(OLD/'accepted'/f'{job}.json');out=ROOT/ticket['output']
        assert sha(out/'done.json')==ticket['study_done_sha256']
        for row in read(out/'rows.json'):
            if row.get('graph_proof'):fresh[row['key']]=row
    eqticket=read(OLD/'accepted/equivalence.json');eq=read(ROOT/eqticket['output']/'equivalence.json')
    context_hashes={x['object_id']:x['context_sha256'] for x in eq['objects']}
    contexts={};records=[];counts=defaultdict(int)
    for oid in sorted({c['object_id'] for c in cases}):
        robot,cm,gmap,mi,cfg=f._robot(oid)
        context=old.context(oid,robot,gmap,cfg)
        assert hashlib.sha256(json.dumps(context,sort_keys=True).encode()).hexdigest()==context_hashes[oid]
        contexts[oid]=context;pool=None
        try:
            for case in [c for c in cases if c['object_id']==oid]:
                blob,z,pos0,rot0,cfg=old.load_case(case,f);top,tau0=f._top5(blob,z,cfg)
                selected=next(c for c in top if c['id']==case['previous']['selected_id'])
                expected_key=graph_input_key(context,selected['se2'],pos0,rot0)
                valid=drag=None;origin=None;origin_file=None
                if case['key'] in fresh:
                    row=fresh[case['key']];proof=row['graph_proof'];path=ROOT/proof['mask_file']
                    assert sha(path)==proof['mask_sha256']
                    assert proof['input_keys'][selected['id']]==expected_key
                    index=proof['candidate_ids'].index(selected['id'])-1
                    with np.load(path,allow_pickle=False) as masks:
                        valid=masks[f'top{index}_valid'].copy();drag=masks[f'top{index}_drag'].copy()
                    origin='fresh_validation_graph';origin_file=str(path.relative_to(ROOT))
                if valid is None and blob['selected_id']==selected['id']:
                    path=ROOT/case['candidate_npz'].replace('/candidates/','/trajectories/')
                    source_out=ROOT/case['candidate_json'].split('/results/')[0]
                    marker=source_out/('study_done.json' if (source_out/'study_done.json').exists() else 'done.json')
                    assert sha(path)==read(marker)['exports'][str(path.relative_to(ROOT))]
                    with np.load(path,allow_pickle=False) as masks:
                        if ('final_valid' in masks and np.array_equal(masks['final_se2'],selected['se2'])):
                            valid=masks['final_valid'].copy();drag=masks['final_drag_valid'].copy()
                            origin='original_verified_selected_graph';origin_file=str(path.relative_to(ROOT))
                if valid is None:
                    if pool is None:pool=GraspSlicePool(oid,'G20',12)
                    pool.cache_epoch+=1
                    measured=pool.map([(selected['id'],selected['se2'])],pos0,rot0,cfg)[0]
                    valid,drag=measured['valid'],measured['drag_valid']
                    origin='local_untimed_graph_reconstruction'
                # Every graph, including reused files, gets an independent DP check.
                result=hgdp_verify(torch.as_tensor(valid),torch.as_tensor(drag),ModeIndex(20,8),
                     lambda rg,sw:action_matrix(ModeIndex(20,8),rg,sw,dtype=torch.float64),
                     mu_rg=cfg.mu_rg,mu_sw=cfg.mu_sw,lambda_rg=cfg.lambda_rg,lambda_sw=cfg.lambda_sw,
                     stay_only=False,compute_path_width=False)
                assert result.hard_pass and old.same_score(result.c_star,selected['c'])
                assert old.same_score(result.j_shgdp,selected['j'])
                path=HERE/'inputs'/f'{case["object_id"]}_{case["task_id"]}_{case["seed"]}.npz'
                path.parent.mkdir(exist_ok=True)
                np.savez_compressed(path,se2=selected['se2'],pos0=pos0,rot0=rot0,valid=valid,drag=drag)
                records.append(dict(key=case['key'],object_id=oid,file=str(path.relative_to(HERE)),
                    sha256=sha(path),input_key=expected_key,c_star=float(result.c_star),j_hgdp=float(result.j_shgdp),
                    source=origin,source_file=origin_file,source_sha256=None if origin_file is None else sha(ROOT/origin_file)))
                counts[origin]+=1
                save(HERE/'preparation_status.json',dict(completed=len(records),total=343,object_id=oid,sources=dict(counts)))
        finally:
            if pool is not None:pool.close()
        del robot,cm,gmap
        print('PREPARED',oid,len(records),dict(counts),flush=True)
    save(HERE/'contexts.json',contexts)
    (HERE/'desktop_baseline_v2.json').write_bytes((OLD/'desktop_baseline_v2.json').read_bytes())
    from new_experiment.core import verified_graph
    contract=dict(version='uniform_original_component_reuse_with_fresh_exact_graph_bookkeeping_v3',
        original_protocol_sha256=sha(OLD/'protocol.json'),source_rows_sha256=prot['frozen_old_rows_sha256'],
        source_clock_policy='Use all original clean same-SSH optimization and downstream motion clocks uniformly. Fresh full reruns are validation only.',
        fresh_validation_rows=drained['completed_timing_rows'],fresh_validation_planning_changes=0,
        timing_pair_count=343,displayed_pair_count=340,original_full_cohort=1260,
        primary_numerical_cohort_unchanged=True,original_object_equal_weighting_unchanged=True,
        contexts_sha256=sha(HERE/'contexts.json'),script_sha256=sha(Path(__file__)),
        helper_sha256=sha(Path(verified_graph.__file__)),records=records,
        fresh_measurements=['immutable retention of the already verified selected graph','exact-input graph handoff'],
        formula='T_total_star = original measured T_opt + new retention + original measured T_plan_without_revalidation + new handoff + original T_exec',
        offline_preparation_not_a_new_optimization_or_planning_experiment=True,
        new_model_binding_sha256=prot['model_binding_sha256'],mask_sources=dict(counts))
    save(HERE/'PREPARED.json',contract)


def clock():
    import numpy as np
    from new_experiment.core.verified_graph import VerifiedGraph
    import subprocess
    UNIT='drag-fig7-graph-handoff-clock-20261128.service'
    assert socket.gethostname()=='WRS-A6000'
    spec=importlib.util.spec_from_file_location('original_clock_monitor',ROOT/'resource_recheck_20261128/driver_v3.py')
    support=importlib.util.module_from_spec(spec);spec.loader.exec_module(support)
    support.HERE=HERE;support.UNIT=UNIT
    monitor=support.Monitor();contract=read(HERE/'PREPARED.json')
    assert sha(OLD/'protocol.json')==contract['original_protocol_sha256']
    assert sha(ROOT/'model_binding.json')==contract['new_model_binding_sha256']
    assert sha(Path(__file__))==contract['script_sha256']
    from new_experiment.core import verified_graph
    assert sha(Path(verified_graph.__file__))==contract['helper_sha256']
    assert sha(HERE/'contexts.json')==contract['contexts_sha256']
    contexts=read(HERE/'contexts.json');quiet=0
    while quiet<3:
        observation=monitor.sample();others=support.active_other_units()
        quiet=quiet+1 if observation['clean'] and not others and observation['sampling_interval_s'] else 0
        save(HERE/'clock_status.json',dict(phase='waiting_for_quiet_host',other_units=others,resource=observation))
        time.sleep(5)
    rows=[];dirty=[]
    for i,record in enumerate(contract['records']):
        p=HERE/record['file'];assert sha(p)==record['sha256']
        with np.load(p,allow_pickle=False) as z:arrays={k:z[k] for k in z.files}
        context=contexts[record['object_id']]
        t=time.perf_counter()
        graph=VerifiedGraph.capture(context,arrays['se2'],arrays['pos0'],arrays['rot0'],
                  arrays['valid'],arrays['drag'],record['c_star'],record['j_hgdp'],True)
        retained_s=time.perf_counter()-t
        assert graph.input_key==record['input_key']
        t=time.perf_counter();got=graph.require(context,arrays['se2'],arrays['pos0'],arrays['rot0'])
        handoff_s=time.perf_counter()-t
        assert got is graph
        rows.append(dict(key=record['key'],retention_s=retained_s,handoff_s=handoff_s))
        if i%20==0:
            observation=monitor.sample()
            if not observation['clean']:dirty.append(observation)
            save(HERE/'clock_status.json',dict(phase='measuring',completed=len(rows),total=343,resource=observation))
    observation=monitor.sample()
    if not observation['clean']:dirty.append(observation)
    save(HERE/'bookkeeping_clocks.json',rows)
    save(HERE/'resource_audit.json',dict(clean=not dirty,dirty_samples=dirty))
    if dirty:raise RuntimeError('Bookkeeping clocks overlap external computation, preserve and repeat')
    save(HERE/'CLOCK_COMPLETE.json',dict(hostname=socket.gethostname(),prepared_sha256=sha(HERE/'PREPARED.json'),
         clocks_sha256=sha(HERE/'bookkeeping_clocks.json'),resource_audit_sha256=sha(HERE/'resource_audit.json'),
         records=len(rows),clean=True))
    print('MEASURED',len(rows),'exact graph handoffs',flush=True)


def review():
    import numpy as np
    contract=read(HERE/'PREPARED.json');done=read(HERE/'CLOCK_COMPLETE.json')
    assert done['prepared_sha256']==sha(HERE/'PREPARED.json')
    assert done['clocks_sha256']==sha(HERE/'bookkeeping_clocks.json')
    assert done['resource_audit_sha256']==sha(HERE/'resource_audit.json') and done['clean']
    original=OLD/'frozen_previous_rows.jsonl';assert sha(original)==contract['source_rows_sha256']
    clocks={x['key']:x for x in read(HERE/'bookkeeping_clocks.json')}
    allrows=[json.loads(s) for s in original.read_text().splitlines() if s.strip()]
    measured=[]
    for old in allrows:
        if not paired(old):continue
        clock=clocks[old['key']]
        row=dict(old,original_downstream_revalidation_s=old['downstream_verification_s'],
             t_opt=old['t_opt']+clock['retention_s'],downstream_verification_s=clock['handoff_s'],
             graph_retention_s=clock['retention_s'],graph_handoff_s=clock['handoff_s'],
             clock_policy='uniform_original_clean_components_plus_fresh_bookkeeping',
             unchanged_planning_clocks_reused=True)
        measured.append(row)
    assert len(measured)==343 and len(clocks)==343
    target=HERE/'paired_time_rows.jsonl';target.write_text(''.join(json.dumps(x)+'\n' for x in measured))
    spec=importlib.util.spec_from_file_location('original_fig7_plot',PROJECT/'paper/imgs_program/task_time_c.py')
    plot=importlib.util.module_from_spec(spec);spec.loader.exec_module(plot)
    plot.DATA_C=target;bars=plot._bar_stats();plot.DATA_C=original;outcomes=plot._outcome_stats()
    groups={}
    for key,s in bars.items():
        subset=[r for r in measured if (plot._bin(r['tau0_c']),plot._bin(r['executed_c']))==key]
        groups['->'.join(key)]=dict(n_task_seed_rows=s['n_trial'],n_objects=s['n_obj'],
             n_tasks=len({(r['object_id'],r['task_id']) for r in subset}),
             mean_components_s=s['mean'].tolist(),baseline_total_s=float(sum(s['mean'][:2])),
             optimized_total_s=float(sum(s['mean'][2:])))
    bottom=plot._bottom_panel(bars,outcomes);plot.OUT=HERE/'fig7_component_reuse_review.pdf'
    plot._compose(PROJECT/'paper/updates/20261128_recheck_final/fig7_top.pdf',bottom)
    import subprocess
    subprocess.run(['pdftoppm','-scale-to','1800','-png','-singlefile',str(plot.OUT),str(HERE/'fig7_component_reuse_review')],check=True)
    save(HERE/'results.json',dict(policy=contract['source_clock_policy'],groups=groups,outcomes=outcomes,
        retention_mean_s=float(np.mean([r['retention_s'] for r in clocks.values()])),
        handoff_mean_s=float(np.mean([r['handoff_s'] for r in clocks.values()])),
        all_343_existing_pairs_retained=True,no_new_independent_tasks_added=True,
        limitation='C2->C1 still has one independent task, so no across-task statistical claim.'))
    save(HERE/'REVIEW_READY.json',dict(prepared_sha256=sha(HERE/'PREPARED.json'),
        exports={p.name:sha(p) for p in [target,HERE/'results.json',plot.OUT,HERE/'fig7_component_reuse_review.png']},
        manuscript_unchanged=True))
    print(json.dumps(groups,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['prepare','clock','review'])
    args=parser.parse_args();globals()[args.mode]()
