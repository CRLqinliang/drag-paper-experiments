"""Remeasure ESDP with new models, retaining identical independent HGDP timings."""
from copy import deepcopy
from new_experiment.ral_v2.analytic_rerun.common import read,save,sha

def install(root,job):
    if job['stage']!='timing':return
    from new_experiment.ral_v2.analytic_rerun import studies,protocol
    from timing_sampling import effective_selection
    original=studies.timing
    samples=protocol.timing_samples
    protocol.timing_samples=lambda *args,**kwargs:[r for r in samples(*args,**kwargs) if r['method']=='cma_j_esdp']
    def timing(root,manifest,args,out):
        target=out/'timing_rows.json'
        if target.exists():
            save(target,[r for r in read(target) if r['method']=='cma_j_esdp'])
        exports=original(root,manifest,args,out)
        source=root/'baseline_timing'/f"{args['object_id']}_{args['kind']}.json"
        old=read(source)
        selected=effective_selection(root,manifest,args['object_id'],args['kind'],read(root/'timing_sampling_amendment.json'))
        expected={(s['task_id'],s['seed']) for s in selected if s['method']=='cma_hard'}
        hard=[deepcopy(r) for r in old if r['method']=='cma_hard']
        assert len(hard)==30 and {(r['task_id'],r['seed']) for r in hard}==expected
        for row in hard:
            assert row['workers']==10 and row['host']=='a6000' and row['env']=='optimization_wall'
            assert row['measurement']=='exclusive_single_host_end_to_end_v2'
            assert row['platform_policy_sha256']==sha(root/'deadline_policy.json')
            row['reused_model_independent_timing']=True
            row['reuse_source']=str(source.relative_to(root));row['reuse_source_sha256']=sha(source)
            row['timing_curve_sample']=True
            row['original_candidate_json']=row['candidate_json']
            row['candidate_json']=f"baseline_timing/candidate_inputs/{args['object_id']}/{args['kind']}/{row['task_id']}/cma_hard_seed{row['seed']}.json"
        fresh=read(target)
        assert all(r['method']=='cma_j_esdp' for r in fresh)
        save(target,fresh+hard)
        p=read(out/'timing_protocol.json');p.update(hgdp_timing_reused=True,
            hgdp_reuse_source_sha256=sha(source),new_ebm_esdp_trials=len(fresh),
            reused_hgdp_trials=len(hard),same_tasks_and_seeds=True)
        save(out/'timing_protocol.json',p)
        return exports
    studies.timing=timing
