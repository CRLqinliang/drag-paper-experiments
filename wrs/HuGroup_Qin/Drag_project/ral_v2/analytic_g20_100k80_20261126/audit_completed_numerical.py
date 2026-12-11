"""Audit completed numerical results locally while SSH runs exclusive timings."""
from pathlib import Path
import time
from collections import Counter
from new_experiment.ral_v2.analytic_rerun.common import read,save,sha,digest,rows,METHODS
from new_experiment.ral_v2.analytic_rerun.__main__ import verify_sources
from model_binding import validate
from run_v3 import fingerprint,is_surrogate_search

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'numerical_completion_audit'
started=time.time()
m=read(ROOT/'manifest.json');jobs=read(ROOT/'jobs.json')
assert digest(jobs)==m['jobs_hash']
verify_sources(ROOT,m)
validate(ROOT)
policy_sha=sha(ROOT/'model_binding.json')
done={k:read(ROOT/j['output']/'done.json') for k,j in jobs.items()
      if j['stage'] not in ('timing','fig7','summary') and (ROOT/j['output']/'done.json').exists()}
expected={k for k,j in jobs.items() if j['stage'] not in ('timing','fig7','summary')}
assert set(done)==expected,'Numerical completion is missing a required job'
exports={};audit_jobs=[]
for key,record in done.items():
    job=jobs[key]
    fp=fingerprint(m,job,{d:done[d]['result_hash'] for d in job['deps']})
    assert record['fingerprint']==fp,key
    assert record['result_hash']==digest(record['exports']),key
    for rel,h in record['exports'].items():
        assert rel not in exports or exports[rel]==h,'Conflicting export hashes: '+rel
        exports[rel]=h
    if is_surrogate_search(job) or job['stage'] in ('ranking','downstream'):
        path=ROOT/job['output']/'new_ebm_audit.json';audit=read(path)
        assert audit['policy_sha256']==policy_sha,key
        assert audit['old_model_fallback_allowed'] is False,key
        assert str(path.relative_to(ROOT)) in record['exports'],key
        audit_jobs.append(key)
save(OUT/'progress.json',{'phase':'verifying_unique_export_bytes','started_at':started,
    'jobs':len(done),'unique_exports':len(exports),'new_model_audits_checked':len(audit_jobs)})
checked=0
for rel,h in exports.items():
    assert (ROOT/rel).is_file() and sha(ROOT/rel)==h,'Missing or changed export: '+rel
    checked+=1
    if checked%1000==0:
        save(OUT/'progress.json',{'phase':'verifying_unique_export_bytes','started_at':started,
             'checked':checked,'total':len(exports),'updated_at':time.time()})
trial_count=0;classifications={}
for oid in m['objects']:
    cohort=read(ROOT/'data'/oid/'paired_cohorts.json')
    a0={r['task_id'] for r in rows(ROOT/'data'/oid/'paired_audit_v1/tasks.jsonl') if r['g20_witness_stratum']=='c0'}
    classifications[oid]={}
    for kind in ('refinement','repair'):
        records=rows(ROOT/'data'/oid/'results'/f"RAL_paired_{m['campaign']}_G20_{kind}"/'trials.jsonl')
        wanted={(tid,method,seed) for tid in cohort[kind+'_test'] for method in METHODS for seed in (0,1,2)}
        assert len(records)==len(wanted) and {(r['task_id'],r['method'],r['seed']) for r in records}==wanted
        assert len(set(cohort[kind+'_test'])&a0)==30
        trial_count+=len(records)
        by_task={}
        for r in records:
            values=[r['initial_c_star'],r['initial_hard_pass']]
            assert r['task_id'] not in by_task or by_task[r['task_id']]==values
            by_task[r['task_id']]=values
        classifications[oid][kind]={tid:{'initial_c_star':v[0],'initial_hard_pass':v[1]}
            for tid,v in by_task.items() if (kind=='refinement' and (not v[1] or not v[0]>0))
            or (kind=='repair' and v[1])}
assert trial_count==15120
save(OUT/'COMPLETE.json',{'completed_at':time.time(),'elapsed_s':time.time()-started,
    'scope':'Completed numerical DAG only. Timings, Fig7, final campaign completion still pending.',
    'jobs_verified':len(done),'unique_export_hashes_verified':len(exports),
    'done_fingerprints_verified':True,'result_hashes_verified':True,'frozen_sources_verified':True,
    'all_14_new_checkpoints_verified':True,'new_model_audits_checked':len(audit_jobs),
    'model_binding_sha256':policy_sha,'task_method_seed_trials_verified':trial_count,
    'cohorts_and_A0_denominators_unchanged':True,'initial_spline_classification_exceptions':classifications,
    'stages':dict(Counter(jobs[k]['stage'] for k in done))})
print('PASS completed numerical audit:',len(done),'jobs,',len(exports),'unique export hashes,',len(audit_jobs),'new model audits,',trial_count,'trials',flush=True)
