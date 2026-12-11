"""Freeze every existing Fig7 case before the new measurements begin."""
from pathlib import Path
import hashlib
import json
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PROJECT=ROOT.parents[1]
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2)+'\n')


def main():
    target=HERE/'protocol.json'
    if target.exists():raise RuntimeError('Protocol is already frozen')
    manifest=read(ROOT/'manifest.json')
    previous=PROJECT/'paper/updates/20261128_recheck_final/fig7_effective_rows.jsonl'
    effective=[json.loads(s) for s in previous.read_text().splitlines() if s.strip()]
    by={r['key']:r for r in effective};assert len(by)==1260
    sources={};source_tickets={}
    for oid in manifest['objects']:
        ticket=ROOT/f'resource_recheck_20261128/accepted/timing_{oid}_refinement.json'
        if ticket.exists():
            d=read(ticket);source=ROOT/d['output']/'timing_rows.json'
            assert sha(ROOT/d['output']/'study_done.json')==d['study_done_sha256']
            expected=read(ROOT/d['output']/'study_done.json')['exports'][str(source.relative_to(ROOT))]
            assert sha(source)==expected
        else:
            source=ROOT/f'artifacts/timing_{oid}_refinement/timing_rows.json'
            assert sha(source)==read(source.parent/'done.json')['exports'][str(source.relative_to(ROOT))]
        source_tickets[str(source.relative_to(ROOT))]=sha(source)
        sources[oid]={(r['task_id'],r['seed']):r for r in read(source) if r['method']=='cma_j_esdp'}
        assert len(sources[oid])==180
    original_jobs=read(ROOT/'jobs.json');jobs={};audit_cases=[]
    for jid,job in original_jobs.items():
        if job['stage']!='fig7':continue
        old=read(ROOT/job['output']/'rows.json');cases=[]
        for r in old:
            row=by[r['key']];oid=row['object_id'];clock=sources[oid][row['task_id'],row['seed']]
            cj=ROOT/clock['candidate_json'];cn=cj.with_suffix('.npz')
            bank=ROOT/f'data/{oid}/paired_straight_bank_v1/{row["task_id"]}.npz'
            assert cj.exists() and cn.exists() and bank.exists()
            case=dict(key=row['key'],object_id=oid,task_id=row['task_id'],seed=row['seed'],
                candidate_json=str(cj.relative_to(ROOT)),candidate_npz=str(cn.relative_to(ROOT)),
                bank_npz=str(bank.relative_to(ROOT)),proposal_s=clock['proposal_s'],previous=row,
                inputs={str(p.relative_to(ROOT)):sha(p) for p in [cj,cn,bank]})
            if not row.get('skip'):
                assert clock['ks_selected_id']['3']==row['selected_id']
                assert clock['proposal_s']==row['optimization_preverification_s']
            cases.append(case)
        assert len(cases)==15
        jobs[jid]=dict(cases=cases,original_job=job,
                       original_done_sha256=sha(ROOT/job['output']/'done.json'))
    assert len(jobs)==84 and sum(len(j['cases']) for j in jobs.values())==1260
    all_cases=[c for j in jobs.values() for c in j['cases']]
    for oid in manifest['objects']:
        # Input C2 only, never a time or successful optimization outcome.
        eligible=[c for c in all_cases if c['object_id']==oid and not c['previous'].get('skip')]
        c2=[c for c in eligible if c['previous']['tau0_c']==2]
        audit_cases.append(sorted(c2 or eligible,key=lambda c:(c['task_id'],c['seed']))[0])
    files=['new_experiment/core/verified_graph.py',
           'new_experiment/tests/test_verified_graph.py',
           str((HERE/'experiment.py').relative_to(PROJECT)),
           str((HERE/'driver.py').relative_to(PROJECT)),
           str((HERE/'sync.py').relative_to(PROJECT)),
           str((HERE/'prepare.py').relative_to(PROJECT))]
    files+=list(manifest['code_sha256'])
    files+=[str((ROOT/n).relative_to(PROJECT)) for n in ['wall_scene.py','model_binding.py',
            'native_memory_policy.py','resource_recheck_20261128/driver_v3.py',
            'resource_recheck_20261128/desktop_baseline_v2.json']]
    files=list(dict.fromkeys(files))
    order=sorted(jobs)
    # Scheduling priority only: every frozen case will run, without replacement.
    pilot=next(k for k,j in jobs.items() if any(c['object_id']=='bottle' and
        c['task_id']=='bf652420aebe0ed1' for c in j['cases']))
    order.remove(pilot);order.insert(0,pilot)
    protocol=dict(version='fig7_live_graph_handoff_v1',created_at=time.time(),hostname='WRS-A6000',
        manifest_sha256=sha(ROOT/'manifest.json'),model_binding_sha256=sha(ROOT/'model_binding.json'),
        wall_policy_sha256=sha(ROOT/'downstream_wall_amendment.json'),
        execution_files={p:sha(PROJECT/p) for p in files},
        scientific_files=manifest['code_sha256'],asset_context=manifest['asset_sha256'],
        frozen_old_rows_sha256=sha(previous),source_clocks=source_tickets,
        audit_cases=audit_cases,jobs=jobs,order=['equivalence']+order,
        invariant=dict(all_original_1260_cases=True,ks=3,seeds=[0,1,2],workers=10,
            draws=3,max_attempts_per_draw=10,pool_cap=40,all_wall=True,
            geometry_models_seeds_budgets_unchanged=True,dense_and_release_checks_unchanged=True,
            ssh_exclusive_measurement=True,deadline=None,automatic_stop_enabled=False),
        measurement=dict(proposals='Frozen original new-EBM geometries and same-host audited proposal clock, explicitly reused.',
            T_opt='Reused proposal clock + fresh once-only live Top3 verification, retention and selection.',
            T_plan='Fresh original motion planner, plus measured exact-input graph handoff on optimized side.',
            tau0_graph='Shared initial graph check excluded from both methods as before.',
            proof='Seven independently constructed factory contexts and 28 graphs must agree bitwise before any timing job.',
            summary='Every original row included, no outcome-based replacement. Planning outcome changes reported.'))
    save(target,protocol)
    baseline=ROOT/'resource_recheck_20261128/desktop_baseline_v2.json'
    (HERE/'desktop_baseline_v2.json').write_bytes(baseline.read_bytes())
    (HERE/'frozen_previous_rows.jsonl').write_bytes(previous.read_bytes())
    print('Frozen',len(jobs),'groups,1260 cases; first timed group',pilot,'protocol',sha(target))


if __name__=='__main__':main()
