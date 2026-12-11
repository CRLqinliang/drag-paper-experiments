import copy
import importlib.util
from pathlib import Path
import json
import time

import deadline_control as control
import deadline_protocol as protocol
import bounded_worker


def job(stage, **kw):
    return dict(id='x', stage=stage, args={}, host='local', exclusive=False,
                cpu=1, gpu=0, memory_gb=2, priority=1, seconds=1, **kw)


def setup_control(tmp_path, monkeypatch, phase='calibrate'):
    (tmp_path/'deadline_policy.json').write_text(json.dumps({'enabled':True,
        'deadline_epoch':time.time()+1000}))
    (tmp_path/'deadline_schedule.json').write_text(json.dumps({'phase':phase}))
    monkeypatch.setattr(control,'ROOT',tmp_path)


def test_new_timing_platform_does_not_mutate_frozen_manifest():
    original={'manifest_hash':'frozen','timing':{'host':'local','workers':10}}
    before=copy.deepcopy(original)
    updated=protocol.platform_manifest(original)
    assert original==before
    assert updated['timing']['host']=='a6000'
    assert updated['timing']['workers']==10
    assert updated['manifest_hash']=='frozen'


def test_calibration_drains_only_ssh_and_keeps_local_work(tmp_path,monkeypatch):
    setup_control(tmp_path,monkeypatch)
    work=job('optimize')
    timed=job('timing');timed['id']=control.FIRST_TIMING
    assert not control.capacity(work,'a6000',[])
    assert control.capacity(work,'local',[])
    assert control.capacity(timed,'a6000',[])


def test_timing_phase_reserves_ssh(tmp_path,monkeypatch):
    setup_control(tmp_path,monkeypatch,'ssh_timing')
    assert control.placement(job('timing'),'a6000')
    assert not control.placement(job('fig7'),'local')
    assert not control.capacity(job('optimize'),'a6000',[])
    assert control.capacity(job('expand'),'local',[])


def test_budgets_and_dependency_dictionaries_unchanged(tmp_path,monkeypatch):
    setup_control(tmp_path,monkeypatch)
    work=job('optimize');work['args']={'method':'cma_j_esdp','start':0,'end':5}
    work['deps']=['frozen','model'];before=copy.deepcopy(work)
    control.sort_key(work);control.capacity(work,'local',[]);control.placement(work,'local')
    assert work==before


def test_deadline_blocks_all_new_jobs(tmp_path,monkeypatch):
    setup_control(tmp_path,monkeypatch)
    (tmp_path/'deadline_policy.json').write_text(json.dumps({'enabled':True,'deadline_epoch':time.time()-1}))
    assert not control.capacity(job('optimize'),'local',[])
    assert not control.capacity(job('timing'),'a6000',[])


def test_user_can_cancel_stop_without_changing_platform_provenance(tmp_path,monkeypatch):
    setup_control(tmp_path,monkeypatch,'ssh_timing')
    (tmp_path/'deadline_policy.json').write_text(json.dumps({'enabled':True,'deadline_epoch':time.time()-1}))
    original=(tmp_path/'deadline_policy.json').read_bytes()
    (tmp_path/'runtime_control.json').write_text(json.dumps({'automatic_stop_enabled':False}))
    assert not control.expired()
    assert control.capacity(job('expand'),'local',[])
    cmd=bounded_worker.command(tmp_path,{'job':job('timing')},['--root',str(tmp_path)],123)
    assert not any(s.startswith('--property=RuntimeMaxSec=') for s in cmd)
    assert '--property=MemoryMax=24G' in cmd
    assert '--property=MemorySwapMax=1G' in cmd
    assert (tmp_path/'deadline_policy.json').read_bytes()==original


def test_expansion_capacity_grows_when_heavy_workers_finish(tmp_path,monkeypatch):
    setup_control(tmp_path,monkeypatch,'ssh_timing')
    heavy=job('optimize');heavy['args']={'method':'cma_hard'}
    curves=[job('expand') for _ in range(6)]
    assert not control.capacity(job('expand'),'local',curves+[heavy,heavy])
    assert control.capacity(job('expand'),'local',curves)
    soft=job('optimize');soft['args']={'method':'cma_j_esdp'}
    assert control.sort_key(soft)<control.sort_key(heavy)<control.sort_key(job('expand'))


def test_all_deadline_workers_have_group_timeout_and_memory_scope(tmp_path):
    (tmp_path/'deadline_policy.json').write_text(json.dumps({'enabled':True,'deadline_epoch':time.time()+1000}))
    for stage in ('optimize','expand','timing','fig7','downstream'):
        cmd=bounded_worker.command(tmp_path,{'job':job(stage)},['--root',str(tmp_path)],123)
        assert any(s.startswith('--property=RuntimeMaxSec=') for s in cmd)
        assert '--property=KillMode=control-group' in cmd
        assert '--property=MemorySwapMax=1G' in cmd
        if stage=='optimize':assert '--property=MemoryMax=30G' in cmd


def test_real_scheduler_keeps_ssh_measurements_exclusive(tmp_path,monkeypatch):
    setup_control(tmp_path,monkeypatch,'ssh_timing')
    path=Path(__file__).with_name('deadline_scheduler.py')
    spec=importlib.util.spec_from_file_location('deadline_scheduler_test',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    host={'cpu':25,'gpu':2,'memory_gb':96,'vram_gb':43,'ranking_limit':18}
    timed=job('timing');timed.update(exclusive=True,cpu=11,gpu=1,memory_gb=8)
    other=job('expand')
    assert module.can_place(timed,'a6000',host,[])
    assert not module.can_place(timed,'a6000',host,[other])
    assert not module.can_place(other,'a6000',host,[timed])


def test_ssh_released_only_after_all_timed_jobs(tmp_path,monkeypatch):
    setup_control(tmp_path,monkeypatch,'ssh_timing')
    jobs={'t':job('timing'),'f':job('fig7'),'o':job('optimize')}
    control.release_ssh_when_timing_complete(tmp_path,jobs,{'t':{}})
    assert control.phase()=='ssh_timing'
    control.release_ssh_when_timing_complete(tmp_path,jobs,{'t':{},'f':{}})
    assert control.phase()=='throughput'


def test_fig7_recovery_checks_one_original_shard_before_releasing_queue(tmp_path,monkeypatch):
    setup_control(tmp_path,monkeypatch,'fig7_recovery')
    (tmp_path/'fig7_recovery.json').write_text(json.dumps({'pilot_job':'pilot'}))
    pilot=job('fig7');pilot['id']='pilot'
    other=job('fig7');other['id']='other'
    assert control.capacity(pilot,'a6000',[])
    assert not control.capacity(other,'a6000',[])
    assert control.capacity(job('expand'),'local',[])
    jobs={'pilot':pilot,'other':other}
    control.release_ssh_when_timing_complete(tmp_path,jobs,{})
    assert control.phase()=='fig7_recovery'
    control.release_ssh_when_timing_complete(tmp_path,jobs,{'pilot':{}})
    assert control.phase()=='ssh_timing'


def test_original_fig7_stage_reads_array_and_preserves_frozen_cases(tmp_path,monkeypatch):
    """Exercise the unchanged Fig.7 assembly, replacing only costly planning."""
    import sys
    import types
    from new_experiment.ral_v2.analytic_rerun import studies
    from new_experiment.ral_v2.analytic_rerun.common import save, read
    import new_experiment.ral_v2 as package
    setup_control(tmp_path,monkeypatch,'fig7_recovery')
    save(tmp_path/'deadline_policy.json',{'enabled':True,'timing_hostname':'test-host',
        'deadline_epoch':time.time()+1000})
    (tmp_path/'deadline_protocol.py').write_bytes(Path(protocol.__file__).read_bytes())
    monkeypatch.setattr(protocol.socket,'gethostname',lambda:'test-host')
    fake=types.ModuleType('new_experiment.ral_v2.run_fig7_cd')
    fake._init_worker=lambda oid:None
    monkeypatch.setitem(sys.modules,fake.__name__,fake)
    monkeypatch.setattr(package,'run_fig7_cd',fake,raising=False)
    # Keep the process-local patch isolated from subsequent tests.
    monkeypatch.setattr(studies,'rows',studies.rows)
    base=tmp_path/'artifacts/timing_bottle_refinement/results'
    base.mkdir(parents=True)
    save(tmp_path/'data/bottle/paired_cohorts.json',{'refinement_test':['a','b']})
    proposals=[dict(task_id=t,seed=s,method=m,proposal_runtime_s=1,
        shortlist_runtime_s=2,preverification_runtime_s=3)
        for t in ('a','b') for s in (0,1,2) for m in ('cma_j_esdp','cma_hard')]
    (base/'trials.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in proposals))
    save(base.parent/'timing_rows.json',[
        dict(task_id=r['task_id'],seed=r['seed'],method=r['method'],ks_runtime={'3':99})
        for r in proposals])
    seen=[]
    def run_object(oid,seed,ctx):
        assert fake.KS==3 and fake.WORKERS==10
        records=[r for r in fake._rows(oid) if r['seed']==seed]
        assert all(r['optimization_runtime_s']==99 for r in records)
        seen.extend((r['task_id'],r['seed']) for r in records)
        with fake.OUT.open('a') as stream:
            for r in records:stream.write(json.dumps(r)+'\n')
        return True
    fake.run_object=run_object
    protocol.install(tmp_path,job('fig7'))
    out=tmp_path/'fig7';out.mkdir()
    studies.fig7(tmp_path,{},dict(object_id='bottle',start=1,end=5),out)
    expected={('a',1),('a',2),('b',0),('b',1)}
    assert set(seen)==expected
    assert {(r['task_id'],r['seed']) for r in read(out/'rows.json')}==expected


def test_fig7_saved_zero_release_prefilter_is_audited_once_without_planning():
    from types import SimpleNamespace
    records=[];planned=[]
    source=[dict(task_id='zero',seed=0,initial_c_star=0,initial_hard_pass=True),
            dict(task_id='positive',seed=0,initial_c_star=2),
            dict(task_id='zero',seed=1,initial_c_star=0)]
    module=SimpleNamespace(KS=3,_rows=lambda oid:source,
        _done=lambda:{r['key'] for r in records},_write=records.append)
    def original(oid,seed,ctx):
        planned.extend(r['task_id'] for r in module._rows(oid)
                       if int(r['seed'])==seed and float(r.get('initial_c_star',1))>0)
        return True
    module.run_object=original
    protocol.install_fig7_skip_audit(module)
    assert module.run_object('box',0,None)
    assert module.run_object('box',0,None)
    assert planned==['positive','positive']
    assert len(records)==1
    assert records[0]['key']=='box:zero:0'
    assert records[0]['skip']=='initial_c_star_not_positive'
    assert records[0]['initial_c_star']==0
    assert records[0]['downstream_planning_performed'] is False
