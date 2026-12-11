import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location('parallel_scheduler', Path(__file__).with_name('parallel_scheduler.py'))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def job(stage='ranking', **kw):
    return dict({'id': 'x', 'stage': stage, 'args': {'variant': 'go'}, 'deps': [],
                 'host': 'a6000', 'cpu': 1, 'gpu': 1, 'memory_gb': 2, 'exclusive': False}, **kw)


def test_dependencies_remain_mandatory():
    jobs = {'a': job(id='a'), 'b': job(id='b', deps=['a'])}
    assert [j['id'] for j in module.ready_jobs(jobs, {}, {}, {})] == ['a']
    assert [j['id'] for j in module.ready_jobs(jobs, {'a': {}}, {}, {})] == ['b']
    assert module.ready_jobs(jobs, {}, {'a': None}, {}) == []


def test_local_gpu_only_takes_smaller_training_variant():
    assert module.placement_allowed(job('train'), 'local')
    assert not module.placement_allowed(job('train', args={'variant': 'fa'}), 'local')
    assert module.placement_allowed(job('train', args={'variant': 'fa'}), 'a6000')


def test_exclusive_measurements_wait_for_all_other_work():
    host = module.RESOURCE_DEFAULTS['local']
    timing = job('timing', host='local', exclusive=True, cpu=11)
    rank = job()
    assert module.can_place(timing, 'local', host, [])
    assert not module.can_place(timing, 'local', host, [rank])
    assert not module.can_place(rank, 'local', host, [timing])
    assert not module.placement_allowed(timing, 'a6000')


def test_ranking_shares_inference_gpu_but_reserves_memory_and_cpu():
    host = module.RESOURCE_DEFAULTS['local']
    rank = job()
    train = job('train', cpu=2, memory_gb=10)
    assert module.can_place(rank, 'local', host, [train] + [rank]*8)
    assert not module.can_place(rank, 'local', host, [train] + [rank]*10)
    assert not module.can_place(rank, 'local', host, [rank]*12)
    assert not module.can_place(rank, 'local', dict(host, cpu=2), [rank]*2)


def test_placement_does_not_mutate_frozen_job_or_dependencies():
    import copy
    original = job(deps=['model_fa', 'model_go'])
    before = copy.deepcopy(original)
    module.charge(original)
    module.can_place(original, 'local', module.RESOURCE_DEFAULTS['local'], [])
    assert original == before


def test_full_verifier_pool_memory_prevents_overcommit():
    host=dict(module.RESOURCE_DEFAULTS['local'],memory_gb=44)
    heavy=job('optimize',cpu=7,gpu=0,memory_gb=6)
    assert module.can_place(heavy,'local',host,[])
    assert not module.can_place(heavy,'local',host,[heavy])
    remote=dict(module.RESOURCE_DEFAULTS['a6000'],memory_gb=96)
    assert module.can_place(heavy,'a6000',remote,[heavy])
    assert not module.can_place(heavy,'a6000',remote,[heavy,heavy])


def test_measured_memory_override_allows_three_but_respects_cpu_and_vram():
    host = dict(module.RESOURCE_DEFAULTS['local'], cpu=22, gpu=3,
                memory_gb=44, vram_gb=10, optimize_memory_gb=12)
    heavy = job('optimize', cpu=7, gpu=1, memory_gb=6)
    assert module.can_place(heavy, 'local', host, [heavy, heavy])
    assert module.charge(heavy, host)['memory_gb'] == 12
    assert not module.can_place(heavy, 'local', host, [heavy]*3)
    assert not module.can_place(heavy, 'local', dict(host, vram_gb=7), [heavy]*2)
    assert not module.can_place(heavy, 'local', dict(host, memory_gb=35), [heavy]*2)


def test_cpu_hard_search_leaves_room_for_one_gpu_surrogate_without_changing_workers():
    host = dict(module.RESOURCE_DEFAULTS['local'], cpu=24, gpu=1, memory_gb=44,
                vram_gb=10, optimize_memory_gb=12, mix_cpu_gpu_search=True,
                surrogate_cpu=2, surrogate_memory_gb=8, surrogate_limit=1)
    hard = job('optimize', cpu=7, memory_gb=6, args={'method': 'cma_hard'})
    soft = job('optimize', cpu=7, memory_gb=6, args={'method': 'cma_j_esdp'})
    assert module.can_place(soft, 'local', host, [hard]*3)
    assert module.charge(hard, host)['gpu'] == 0
    assert module.charge(hard, host)['vram_gb'] == .5
    assert module.charge(soft, host)['gpu'] == 1
    assert not module.can_place(hard, 'local', host, [hard]*3+[soft])
    assert not module.can_place(soft, 'local', host, [hard]*3+[soft])
    timed = job('timing', host='local', exclusive=True)
    assert not module.can_place(timed, 'local', host, [soft])
    assert soft['cpu'] == 7, 'Only scheduling estimates may change, never worker definitions'


def test_real_process_handoff_keeps_worker_once_and_timing_exclusive(tmp_path, monkeypatch):
    """Use the original scheduler in a real process, not a mock handoff."""
    import json
    import subprocess
    import sys
    import time
    from new_experiment.ral_v2.analytic_rerun.common import digest, save, read
    import new_experiment.ral_v2.analytic_rerun.__main__ as entry

    jobs = {
        'a': job('freeze', id='a', host='local', gpu=0, priority=100, seconds=1,
                 output='artifacts/a', delay=8),
        'b': job('ranking', id='b', host='local', gpu=0, priority=50, seconds=1,
                 output='artifacts/b', delay=.1),
        'd': job('freeze', id='d', host='local', gpu=0, priority=80, seconds=1,
                 output='artifacts/d', delay=.1, deps=['a']),
        't': job('timing', id='t', host='local', gpu=0, priority=0, seconds=1,
                 output='artifacts/t', delay=.1, exclusive=True, deps=['b']),
    }
    manifest = {'manifest_hash': 'fixture-only', 'jobs_hash': digest(jobs)}
    save(tmp_path/'jobs.json', jobs)
    save(tmp_path/'fixture_manifest.json', manifest)
    save(tmp_path/'hosts.json', {'local': {'cpu': 1, 'gpu': 1, 'memory_gb': 8,
                                          'speed': 1, 'python': sys.executable}})
    save(tmp_path/'score_recovery_status.json', {'complete': True, 'running': {}})
    worker = tmp_path/'fixture_worker.py'
    worker.write_text('''import json,sys,time,os
from pathlib import Path
from new_experiment.ral_v2.analytic_rerun.common import save,sha,digest
root=Path(sys.argv[1]);job=json.loads(sys.argv[2]);fp=sys.argv[3]
def event(kind):
 with (root/'events.jsonl').open('a') as f:f.write(json.dumps({'kind':kind,'id':job['id'],'pid':os.getpid(),'time':time.time()})+'\\n')
event('start');time.sleep(job['delay']);out=root/job['output'];out.mkdir(parents=True,exist_ok=True)
save(out/'value.json',{'id':job['id']});files={str((out/'value.json').relative_to(root)):sha(out/'value.json')}
event('end');save(out/'done.json',{'fingerprint':fp,'exports':files,'result_hash':digest(files)})
''')
    launcher = tmp_path/'fixture_executor.py'
    launcher.write_text('''import subprocess,sys,json
from new_experiment.ral_v2.analytic_rerun.common import read
from new_experiment.ral_v2.analytic_rerun.scheduler import valid_done
def execute(root,jobs,job,host,fp):
 subprocess.run([sys.executable,str(root/'fixture_worker.py'),str(root),json.dumps(job),fp],check=True)
 return valid_done(root,job,fp)
''')
    old_script = tmp_path/'old.py'
    old_script.write_text('''from pathlib import Path
import sys
from new_experiment.ral_v2.analytic_rerun import scheduler
from new_experiment.ral_v2.analytic_rerun.common import read,locked
from fixture_executor import execute
root=Path(sys.argv[1]);scheduler.campaign_manifest=lambda p:read(root/'fixture_manifest.json')
scheduler.execute_host=execute
with locked(root/'parallel_coordinator.lock',blocking=False):
 scheduler.run(root,deploy_first=False,poll_seconds=.1)
''')
    with (tmp_path/'old.log').open('w') as log:
        old = subprocess.Popen([sys.executable, str(old_script), str(tmp_path)], stdout=log, stderr=log)
        try:
            deadline = time.monotonic()+10
            while not (tmp_path/'status.json').exists():
                assert old.poll() is None
                assert time.monotonic() < deadline
                time.sleep(.02)
            monkeypatch.syspath_prepend(str(tmp_path))
            from fixture_executor import execute
            monkeypatch.setattr(module, 'ROOT', tmp_path)
            # A successor coordinator may adopt workers while the predecessor
            # still holds its own coordinator lock during executor draining.
            monkeypatch.setattr(module, 'COORDINATOR_LOCK', 'parallel_successor.lock')
            monkeypatch.setattr(module, 'campaign_manifest', lambda p: manifest)
            monkeypatch.setattr(module, 'execute_host', execute)
            monkeypatch.setattr(entry, 'verify_sources', lambda *args: None)
            real_run = subprocess.run

            def run(argv, **kwargs):
                if argv[:3] == ['systemctl', '--user', 'stop']:
                    # Stopping the drained service must happen after the old
                    # worker finished. Real process termination is unnecessary.
                    events = [json.loads(l) for l in (tmp_path/'events.jsonl').read_text().splitlines()]
                    assert any(e['id']=='a' and e['kind']=='end' for e in events)
                    old.wait(timeout=3)
                    return subprocess.CompletedProcess(argv, 0)
                return real_run(argv, **kwargs)

            monkeypatch.setattr(module.subprocess, 'run', run)
            module.main()
            assert read(tmp_path/'status.json')['complete']
            events = [json.loads(l) for l in (tmp_path/'events.jsonl').read_text().splitlines()]
            starts = {e['id']:e for e in events if e['kind']=='start'}
            ends = {e['id']:e for e in events if e['kind']=='end'}
            assert len(events) == 8, 'Every job must execute exactly once'
            assert starts['b']['time'] < ends['a']['time'], 'Independent work must overlap adopted worker'
            assert starts['d']['time'] >= ends['a']['time'], 'Dependency must remain intact'
            assert starts['t']['time'] >= max(ends[k]['time'] for k in ('a','b','d'))
            for key, definition in jobs.items():
                dependencies = {d:read(tmp_path/jobs[d]['output']/'done.json')['result_hash'] for d in definition['deps']}
                expected = module.job_fingerprint(manifest, definition, dependencies)
                assert read(tmp_path/definition['output']/'done.json')['fingerprint'] == expected
        finally:
            if old.poll() is None:
                old.terminate()
                old.wait(timeout=15)


def load_supervisor():
    spec = importlib.util.spec_from_file_location('drain_supervisor', Path(__file__).with_name('resume_after_drain.py'))
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def test_resume_supervisor_waits_for_drain_and_runs_only_once(tmp_path, monkeypatch):
    from new_experiment.ral_v2.analytic_rerun.common import save
    helper = load_supervisor()
    monkeypatch.setattr(helper, 'ROOT', tmp_path)
    monkeypatch.setattr(helper, 'retry_active', lambda: False)
    states = iter([{'ActiveState':'active','MainPID':'123'},
                   {'ActiveState':'failed','MainPID':'0'}])
    monkeypatch.setattr(helper, 'show', lambda: next(states))
    monkeypatch.setattr(helper.time, 'sleep', lambda n: None)
    save(tmp_path/'status.json', {'complete':False,'running':{},'pid':999999999,
                                'completed':10,'failed':{'one':'old failure'}})
    calls=[]
    monkeypatch.setattr(helper.subprocess, 'run', lambda argv, **kw: calls.append(argv))
    helper.main()
    helper.main()
    assert calls == [['systemctl','--user','start',helper.UNIT]]


def test_resume_supervisor_refuses_outstanding_workers(tmp_path, monkeypatch):
    import pytest
    from new_experiment.ral_v2.analytic_rerun.common import save
    helper = load_supervisor()
    monkeypatch.setattr(helper, 'ROOT', tmp_path)
    monkeypatch.setattr(helper, 'retry_active', lambda: False)
    monkeypatch.setattr(helper, 'show', lambda: {'ActiveState':'failed','MainPID':'0'})
    save(tmp_path/'status.json', {'complete':False,'running':{'x':'local'},'pid':999999999})
    calls=[]
    monkeypatch.setattr(helper.subprocess, 'run', lambda argv, **kw: calls.append(argv))
    with pytest.raises(RuntimeError, match='outstanding work'):
        helper.main()
    assert not calls


def test_drained_retired_process_does_not_create_ghost_running_jobs(tmp_path, monkeypatch):
    import subprocess
    from new_experiment.ral_v2.analytic_rerun.common import digest, save, read
    import new_experiment.ral_v2.analytic_rerun.__main__ as entry
    jobs={'a':job('freeze',id='a',host='local',gpu=0,priority=1,seconds=1,output='artifacts/a')}
    manifest={'manifest_hash':'fixture','jobs_hash':digest(jobs)}
    save(tmp_path/'jobs.json',jobs)
    save(tmp_path/'hosts.json',{'local':{'cpu':1,'gpu':1,'memory_gb':8,'speed':1,'python':'unused'}})
    save(tmp_path/'score_recovery_status.json',{'complete':True,'running':{}})
    monkeypatch.setattr(module,'ROOT',tmp_path)
    monkeypatch.setattr(module,'campaign_manifest',lambda p:manifest)
    monkeypatch.setattr(entry,'verify_sources',lambda *a:None)
    monkeypatch.setattr(module,'handoff',lambda p:{'old_pid':999999999,'old_service':'already-gone','adopted':{'a':'local'}})
    def refuse(*a):
        raise AssertionError('A dead retired coordinator must not be awaited')
    monkeypatch.setattr(module,'wait_adopted',refuse)
    monkeypatch.setattr(module,'execute_host',lambda *a:{'result_hash':'completed'})
    monkeypatch.setattr(module.subprocess,'run',lambda argv,**kw:subprocess.CompletedProcess(argv,5,stderr='Unit already-gone not loaded.'))
    monkeypatch.setattr(module.time,'sleep',lambda n:None)
    module.main()
    assert read(tmp_path/'status.json')['complete']
    assert read(tmp_path/'status.json')['adopted_running']==[]


def test_freeze_migration_copies_accepted_samples_before_worker_starts(tmp_path, monkeypatch):
    target=job('freeze',id='a',output='artifacts/a')
    pool=tmp_path/'artifacts/a/replacement_pool';pool.mkdir(parents=True)
    (pool/'tasks.jsonl').write_text('accepted task\n')
    (pool/'p1_route_state.json').write_text('{}')
    calls=[]
    monkeypatch.setattr(module,'remote_root',lambda *a:Path('/remote'))
    monkeypatch.setattr(module,'transfer',lambda h,src,dst,files:calls.append(('transfer',sorted(files))))
    def execute(*args):
        assert calls and calls[0][0]=='transfer'
        calls.append(('execute',))
        return {'result_hash':'ok'}
    monkeypatch.setattr(module,'execute_host',execute)
    result=module.execute_guarded(tmp_path,{'a':target},target,{'ssh':'fixture'},'fp')
    assert result['result_hash']=='ok'
    assert calls[0][1]==['artifacts/a/replacement_pool/p1_route_state.json','artifacts/a/replacement_pool/tasks.jsonl']
    assert (pool/'tasks.jsonl').read_text()=='accepted task\n'
