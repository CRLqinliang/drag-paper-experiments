"""Fill SSH inference capacity while downstream planners hold GPU credits.

Uses v3's existing, live external-unit registry. A worker cannot execute until
v3 publishes an acknowledgment excluding its job from v3's own running set.
The registry entry stays active through execution, transfer and hash validation.
No coordinator restart, scientific parameter change or worker replacement.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
OUT = ROOT/'gpu_fill'
sys.path.insert(0, str(PROJECT))
from new_experiment.ral_v2.analytic_rerun.common import read, save, sha, locked
from new_experiment.ral_v2.analytic_rerun.scheduler import execute_host, valid_done
import run_v3


def active(unit):
    p = subprocess.run(['systemctl', '--user', 'is-active', unit], text=True, capture_output=True)
    return p.stdout.strip() in ('active', 'activating')


def busy_searches(status, jobs):
    # The active and adopted sets must be disjoint before starting a worker.
    combined = dict(status['running'])
    for key, host in status.get('adopted_running', {}).items():
        combined.setdefault(key, host)
    return sum(host == 'a6000' and run_v3.is_surrogate_search(jobs[key])
               for key, host in combined.items())


def no_duplicate_process(job_id):
    # Read-only remote check after the coordinator's acknowledgment. Native
    # worker command lines include the unchanged canonical request path.
    program = """from pathlib import Path
import json
hits=[]
for p in Path('/proc').iterdir():
 if not p.name.isdigit():continue
 try:c=(p/'cmdline').read_bytes().split(b'\\0')
 except (PermissionError,FileNotFoundError,ProcessLookupError):continue
 if any(x.endswith(b'worker_launcher.py') for x in c) and b'requests/JOB.json' in c:hits.append(p.name)
print(json.dumps(hits))
""".replace('JOB', job_id)
    result = subprocess.run(['ssh', 'wrs-a6000', '/home/lqin/miniconda3/envs/wrs/bin/python -'],
                            input=program, text=True, capture_output=True, check=True)
    assert not json.loads(result.stdout), 'Existing native worker: '+result.stdout


def verify_gate(status, job_id, registered_at, jobs):
    assert time.time()-status['updated_at'] < 20, 'Main coordinator status is stale'
    assert status['updated_at'] > registered_at, 'Coordinator has not read this registration'
    assert status.get('adopted_running', {}).get(job_id) == 'a6000', 'External job not acknowledged'
    assert job_id not in status['running'], 'Coordinator already owns this job'
    assert busy_searches(status, jobs) <= 2, 'SSH surrogate-search limit exceeded'
    host = read(ROOT/'parallel_resources.json')['a6000']
    for field in ('cpu', 'memory_gb', 'vram_gb'):
        assert status['allocation']['a6000'][field] <= host[field], 'External reservations exceed '+field
    # No timed/exclusive job may overlap this supplementary search.
    assert not any(host == 'a6000' and jobs[k]['exclusive'] for k, host in status['running'].items())


def worker(token):
    ticket = OUT/'tickets'/f'{token}.json'
    deadline = time.time()+120  # Only an idle handoff timeout, never a compute deadline.
    while not ticket.exists():
        if time.time() > deadline:
            raise RuntimeError('Idle registration timeout; no experiment started')
        time.sleep(1)
    item = read(ticket)
    jobs = read(ROOT/'jobs.json')
    key = item['job']
    assert run_v3.is_surrogate_search(jobs[key])
    while True:
        status = read(ROOT/'status.json')
        if key in status['running']:
            raise RuntimeError('Main coordinator won the handoff; no supplementary computation started')
        if status.get('adopted_running', {}).get(key) == 'a6000' and status['updated_at'] > item['registered_at']:
            verify_gate(status, key, item['registered_at'], jobs)
            break
        if time.time() > deadline:
            raise RuntimeError('Idle acknowledgment timeout; no experiment started')
        time.sleep(1)
    assert not (ROOT/jobs[key]['output']/'done.json').exists()
    no_duplicate_process(key)
    manifest = read(ROOT/'manifest.json')
    deps = {d: read(ROOT/jobs[d]['output']/'done.json')['result_hash'] for d in jobs[key]['deps']}
    fingerprint = run_v3.fingerprint(manifest, jobs[key], deps)
    save(OUT/'tickets'/f'{token}_ack.json', {'acknowledged_at':time.time(), 'job':key,
        'status_updated_at':status['updated_at'], 'fingerprint':fingerprint,
        'no_duplicate_native_worker':True, 'code_sha256':sha(Path(__file__))})
    host = dict(read(ROOT/'hosts.json')['a6000'], name='a6000')
    host.update(read(ROOT/'parallel_resources.json')['a6000'])
    result = execute_host(ROOT, jobs, jobs[key], host, fingerprint)
    assert valid_done(ROOT, jobs[key], fingerprint)
    audit = read(ROOT/jobs[key]['output']/'new_ebm_audit.json')
    assert audit['policy_sha256'] == sha(ROOT/'model_binding.json')
    assert not audit['old_model_fallback_allowed']
    save(OUT/'tickets'/f'{token}_complete.json', {'completed_at':time.time(),'job':key,
        'result_hash':result['result_hash'],'all_exports_verified':True,'new_model_binding_verified':True})
    print('COMPLETE', key, 'all hashes and new model binding verified', flush=True)


def registry_update(add=None, remove=None):
    path = ROOT/'external_baselines.json'
    entries = read(path) if path.exists() else []
    if remove is not None:
        entries = [x for x in entries if x.get('gpu_fill_token') != remove]
    if add is not None:
        assert not any(x['job'] == add['job'] and active(x['unit']) for x in entries)
        entries.append(add)
    save(path, entries)


def supervisor():
    OUT.mkdir(exist_ok=True)
    with locked(OUT/'supervisor.lock', blocking=False):
        jobs = read(ROOT/'jobs.json')
        inflight = {}
        finished = []
        while True:
            for token, item in list(inflight.items()):
                if active(item['unit']):
                    continue
                complete = OUT/'tickets'/f'{token}_complete.json'
                failed = OUT/'tickets'/f'{token}_failed.json'
                if complete.exists():
                    finished.append(read(complete))
                elif not failed.exists():
                    save(failed, {'time':time.time(),'job':item['job'],
                                  'reason':'Reservation service exited without verified completion; main coordinator may retry'})
                registry_update(remove=token)
                del inflight[token]
            status = read(ROOT/'status.json')
            pending = [j for k,j in jobs.items() if run_v3.is_surrogate_search(j)
                       and not (ROOT/j['output']/'done.json').exists()]
            if not pending and not inflight:
                save(OUT/'COMPLETE.json', {'completed_at':time.time(), 'jobs_completed':finished})
                return
            # Downstream jobs predominantly plan on CPU after their short EBM
            # phase. Fill only while they hold SSH's logical GPU reservations.
            planners = [k for k,h in status['running'].items() if h == 'a6000' and jobs[k]['stage'] == 'downstream']
            exclusive = any(h == 'a6000' and jobs[k]['exclusive'] for k,h in status['running'].items())
            if (time.time()-status['updated_at'] < 20 and planners and not exclusive
                    and busy_searches(status,jobs) < 2 and len(inflight) < 2
                    and all(status.get('adopted_running',{}).get(x['job']) == 'a6000' for x in inflight.values())):
                occupied = set(status['running']) | set(status.get('adopted_running', {})) | {x['job'] for x in inflight.values()}
                ready = sorted([j for j in pending if j['id'] not in occupied
                    and all((ROOT/jobs[d]['output']/'done.json').exists() for d in j['deps'])], key=run_v3.priority)
                if ready:
                    job = ready[0]
                    host = read(ROOT/'parallel_resources.json')['a6000']
                    charge = run_v3.costs(job, host)
                    if any(status['allocation']['a6000'][field]+charge[field] > host[field]
                           for field in ('cpu','memory_gb','vram_gb')):
                        time.sleep(3)
                        continue
                    token = uuid.uuid4().hex[:12]
                    unit = 'drag-new-ebm-gpu-fill-'+token+'.service'
                    subprocess.run(['systemd-run','--user','--unit='+unit,
                        '--property=MemoryMax=1G','--property=MemorySwapMax=128M','--property=Nice=5',
                        '--property=Restart=no','--property=WorkingDirectory='+str(PROJECT),
                        '--setenv=PYTHONPATH='+os.environ.get('PYTHONPATH',''),
                        sys.executable,'-u',str(Path(__file__)),'worker','--token',token], check=True)
                    assert active(unit)
                    item = {'job':job['id'],'host':'a6000','unit':unit,'gpu_fill_token':token,
                            'role':'new EBM search; external registry is a generic v3 handoff interface',
                            'registered_at':time.time()}
                    registry_update(add=item)
                    save(OUT/'tickets'/f'{token}.json',item)
                    inflight[token] = item
                    print('REGISTER',job['id'],unit,'waiting for coordinator acknowledgment',flush=True)
            save(OUT/'status.json', {'updated_at':time.time(),'inflight':inflight,'completed':len(finished),
                'main_completed':status['completed'],'max_ssh_surrogate_searches':2,
                'main_coordinator_unchanged':True})
            time.sleep(3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['supervisor','worker'])
    parser.add_argument('--token')
    args = parser.parse_args()
    if args.command == 'worker':
        try:
            worker(args.token)
        except Exception as exc:
            save(OUT/'tickets'/f'{args.token}_failed.json', {'time':time.time(),'error':str(exc)})
            raise
    else:
        supervisor()


if __name__ == '__main__':
    main()
