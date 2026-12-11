"""Operational addition of one local GPU; frozen workers and setups unchanged."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import fcntl
import os
import signal
import socket
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'code'))
import orchestrate as base
from data import read,save,sha,ORDER

OLD_SERVICE='drag-ebm-g20-80ep-20261126.service'
POLICY=ROOT/'local_gpu_amendment.json'

def local_gpu():
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=memory.total,memory.used,utilization.gpu',
        '--format=csv,noheader,nounits'],text=True).strip().splitlines()[0]
    total,used,util=map(int,raw.split(','))
    return {'total_mib':total,'used_mib':used,'free_mib':total-used,'utilization_percent':util,'updated_at':time.time()}

def allowed(job,host,active,legacy,gpu,policy):
    if host!='local' or job['stage']!='train':return base.allowed(job,host,active,legacy)
    if job['variant'] not in policy['local_variants']:return False
    busy=[j for j,h in active if h=='local']
    if sum(j['stage']=='train' for j in busy)>=policy['local_concurrent_trainers']:return False
    if legacy.get('allocation',{}).get('local',{}).get('gpu',0):return False
    if gpu['free_mib']<policy['local_minimum_free_vram_mib']:return False
    used=legacy.get('allocation',{}).get('local',{})
    return all(used.get(k,0)+sum(base.costs(j)[k] for j in busy)+base.costs(job)[k]<=base.LIMITS['local'][k]
               for k in ('cpu','memory_gb'))

def handoff():
    target=ROOT/'local_gpu_v1/handoff.json'
    if target.exists():return read(target)
    until=time.monotonic()+20
    while time.monotonic()<until:
        status=read(ROOT/'status.json');pid=status['pid']
        try:sleeping=Path(f'/proc/{pid}/wchan').read_text().strip()=='hrtimer_nanosleep'
        except FileNotFoundError:
            sleeping=False
            # A completed/drained coordinator has no live workers to adopt.
            if not status['running']:
                state={'old_pid':pid,'old_service':OLD_SERVICE,'adopted':{},'created_at':time.time()}
                save(target,state);return state
            raise RuntimeError('Old coordinator absent but still reports workers; inspect before takeover')
        if sleeping and time.time()-status['updated_at']<5:
            state={'old_pid':pid,'old_service':OLD_SERVICE,'adopted':status['running'],
                   'created_at':time.time(),'policy_sha256':sha(POLICY)}
            save(target,state);os.kill(pid,signal.SIGINT);time.sleep(3)
            assert read(ROOT/'status.json')['updated_at']==status['updated_at'],'Old scheduling loop did not stop'
            print('ADOPT existing SSH workers',state['adopted'],flush=True);return state
        time.sleep(.05)
    raise RuntimeError('Could not find a safe handoff point')

def wait_adopted(job,old_pid):
    missing_since=None
    while True:
        try:
            if base.valid(job):return read(ROOT/job['output']/'done.json')
        except (AssertionError,FileNotFoundError):
            # rsync can expose done.json before the remaining exports arrive.
            pass
        if not Path(f'/proc/{old_pid}').exists():
            missing_since=missing_since or time.monotonic()
            if time.monotonic()-missing_since>120:raise RuntimeError('Adopted SSH worker did not return exports: '+job['id'])
        time.sleep(2)

def execute(job,host):
    # Audited per-job placement is part of the worker's normal hashed exports.
    path=ROOT/job['output']/'execution_platform.json'
    save(path,{'amendment_sha256':sha(POLICY),'host':host,
        'hostname':socket.gethostname() if host=='local' else 'WRS-A6000',
        'gpu':'NVIDIA GeForce GTX 1080 Ti' if host=='local' else 'NVIDIA RTX A6000',
        'scientific_setup_changed':False,'epochs':80,'variant':job.get('variant'),
        'code_manifest_sha256':sha(ROOT/'code_manifest.json'),'started_at':time.time()})
    if host=='a6000':base.transfer([str(path.relative_to(ROOT))])
    with (ROOT/'local_gpu_v1'/f'{job["id"]}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return base.execute(job,host)

def main():
    policy=read(POLICY)
    assert policy['enabled'] and policy['parent_protocol_sha256']==sha(ROOT/'protocol.json')
    with (ROOT/'local_gpu_v1/coordinator.lock').open('a') as lock,ThreadPoolExecutor(max_workers=16) as executor:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        jobs=base.plan();done={k for k,j in jobs.items() if base.valid(j)}
        state=handoff();active={};failed={};adopted=set()
        for key,host in state['adopted'].items():
            if key in done:continue
            if base.valid(jobs[key]):done.add(key);continue
            adopted.add(key);active[key]=(executor.submit(wait_adopted,jobs[key],state['old_pid']),host)
        assembled={oid for oid in ORDER if (ROOT/'data'/oid/'dataset/ready.json').exists()}
        old_stopped=False;canonical_lock=None
        while True:
            for key in list(active):
                future,host=active[key]
                if not future.done():continue
                del active[key];adopted.discard(key)
                try:future.result();done.add(key);print('DONE',key,host,len(done),'/',len(jobs),flush=True)
                except Exception as exc:failed[key]=str(exc);print('FAILED',key,str(exc),flush=True)
            if not adopted and not old_stopped:
                subprocess.run(['systemctl','--user','stop',state['old_service']],check=False)
                canonical_lock=(ROOT/'coordinator.lock').open('a')
                fcntl.flock(canonical_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                old_stopped=True
            legacy=base.old_status();gpu=local_gpu();running=[(jobs[k],h) for k,(_,h) in active.items()]
            candidates=[j for k,j in jobs.items() if k not in done and k not in active and k not in failed
                and (j['stage']=='label' or j['object_id'] in assembled)]
            candidates.sort(key=lambda j:(0 if j['stage']=='train' else 1,ORDER.index(j['object_id']),j['id']))
            for job in candidates:
                hosts=[h for h in ('a6000','local') if allowed(job,h,running,legacy,gpu,policy)]
                if not hosts:continue
                # Keep FA on SSH; use the local GTX for one smaller GO model.
                host=min(hosts,key=lambda h:sum(base.costs(j)['cpu'] for j,hh in running if hh==h)/base.LIMITS[h]['cpu'])
                active[job['id']]=(executor.submit(execute,job,host),host);running.append((job,host))
                print('START',job['id'],host,flush=True)
            save(ROOT/'status.json',{'pid':os.getpid(),'updated_at':time.time(),'completed':len(done),'total':len(jobs),
                'complete':len(done)==len(jobs),'assembled_objects':sorted(assembled),
                'running':{k:h for k,(_,h) in active.items()},'failed':failed,
                'allocation':{h:{k:sum(base.costs(j)[k] for j,hh in running if hh==h) for k in ('cpu','memory_gb')} for h in base.LIMITS},
                'legacy_running':legacy.get('running',{}),'protocol_sha256':sha(ROOT/'protocol.json'),
                'scheduler':'local_gpu_v1','placement_amendment_sha256':sha(POLICY),
                'adopted_running':sorted(adopted),'local_gpu':gpu})
            if len(done)==len(jobs):break
            if not active and failed:raise RuntimeError('Campaign has failed jobs; inspect status.json')
            time.sleep(3)
    subprocess.run([base.PYTHON,str(ROOT/'code/report.py')],check=True)
    base.release_legacy_gate()
    save(ROOT/'COMPLETE.json',{'completed_at':time.time(),'models':14,'epochs_each':80,
        'protocol_sha256':sha(ROOT/'protocol.json'),'report':'training_report.txt',
        'legacy_gate_released':True,'placement_amendment_sha256':sha(POLICY)})

if __name__=='__main__':main()
