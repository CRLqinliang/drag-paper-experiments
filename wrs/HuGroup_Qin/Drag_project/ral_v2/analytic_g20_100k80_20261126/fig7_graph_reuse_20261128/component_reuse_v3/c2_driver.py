"""Exclusive, resumable SSH queue for the prospectively frozen C2 supplement."""
from pathlib import Path
import fcntl
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent.parent
OUT=HERE/'c2_supplement'
UNIT='drag-c2-supplement-timing-20261128.service'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.tmp')
    q.write_text(json.dumps(x,indent=2)+'\n');q.replace(p)

def main():
    lock=(OUT/'driver.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    amendment=read(OUT/'timing_amendment.json')
    for rel,h in amendment['execution_hashes'].items():assert sha(ROOT/rel)==h,rel
    assert sha(OUT/'READY.json')==amendment['ready_sha256']
    ready=read(OUT/'READY.json');jobs=[(oid,r['task_id']) for oid,rs in
        ready['frozen_accepted_records'].items() for r in rs]
    spec=importlib.util.spec_from_file_location('c2_original_resource_monitor',
        ROOT/'resource_recheck_20261128/driver_v3.py')
    support=importlib.util.module_from_spec(spec);spec.loader.exec_module(support)
    support.HERE=OUT;support.UNIT=UNIT;monitor=support.Monitor();completed=[]
    for oid,tid in jobs:
        key=f'{oid}_{tid}';ticket=OUT/'accepted'/f'{key}.json'
        if ticket.exists():
            t=read(ticket);marker=ROOT/t['output']/'done.json'
            assert sha(marker)==t['done_sha256']
            for rel,h in read(marker)['exports'].items():assert sha(ROOT/rel)==h,rel
        else:
            parent=OUT/'attempts'/key;parent.mkdir(parents=True,exist_ok=True)
            attempt=max([int(p.name) for p in parent.iterdir() if p.is_dir()]+[0])+1
            while True:
                quiet=0
                while quiet<3:
                    others=support.active_other_units();obs=monitor.sample()
                    quiet=quiet+1 if obs['clean'] and not others and obs['sampling_interval_s'] else 0
                    save(OUT/'timing_status.json',dict(phase='waiting_for_quiet_host',
                        completed=completed,total_tasks=len(jobs),next_job=key,resource=obs,
                        other_drag_units=others,updated_at=time.time()))
                    time.sleep(5)
                target=parent/f'{attempt:03d}'
                log_path=parent/f'{attempt:03d}.log';log=log_path.open('a')
                started=time.time();dirty=[];samples=0
                child=subprocess.Popen([sys.executable,str(HERE/'c2_worker.py'),'--object',oid,
                    '--task',tid,'--out',str(target)],stdout=log,stderr=subprocess.STDOUT,
                    cwd=ROOT.parents[1],env=dict(os.environ))
                while child.poll() is None:
                    obs=monitor.sample();samples+=1
                    if not obs['clean']:dirty.append(obs)
                    progress=read(target/'progress.json') if (target/'progress.json').exists() else {}
                    save(OUT/'timing_status.json',dict(phase='running',completed=completed,
                        total_tasks=len(jobs),current_job=key,attempt=attempt,progress=progress,
                        started_at=started,resource=obs,dirty_samples=len(dirty),updated_at=time.time()))
                    time.sleep(5)
                log.close()
                audit=dict(started_at=started,finished_at=time.time(),samples=samples,
                    clean=not dirty,dirty_samples=dirty,returncode=child.returncode)
                save(parent/f'{attempt:03d}_resource_audit.json',audit)
                if child.returncode:
                    save(OUT/'TIMING_FAILED.json',dict(job=key,attempt=attempt,
                        log=str(log_path.relative_to(ROOT)),returncode=child.returncode))
                    raise RuntimeError(f'Fresh C2 task failed: {key}; original results preserved')
                marker=target/'done.json';assert marker.exists()
                for rel,h in read(marker)['exports'].items():assert sha(ROOT/rel)==h,rel
                if not dirty:
                    save(ticket,dict(job=key,output=str(target.relative_to(ROOT)),
                        done_sha256=sha(marker),resource_audit=str((parent/f'{attempt:03d}_resource_audit.json').relative_to(ROOT)),
                        resource_audit_sha256=sha(parent/f'{attempt:03d}_resource_audit.json'),
                        timing_amendment_sha256=sha(OUT/'timing_amendment.json')))
                    break
                # Resource-contaminated observations are preserved separately.
                # They never enter the accepted timing data or change admission.
                attempt+=1
        completed.append(key)
        save(OUT/'timing_status.json',dict(phase='awaiting_transfer',completed=completed,
            total_tasks=len(jobs),current_job=key,updated_at=time.time()))
        ack=OUT/'transfer_acks'/f'{key}.json'
        while not ack.exists() or read(ack).get('accepted_sha256')!=sha(ticket):time.sleep(3)
    save(OUT/'TIMING_COMPLETE.json',dict(completed=completed,n_tasks=len(jobs),
        n_trials=3*len(jobs),ready_sha256=sha(OUT/'READY.json'),finished_at=time.time()))
    save(OUT/'timing_status.json',dict(phase='complete',completed=completed,total_tasks=len(jobs),updated_at=time.time()))

if __name__=='__main__':
    try:main()
    except Exception as exc:
        save(OUT/'timing_status.json',dict(phase='failed_requires_inspection',error=repr(exc),updated_at=time.time()))
        raise
