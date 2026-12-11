"""Exclusive SSH measurements with the existing, hash-bound resource monitor."""
from pathlib import Path
import fcntl
import importlib.util
import json
import os
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
UNIT='drag-fig7-graph-reuse-20261128.service'
def read(p):return json.loads(p.read_text())
def sha(p):
    import hashlib
    return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.tmp')
    q.write_text(json.dumps(x,indent=2)+'\n');q.replace(p)


def main():
    lock=(HERE/'driver.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    spec=importlib.util.spec_from_file_location('frozen_resource_monitor',
            ROOT/'resource_recheck_20261128/driver_v3.py')
    support=importlib.util.module_from_spec(spec);spec.loader.exec_module(support)
    support.HERE=HERE;support.UNIT=UNIT
    monitor=support.Monitor();prot=read(HERE/'protocol.json');psha=sha(HERE/'protocol.json')
    done=[]
    for job in prot['order']:
        ticket=HERE/'accepted'/f'{job}.json'
        if ticket.exists():
            d=read(ticket);assert d['protocol_sha256']==psha
            marker=ROOT/d['output']/'done.json';assert sha(marker)==d['study_done_sha256']
            for rel,h in read(marker)['exports'].items():assert sha(ROOT/rel)==h
        else:
            parent=HERE/'attempts'/job;parent.mkdir(parents=True,exist_ok=True)
            attempt=max([int(p.name) for p in parent.iterdir() if p.is_dir()]+[0])+1
            while True:
                quiet=0
                while quiet<3:
                    other=support.active_other_units();obs=monitor.sample()
                    quiet=quiet+1 if obs['clean'] and not other and obs['sampling_interval_s'] else 0
                    save(HERE/'status.json',dict(phase='waiting_for_quiet_host',completed=done,
                         total=len(prot['order']),next_job=job,other_drag_units=other,resource=obs,updated_at=time.time()))
                    time.sleep(5)
                out=parent/f'{attempt:03d}';out.mkdir()
                log=(out/'stdout.log').open('a');began=time.time()
                child=subprocess.Popen([sys.executable,str(HERE/'experiment.py'),'--job',job,
                     '--attempt',str(attempt)],stdout=log,stderr=subprocess.STDOUT,cwd=ROOT.parents[1],
                     env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'))
                dirty=[];n=0
                print('START',job,attempt,flush=True)
                while child.poll() is None:
                    obs=monitor.sample();n+=1
                    if not obs['clean']:dirty.append(obs)
                    progress={}
                    for name in ('progress.json','audit_progress.json'):
                        if (out/name).exists():
                            try:progress=read(out/name)
                            except ValueError:pass
                    save(HERE/'status.json',dict(phase='running',completed=done,total=len(prot['order']),
                         current_job=job,attempt=attempt,started_at=began,progress=progress,
                         dirty_samples=len(dirty),resource=obs,updated_at=time.time()))
                    time.sleep(5)
                log.close()
                audit=dict(started_at=began,finished_at=time.time(),samples=n,
                           dirty_samples=dirty,clean=not dirty,returncode=child.returncode)
                save(out/'resource_audit.json',audit)
                if child.returncode:
                    failure=dict(job=job,attempt=attempt,returncode=child.returncode,
                                 log=str((out/'stdout.log').relative_to(ROOT)))
                    save(HERE/'FAILED.json',failure)
                    save(HERE/'status.json',dict(phase='failed',completed=done,total=len(prot['order']),**failure))
                    raise RuntimeError('Worker failed: '+job)
                if dirty:
                    print('QUARANTINE',job,attempt,flush=True);attempt+=1;continue
                marker=out/'done.json';d=read(marker);assert d['protocol_sha256']==psha
                for rel,h in d['exports'].items():assert sha(ROOT/rel)==h
                save(ticket,dict(job=job,protocol_sha256=psha,output=str(out.relative_to(ROOT)),
                     study_done_sha256=sha(marker),resource_audit_sha256=sha(out/'resource_audit.json'),
                     clean=True,accepted_at=time.time()))
                break
        done.append(job)
        save(HERE/'status.json',dict(phase='awaiting_transfer',completed=done,total=len(prot['order']),
             current_job=job,updated_at=time.time()))
        ack=HERE/'transfer_acks'/f'{job}.json'
        while not ack.exists() or read(ack).get('accepted_sha256')!=sha(ticket):time.sleep(3)
        print('DONE',job,len(done),'/',len(prot['order']),flush=True)
    save(HERE/'COMPLETE.json',dict(protocol_sha256=psha,jobs=done,finished_at=time.time(),
         accepted={p.name:sha(p) for p in sorted((HERE/'accepted').glob('*.json'))}))
    save(HERE/'status.json',dict(phase='complete',completed=done,total=len(prot['order']),updated_at=time.time()))


if __name__=='__main__':main()
