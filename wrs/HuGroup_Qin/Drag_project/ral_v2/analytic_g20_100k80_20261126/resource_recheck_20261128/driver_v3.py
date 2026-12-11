"""Single-host sequential recheck with external-load gating and immutable attempts."""
from pathlib import Path
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
import csv

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
UNIT='drag-resource-recheck-v3-20261128.service'


def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,value):
    p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_name(p.name+'.tmp')
    temp.write_text(json.dumps(value,indent=2)+'\n')
    temp.replace(p)


def external_clean(outside,gpu):
    return not gpu and sum(x['cores'] for x in outside)<=1.0 and all(x['cores']<=.5 for x in outside)


class Monitor:
    def __init__(self):
        self.own=Path('/proc/self/cgroup').read_text().splitlines()[-1].split(':',2)[2]
        assert self.own.endswith('/'+UNIT),'Run the monitor in its dedicated systemd unit.'
        self.previous={}
        self.last=None
        self.clock=os.sysconf('SC_CLK_TCK')
        self.baseline=read(HERE/'desktop_baseline_v2.json')
        self.desktop={x['pid']:x for x in self.baseline['desktop_processes']}
    def is_desktop(self,pid,start,comm,group):
        spec=self.desktop.get(pid)
        if spec is None:return False
        try:command=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')[0].decode()
        except OSError:return False
        return (start,comm,group,command)==(spec['start_ticks'],spec['comm'],spec['cgroup'],spec['command'])
    def sample(self):
        now=time.monotonic();current={};outside=[];desktop=[]
        for entry in Path('/proc').iterdir():
            if not entry.name.isdigit():continue
            try:
                raw=(entry/'stat').read_text();tail=raw[raw.rfind(')')+2:].split()
                ticks=int(tail[11])+int(tail[12]);identity=(int(entry.name),tail[19])
                group=(entry/'cgroup').read_text().splitlines()[-1].split(':',2)[2]
                current[identity]=ticks
                if group==self.own or group.startswith(self.own+'/'):continue
                if self.last is not None and identity in self.previous:
                    cores=max(0,ticks-self.previous[identity])/self.clock/(now-self.last)
                    if cores>.05:
                        comm=raw[raw.find('(')+1:raw.rfind(')')]
                        target=desktop if self.is_desktop(identity[0],identity[1],comm,group) else outside
                        target.append(dict(pid=identity[0],comm=comm,cores=cores))
            except (OSError,ValueError,IndexError):continue
        gpu=[];desktop_gpu=[]
        query=subprocess.run(['nvidia-smi','--query-compute-apps=pid,used_memory,process_name','--format=csv,noheader,nounits'],
            capture_output=True,text=True,timeout=10)
        if query.returncode:raise RuntimeError('Cannot monitor external GPU processes')
        for fields in csv.reader(query.stdout.splitlines()):
            try:
                pid=int(fields[0].strip());mem=float(fields[1].strip());name=fields[2].strip()
                entry=Path(f'/proc/{pid}');group=(entry/'cgroup').read_text().splitlines()[-1].split(':',2)[2]
                if group==self.own or group.startswith(self.own+'/'):continue
                raw=(entry/'stat').read_text();tail=raw[raw.rfind(')')+2:].split()
                known=self.is_desktop(pid,tail[19],(entry/'comm').read_text().strip(),group)
                cap=self.baseline['max_gpu_memory_mib'].get(str(pid),-1)
                if known and mem<=cap and name==self.desktop[pid]['command']:
                    desktop_gpu.append(dict(pid=pid,memory_mib=mem))
                else:gpu.append(pid)
            except PermissionError:gpu.append(pid)
            except (ValueError,OSError,IndexError):pass
        pmon=subprocess.run(['nvidia-smi','pmon','-c','1','-s','u'],capture_output=True,text=True,timeout=10)
        if pmon.returncode:raise RuntimeError('Cannot sample desktop GPU activity')
        for line in pmon.stdout.splitlines():
            parts=line.split()
            if not parts or parts[0].startswith('#'):continue
            try:pid=int(parts[1]);sm=0 if parts[3]=='-' else float(parts[3]);enc=0 if parts[5]=='-' else float(parts[5])
            except (ValueError,IndexError):continue
            for item in desktop_gpu:
                if pid==item['pid']:
                    item.update(sm_percent=sm,encoder_percent=enc)
                    if sm>10 or enc>25:gpu.append(pid)
        total=sum(x['cores'] for x in outside)
        dirty=not external_clean(outside,gpu)
        if sum(x['cores'] for x in desktop)>self.baseline['max_desktop_cpu_cores']:dirty=True
        if any(x['cores']>self.desktop[x['pid']]['max_cpu_cores'] for x in desktop):dirty=True
        observation=dict(time=time.time(),external_cpu_cores=total,external_busy_processes=outside,
                         desktop_baseline_cpu=desktop,desktop_baseline_gpu=desktop_gpu,
                         desktop_baseline_sha256=sha(HERE/'desktop_baseline_v2.json'),
                         external_gpu_pids=gpu,clean=not dirty,sampling_interval_s=None if self.last is None else now-self.last)
        self.previous=current;self.last=now
        with (HERE/'resource_observations.jsonl').open('a') as f:f.write(json.dumps(observation)+'\n')
        return observation


def active_other_units():
    out=subprocess.check_output(['systemctl','--user','list-units','--type=service','--state=running',
        '--plain','--no-legend','drag-*'],text=True)
    return [line.split()[0] for line in out.splitlines() if line.split() and line.split()[0]!=UNIT]


def valid(ticket,spec,protocol_sha):
    if not ticket.exists():return None
    d=read(ticket);out=ROOT/d['output'];marker=out/'study_done.json'
    assert d['protocol_sha256']==protocol_sha and d['job']==spec['id']
    assert sha(marker)==d['study_done_sha256']
    for rel,h in read(marker)['exports'].items():assert sha(ROOT/rel)==h,rel
    return d


def wait_transfer(ticket,job,completed,total):
    save(HERE/'status.json',dict(phase='awaiting_transfer',completed=completed,
         total=total,current_job=job,updated_at=time.time()))
    ack=HERE/'transfer_acks'/f'{job}.json'
    while not ack.exists() or read(ack).get('accepted_sha256')!=sha(ticket):
        time.sleep(3)


def main():
    lock=(HERE/'driver.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    protocol=read(HERE/'protocol_v3.json');psha=sha(HERE/'protocol_v3.json')
    for rel,h in protocol['execution_code_sha256'].items():assert sha(ROOT/rel)==h,rel
    assert sha(ROOT/'model_binding.json')==protocol['model_binding_sha256']
    monitor=Monitor();completed=[];began=time.time()
    for index,spec in enumerate(protocol['jobs']):
        ticket=HERE/'accepted'/f'{spec["id"]}.json'
        if valid(ticket,spec,psha):
            completed.append(spec['id'])
            wait_transfer(ticket,spec['id'],completed,len(protocol['jobs']))
            continue
        parent=HERE/'attempts'/spec['id'];parent.mkdir(parents=True,exist_ok=True)
        attempt=max([int(p.name) for p in parent.iterdir() if p.is_dir()]+[0])+1
        while True:
            quiet=0
            while quiet<3:
                other=active_other_units();obs=monitor.sample()
                quiet=quiet+1 if obs['clean'] and not other and obs['sampling_interval_s'] is not None else 0
                save(HERE/'status.json',dict(phase='waiting_for_quiet_host',completed=completed,total=len(protocol['jobs']),
                     next_job=spec['id'],other_drag_units=other,resource=obs,updated_at=time.time()))
                time.sleep(5)
            out=parent/f'{attempt:03d}';out.mkdir()
            log=(out/'stdout.log').open('a')
            env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
            child=subprocess.Popen([sys.executable,str(HERE/'study_v3.py'),'--index',str(index),'--attempt',str(attempt)],
                stdout=log,stderr=subprocess.STDOUT,env=env,cwd=ROOT.parents[1])
            dirty=[];observations=0;start=time.time()
            print('START',spec['id'],'attempt',attempt,flush=True)
            while child.poll() is None:
                obs=monitor.sample();observations+=1
                if not obs['clean']:dirty.append(obs)
                counters={}
                p=out/'timing_rows.json'
                if p.exists():
                    try:counters['timing_records']=len(read(p))
                    except (OSError,ValueError):pass
                p=out/'results/trials.jsonl'
                if p.exists():counters['proposal_trials']=sum(1 for line in p.open() if line.strip())
                p=out/'rows.jsonl'
                if p.exists():counters['planning_records']=sum(1 for line in p.open() if line.strip())
                save(HERE/'status.json',dict(phase='running',completed=completed,total=len(protocol['jobs']),
                    current_job=spec['id'],attempt=attempt,started_at=start,worker_pid=child.pid,
                    counters=counters,resource=obs,dirty_samples=len(dirty),updated_at=time.time()))
                time.sleep(5)
            log.close()
            resource=dict(started_at=start,finished_at=time.time(),samples=observations,
                          dirty_samples=dirty,clean=not dirty,returncode=child.returncode)
            save(out/'resource_audit.json',resource)
            if child.returncode:
                save(HERE/'FAILED.json',dict(job=spec['id'],attempt=attempt,time=time.time(),
                     returncode=child.returncode,log=str((out/'stdout.log').relative_to(ROOT))))
                save(HERE/'status.json',dict(phase='failed',completed=completed,total=len(protocol['jobs']),
                    current_job=spec['id'],attempt=attempt,updated_at=time.time()))
                raise RuntimeError('Recheck worker failed; original outputs preserved: '+spec['id'])
            if dirty:
                print('QUARANTINE external-load overlap',spec['id'],attempt,flush=True)
                attempt+=1;continue
            marker=out/'study_done.json';d=read(marker)
            assert d['protocol_sha256']==psha
            for rel,h in d['exports'].items():assert sha(ROOT/rel)==h
            save(ticket,dict(job=spec['id'],protocol_sha256=psha,output=str(out.relative_to(ROOT)),
                study_done_sha256=sha(marker),resource_audit_sha256=sha(out/'resource_audit.json'),
                clean=True,accepted_at=time.time()))
            completed.append(spec['id'])
            print('DONE',spec['id'],len(completed),'/',len(protocol['jobs']),flush=True)
            # Transfer/hash checks happen between timed jobs, never during a
            # timed worker. An explicit ticket hash prevents stale ACK reuse.
            wait_transfer(ticket,spec['id'],completed,len(protocol['jobs']))
            break
    save(HERE/'COMPLETE.json',dict(completed_at=time.time(),started_at=began,jobs=completed,
         protocol_sha256=psha,all_accepted_attempts_clean=True,
         accepted={p.name:sha(p) for p in sorted((HERE/'accepted').glob('*.json'))}))
    save(HERE/'status.json',dict(phase='complete',completed=completed,total=len(protocol['jobs']),updated_at=time.time()))


if __name__=='__main__':
    try:main()
    except BaseException as exc:
        state=read(HERE/'status.json') if (HERE/'status.json').exists() else {}
        state.update(phase='failed',error=str(exc),updated_at=time.time())
        save(HERE/'status.json',state)
        raise
