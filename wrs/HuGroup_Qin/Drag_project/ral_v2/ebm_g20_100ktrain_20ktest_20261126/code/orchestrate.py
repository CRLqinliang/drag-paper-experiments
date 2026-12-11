"""Resumable two-host queue. Timed work drains before new SSH activity."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import fcntl
import json
import os
import shlex
import subprocess
import sys
import time
from data import ROOT,PROJECT,OLD,ORDER,read,save,sha,assemble

REMOTE_PROJECT=Path('/home/lqin/drag_analytic_runs/analytic_branch_v4_20261124/wrs/wrs/HuGroup_Qin/Drag_project')
REMOTE_ROOT=REMOTE_PROJECT/'ral_v2'/ROOT.name
REMOTE_OLD=REMOTE_PROJECT/'ral_v2'/OLD.name
PYTHON='/home/lqin/miniconda3/envs/wrs/bin/python'
ENV={'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','MPLBACKEND':'Agg'}
LIMITS={'local':{'cpu':26,'memory_gb':55},'a6000':{'cpu':18,'memory_gb':104}}

def costs(job):return {'cpu':3,'memory_gb':20} if job['stage']=='train' else {'cpu':1,'memory_gb':4}

def allowed(job,host,active,old):
    if host=='local' and job['stage']=='train':return False
    if host=='a6000' and any(h=='a6000' for h in old.get('running',{}).values()):return False
    busy=[j for j,h in active if h==host]
    if job['stage']=='train' and sum(j['stage']=='train' for j in busy)>=2:return False
    used=old.get('allocation',{}).get(host,{})
    for k in ('cpu','memory_gb'):
        if used.get(k,0)+sum(costs(j)[k] for j in busy)+costs(job)[k]>LIMITS[host][k]:return False
    return True

def old_status():
    s=read(OLD/'status.json')
    if not Path(f'/proc/{s["pid"]}').exists():return {'running':{},'allocation':{}}
    return s

def plan():
    path=ROOT/'jobs.json'
    if path.exists():return read(path)
    protocol_sha=sha(ROOT/'protocol.json');jobs={}
    for oid in ORDER:
        prepared=read(ROOT/'data'/oid/'prepared.json');assert prepared['protocol_sha256']==protocol_sha
        n=prepared['new_pose_count'];topup=f'data/{oid}/topup_poses.npz'
        for start in range(0,n,500):
            key=f'label_{oid}_{start:06d}'
            jobs[key]={'id':key,'stage':'label','object_id':oid,'start':start,'end':min(start+500,n),
                'protocol_sha256':protocol_sha,'output':'artifacts/'+key,
                'expected_inputs':{topup:sha(ROOT/topup)}}
        for variant in ('fa','go'):
            key=f'train_{oid}_{variant}';template=f'data/{oid}/models/{variant}/train_template.json'
            jobs[key]={'id':key,'stage':'train','object_id':oid,'variant':variant,
                'protocol_sha256':protocol_sha,'output':'artifacts/'+key,
                'expected_inputs':{template:sha(ROOT/template)}}
    save(path,jobs);return jobs

def valid(job):
    path=ROOT/job['output']/'done.json'
    if not path.exists():return False
    d=read(path);assert d['job']==job and d['protocol_sha256']==sha(ROOT/'protocol.json')
    for rel,expected in d['exports'].items():assert sha(ROOT/rel)==expected
    return True

def transfer(files,pull=False):
    if not files:return
    args=['rsync','-a','--relative','--protect-args']
    if pull:
        args.extend('wrs-a6000:'+str(REMOTE_ROOT)+'/./'+f for f in files)
        args.append(str(ROOT)+'/')
    else:
        args.extend(str(ROOT)+'/./'+f for f in files)
        args.append('wrs-a6000:'+str(REMOTE_ROOT)+'/')
    subprocess.run(args,check=True,stdout=subprocess.DEVNULL)

def execute(job,host):
    output=ROOT/job['output'];output.mkdir(parents=True,exist_ok=True)
    req=f'requests/{job["id"]}.json';save(ROOT/req,job)
    if host=='a6000':
        oid=job['object_id'];files=[req]
        if job['stage']=='train':
            files.extend(str(p.relative_to(ROOT)) for p in (ROOT/'data'/oid/'dataset').glob('*') if p.is_file())
        transfer(files)
    root=REMOTE_ROOT if host=='a6000' else ROOT;project=REMOTE_PROJECT if host=='a6000' else PROJECT
    old=REMOTE_OLD if host=='a6000' else OLD
    env=dict(ENV,PYTHONPATH=f'{project.parents[2]}:{project}:{old}')
    if job['stage']=='label':env['CUDA_VISIBLE_DEVICES']=''
    unit='ebm-g20-'+job['id'].replace('_','-')+'-'+str(time.time_ns())
    argv=['systemd-run','--user','--wait','--pipe','--collect','--quiet',f'--unit={unit}',
        '--slice=drag-ebm-g20.slice',f'--working-directory={project}',
        f'--property=MemoryMax={costs(job)["memory_gb"]}G','--property=MemorySwapMax=512M','--property=OOMPolicy=kill']
    for k,v in env.items():argv.append(f'--setenv={k}={v}')
    argv.extend([PYTHON,'-u',str(root/'code/worker.py'),'--job',req])
    if host=='a6000':
        argv=['ssh','-o','BatchMode=yes','wrs-a6000',shlex.join(['env','XDG_RUNTIME_DIR=/run/user/1001',
            'DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1001/bus',*argv])]
    with (output/'stdout.log').open('a') as log:
        result=subprocess.run(argv,cwd=PROJECT,stdout=log,stderr=subprocess.STDOUT)
    if result.returncode:
        if host=='a6000':
            subprocess.run(['rsync','-a','--protect-args','wrs-a6000:'+str(REMOTE_ROOT/job['output'])+'/',str(output)+'/'],check=False,stdout=subprocess.DEVNULL)
        raise RuntimeError(f'{job["id"]} failed with {result.returncode}; inspect {output}/stdout.log')
    if host=='a6000':
        done=json.loads(subprocess.check_output(['ssh','wrs-a6000','cat '+shlex.quote(str(REMOTE_ROOT/job['output']/'done.json'))],text=True))
        transfer([*done['exports'],job['output']+'/done.json'],pull=True)
    assert valid(job);return read(output/'done.json')

def release_legacy_gate():
    previous=read(ROOT/'legacy_gate_before.json');save(OLD/'repair_first_gate.json',previous)
    # Retain the older coordinator if it is still draining; otherwise resume
    # its immutable jobs through its existing resumable scene scheduler.
    status=read(OLD/'status.json')
    if not Path(f'/proc/{status["pid"]}').exists():
        argv=['systemd-run','--user','--unit=drag-analytic-v4-wall-after-ebm-20261126',
            '--property=Restart=no',f'--working-directory={PROJECT}',
            f'--setenv=PYTHONPATH={PROJECT.parents[2]}:{PROJECT}:{OLD}',
            '--setenv=OMP_NUM_THREADS=1','--setenv=OPENBLAS_NUM_THREADS=1',
            '--setenv=DRAG_PARALLEL_LOCK=wall_coordinator.lock',
            '--setenv=DRAG_PARALLEL_HANDOFF=wall_handoff_state.json',
            '--setenv=DRAG_PREDECESSOR_SERVICE=drag-analytic-v4-completion-20261126.service',
            PYTHON,'-u',str(OLD/'wall_scheduler.py')]
        subprocess.run(argv,check=True)
    save(ROOT/'legacy_gate_released.json',{'released_at':time.time(),'reason':'All fourteen G20 models completed and evaluated'})

def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    lock=(ROOT/'coordinator.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    jobs=plan();done={k for k,j in jobs.items() if valid(j)};active={};failed={};attempts={}
    assembled={oid for oid in ORDER if (ROOT/'data'/oid/'dataset/ready.json').exists()}
    with ThreadPoolExecutor(max_workers=48) as executor:
        while True:
            for key in list(active):
                future,host=active[key]
                if not future.done():continue
                del active[key]
                try:
                    future.result();done.add(key);print('DONE',key,host,len(done),'/',len(jobs),flush=True)
                except Exception as exc:
                    attempts[key]=attempts.get(key,0)+1
                    # Failed training requires inspection; do not silently
                    # resume with incomplete RNG state or report success.
                    failed[key]=str(exc);print('FAILED',key,str(exc),flush=True)
            for oid in ORDER:
                if oid in assembled:continue
                chunks=[j for j in jobs.values() if j['stage']=='label' and j['object_id']==oid]
                if all(j['id'] in done for j in chunks):
                    try:
                        assemble(oid,chunks);assembled.add(oid)
                    except Exception as exc:
                        failed['assemble_'+oid]=str(exc)
            old=old_status();running=[(jobs[k],h) for k,(_,h) in active.items()]
            candidates=[j for k,j in jobs.items() if k not in done and k not in active and k not in failed
                and (j['stage']=='label' or j['object_id'] in assembled)]
            candidates.sort(key=lambda j:(0 if j['stage']=='train' else 1,ORDER.index(j['object_id']),j['id']))
            started=0
            for job in candidates:
                hosts=[h for h in ('a6000','local') if allowed(job,h,running,old)]
                if not hosts:continue
                host=min(hosts,key=lambda h:sum(costs(j)['cpu'] for j,hh in running if hh==h)/LIMITS[h]['cpu'])
                active[job['id']]=(executor.submit(execute,job,host),host);running.append((job,host));started+=1
                print('START',job['id'],host,flush=True)
                if started>=4:break
            save(ROOT/'status.json',{'pid':os.getpid(),'updated_at':time.time(),'completed':len(done),'total':len(jobs),
                'complete':len(done)==len(jobs),'assembled_objects':sorted(assembled),
                'running':{k:h for k,(_,h) in active.items()},'failed':failed,
                'allocation':{h:{k:sum(costs(j)[k] for j,hh in running if hh==h) for k in ('cpu','memory_gb')} for h in LIMITS},
                'legacy_running':old.get('running',{}),'protocol_sha256':sha(ROOT/'protocol.json')})
            if len(done)==len(jobs):break
            if not active and failed:raise RuntimeError('Training campaign has failed jobs; inspect status.json')
            time.sleep(3)
    subprocess.run([PYTHON,str(ROOT/'code/report.py')],check=True)
    release_legacy_gate()
    save(ROOT/'COMPLETE.json',{'completed_at':time.time(),'models':14,'epochs_each':80,
        'protocol_sha256':sha(ROOT/'protocol.json'),'report':'training_report.txt','legacy_gate_released':True})

if __name__=='__main__':main()
