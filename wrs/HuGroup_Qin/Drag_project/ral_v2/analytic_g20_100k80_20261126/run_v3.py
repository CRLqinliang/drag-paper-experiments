"""Bounded two-host execution of the new-EBM campaign, with no time stop."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parents[1]
PARENT=PROJECT/'ral_v2/analytic_branch_v4_20261124'
sys.path.insert(0,str(PROJECT))
from new_experiment.ral_v2.analytic_rerun.common import read,save,digest,sha
from new_experiment.ral_v2.analytic_rerun.scheduler import execute_host,valid_done,job_fingerprint
from deadline_scheduler import charge,is_surrogate_search
from reuse import reusable,import_result
from wall_scene import fingerprint as wall_fingerprint

def fingerprint(manifest,job,dependencies):
    return wall_fingerprint(manifest,job,dependencies,job_fingerprint,sha(ROOT/'downstream_wall_amendment.json'))

def costs(job,host):
    return charge(job,host)

def fits(job,name,host,active):
    if job['stage'] in ('train','freeze'):
        raise RuntimeError('A required immutable model/task import is missing: '+job['id'])
    if job['stage'] in ('timing','fig7') and name!='a6000':return False
    if job['stage']=='summary' and name!='local':return False
    if (job['exclusive'] and active) or any(j['exclusive'] for j in active):return False
    if is_surrogate_search(job) and sum(is_surrogate_search(j) for j in active)>=host['surrogate_limit']:return False
    if job['stage']=='ranking' and sum(j['stage']=='ranking' for j in active)>=host['ranking_limit']:return False
    if name=='local':
        # The 1080 Ti cannot safely share an EBM batch with another inference job.
        infer=lambda j: bool(costs(j,host)['gpu']) or j['stage']=='ranking'
        if infer(job) and any(infer(j) for j in active):return False
    entries=[costs(j,host) for j in [*active,job]]
    return all(sum(c[k] for c in entries)<=host[k] for k in ('cpu','memory_gb','gpu','vram_gb'))

def priority(job):
    st=job['stage'];a=job['args']
    value={'merge':140,'downstream':135,'optimize':110,'ranking':100,'expand':90,
           'timing':105,'fig7':106,'score_select':85,'summary':-100}.get(st,50)
    if st=='optimize':
        method=a.get('method')
        value=120 if method=='cma_j_esdp' else (110 if is_surrogate_search(job) else 80)
    order=('pitcher','bottle','bunny','big_screwer','mug','long_bench','big_box')
    return (-value,order.index(a['object_id']) if a.get('object_id') in order else 9,
            0 if a.get('kind')=='refinement' else 1,job['id'])

def external_baselines(jobs):
    state=read(ROOT/'scheduler_v3_handoff.json')
    result={}
    legacy=ROOT/'external_baselines.json'
    if legacy.exists():
        for item in read(legacy):
            check=subprocess.run(['systemctl','--user','is-active',item['unit']],capture_output=True,text=True)
            if check.stdout.strip() in ('active','activating'):result[item['job']]=item['host']
    manifest=read(ROOT/'manifest.json')
    # An adopted done marker may precede its final rsync exports. Keep the
    # reservation until all immutable exports are locally present and valid.
    for key,host in state['adopted'].items():
        if key not in jobs:continue
        marker=ROOT/jobs[key]['output']/'done.json'
        complete=False
        if marker.exists():
            d=read(marker)
            complete=all((ROOT/rel).is_file() and sha(ROOT/rel)==h for rel,h in d['exports'].items())
        if not complete and any(Path(f'/proc/{pid}').exists() for pid in state['owners']):
            result[key]=host
    return result

def main():
    from new_experiment.ral_v2.analytic_rerun.common import campaign_manifest
    from new_experiment.ral_v2.analytic_rerun.__main__ import verify_sources
    from model_binding import validate
    manifest=campaign_manifest(ROOT);jobs=read(ROOT/'jobs.json')
    assert digest(jobs)==manifest['jobs_hash'];verify_sources(ROOT,manifest);validate(ROOT)
    lock=(ROOT/'coordinator_v3.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    hosts={k:dict(v,name=k) for k,v in read(ROOT/'hosts.json').items()}
    for k,v in read(ROOT/'parallel_resources.json').items():hosts[k].update(v)
    hosts['local'].update(gpu=1,ranking_limit=1)
    hosts['a6000'].update(ranking_limit=2)
    done={};active={};failed={};retries={}
    # Verify imported results and resume new results strictly in dependency order.
    while True:
        count=len(done)
        for key,j in jobs.items():
            if key in done or not all(d in done for d in j['deps']):continue
            fp=fingerprint(manifest,j,{d:done[d]['result_hash'] for d in j['deps']})
            try:d=valid_done(ROOT,j,fp)
            except RuntimeError as exc:
                if 'missing or changed result' not in str(exc):raise
                continue
            if d:done[key]=d
        if len(done)==count:break
    print('RESTORED',len(done),'/',len(jobs),'new EBM binding',sha(ROOT/'model_binding.json'),flush=True)
    executor=ThreadPoolExecutor(max_workers=48)
    if True:
        while len(done)<len(jobs):
            for key in list(active):
                future,host=active[key]
                if not future.done():continue
                del active[key]
                try:
                    done[key]=future.result();print('DONE',key,host,len(done),'/',len(jobs),flush=True)
                except Exception as exc:
                    retries[key]=retries.get(key,0)+1
                    with (ROOT/'attempts.jsonl').open('a') as stream:
                        stream.write(json.dumps({'job':key,'host':host,'attempt':retries[key],
                            'time':time.time(),'error':str(exc)})+'\n')
                    if retries[key]>=2:failed[key]=str(exc)
                    print('FAILED' if key in failed else 'RETRY',key,str(exc),flush=True)
            external=external_baselines(jobs)
            ready=sorted((j for k,j in jobs.items() if k not in done and k not in active
                and k not in failed and k not in external and all(d in done for d in j['deps'])),key=priority)
            for job in ready:
                fp=fingerprint(manifest,job,{d:done[d]['result_hash'] for d in job['deps']})
                try:existing=valid_done(ROOT,job,fp)
                except RuntimeError as exc:
                    if 'missing or changed result' not in str(exc):raise
                    print('WAIT incomplete adopted transfer',job['id'],flush=True);continue
                if existing:
                    done[job['id']]=existing;print('COLLECT',job['id'],flush=True);continue
                # Collect late baseline completions from the stopped predecessor.
                if reusable(job) and job['stage']!='score_select':
                    result=import_result(ROOT,PARENT,job,fp)
                    if result:
                        done[job['id']]=result;print('REUSE',job['id'],flush=True);continue
                choices=[]
                for name,host in hosts.items():
                    busy=[jobs[k] for k,(_,h) in active.items() if h==name]
                    busy.extend(jobs[k] for k,h in external.items() if h==name)
                    if fits(job,name,host,busy):
                        load=sum(costs(j,host)['cpu'] for j in busy)/host['cpu']
                        choices.append((load+(0 if name=='a6000' and job['gpu'] else .05),name))
                if not choices:continue
                name=min(choices)[1]
                active[job['id']]=(executor.submit(execute_host,ROOT,jobs,job,hosts[name],fp),name)
                print('START',job['id'],name,flush=True)
            allocation={}
            for name,host in hosts.items():
                busy=[jobs[k] for k,(_,h) in active.items() if h==name]
                busy.extend(jobs[k] for k,h in external.items() if h==name)
                allocation[name]={v:sum(costs(j,host)[v] for j in busy) for v in ('cpu','memory_gb','gpu','vram_gb')}
            save(ROOT/'status.json',{'updated_at':time.time(),'pid':os.getpid(),'complete':len(done)==len(jobs),
                'completed':len(done),'total':len(jobs),'running':{k:h for k,(_,h) in active.items()},
                'failed':failed,'adopted_running':external,'allocation':allocation,
                'model_binding_sha256':sha(ROOT/'model_binding.json'),'all_model_dependent_jobs_use_new_ebm':True,
                'manifest_hash':manifest['manifest_hash'],'scheduler':'new_ebm_two_host_v3', 'scheduler_sha256':sha(Path(__file__)),
                'automatic_stop_enabled':False,
                'completed_by_stage':{st:sum(jobs[k]['stage']==st for k in done) for st in sorted({j['stage'] for j in jobs.values()})}})
            if not active and not external and len(done)<len(jobs):
                raise RuntimeError('Incomplete campaign: '+str(failed))
            time.sleep(3)
    save(ROOT/'COMPLETE.json',{'completed_at':time.time(),'jobs':len(done),
        'model_binding_sha256':sha(ROOT/'model_binding.json'),'manifest_hash':manifest['manifest_hash']})

if __name__=='__main__':
    try:main()
    except BaseException:
        import traceback
        detail=traceback.format_exc();print(detail,flush=True)
        save(ROOT/'scheduler_error.json',{'time':time.time(),'traceback':detail})
        raise
