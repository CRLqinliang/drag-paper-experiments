"""SSH-only repair of endpoint-invalid score tasks, independent of planning outcomes."""
from pathlib import Path
from copy import deepcopy
from collections import Counter
import json
import multiprocessing as mp
import os
import shutil
import socket
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parents[1]
OUT=ROOT/'score_wall_repairs/pitcher_v1'
sys.path.insert(0,str(PROJECT))
from new_experiment.ral_v2.analytic_rerun.common import read,save,sha,digest,activate
from repair_score_inputs import qualified,allocate,curve_task

W={}

def initialize():
    os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    activate(ROOT)
    from native_memory_policy import configure
    configure()
    from wall_scene import install_factory,SCENE
    install_factory()
    from new_experiment.ral_v2.analytic_rerun.steps import config
    from new_experiment.ral_v2.attach_full40_masks import _load_robot_and_object
    m=read(ROOT/'manifest.json');m['manifest_hash']=digest([m['manifest_hash'],SCENE,sha(ROOT/'downstream_wall_amendment.json')])
    _,_,_,_,stables,rm=_load_robot_and_object('pitcher')
    W.update(manifest=m,cfg=config('pitcher'),stables=stables,rm=rm)

def work(item):
    import numpy as np
    from new_experiment.ral_v2.analytic_rerun.steps import graph
    from new_experiment.ral_v2.analytic_rerun.studies import score
    from new_experiment.ral_v2.attach_full40_masks import _pos0_rot0_for_start
    from new_experiment.ral_v2.straight_bank import build_straight_trajectory
    from new_experiment.ral_v2.objects import get_object
    from new_experiment.ral_v2.generate_paired_endpoints import _release_heap
    kind=item['kind']
    if kind=='metadata':return {'stable_count':len(W['stables'])}
    if kind in ('reserve','diagnose'):
        task=item['task'];tid=task['task_id'];se2=np.asarray(task['candidates'][0]['se2'])
        pos,rot=np.asarray(task['pos0']),np.asarray(task['rot0'])
        directory=OUT/('diagnosis' if kind=='diagnose' else 'reserves')/tid
    else:
        ep=item['endpoint'];tid=ep['endpoint_id'];directory=OUT/'attempts'/f"{item['attempt']:06}_{tid}"
        pos,rot=_pos0_rot0_for_start(ep['start'],*W['stables'][ep['stable_idx']][:2],W['rm'])
        se2=build_straight_trajectory(ep['start'],ep['goal'],object_radius=get_object('pitcher').object_radius)['se2']
    marker=directory/'result.json'
    if marker.exists():return read(marker)
    directory.mkdir(parents=True,exist_ok=True)
    try:
        _,ends=graph(ROOT,W['manifest'],'pitcher',se2[[0,-1]],pos,rot,subset='G10',downstream=True,cache=kind!='diagnose')
        counts=[int(ends['valid'][i].sum()) for i in (0,1)]
        result={'task_id':tid,'kind':kind,'endpoint_mode_counts':counts,'qualified':False}
        if kind=='diagnose':
            assert min(counts)==0,'Saved endpoint invalidity did not reproduce'
            result['independently_confirmed_endpoint_invalid']=True
        elif min(counts)==0:result['reason']='endpoint_invalid'
        else:
            if kind=='new':
                gm,_=graph(ROOT,W['manifest'],'pitcher',se2,pos,rot,subset='G10',downstream=True)
                if gm['c_star']!=1:
                    result['reason']='straight_not_C1';save(marker,result);return result
                task=curve_task('pitcher',ep,se2,pos,rot,item['split'],W['cfg'])
                task['collection_attempt']=item['attempt']
            local=deepcopy(W['manifest']);local['score_pool']={'pitcher':[task]}
            save(directory/'geometry.json',task)
            score(ROOT,local,{'object_id':'pitcher','start':0,'end':1},directory)
            measured=read(directory/'metrics.json')[0]
            result.update(qualified=qualified(measured),reason='measured')
            if result['qualified']:result['task']={**task,'candidates':measured['candidates']}
        save(marker,result);return result
    finally:_release_heap()

def snapshot_current(payload):
    records=read(ROOT/'artifacts/score_select_pitcher/wall_score_metrics.json')
    assert {t['task_id'] for t in records}=={t['task_id'] for t in payload['current_tasks']}
    scored={}
    for record in records:
        record=deepcopy(record)
        for c in record['candidates']:
            src=ROOT/c['mask_npz'];dest=OUT/'retained_masks'/src.name
            dest.parent.mkdir(exist_ok=True);shutil.copy2(src,dest)
            c['mask_npz']=str(dest.relative_to(ROOT))
        scored[record['task_id']]=record
    save(OUT/'current_wall_scored.json',scored)
    return scored

def collect(payload):
    from new_experiment.ral_v2.straight_bank import sample_endpoints,pair_key
    if (OUT/'READY.json').exists():return read(OUT/'READY.json')
    scored=read(OUT/'current_wall_scored.json') if (OUT/'current_wall_scored.json').exists() else snapshot_current(payload)
    current=payload['current_tasks'];bad=[t for t in current if not qualified(scored[t['task_id']])]
    assert len(bad)==16
    state=read(OUT/'collection_state.json') if (OUT/'collection_state.json').exists() else {
        'next_attempt':payload['attempt_start'],'accepted':[],'counts':{}}
    with mp.get_context('spawn').Pool(payload['workers'],initializer=initialize,maxtasksperchild=24) as pool:
        diagnosis=pool.map(work,[{'kind':'diagnose','task':t} for t in bad],chunksize=1)
        save(OUT/'endpoint_diagnosis.json',diagnosis)
        reserves=pool.map(work,[{'kind':'reserve','task':t} for t in payload['historical_reserves']],chunksize=1)
        available=[r['task'] for r in reserves if r['qualified']]+state['accepted']
        stable_count=pool.apply(work,({'kind':'metadata'},))['stable_count']
        forbidden={pair_key(start,goal,stable) for stable,start,goal in payload['forbidden_pairs']}
        while True:
            tasks,mapping,missing=allocate(current,scored,available)
            save(OUT/'progress.json',{'updated_at':time.time(),'phase':'collection','invalid_slots':len(bad),
                'replacements_ready':len(mapping),'remaining':len(missing),'next_attempt':state['next_attempt'],
                'retained_current_tasks':len(current)-len(bad),'workers':payload['workers']})
            if not missing:break
            if state['next_attempt']>=payload['attempt_cap']:raise RuntimeError('Original attempt cap reached')
            batch=[]
            # The destination split is fixed before any result in this batch is seen.
            split=missing[0]['split']
            for _ in range(payload['batch_size']):
                if state['next_attempt']>=payload['attempt_cap']:break
                attempt=state['next_attempt'];state['next_attempt']+=1
                ep=sample_endpoints('pitcher',1,seed=505+31000+attempt,n_stable=stable_count)[0]
                if pair_key(ep['start'],ep['goal'],ep['stable_idx']) in forbidden:
                    state['counts']['duplicate']=state['counts'].get('duplicate',0)+1;continue
                batch.append({'kind':'new','endpoint':ep,'attempt':attempt,'split':split})
            for result in pool.map(work,batch,chunksize=1):
                reason=result['reason'];state['counts'][reason]=state['counts'].get(reason,0)+1
                if result['qualified']:
                    task=result['task'];state['accepted'].append(task);available.append(task)
                    forbidden.add(pair_key(task['start'],task['goal'],task['stable_idx']))
                    print('ACCEPT',task['task_id'],task['split'],'attempt',task['collection_attempt'],flush=True)
            save(OUT/'collection_state.json',state)
        assert len(tasks)==30 and len({t['task_id'] for t in tasks})==30
        assert Counter(t['split'] for t in tasks)==Counter(t['split'] for t in current)
        assert len(mapping)==16 and all(qualified(t) for t in tasks)
        for old,new in zip(current,tasks):
            if qualified(scored[old['task_id']]):
                assert old['task_id']==new['task_id']
                assert [c['se2'] for c in old['candidates']]==[c['se2'] for c in new['candidates']]
        source={'manifest_hash':payload['manifest_hash'],'original':current,'scored':scored,
            'reserves':available,'forbidden_pairs':payload['forbidden_pairs'],
            'historical_source':payload['historical_source'],'wall_scene':True,
            'repair_input_sha256':sha(OUT/'input.json'),'planning_results_used':False}
        save(OUT/'source.json',source)
        parent=payload['previous_migration']['replacements']
        composed={}
        for original in read(ROOT/'manifest.json')['score_pool']['pitcher']:
            tid=original['task_id'];middle=parent.get(tid,tid);final=mapping.get(middle,middle)
            if final!=tid:composed[tid]=final
        migration={'manifest_hash':payload['manifest_hash'],'object_id':'pitcher','complete':True,
            'original_n':30,'retained_original_n':14,'replacements':mapping,'missing_slots':[],
            'tasks':tasks,'planning_results_used':False,'source_sha256':sha(OUT/'source.json'),
            'rule':'Only independently endpoint-invalid slots; historical reserves then original endpoint/curve sampler; same split/count',
            'parent_migration_sha256':payload['previous_migration_sha256'],'composed_replacements':composed,
            'repair_input_sha256':sha(OUT/'input.json'),'updated_at':time.time()}
        save(OUT/'migration.json',migration)
        masks={c['mask_npz']:sha(ROOT/c['mask_npz']) for t in tasks for c in t['candidates']}
        save(OUT/'mask_hashes.json',masks)
        ready={'completed_at':time.time(),'tasks':30,'retained':14,'replaced':16,
            'splits':dict(Counter(t['split'] for t in tasks)),'source_sha256':sha(OUT/'source.json'),
            'migration_sha256':sha(OUT/'migration.json'),'mask_hashes_sha256':sha(OUT/'mask_hashes.json'),
            'planning_results_used_for_selection':False}
        save(OUT/'READY.json',ready);return ready

def main():
    assert socket.gethostname()=='WRS-A6000','This repair is authorized on SSH'
    activate(ROOT)
    payload=read(OUT/'input.json');assert payload['manifest_hash']==read(ROOT/'manifest.json')['manifest_hash']
    assert payload['repair_code_sha256']==sha(Path(__file__))
    ready=collect(payload)
    target=ROOT/'score_input_repairs/pitcher'
    for name in ('source.json','migration.json'):
        backup=OUT/('previous_'+name)
        if not backup.exists():shutil.copy2(target/name,backup)
        shutil.copy2(OUT/name,target/name)
    # Independently reconstruct the production adapter's allocation, including
    # its historical generated reserve file, before invoking the worker.
    source=read(target/'source.json');generated=read(target/'accepted.json')
    tasks,mapping,missing=allocate(source['original'],source['scored'],source['reserves']+generated)
    assert not missing and mapping==read(target/'migration.json')['replacements']
    save(OUT/'ACTIVATED.json',dict(ready,activated_at=time.time()))
    save(OUT/'progress.json',dict(ready,phase='planning_retry',updated_at=time.time()))
    request='requests/score_select_pitcher.json'
    subprocess.run([sys.executable,str(ROOT/'worker_launcher.py'),'-m','new_experiment.ral_v2.analytic_rerun',
        'worker','--root',str(ROOT),'--request',request],check=True)
    done=read(ROOT/'artifacts/score_select_pitcher/done.json')
    for rel,h in done['exports'].items():assert sha(ROOT/rel)==h
    assert read(ROOT/'artifacts/score_select_pitcher/cohort.json')['n_tasks']==30
    save(OUT/'COMPLETE.json',{'completed_at':time.time(),'tasks':30,'retained':14,'replaced':16,
        'figure_job_result_hash':done['result_hash'],'migration_sha256':sha(target/'migration.json')})
    print('COMPLETE Pitcher wall repair and Fig8(a) planning',flush=True)

if __name__=='__main__':
    from new_experiment.ral_v2.analytic_rerun.common import locked
    with locked(OUT/'driver.lock',blocking=False):main()
