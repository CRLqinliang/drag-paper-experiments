"""Read-only audit of every experiment's effective pose-pair inputs."""
from pathlib import Path
from collections import Counter,defaultdict
import itertools
import json
import hashlib
import subprocess
import shlex
import sys
import time
import numpy as np

D=Path(__file__).resolve().parent
ROOT=D.parents[1]
sys.path.insert(0,str(ROOT))
PROJECT=ROOT.parents[1]
sys.path[:0]=[str(PROJECT.parents[2]),str(PROJECT)]
from new_experiment.ral_v2.analytic_rerun.common import read,rows,save,sha,campaign_manifest,activate
from independent_data_audit import geometry,pair_key

def load(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}

def signature(se2,pos,rot):
    endpoints=np.asarray(se2)[[0,-1]].copy();endpoints[:,2]=(endpoints[:,2]+np.pi)%(2*np.pi)-np.pi
    value=np.r_[endpoints.ravel(),np.asarray(pos).ravel(),np.asarray(rot).ravel()]
    return tuple(np.round(value,6))

def main():
    activate(ROOT);m=campaign_manifest(ROOT);required={};problems=[];warnings=[];report={'started_at':time.time(),'objects':{}}
    def need(path,expected=None):
        path=Path(path)
        if not path.is_file():raise ValueError('Missing input '+str(path))
        rel=str(path.relative_to(ROOT));actual=sha(path)
        if expected is not None and expected!=actual:raise ValueError('Changed input '+rel)
        if rel in required:assert required[rel]==actual
        required[rel]=actual
    for rel,value in m['frozen_files'].items():
        if any(part in rel for part in ('/audit/','/ranking/','inputs/sensitivity/','inputs/illustrations/')):need(ROOT/rel,value)
    need(ROOT/'manifest.json');need(ROOT/'timing_sampling_amendment.json')
    from timing_sampling import effective_selection
    amendment=read(ROOT/'timing_sampling_amendment.json')
    expected_inputs=read(ROOT/'crosshost_expected_inputs.json')
    for oid in m['objects']:
        base=ROOT/'data'/oid
        cohorts=read(base/'paired_cohorts.json');policy=read(base/'full_plan_policy_manifest.json')
        byid={r['task_id']:r for r in rows(base/'paired_audit_v1/tasks.jsonl')}
        bankrows={r['task_id']:r for r in rows(base/'paired_straight_bank_v1/tasks.jsonl')}
        need(base/'paired_cohorts.json');need(base/'full_plan_policy_manifest.json');need(base/'paired_audit_v1/tasks.jsonl');need(base/'paired_straight_bank_v1/tasks.jsonl')
        primary=['refinement_calibration','refinement_test','repair_calibration','repair_test']
        ids=[tid for split in primary for tid in cohorts[split]]
        assert [len(cohorts[s]) for s in primary]==[10,60,10,60]
        assert len(ids)==len(set(ids))==140
        assert len({pair_key(byid[t]) for t in ids})==140
        pids=[t for tids in policy['selected'].values() for t in tids]
        assert len(pids)==len(set(pids))==40 and all(len(tids)==10 for tids in policy['selected'].values())
        selected=set(ids+pids);main_geometry=set()
        for tid in selected:
            row=byid[tid];bp=base/'paired_straight_bank_v1'/f'{tid}.npz';ap=base/'paired_audit_v1'/row['npz']
            need(bp,expected_inputs.get(str(bp.relative_to(ROOT))));need(ap,expected_inputs.get(str(ap.relative_to(ROOT))))
            bank=load(bp);audit=load(ap)
            geometry(bank,row['start'],row['goal'],'se2')
            geometry(audit,row['start'],row['goal'],'straight_se2');geometry(audit,row['start'],row['goal'],'witness_se2')
            assert np.array_equal(bank['se2'],audit['straight_se2'])
            assert np.allclose(bank['pos0'][:2],row['start'][:2],atol=3e-6,rtol=0)
            assert np.allclose(bank['start'],row['start'],atol=3e-6,rtol=0)
            assert np.allclose(bank['goal'],row['goal'],atol=3e-6,rtol=0)
            assert tid in bankrows and int(row['stable_idx'])>=0
            assert not any('witness' in k for k in bank)
            if tid in ids:assert np.isfinite(row['witness_scores']['G20']['c_star'])
            main_geometry.add(signature(bank['se2'],bank['pos0'],bank['rot0']))
        for split in ('refinement_test','repair_test'):
            expected_kind='refinement' if split.startswith('refinement') else 'repair'
            assert all(byid[t]['g20_input_kind']==expected_kind for t in cohorts[split])
            assert Counter(byid[t]['g20_witness_stratum'] for t in cohorts[split])=={'c0':30,'cge1':30}
        rank_geometry=set()
        for task in m['ranking'][oid]:
            path=ROOT/'inputs'/oid/'ranking'/f"{task['task_id']}.npz";need(path,m['frozen_files'][str(path.relative_to(ROOT))]);z=load(path)
            geometry(z,z['start'],z['goal'],'se2');assert len(task['candidate_hashes'])==31
            rank_geometry.add(signature(z['se2'],z['pos0'],z['rot0']))
        assert len(rank_geometry)==len(m['ranking'][oid]);overlap=len(main_geometry&rank_geometry)
        if overlap:problems.append({'object_id':oid,'issue':'ranking/main endpoint overlap','count':overlap})
        migration=ROOT/'score_input_repairs'/oid/'migration.json'
        if migration.exists():
            need(migration);migrated=read(migration);assert migrated['complete'] and not migrated['missing_slots']
            tasks=migrated['tasks']
        else:
            measured={}
            for p in sorted((ROOT/'artifacts').glob(f'score_{oid}_*/metrics.json')):
                need(p)
                for row in read(p):measured[row['task_id']]=row
            tasks=[dict(t,candidates=measured[t['task_id']]['candidates']) for t in m['score_pool'][oid]]
        assert len(tasks)==len({t['task_id'] for t in tasks})==30
        score_geometry=set();candidate_count=0
        for task in tasks:
            candidates=task['candidates'];assert len(candidates)>=2
            ref=np.asarray(candidates[0]['se2']);sg=signature(ref,task['pos0'],task['rot0']);score_geometry.add(sg)
            for c in candidates:
                z={'se2':np.asarray(c['se2']),'pos0':np.asarray(task['pos0']),'rot0':np.asarray(task['rot0'])}
                geometry(z,ref[0],ref[-1],'se2');assert signature(z['se2'],z['pos0'],z['rot0'])==sg
                path=ROOT/c['mask_npz'];need(path);mask=load(path)
                assert mask['valid'].shape==(len(z['se2']),80)
                assert mask['drag_valid'].shape==(len(z['se2'])-1,80)
                assert str(mask['branch_convention'])==m['branch_convention'];candidate_count+=1
        assert len(score_geometry)==30
        timing={}
        for kind in ('refinement','repair'):
            selected_timing=effective_selection(ROOT,m,oid,kind,amendment)
            tids={r['task_id'] for r in selected_timing};assert len(tids)==10
            assert len(selected_timing)==60 and tids<=set(cohorts[kind+'_test'])
            assert all({r['seed'] for r in selected_timing if r['task_id']==tid}=={0,1,2} for tid in tids)
            timing[kind]=len(tids)
        for key in ('optimization_sensitivity_refinement','optimization_sensitivity_repair'):
            assert len(cohorts[key])==6 and set(cohorts[key])<=set(cohorts[key.replace('optimization_sensitivity_','')+'_test'])
        # Saved raw-straight labels and actual B-spline input classes are
        # separate from file completeness. Inspect existing execution records.
        actual=defaultdict(set)
        for path in (ROOT/'artifacts').glob(f'opt_{oid}_refinement_*/results/trials.jsonl'):
            for row in rows(path):
                if row['task_id'] in cohorts['refinement_test']:
                    actual[row['task_id']].add(float(row['initial_c_star']))
        admission=[]
        for tid,values in actual.items():
            if values!={float(byid[tid]['straight_scores']['G20']['c_star'])}:
                item={'object_id':oid,'task_id':tid,'saved_straight_C':byid[tid]['straight_scores']['G20']['c_star'],
                      'executed_initial_C':sorted(values),'missing_pose_data':False}
                admission.append(item);warnings.append(item)
        report['objects'][oid]={'refinement_test':60,'repair_test':60,'calibration_pairs':20,
            'ranking_test':len(rank_geometry),'ranking_candidates_per_pair':31,'score_selection':30,
            'score_candidate_trajectories':candidate_count,'policy_pairs':40,
            'policy_pairs_also_in_primary':len(set(pids)&set(ids)),
            'selected_unique_primary_and_policy':len(selected),'timing_pairs_each_kind':timing,
            'fig7_pairs':len(cohorts['refinement_test']),
            'budget_sensitivity_pairs_each_kind':6,'ranking_main_overlap':overlap,
            'score_main_overlap':len(score_geometry&main_geometry),
            'inputs_present_and_geometry_valid':True,'actual_initial_class_warnings':admission}
        print('PAIRS_OK',oid,report['objects'][oid],flush=True)
    sensitivity=m['sensitivity']
    for tid in sensitivity['task_ids']:
        p=ROOT/'inputs/sensitivity'/f'{tid}.npz';need(p);z=load(p)
        assert z['pos0'].shape==(3,) and z['rot0'].shape==(3,3)
        cp=ROOT/'inputs/sensitivity'/f'{tid}.json';need(cp)
        assert np.isfinite(np.asarray(read(cp)['controls'])).all()
    for case in m['illustrations']['cases']:
        for c in case['candidates']:
            need(ROOT/c['input'],c['source_sha256']);z=load(ROOT/c['input'])
            assert z['se2'].ndim==2 and z['se2'].shape[1]==3
    report['auxiliary']={'bottle_discretization_task_count':len(sensitivity['task_ids']),
        'bottle_discretization_panel_a_count':len(sensitivity['panel_a_task_ids']),
        'illustration_cases':len(m['illustrations']['cases'])}
    save(D/'expected_files.json',required)
    remote="""import pathlib,hashlib,json,sys,time
root=pathlib.Path('/home/lqin/drag_analytic_runs/analytic_branch_v4_20261124/wrs/wrs/HuGroup_Qin/Drag_project/ral_v2/analytic_branch_v4_20261124')
expected=json.load(sys.stdin);missing=[];changed=[]
for rel,want in expected.items():
 p=root/rel
 if not p.is_file():missing.append(rel);continue
 h=hashlib.sha256()
 with p.open('rb') as f:
  for block in iter(lambda:f.read(1048576),b''):h.update(block)
 if h.hexdigest()!=want:changed.append(rel)
print(json.dumps({'checked_files':len(expected),'missing':missing,'changed':changed,'passed':not(missing or changed),'checked_at':time.time()}))
"""
    response=subprocess.run(['ssh','-o','BatchMode=yes','wrs-a6000',
        '/home/lqin/miniconda3/envs/wrs/bin/python -c '+shlex.quote(remote)],input=json.dumps(required),text=True,capture_output=True,check=True)
    report['ssh']=json.loads(response.stdout);save(D/'ssh_check.json',report['ssh'])
    report.update(complete=True,input_files_checked=len(required),issues=problems,
        input_completeness_passed=not problems and report['ssh']['passed'],
        actual_input_class_warnings=warnings,finished_at=time.time(),
        wall_score_masks_status='Existing saved score masks predate all-wall amendment for first five objects. Full trajectory-mask revalidation is required before new downstream statistics; this is separate from pose-pair completeness.')
    save(D/'report.json',report)
    print('FINAL',report['input_completeness_passed'],'files',len(required),'ssh',report['ssh'],flush=True)

if __name__=='__main__':main()
