"""Independent completion audit of the five authorized Fig.8(a) repairs."""
from pathlib import Path
from collections import Counter
import numpy as np
import time

ROOT=Path(__file__).resolve().parent
from new_experiment.ral_v2.analytic_rerun.common import read,save,sha,digest
from repair_score_inputs import allocate,qualified
from new_experiment.ral_v2.analytic_rerun.scheduler import valid_done
import run_v3

m=read(ROOT/'manifest.json');jobs=read(ROOT/'jobs.json');report={};all_exports={}
for oid,expected in [('bottle',8),('bunny',9),('big_screwer',2),('mug',18),('pitcher',16)]:
    repair=ROOT/('score_wall_repairs/pitcher_v1' if oid=='pitcher' else f'score_wall_repairs/local_four_v1/{oid}')
    target=ROOT/'score_input_repairs'/oid;out=ROOT/f'artifacts/score_select_{oid}'
    payload=read(repair/'input.json');ready=read(repair/'READY.json');completed=read(repair/'COMPLETE.json')
    migration=read(target/'migration.json');source=read(target/'source.json')
    assert sha(target/'source.json')==migration['source_sha256']==ready['source_sha256']
    assert sha(target/'migration.json')==ready['migration_sha256']
    assert sha(repair/'mask_hashes.json')==ready['mask_hashes_sha256']
    for path,h in read(repair/'mask_hashes.json').items():assert sha(ROOT/path)==h
    generated=read(target/'accepted.json') if (target/'accepted.json').exists() else []
    tasks,mapping,missing=allocate(source['original'],source['scored'],source['reserves']+generated)
    assert not missing and len(tasks)==30 and len(mapping)==expected
    assert mapping==migration['replacements']
    assert [t['task_id'] for t in tasks]==[t['task_id'] for t in migration['tasks']]
    assert len({t['task_id'] for t in tasks})==30
    assert Counter(t['split'] for t in tasks)==Counter(t['split'] for t in payload['current_tasks'])
    assert all(qualified(t) for t in tasks)
    byid={t['task_id']:t for t in tasks}
    for old in payload['current_tasks']:
        final=byid[mapping.get(old['task_id'],old['task_id'])]
        assert final['split']==old['split']
        if old['task_id'] not in mapping:
            assert [c['se2'] for c in old['candidates']]==[c['se2'] for c in final['candidates']]
            assert old['pos0']==final['pos0'] and old['rot0']==final['rot0']
    endpoints=[digest([np.asarray(t['candidates'][0]['se2'])[[0,-1]].tolist(),t['pos0'],t['rot0']]) for t in tasks]
    assert len(set(endpoints))==30
    job=jobs['score_select_'+oid]
    dependencies={d:read(ROOT/jobs[d]['output']/'done.json')['result_hash'] for d in job['deps']}
    fp=run_v3.fingerprint(m,job,dependencies)
    done=valid_done(ROOT,job,fp)
    assert done and done['result_hash']==digest(done['exports'])
    recorded=completed.get('figure_job_result_hash',completed.get('result_hash'))
    assert recorded==done['result_hash']
    all_exports.update(done['exports'])
    cohort=read(out/'cohort.json');rows=read(out/'rows.json')
    assert cohort['n_tasks']==30 and set(cohort['task_ids'])==set(byid)
    assert cohort['sequence_budget']==10 and cohort['ik_failures_count']
    counts=Counter((r['task_id'],r['method']) for r in rows)
    methods=['Min-J-C1','Random-C1','Max-J-C1']
    assert counts==Counter({(tid,method):1 for tid in byid for method in methods})
    assert all(r['success_at_10'] is not None for r in rows)
    wall=read(out/'wall_score_metrics.json');assert len(wall)==30 and all(qualified(t) for t in wall)
    assert {t['task_id'] for t in wall}==set(byid)
    mask_count=0
    for t in wall:
        src={c['candidate_id']:c for c in byid[t['task_id']]['candidates']}
        assert set(src)=={c['candidate_id'] for c in t['candidates']}
        for c in t['candidates']:
            original=src[c['candidate_id']];assert c['se2']==original['se2']
            with np.load(ROOT/c['mask_npz']) as a,np.load(ROOT/original['mask_npz']) as b:
                for field in ['valid','drag_valid','branch_convention']:assert np.array_equal(a[field],b[field])
            mask_count+=1
    scene=read(out/'execution_overlay.json')['downstream_wall_amendment']
    assert scene['all_downstream_objects_have_wall'] and scene['policy_sha256']==sha(ROOT/'downstream_wall_amendment.json')
    report[oid]={'tasks':30,'retained':30-expected,'replaced':expected,'splits':dict(Counter(t['split'] for t in tasks)),
        'planning_rows':len(rows),'candidates_independently_revalidated':mask_count,'exports_verified':len(done['exports']),
        'result_hash':done['result_hash'],'fingerprint':fp,'all_methods_complete':True,'wall_masks_identical_to_collected_masks':True,
        'success_at_10':{method:sum(r['success_at_10'] for r in rows if r['method']==method)/30 for method in methods}}
    print(oid,'PASS',report[oid]['exports_verified'],'exports',mask_count,'candidate masks',flush=True)
result={'verified_at':time.time(),'objects':report,'all_five_repairs_complete':True,'tasks':150,'replaced':53,
        'canonical_exports_verified':len(all_exports),'export_hashes':all_exports,'main_coordinator_restarted':False,
        'coordinator_collection_pending':True,'manifest_hash':m['manifest_hash']}
save(ROOT/'score_wall_repairs/verification_20261126.json',result)
print('PASS all five Fig.8(a) repaired cohorts, canonical results and exports',flush=True)
