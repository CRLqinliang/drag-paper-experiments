import copy
import json
from pathlib import Path
import pytest
from timing_sampling import freeze_selection, execution_samples, effective_selection, is_curve_sample


def manifest():
    records=[dict(task_id=str(t),seed=s,method=m) for t in range(10)
             for s in (0,1,2) for m in ('cma_j_esdp','cma_hard')]
    records += [dict(task_id=str(t),seed=s,method='cma_j_esdp')
                for t in range(10,60) for s in (0,1,2)]
    # Additional historical Bottle hard timings must not expand the cohort.
    records += [dict(task_id=str(t),seed=0,method='cma_hard') for t in range(10,60)]
    return {'manifest_hash':'frozen','timing':{'records':{'obj':{
        'refinement':copy.deepcopy(records),'repair':copy.deepcopy(records)}}}}


def test_fixed_historical_tasks_and_all_three_seeds_are_paired():
    m=manifest();before=copy.deepcopy(m);a=freeze_selection(m)
    assert m==before
    for rows in a['records']['obj'].values():
        assert len(rows)==60
        assert {r['task_id'] for r in rows}=={str(t) for t in range(10)}
        for method in ('cma_j_esdp','cma_hard'):
            assert {(r['task_id'],r['seed']) for r in rows if r['method']==method}=={
                (str(t),s) for t in range(10) for s in (0,1,2)}


def test_refinement_keeps_all_180_fig7_observations(tmp_path):
    p=tmp_path/'artifacts/freeze_obj';p.mkdir(parents=True)
    (p/'migration_audit.json').write_text(json.dumps({'replacements':{'0':'replacement'}}))
    m=manifest();a=freeze_selection(m)
    original=lambda *args:[dict(r,task_id='replacement' if r['task_id']=='0' else r['task_id'])
                          for r in m['timing']['records']['obj'][args[-1]]]
    rows=execution_samples(tmp_path,m,'obj','refinement',a,original)
    assert len(rows)==210
    assert sum(r['method']=='cma_j_esdp' for r in rows)==180
    selected=effective_selection(tmp_path,m,'obj','refinement',a)
    assert sum(is_curve_sample(r,selected) for r in rows)==60
    rows=execution_samples(tmp_path,m,'obj','repair',a,original)
    assert len(rows)==60


def test_missing_seed_cannot_silently_change_denominator():
    m=manifest()
    m['timing']['records']['obj']['repair']=[r for r in m['timing']['records']['obj']['repair']
        if not (r['method']=='cma_hard' and r['task_id']=='0' and r['seed']==2)]
    with pytest.raises(RuntimeError,match='ten historically paired'):
        freeze_selection(m)
