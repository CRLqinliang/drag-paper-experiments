import pytest
from contrast import aggregate, outcomes, shortlists


def test_same_eligible_pool_and_deterministic_ties():
    soft=[{'candidate_id':c,'eligible':c!='excluded'} for c in ['b','a','excluded']]
    scores={m:{c:{s:v for s in ['esdp','pos','best']} for c,v in [('a',1),('b',1),('excluded',-100)]}
            for m in ['old','new']}
    lists=shortlists(soft,scores,k=1)
    assert all(v==['a'] for v in lists.values())


def test_new_oracle_selection_includes_initial_and_rejects_missing_labels():
    label=lambda cid,c,j:dict(candidate_id=cid,c_star=c,j_shgdp=j,hard_pass=True)
    labels={'tau0':label('tau0',1,2),'a':label('a',0,5),'b':label('b',1,1)}
    result=outcomes({'old_esdp':['a'],'new_esdp':['b']},labels,1)
    assert result['old_esdp']['zero_release']
    assert not result['new_esdp']['zero_release']
    labels['tau0']=label('tau0',0,0)
    assert outcomes({'new_esdp':['b']},labels,0)['new_esdp']['zero_release']
    with pytest.raises(ValueError,match='Unverified'):
        outcomes({'new_esdp':['unverified']},labels,0)


def test_partial_objects_have_no_rate_and_existing_zero_is_excluded():
    protocol={'objects':['o'],'cases':[{'object_id':'o'}]*3}
    names=[m+'_'+s for m in ['old','new'] for s in ['esdp','pos','best']]
    def row(t,eligible,old,new):
        return {'object_id':'o','task_id':t,'seed':0,'initial_c_star':1 if eligible else 0,
            'refinement_eligible':eligible,'outcomes':{k:{'zero_release':old if k.startswith('old') else new,'decreased':False} for k in names},
            'pool_has_C0':True,'shortlists':{k:['a'] for k in names},'new_score_max_error':0,
            'new_esdp_top10_replay_exact':True,'additional_hard_checks':0}
    records=[row('a',True,False,True),row('b',True,False,False)]
    assert 'R0' not in aggregate(protocol,records)['objects']['o']
    records.append(row('excluded',False,True,True))
    summary=aggregate(protocol,records)
    assert summary['complete']
    obj=summary['objects']['o']
    assert obj['n_analyzed']==2 and obj['n_excluded']==1
    assert obj['R0']['old_esdp']==0 and obj['R0']['new_esdp']==.5
    assert obj['paired_new_minus_old_esdp']['n_tasks']==2


def test_legacy_model_is_read_only_and_canonical_loader_still_rejects_it():
    import hashlib
    from pathlib import Path
    import torch
    from contrast import load_diagnostic_model
    from experiment.ik_branch import BranchConventionError
    path=Path(__file__).parent/'models_old/bottle.pt'
    before=hashlib.sha256(path.read_bytes()).hexdigest()
    runtime,h,t=load_diagnostic_model(path,torch.device('cpu'),legacy=True)
    checkpoint=torch.load(path,map_location='cpu',weights_only=False)
    assert checkpoint.get('branch_convention') is None
    assert h==checkpoint['calibration']['h_e'] and t==checkpoint['calibration']['t_e']
    for name,value in runtime.model.state_dict().items():
        assert torch.equal(value,checkpoint['model_state_dict'][name])
    assert hashlib.sha256(path.read_bytes()).hexdigest()==before
    with pytest.raises(BranchConventionError):
        load_diagnostic_model(path,torch.device('cpu'),legacy=False)
