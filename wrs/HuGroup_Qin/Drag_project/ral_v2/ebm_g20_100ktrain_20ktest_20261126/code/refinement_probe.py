"""Frozen-pool retrieval of already verified C0 candidates; no success imputation."""
import gc
import math
import numpy as np
from data import ROOT,OLD,read,save,sha,load

def run(oid,checkpoint,out):
    import torch
    from dataclasses import replace
    from new_experiment.ral_v2.analytic_rerun.steps import config
    from new_experiment.common.pool_utils import make_repair_config
    from new_experiment.core.ebm_bridge import load_calibrated_runtime,make_local_cost_fn
    from new_experiment.core.mode_index import ModeIndex,action_matrix
    from new_experiment.ral_v2.refinement_run import _score_ctrl_batch,refinement_weights
    parent=OLD/'diagnostics/refinement_model_v2_20261126';protocol=read(parent/'protocol.json')
    cases=[c for c in protocol['cases'] if c['object_id']==oid]
    runtime,h,t=load_calibrated_runtime(str(checkpoint),torch.device('cuda'))
    features=torch.as_tensor(np.load(ROOT/'data'/oid/'grasps.npy'),dtype=torch.float32)
    cfg=replace(make_repair_config(config(oid)),lambda_rg=.125,lambda_sw=.125)
    mi=ModeIndex(20,8);A=action_matrix(mi,cfg.mu_rg,cfg.mu_sw,dtype=torch.float64)
    records=[]
    for case in cases:
        key=f"{oid}_{case['task_id']}_{case['seed']}";target=out/'refinement_cases'/f'{key}.json'
        if target.exists():
            result=read(target);assert result['checkpoint_sha256']==sha(checkpoint)
            records.append(result);continue
        previous=read(parent/'cases'/f'{key}.json')
        assert previous['protocol_sha256']==sha(parent/'protocol.json')
        for rel in (case['candidate_json'],case['candidate_npz'],case['bank_npz']):
            assert sha(OLD/rel)==protocol['file_sha256'][rel]
        blob=read(OLD/case['candidate_json']);z=load(OLD/case['candidate_npz']);bank=load(OLD/case['bank_npz'])
        ctrl0=z['ctrl0'];ctrls=z['soft_ctrl'];mask=np.zeros(len(ctrl0),bool);mask[1:-1]=True
        fn=make_local_cost_fn(runtime,features,list(range(20)),torch.as_tensor(bank['pos0'],dtype=torch.float32),
                              torch.as_tensor(bank['rot0'],dtype=torch.float32),h,t,gamma_e=32)
        values=[]
        with torch.no_grad():
            for first in range(0,len(ctrls),10):
                evaluated=_score_ctrl_batch(ctrls[first:first+10],torch.as_tensor(ctrl0,dtype=torch.float64),
                    fn,A,refinement_weights('cma_j_esdp'),cfg,mask,mi)
                values.extend({'esdp':float(v.j_pr),'pos':float(v.j_pos),'best':float(v.j_best)} for v,_ in evaluated)
        scores={c['candidate_id']:v for c,v in zip(blob['soft'],values)}
        eligible=[c['candidate_id'] for c in blob['soft'] if c['eligible']]
        labels=previous['verified_new_oracle_labels']
        known0={cid for cid,v in labels.items() if cid!='tau0' and v['hard_pass'] and v['c_star']==0}
        outcome={}
        for objective in ('esdp','pos','best'):
            assert all(math.isfinite(scores[c][objective]) for c in eligible)
            ranked=sorted(eligible,key=lambda c:(scores[c][objective],c));new=ranked[:10]
            old=previous['shortlists']['new_'+objective]
            outcome[objective]={'old_known_C0_hit':bool(set(old)&known0),'new_known_C0_hit':bool(set(new)&known0),
                'new_unverified_top10':sum(c not in labels for c in new),
                'old_top10':old,'new_top10':new,
                'best_known_C0_rank':min((ranked.index(c)+1 for c in known0 if c in ranked),default=None)}
        result={'checkpoint_sha256':sha(checkpoint),'task_id':case['task_id'],'seed':case['seed'],
            'refinement_eligible':previous['refinement_eligible'],'known_C0_candidates':len(known0),
            'outcomes':outcome,'parent_case_sha256':sha(parent/'cases'/f'{key}.json')}
        save(target,result);records.append(result);gc.collect()
    eligible=[r for r in records if r['refinement_eligible']]
    summary={'object_id':oid,'complete':len(records)==len(cases),'n_cases':len(records),
        'eligible_cases':len(eligible),'interpretation':'Conditional retrieval on fixed old-generated pools; only already verified C0 labels count. Unverified new Top10 candidates are explicitly counted, not declared failures. These are lower bounds, not fresh R0 or new CMA search outcomes.',
        'scores':{objective:{'old_known_C0_hits':sum(r['outcomes'][objective]['old_known_C0_hit'] for r in eligible),
            'new_known_C0_hits':sum(r['outcomes'][objective]['new_known_C0_hit'] for r in eligible),
            'new_unverified_top10_candidates':sum(r['outcomes'][objective]['new_unverified_top10'] for r in eligible)}
            for objective in ('esdp','pos','best')}}
    save(out/'refinement_probe.json',summary)

