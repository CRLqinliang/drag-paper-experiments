from pathlib import Path
from collections import defaultdict
import gc
import numpy as np
D=Path(__file__).resolve().parent;R=D.parents[1]

def main():
 from new_experiment.ral_v2.analytic_rerun.common import activate,read,save,sha
 activate(R)
 import torch
 torch.set_num_threads(1)
 from native_memory_policy import configure
 configure()
 from dataclasses import replace
 from contrast import load_diagnostic_model
 from new_experiment.ral_v2.analytic_rerun.steps import config
 from new_experiment.common.pool_utils import make_repair_config
 from new_experiment.core.ebm_bridge import load_grasp_features,make_local_cost_fn
 from new_experiment.core.mode_index import ModeIndex,action_matrix
 from new_experiment.ral_v2.refinement_run import _score_ctrl_batch,refinement_weights
 from new_experiment.ral_v2.objects import get_object
 from new_experiment.ral_v2.grasp_manifest import load_grasp_manifest
 p=read(D/'protocol.json');plan=read(D/'historical_score_replay_plan.json');assert plan['protocol_sha256']==sha(D/'protocol.json')
 cases={(c['object_id'],c['task_id'],c['seed']):c for c in p['cases']};by=defaultdict(list)
 for ref in plan['references']:by[ref['object_id']].append(ref)
 result={'passed':False,'protocol_sha256':sha(D/'protocol.json'),'batches':0,'candidates':0,'objects':{}}
 for oid,refs in by.items():
  cfg=replace(make_repair_config(config(oid)),lambda_rg=.125,lambda_sw=.125);mi=ModeIndex(20,8);A=action_matrix(mi,cfg.mu_rg,cfg.mu_sw,dtype=torch.float64)
  feat=torch.as_tensor(load_grasp_features(str(get_object(oid).grasp_fps40_path)),dtype=torch.float32)[load_grasp_manifest(oid)['G20_indices']]
  rt,h,t=load_diagnostic_model(R/p['models'][oid]['old']['checkpoint'],torch.device('cuda'),legacy=True);errors=[]
  for ref in refs:
   c=cases[oid,ref['task_id'],ref['seed']]
   with np.load(R/c['candidate_npz']) as z:ctrl0=z['ctrl0'];ctrls=z['soft_ctrl'][:10]
   with np.load(R/c['bank_npz']) as z:pos=z['pos0'];rot=z['rot0']
   mask=np.zeros(len(ctrl0),bool);mask[1:-1]=True
   fn=make_local_cost_fn(rt,feat,list(range(20)),torch.as_tensor(pos,dtype=torch.float32),torch.as_tensor(rot,dtype=torch.float32),h,t,gamma_e=32)
   with torch.no_grad():data=_score_ctrl_batch(ctrls,torch.as_tensor(ctrl0,dtype=torch.float64),fn,A,refinement_weights('cma_j_esdp'),cfg,mask,mi)
   actual={f'cma_g0_{i}':float(terms.j_pr) for i,(terms,_) in enumerate(data)}
   errors.extend(abs(actual[x['candidate_id']]-x['j_pr']) for x in ref['first_generation'])
   result['batches']+=1;result['candidates']+=10
  result['objects'][oid]={'batches':len(refs),'max_score_error':max(errors),'passed':max(errors)<2e-4}
  print(oid,result['objects'][oid],flush=True)
  save(D/'historical_score_preflight.json',result)
  del rt,fn;gc.collect();torch.cuda.empty_cache()
 result['passed']=all(o['passed'] for o in result['objects'].values());save(D/'historical_score_preflight.json',result)
 if not result['passed']:raise RuntimeError('Historical scores did not replay; do not interpret old/new contrast yet')
if __name__=='__main__':main()
