from pathlib import Path
import gc
import numpy as np
D=Path(__file__).resolve().parent;R=D.parents[1]

def main():
 from new_experiment.ral_v2.analytic_rerun.common import activate,read,save
 activate(R)
 import torch
 torch.set_num_threads(1)
 from native_memory_policy import configure
 configure()
 from dataclasses import replace
 from new_experiment.ral_v2.analytic_rerun.steps import config
 from new_experiment.common.pool_utils import make_repair_config
 from new_experiment.core.ebm_bridge import load_calibrated_runtime,load_grasp_features,make_local_cost_fn
 from new_experiment.core.mode_index import ModeIndex,action_matrix
 from new_experiment.ral_v2.refinement_run import _score_ctrl_batch,refinement_weights
 from new_experiment.ral_v2.objects import get_object
 from new_experiment.ral_v2.grasp_manifest import load_grasp_manifest
 from contrast import shortlists,load_diagnostic_model
 protocol=read(D/'protocol.json');case=protocol['cases'][0];oid=case['object_id'];blob=read(R/case['candidate_json'])
 with np.load(R/case['candidate_npz']) as f:ctrl0=f['ctrl0'];ctrls=f['soft_ctrl']
 with np.load(R/case['bank_npz']) as f:pos=f['pos0'];rot=f['rot0']
 cfg=replace(make_repair_config(config(oid)),lambda_rg=.125,lambda_sw=.125);mi=ModeIndex(20,8);A=action_matrix(mi,cfg.mu_rg,cfg.mu_sw,dtype=torch.float64);mask=np.zeros(len(ctrl0),bool);mask[1:-1]=True
 feat=torch.as_tensor(load_grasp_features(str(get_object(oid).grasp_fps40_path)),dtype=torch.float32)[load_grasp_manifest(oid)['G20_indices']]
 scores={}
 for name in ['old','new']:
  rt,h,t=load_diagnostic_model(R/protocol['models'][oid][name]['checkpoint'],torch.device('cuda'),legacy=name=='old')
  fn=make_local_cost_fn(rt,feat,list(range(20)),torch.as_tensor(pos,dtype=torch.float32),torch.as_tensor(rot,dtype=torch.float32),h,t,gamma_e=32)
  vals=[]
  with torch.no_grad():
   for first in range(0,110,10):
    data=_score_ctrl_batch(ctrls[first:first+10],torch.as_tensor(ctrl0,dtype=torch.float64),fn,A,refinement_weights('cma_j_esdp'),cfg,mask,mi)
    vals.extend({'esdp':float(x.j_pr),'pos':float(x.j_pos),'best':float(x.j_best)} for x,_ in data)
  scores[name]={c['candidate_id']:v for c,v in zip(blob['soft'],vals)}
  del fn,rt;gc.collect();torch.cuda.empty_cache()
 lists=shortlists(blob['soft'],scores);original=[c['candidate_id'] for c in sorted((c for c in blob['soft'] if c['eligible']),key=lambda c:(c['j_pr'],c['candidate_id']))[:10]]
 error=max(abs(scores['new'][c['candidate_id']]['esdp']-c['j_pr']) for c in blob['soft']);assert error<2e-4 and lists['new_esdp']==original
 result={'passed':True,'host':'local GPU preflight, not an additional reported trial','object_id':oid,'task_id':case['task_id'],'seed':case['seed'],'new_score_max_error':error,'new_top10_matches':lists['new_esdp']==original,'shortlists':lists}
 save(D/'score_preflight.json',result);print(result,flush=True)
if __name__=='__main__':main()
