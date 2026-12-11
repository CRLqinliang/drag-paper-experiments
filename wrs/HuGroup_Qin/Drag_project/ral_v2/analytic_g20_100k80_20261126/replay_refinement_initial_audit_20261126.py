"""Fresh, read-only replay of saved-vs-executed refinement initial graphs."""
from pathlib import Path
import time
import numpy as np
ROOT=Path(__file__).resolve().parent

def main():
 from new_experiment.ral_v2.analytic_rerun.common import activate,read,rows,save
 activate(ROOT)
 from native_memory_policy import configure
 configure()
 import torch
 torch.set_num_threads(1)
 from new_experiment.ral_v2.analytic_rerun.steps import graph,config
 from new_experiment.common.pool_utils import make_repair_config
 from new_experiment.core.bspline import fit_initial_spline,resample_once
 report=read(ROOT/'refinement_pair_execution_audit_20261126.json')
 result={'started_at':time.time(),'complete':False,'cases':[],'manifest_hash':read(ROOT/'manifest.json')['manifest_hash']}
 m=read(ROOT/'manifest.json')
 for oid,info in report['objects'].items():
  for case in info['saved_vs_executed_C_changes']:
   tid=case['task_id'];base=ROOT/f'artifacts/timing_{oid}_refinement/results'
   row=next(x for x in rows(base/'trials.jsonl') if x['method']=='cma_j_esdp' and x['task_id']==tid and x['seed']==0)
   with np.load(ROOT/f'data/{oid}/paired_straight_bank_v1/{tid}.npz') as f:bank={k:f[k] for k in f.files}
   with np.load(base/row['candidate_npz']) as f:initial=f['initial_se2']
   cfg=make_repair_config(config(oid))
   rebuilt=resample_once(fit_initial_spline(bank['se2'],cfg.n_ctrl,degree=cfg.degree),**cfg.resample_kwargs,degree=cfg.degree).se2
   assert rebuilt.shape==initial.shape and np.allclose(rebuilt,initial,atol=1e-12,rtol=0)
   observed={}
   for label,se2 in [('raw_straight',bank['se2']),('optimizer_initial',initial)]:
    gm,g=graph(ROOT,m,oid,se2,bank['pos0'],bank['rot0'],cache=False)
    observed[label]={'c_star':gm['c_star'],'j_hgdp':gm['j_hgdp'],'waypoints':len(se2),'verification_s':float(g['verification_s'])}
   a=np.asarray(bank['se2']).copy();b=np.asarray(initial).copy();a[:,2]=np.unwrap(a[:,2]);b[:,2]=np.unwrap(b[:,2]);b[:,2]+=2*np.pi*round((a[0,2]-b[0,2])/(2*np.pi))
   v=a[-1]-a[0];t=((b-a[0])@v)/(v@v);residual=b-(a[0]+t[:,None]*v)
   out={'object_id':oid,'task_id':tid,'saved':case,'fresh':observed,
    'optimizer_initial_reproduced_from_bank':True,
    'max_deviation_from_raw_straight_xy_m':float(np.linalg.norm(residual[:,:2],axis=1).max()),
    'max_deviation_from_raw_straight_yaw_rad':float(np.abs(residual[:,2]).max())}
   result['cases'].append(out);save(ROOT/'refinement_initial_fresh_replay_20261126.json',result)
   print(out,flush=True)
 result.update(complete=True,finished_at=time.time());save(ROOT/'refinement_initial_fresh_replay_20261126.json',result)
if __name__=='__main__':main()
