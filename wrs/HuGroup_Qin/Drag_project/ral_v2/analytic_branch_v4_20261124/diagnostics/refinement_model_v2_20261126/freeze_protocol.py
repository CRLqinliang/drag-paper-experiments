"""Freeze the previously selected paired cohort and both checkpoint identities."""
from pathlib import Path
import hashlib
import shutil
import time
from new_experiment.ral_v2.analytic_rerun.common import read,rows,save,sha,PROJECT,OBJECTS
D=Path(__file__).resolve().parent;R=D.parents[1]

def main():
 if (D/'protocol.json').exists():raise FileExistsError('Diagnostic protocol is immutable; resume existing results')
 manifest=read(R/'manifest.json');files={};cases=[];models={}
 def track(p):
  p=Path(p);rel=str(p.relative_to(R));files[rel]=sha(p);return rel
 for oid in OBJECTS:
  camp='paired_flat_v1_famgap' if oid in ('long_bench','big_box') else 'paired_flat_v1'
  oldmeta_path=PROJECT/f'ral_v2/{oid}/results/RAL_paired_{camp}_G20_refinement/run_manifest.json'
  oldmeta=read(oldmeta_path);source=Path(oldmeta['fa_ckpt'])
  if hashlib.sha1(source.read_bytes()).hexdigest()[:16]!=oldmeta['fa_ckpt_sha1']:
   raise RuntimeError('Historical checkpoint differs from its run manifest: '+oid)
  old=D/'models_old'/f'{oid}.pt';old.parent.mkdir(exist_ok=True);shutil.copy2(source,old)
  meta=D/'models_old'/f'{oid}_run_manifest.json';shutil.copy2(oldmeta_path,meta)
  new=R/f'data/{oid}/models/fa/checkpoints/best.pt'
  models[oid]={'old':{'checkpoint':track(old),'historical_sha1':oldmeta['fa_ckpt_sha1'],'historical_manifest':track(meta)},
               'new':{'checkpoint':track(new),'branch_convention':manifest['branch_convention']}}
  track(R/f'configs/experiment_ral_v2_{oid}.yaml');track(R/f'data/{oid}/grasp_manifest.json')
  base=R/f'artifacts/timing_{oid}_refinement/results';trials=rows(base/'trials.jsonl');by={(x['task_id'],x['method'],x['seed']):x for x in trials}
  clocks=read(R/f'artifacts/timing_{oid}_refinement/timing_curve_rows.json');selected=[x for x in clocks if x['method']=='cma_j_esdp']
  assert len(selected)==30 and len({x['task_id'] for x in selected})==10
  track(R/f'artifacts/timing_{oid}_refinement/timing_curve_rows.json');track(base/'trials.jsonl')
  for x in selected:
   row=by[x['task_id'],'cma_j_esdp',x['seed']]
   blob=read(base/row['candidate_json']);assert len(blob['soft'])==110
   cases.append({'object_id':oid,'task_id':x['task_id'],'seed':x['seed'],
    'candidate_json':track(base/row['candidate_json']),
    'candidate_npz':track(base/row['candidate_npz']),
    'bank_npz':track(R/f'data/{oid}/paired_straight_bank_v1/{x["task_id"]}.npz'),
    'initial_c_star':row['initial_c_star'],'full_pool_outcome':x['ks_outcomes']['110'],
    'candidate_fingerprints':[(c['candidate_id'],c['fingerprint']) for c in blob['soft']]})
 files[str((D/'contrast.py').relative_to(R))]=sha(D/'contrast.py')
 protocol={'version':'refinement_model_fixed_pool_v2_legacy_loader','created_at':time.time(),
  'authorization':'User approved fixed-pool old/new model comparison and prioritized refinement diagnosis',
  'campaign_manifest_hash':manifest['manifest_hash'],'objects':list(OBJECTS),
  'execution_hostname':'WRS-A6000','models':models,'cases':cases,'file_sha256':files,
  'selection':'Existing paired timing cohort frozen before this rerun outcomes: 10 tasks x 3 seeds per object, all seven objects',
  'candidate_source':'The same complete 110-proposal new-ESDP pool for both scoring models',
  'scores':['old_esdp','new_esdp','old_pos','new_pos','old_best','new_best'],
  'top_k':10,'Lambda':.25,'alpha_e':32,'hard_oracle':manifest['branch_convention'],
  'reuse':'Committed new-oracle Top-10 and full-pool selected outcome; verify missing union candidates plus fresh tau0',
  'eligibility':'Primary refinement rates require actual initial 0<C_star<=4; preexisting zero cases are audited and excluded symmetrically',
  'primary':'New-oracle zero-release rate of old vs new ESDP Top-10 on identical candidate pools',
  'controls':'Pointwise and best-sequence objectives from each model on the same pools',
  'interpretation':'Conditional shortlist comparison, not a rerun of old/new model-guided CMA proposal generation',
  'paper_experiment_inputs_modified':False,'automatic_stop_enabled':False}
 assert len(cases)==210 and len({(c['object_id'],c['task_id'],c['seed']) for c in cases})==210
 save(D/'protocol.json',protocol)
 print('Frozen',len(cases),'pools,',len(files),'input SHA256 checks, exact historical checkpoint identities verified')
if __name__=='__main__':main()
