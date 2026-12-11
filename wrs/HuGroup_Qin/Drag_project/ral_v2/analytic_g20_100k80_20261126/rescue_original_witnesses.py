"""Search fresh witnesses at unchanged original endpoints; no cohort edits."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing as mp
from pathlib import Path
import math
import time
import numpy as np


def pose_tensors(arrays):
    import torch
    return tuple(torch.as_tensor(arrays[k],dtype=torch.float32) for k in ('pos0','rot0'))


def one(oid):
    from new_experiment.ral_v2.analytic_rerun.common import activate,read,save,savez,digest,sha
    root=Path(__file__).resolve().parent;activate(root)
    from native_memory_policy import configure
    configure()
    from new_experiment.ral_v2 import generate_paired_endpoints as g
    from new_experiment.ral_v2.analytic_rerun.steps import config
    from new_experiment.common.pool_utils import make_repair_config
    from new_experiment.ral_v2.grasp_manifest import load_grasp_manifest,subset_indices
    from new_experiment.ral_v2.paired_schema import score_payload,assert_nested
    from new_experiment.ral_v2.analytic_rerun.cohorts import eligible
    m=read(root/'manifest.json');settings=m['task_migration'][oid]
    requested=[r for r in read(root/'old_data_missing_slot_explanation.json')[oid]
               if not math.isfinite(float(r['revalidated']['witness_C']))]
    if not requested:return {'object':oid,'checked':0,'rescued':0}
    refreshed={r['task_id']:r for p in sorted((root/'artifacts').glob(f'audit_{oid}_*/rows.json')) for r in read(p)}
    robot,obj,grasps,_,_=g._load_env(oid)
    manifest=load_grasp_manifest(oid)
    subsets={name:subset_indices(manifest,name) for name in ('G10','G20','G40')}
    rcfg=make_repair_config(config(oid));out=root/'original_witness_rescue'/oid;out.mkdir(parents=True,exist_ok=True)
    results=read(out/'attempts.json') if (out/'attempts.json').exists() else []
    attempted={r['task_id'] for r in results}
    for entry in requested:
        req=entry['required'];tid=req['task_id'];src=root/'inputs'/oid/'audit'/refreshed[tid]['npz']
        if tid in attempted:continue
        with np.load(src,allow_pickle=False) as z:arrays={k:z[k] for k in z.files}
        start,goal=(arrays[k] for k in ('start','goal'))
        pos0,rot0=pose_tensors(arrays)
        straight=arrays['straight_se2']
        save(out/'progress.json',{'task_id':tid,'phase':'revalidate_straight','updated_at':time.time()})
        h10=g._score(robot,obj,grasps,subsets['G10'],straight,pos0,rot0,rcfg)
        h20=g._score(robot,obj,grasps,subsets['G20'],straight,pos0,rot0,rcfg)
        save(out/'progress.json',{'task_id':tid,'phase':'search_witness','updated_at':time.time()})
        seed=int(digest([m['manifest_hash'],'same_original_endpoint_witness',oid,tid])[:16],16)
        witness,_=g._witness(np.random.default_rng(seed),robot,obj,grasps,subsets['G10'],subsets['G20'],
                            start,goal,pos0,rot0,rcfg,straight,h10,h20,req['stratum'],
                            settings['max_iters'],settings['n_modes'],settings['n_candidates'],
                            warm=arrays['witness_se2'],warm_source='original_saved_witness')
        info={'task_id':tid,'source_sha256':sha(src),'seed':seed,'endpoints_changed':False,
              'search_budget':{k:settings[k] for k in ('max_iters','n_modes','n_candidates')},
              'witness_found':witness is not None,'eligible_for_original_slot':False}
        if witness is not None:
            scores={'G10':score_payload(witness['h']),'G20':score_payload(witness['h20']),
                    'G40':score_payload(g._score(robot,obj,grasps,subsets['G40'],witness['se2'],pos0,rot0,rcfg))}
            assert_nested(scores)
            row=dict(refreshed[tid]);row.update(witness_scores=scores,g20_witness_stratum=req['stratum'],
                                              witness_source=witness['source'])
            info['eligible_for_original_slot']=eligible(row,req)
            info['new_witness_scores']=scores
            if info['eligible_for_original_slot']:
                savez(out/(tid+'.npz'),straight_se2=straight,witness_se2=witness['se2'],
                       start=start,goal=goal,pos0=arrays['pos0'],rot0=arrays['rot0'])
                save(out/(tid+'.json'),row)
        results.append(info);save(out/'attempts.json',results)
        print(oid,tid,'rescued',info['eligible_for_original_slot'],flush=True)
        g._release_heap()
    return {'object':oid,'checked':len(results),'rescued':sum(r['eligible_for_original_slot'] for r in results)}


def main():
    from new_experiment.ral_v2.analytic_rerun.common import save
    root=Path(__file__).resolve().parent;path=root/'original_witness_rescue/status.json';results=[]
    save(path,{'complete':False,'cohort_changed':False,'results':results,'started_at':time.time()})
    with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context('spawn')) as pool:
        futures=[pool.submit(one,oid) for oid in ('big_screwer','bunny','mug')]
        try:
            for f in as_completed(futures):
                results.append(f.result());save(path,{'complete':False,'cohort_changed':False,'results':results})
        except Exception as exc:
            save(path,{'complete':False,'cohort_changed':False,'results':results,
                       'error':str(exc),'failed_at':time.time()})
            raise
    save(path,{'complete':True,'cohort_changed':False,'results':results,'finished_at':time.time()})


if __name__=='__main__':main()
