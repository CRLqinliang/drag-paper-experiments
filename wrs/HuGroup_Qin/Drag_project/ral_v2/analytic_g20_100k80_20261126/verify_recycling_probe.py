"""Replay 110 distinct frozen hard-CMA candidates across real recycled workers."""
from pathlib import Path
from collections import Counter
import json
import os
import threading
import time
import numpy as np
import psutil
from new_experiment.ral_v2.analytic_rerun.common import activate,read,save


def candidate(item):
    from verification_heap import verify_candidate
    row=verify_candidate(item)
    row['_pid']=os.getpid()
    row['_rss']=psutil.Process().memory_info().rss
    return row


def main():
    root=Path(__file__).resolve().parent
    activate(root)
    from new_experiment.ral_v2 import anytime_pool as ap
    from new_experiment.common.config import load_config
    from new_experiment.common.pool_utils import make_repair_config
    from new_experiment.core.bspline import resample_once
    from verification_heap import PoolAdapter
    result_dir=root/'artifacts/opt_bottle_refinement_cma_hard_20/results'
    source=json.loads((result_dir/'trials.jsonl').read_text().splitlines()[0])
    cfg=load_config(root/'configs/experiment_ral_v2_bottle.yaml',data_mode='full')
    rcfg=make_repair_config(cfg)
    z=np.load(root/'data/bottle/paired_straight_bank_v1'/f"{source['task_id']}.npz")
    candidates=np.load(result_dir/source['candidate_npz'])['hard_ctrl']
    expected=read(result_dir/source['candidate_json'])['hard']
    items=[(r['candidate_id'],resample_once(ctrl,**rcfg.resample_kwargs,degree=rcfg.degree).se2)
           for r,ctrl in zip(expected,candidates)]
    assert len(items)==110
    PoolAdapter.install()
    pool=ap.AnytimePool('bottle','G20',6)
    proc=psutil.Process();peak={'aggregate_rss':0,'worker_rss':0};stop=threading.Event()
    def monitor():
        while not stop.wait(.1):
            rss=[]
            for child in proc.children(recursive=True):
                try:rss.append(child.memory_info().rss)
                except psutil.NoSuchProcess:pass
            peak['aggregate_rss']=max(peak['aggregate_rss'],sum(rss)+proc.memory_info().rss)
            peak['worker_rss']=max([peak['worker_rss'],*rss])
    thread=threading.Thread(target=monitor,daemon=True);thread.start()
    rows=[]
    try:
        for i,row in enumerate(pool.pool.imap(candidate,pool._payload(items,z['pos0'],z['rot0'],rcfg),chunksize=1)):
            e=expected[i]
            for key in ('candidate_id','c_star','j_shgdp','hard_pass','n_rg_star','n_sw_star'):
                assert row[key]==e[key],(i,key,row[key],e[key])
            rows.append({'pid':row['_pid'],'rss':row['_rss']})
            if (i+1)%10==0:print('verified',i+1,'peak',peak,flush=True)
    finally:
        pool.close();stop.set();thread.join()
    counts=Counter(r['pid'] for r in rows)
    assert len(counts)>6,'Expected actual worker replacement after 16 candidates'
    assert max(counts.values())<=16,counts
    result={'exact_original_outputs_equal':True,'distinct_candidates':len(rows),
            'workers':6,'candidate_counts_by_pid':dict(counts),
            'max_candidates_per_worker':16,**peak,'completed_at':time.time()}
    save(root/'recycling_real_validation.json',result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
