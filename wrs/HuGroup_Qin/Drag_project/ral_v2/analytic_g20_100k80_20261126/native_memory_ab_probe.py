"""Separate Panda state retention from ODE ownership on identical candidates."""
from pathlib import Path
import argparse
import gc
import importlib.util
import json
import time
import numpy as np
import psutil


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('variant',choices=['baseline','states','ode','both'])
    parser.add_argument('--count',type=int,default=32)
    args=parser.parse_args()
    root=Path(__file__).resolve().parent
    from new_experiment.ral_v2.analytic_rerun.common import activate,read,save,sha
    activate(root)
    from panda3d.core import loadPrcFileData,TransformState,RenderState
    if args.variant in ('states','both'):
        loadPrcFileData('drag-native-ab','garbage-collect-states false')
        TransformState.garbage_collect();RenderState.garbage_collect()
    from new_experiment.ral_v2 import anytime_pool as ap
    reference=Path('/home/lqin/Desktop/qinl/wrs/wrs/modeling/_ode_cdhelper.py')
    if args.variant in ('ode','both'):
        import wrs.modeling._ode_cdhelper as current
        spec=importlib.util.spec_from_file_location('reference_owned_ode',reference)
        repaired=importlib.util.module_from_spec(spec);spec.loader.exec_module(repaired)
        for name in ('gen_cdmesh','copy_cdmesh','rayhit_closet','rayhit_all'):
            setattr(current,name,getattr(repaired,name))
    from new_experiment.common.config import load_config
    from new_experiment.common.pool_utils import make_repair_config
    from new_experiment.core.bspline import resample_once
    from verification_heap import release_heap
    result_dir=root/'artifacts/opt_bottle_refinement_cma_hard_20/results'
    source=json.loads((result_dir/'trials.jsonl').read_text().splitlines()[0])
    cfg=load_config(root/'configs/experiment_ral_v2_bottle.yaml',data_mode='full')
    rcfg=make_repair_config(cfg)
    z=np.load(root/'data/bottle/paired_straight_bank_v1'/f"{source['task_id']}.npz")
    ctrls=np.load(result_dir/source['candidate_npz'])['hard_ctrl'][:args.count]
    expected=read(result_dir/source['candidate_json'])['hard'][:args.count]
    ap._init_worker({'object_id':'bottle','subset':'G20'})
    proc=psutil.Process()
    def snapshot(i):
        return dict(candidate=i,rss=proc.memory_info().rss,
                    transform_states=TransformState.get_num_states(),
                    render_states=RenderState.get_num_states())
    snapshots=[snapshot(0)]
    for i,(ctrl,original) in enumerate(zip(ctrls,expected),1):
        se2=resample_once(ctrl,**rcfg.resample_kwargs,degree=rcfg.degree).se2
        item=(original['candidate_id'],se2,np.asarray(z['pos0'],dtype=np.float32),
              np.asarray(z['rot0'],dtype=np.float32),rcfg,0)
        row=ap._worker_verify(item)
        for key in ('candidate_id','c_star','j_shgdp','hard_pass','n_rg_star','n_sw_star'):
            assert row[key]==original[key],(args.variant,i,key,row[key],original[key])
        del row
        release_heap()
        snapshots.append(snapshot(i))
        if i%8==0:print(args.variant,snapshots[-1],flush=True)
    result=dict(variant=args.variant,exact_original_outputs_equal=True,
                candidates=len(ctrls),worker_recycling=False,snapshots=snapshots,
                source_reference=str(reference),source_reference_sha256=sha(reference),
                completed_at=time.time())
    save(root/f'native_ab_{args.variant}.json',result)
    print('DONE',args.variant,snapshots[0],snapshots[-1],flush=True)


if __name__=='__main__':main()
