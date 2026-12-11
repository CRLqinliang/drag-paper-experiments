"""Compare full numerical worker outputs and RSS on one real frozen task."""
from pathlib import Path
import gc
import json
import sys
import numpy as np
import psutil
from new_experiment.ral_v2.analytic_rerun.common import activate,read,save


def main():
    root=Path(__file__).resolve().parent
    activate(root)
    from new_experiment.ral_v2 import anytime_pool as ap
    from new_experiment.common.config import load_config
    from new_experiment.common.pool_utils import make_repair_config
    import verification_heap as helper
    cfg=load_config(root/'configs/experiment_ral_v2_bottle.yaml',data_mode='full')
    rcfg=make_repair_config(cfg)
    cohort=read(root/'data/bottle/paired_cohorts.json')
    z=np.load(root/'data/bottle/paired_straight_bank_v1'/f"{cohort['refinement_test'][0]}.npz")
    ap._init_worker({'object_id':'bottle','subset':'G20'})
    item=('tau0',z['se2'],z['pos0'],z['rot0'],rcfg,0)
    proc=psutil.Process()
    before=proc.memory_info().rss
    original=ap._worker_verify(item)
    after_original=proc.memory_info().rss
    native_policy='--native-policy' in sys.argv
    if native_policy:
        from native_memory_policy import configure
        configure()
    helper.release_heap()
    records=[]
    for i in range(3):
        actual=helper.verify_candidate(item)
        for key in original:
            if key=='hard_runtime_s': continue
            if isinstance(original[key],np.ndarray):
                assert np.array_equal(original[key],actual[key]),key
            else:
                assert original[key]==actual[key],key
        records.append(proc.memory_info().rss)
    report=root/('native_policy_mask_validation.json' if native_policy else 'heap_real_validation.json')
    save(report,{'exact_outputs_equal':True,'full_valid_and_drag_masks_equal':True,
         'native_policy_enabled_after_original':native_policy,'repetitions':3,
         'rss_before':before,'rss_after_original':after_original,'rss_after_cleaned':records,
         'excluded_comparison':'elapsed wall time only'})
    print(json.dumps(read(report)),flush=True)


if __name__=='__main__':main()
