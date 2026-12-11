"""Matched candidate-pool model comparison, separate from paper experiments.

No CMA search, task replacement, fitting, or model calibration is performed.
Only missing labels in the union of six fixed Top-10 lists are evaluated.
"""
from collections import defaultdict
from pathlib import Path
import argparse
import gc
import math
import socket
import time

import numpy as np

SCORES = ('esdp', 'pos', 'best')


def load_diagnostic_model(path, device, *, legacy):
    """Historical inference keeps sign-bin semantics; no branch tag is forged.

    The canonical loader remains mandatory for the new model. The explicit
    historical path is private to this comparison and never supplies masks or
    a model to the main optimizer.
    """
    from new_experiment.core.ebm_bridge import load_calibrated_runtime
    if not legacy:
        return load_calibrated_runtime(str(path),device)
    from family_aware_ebm.utils.checkpoint import load_checkpoint, get_calibration
    from family_aware_ebm.models.ebm import build_ebm_from_cfg
    from family_aware_ebm.data.dataset import NormStats
    from experiment.lib.models.family_aware_adapter import FamilyAwareRuntime
    checkpoint=load_checkpoint(str(path),device)
    cfg=dict(checkpoint['model_cfg'])
    cfg.setdefault('variant','family_aware' if 'beta_embed.weight' in checkpoint['model_state_dict'] else 'grasp_only')
    model=build_ebm_from_cfg(cfg).to(device)
    model.load_state_dict(checkpoint['model_state_dict'],strict=True)
    model.eval()
    stats=NormStats.from_dict(checkpoint['norm_stats']) if checkpoint.get('norm_stats') else None
    calibration=get_calibration(checkpoint,required=True)
    runtime=FamilyAwareRuntime(model,stats,device)
    runtime.h_e=float(calibration['h_e']);runtime.t_e=float(calibration['t_e'])
    return runtime,runtime.h_e,runtime.t_e


def shortlists(soft, scores, k=10):
    ids = [c['candidate_id'] for c in soft if c['eligible']]
    result = {}
    for model, values in scores.items():
        for score in SCORES:
            if any(not math.isfinite(values[cid][score]) for cid in ids):
                raise ValueError('Non-finite candidate score')
            result[model+'_'+score] = sorted(ids, key=lambda cid: (values[cid][score], cid))[:k]
    return result


def outcomes(lists, labels, initial):
    result = {}
    for name, ids in lists.items():
        if any(cid not in labels for cid in ['tau0', *ids]):
            raise ValueError('Unverified Top-10 candidate cannot be treated as failure')
        candidates = [labels[cid] for cid in ['tau0', *ids]]
        selected = min((c for c in candidates if c['hard_pass'] and math.isfinite(c['c_star'])),
                       key=lambda c: (c['c_star'], c['j_shgdp'], c['candidate_id']), default=None)
        result[name] = {'selected_id': None if selected is None else selected['candidate_id'],
            'hard_pass': selected is not None,
            'c_star': None if selected is None else selected['c_star'],
            'zero_release': selected is not None and selected['c_star'] == 0,
            'decreased': selected is not None and selected['c_star'] < initial}
    return result


def plain_label(row):
    return {k: row[k] for k in ('candidate_id', 'c_star', 'j_shgdp', 'hard_pass')}


def aggregate(protocol, records):
    """Only paired, eligible tasks enter rates; no partial object gets a rate."""
    names = [model+'_'+score for model in ('old', 'new') for score in SCORES]
    result = {'complete': len(records) == len(protocol['cases']), 'objects': {}}
    for oid in protocol['objects']:
        cases = [c for c in protocol['cases'] if c['object_id'] == oid]
        values = [r for r in records if r['object_id'] == oid]
        item = {'completed_cases': len(values), 'expected_cases': len(cases), 'complete': len(values) == len(cases)}
        if item['complete']:
            eligible = [r for r in values if r['refinement_eligible']]
            if not eligible:
                raise ValueError('No eligible refinement cases')
            item.update(n_analyzed=len(eligible), n_excluded=len(values)-len(eligible),
                excluded=[{'task_id':r['task_id'],'seed':r['seed'],'initial_c_star':r['initial_c_star']}
                          for r in values if not r['refinement_eligible']],
                R0={name: float(np.mean([r['outcomes'][name]['zero_release'] for r in eligible])) for name in names},
                R_dec={name: float(np.mean([r['outcomes'][name]['decreased'] for r in eligible])) for name in names},
                pool_has_C0_rate=float(np.mean([r['pool_has_C0'] for r in eligible])),
                mean_esdp_top10_overlap=float(np.mean([len(set(r['shortlists']['old_esdp']) & set(r['shortlists']['new_esdp'])) for r in eligible])),
                new_score_max_error=max(r['new_score_max_error'] for r in values),
                new_esdp_top10_replay_exact=all(r['new_esdp_top10_replay_exact'] for r in values),
                additional_hard_checks=sum(r['additional_hard_checks'] for r in values))
            tasks = defaultdict(list)
            for r in eligible:
                tasks[r['task_id']].append(float(r['outcomes']['new_esdp']['zero_release'])-float(r['outcomes']['old_esdp']['zero_release']))
            diffs = np.asarray([np.mean(tasks[t]) for t in sorted(tasks)])
            rng = np.random.default_rng(20261126)
            boot = diffs[rng.integers(0,len(diffs),(5000,len(diffs)))].mean(1)
            item['paired_new_minus_old_esdp'] = {'difference':float(diffs.mean()),
                'task_bootstrap_ci95':np.quantile(boot,[.025,.975]).tolist(), 'n_tasks':len(diffs)}
        result['objects'][oid] = item
    if result['complete']:
        result['macro_R0'] = {name:float(np.mean([o['R0'][name] for o in result['objects'].values()])) for name in names}
    return result


def run(root, directory):
    from new_experiment.ral_v2.analytic_rerun.common import activate, read, rows, save, sha, digest
    activate(root)
    from native_memory_policy import configure, install_timing_initializer
    configure(); install_timing_initializer()
    import torch
    torch.set_num_threads(1)
    from dataclasses import replace
    from new_experiment.ral_v2.analytic_rerun.steps import config
    from new_experiment.ral_v2.analytic_rerun.timing import GraspSlicePool, require_equal_graphs
    from new_experiment.common.pool_utils import make_repair_config
    from new_experiment.core.ebm_bridge import load_calibrated_runtime, load_grasp_features, make_local_cost_fn
    from new_experiment.core.mode_index import ModeIndex, action_matrix
    from new_experiment.core.bspline import resample_once
    from new_experiment.ral_v2.refinement_run import _score_ctrl_batch, refinement_weights
    from new_experiment.ral_v2.objects import get_object
    from new_experiment.ral_v2.grasp_manifest import load_grasp_manifest
    protocol = read(directory/'protocol.json')
    protocol_sha = sha(directory/'protocol.json')
    if socket.gethostname() != protocol['execution_hostname']:
        raise RuntimeError('This diagnostic is reserved on the SSH host')
    if not torch.cuda.is_available():
        raise RuntimeError('GPU scoring requires CUDA')
    for rel, expected in protocol['file_sha256'].items():
        if sha(root/rel) != expected:
            raise RuntimeError('Diagnostic input changed: '+rel)
    records = []
    by_object = defaultdict(list)
    for case in protocol['cases']:
        by_object[case['object_id']].append(case)
    start = time.time()
    def checkpoint():
        save(directory/'summary.json', {'protocol_sha256':protocol_sha,
            'elapsed_s':time.time()-start, **aggregate(protocol,records)})
        save(directory/'progress.json', {'completed':len(records),'total':len(protocol['cases']),
            'updated_at':time.time(),'hostname':socket.gethostname(),'protocol_sha256':protocol_sha})
    for oid in protocol['objects']:
        cases = by_object[oid]
        cfg = make_repair_config(config(oid))
        cfg = replace(cfg, lambda_rg=.125, lambda_sw=.125)
        mi = ModeIndex(20,8)
        A = action_matrix(mi,cfg.mu_rg,cfg.mu_sw,dtype=torch.float64)
        features = torch.as_tensor(load_grasp_features(str(get_object(oid).grasp_fps40_path)),dtype=torch.float32)
        idxs = list(load_grasp_manifest(oid)['G20_indices'])
        features = features[idxs]
        models = {name:load_diagnostic_model(root/protocol['models'][oid][name]['checkpoint'],torch.device('cuda'),legacy=name=='old')
                  for name in ('old','new')}
        pool = None
        try:
            for case in cases:
                key = f"{oid}_{case['task_id']}_{case['seed']}"
                target = directory/'cases'/f'{key}.json'
                if target.exists():
                    saved = read(target)
                    if saved['protocol_sha256'] != protocol_sha or saved['case_hash'] != digest(case):
                        raise RuntimeError('Resume result belongs to another diagnostic protocol')
                    records.append(saved);checkpoint();continue
                blob = read(root/case['candidate_json'])
                with np.load(root/case['candidate_npz']) as f:
                    ctrl0=np.asarray(f['ctrl0']);ctrls=np.asarray(f['soft_ctrl'])
                with np.load(root/case['bank_npz']) as f:
                    pos0=np.asarray(f['pos0']);rot0=np.asarray(f['rot0'])
                mask=np.zeros(len(ctrl0),bool);mask[1:-1]=True
                soft=blob['soft']
                if len(ctrls)!=110 or len(soft)!=110:
                    raise RuntimeError('Expected the entire frozen 110-proposal pool')
                scores={}
                with torch.no_grad():
                    for name,(runtime,h,t) in models.items():
                        fn=make_local_cost_fn(runtime,features,list(range(20)),
                            torch.as_tensor(pos0,dtype=torch.float32),torch.as_tensor(rot0,dtype=torch.float32),h,t,gamma_e=32)
                        values=[]
                        for first in range(0,len(ctrls),10):
                            evaluated=_score_ctrl_batch(ctrls[first:first+10],torch.as_tensor(ctrl0,dtype=torch.float64),
                                fn,A,refinement_weights('cma_j_esdp'),cfg,mask,mi)
                            values.extend({'esdp':float(terms.j_pr),'pos':float(terms.j_pos),'best':float(terms.j_best)} for terms,_ in evaluated)
                        scores[name]={c['candidate_id']:v for c,v in zip(soft,values)}
                errors=[abs(scores['new'][c['candidate_id']]['esdp']-c['j_pr']) for c in soft]
                if max(errors)>2e-4:
                    raise RuntimeError(f'Current scoring replay differs from original pool: {max(errors)}')
                lists=shortlists(soft,scores)
                original_ids=[c['candidate_id'] for c in sorted((c for c in soft if c['eligible']),key=lambda c:(c['j_pr'],c['candidate_id']))[:10]]
                replay_exact=lists['new_esdp']==original_ids
                if not replay_exact:
                    raise RuntimeError('New-model Top-10 replay changed; diagnostic cannot be compared')
                labels={c['candidate_id']:plain_label(c) for c in blob['verified']}
                full=case['full_pool_outcome']
                if full is not None:
                    cid=full['candidate_id']
                    if cid in labels:
                        require_equal_graphs([labels[cid]],[dict(full,j_shgdp=full['j_shgdp'])])
                    else:labels[cid]=plain_label(full)
                needed=sorted(set(cid for ids in lists.values() for cid in ids)-set(labels))
                if pool is None:pool=GraspSlicePool(oid,'G20',10)
                byindex={c['candidate_id']:i for i,c in enumerate(soft)}
                # A fresh tau0 check guards reuse of committed new-oracle labels.
                with np.load(root/case['candidate_npz']) as f:tau0=np.asarray(f['initial_se2'])
                items=[('tau0',tau0)]+[(cid,np.asarray(resample_once(ctrls[byindex[cid]],**cfg.resample_kwargs,degree=cfg.degree).se2)) for cid in needed]
                pool.cache_epoch+=1
                measured=pool.map(items,pos0,rot0,cfg)
                require_equal_graphs([labels['tau0']],measured)
                labels.update({v['candidate_id']:plain_label(v) for v in measured})
                initial=labels['tau0']['c_star']
                if initial != case['initial_c_star']:
                    raise RuntimeError('Initial graph differs from frozen diagnostic record')
                result={'protocol_sha256':protocol_sha,'case_hash':digest(case),
                    'object_id':oid,'task_id':case['task_id'],'seed':case['seed'],
                    'initial_c_star':initial,'refinement_eligible':bool(0<initial<=4),
                    'pool_has_C0':bool(full and full['hard_pass'] and full['c_star']==0),
                    'shortlists':lists,'outcomes':outcomes(lists,labels,initial),
                    'candidate_scores':scores,'verified_new_oracle_labels':labels,
                    'additional_hard_checks':len(needed),'new_score_max_error':max(errors),
                    'new_esdp_top10_replay_exact':replay_exact}
                save(target,result);records.append(result);checkpoint()
                print('CASE',len(records),'/',len(protocol['cases']),oid,case['task_id'],case['seed'],
                    'old/new ESDP',result['outcomes']['old_esdp']['zero_release'],result['outcomes']['new_esdp']['zero_release'],
                    'extra_checks',len(needed),flush=True)
                gc.collect()
        finally:
            if pool is not None:pool.close()
            del models
            gc.collect();torch.cuda.empty_cache()
    checkpoint()
    if not read(directory/'summary.json')['complete']:
        raise RuntimeError('Incomplete fixed-pool comparison')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--directory',type=Path,required=True)
    args=parser.parse_args()
    run(args.root.resolve(),args.directory.resolve())
