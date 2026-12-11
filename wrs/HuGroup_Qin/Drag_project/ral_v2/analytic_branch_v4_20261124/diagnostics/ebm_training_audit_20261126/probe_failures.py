"""Replay failure examples and inspect nearby original training supervision."""
from pathlib import Path
import json
import numpy as np

D=Path(__file__).resolve().parent
ROOT=D.parents[1]
PREVIOUS=ROOT/'diagnostics/refinement_model_v2_20261126'


def main():
    from new_experiment.ral_v2.analytic_rerun.common import activate,read,save
    activate(ROOT)
    from native_memory_policy import configure,install_timing_initializer
    configure();install_timing_initializer()
    import torch
    torch.set_num_threads(1)
    from scipy.spatial import cKDTree
    from scipy.special import expit
    from new_experiment.ral_v2.analytic_rerun.timing import GraspSlicePool,require_equal_graphs
    from new_experiment.ral_v2.analytic_rerun.steps import config,pose_from_9
    from new_experiment.common.pool_utils import make_repair_config
    from new_experiment.core.ebm_bridge import load_calibrated_runtime
    from new_experiment.core.bspline import resample_once
    from experiment.pipelines.core.shared import real_pose_seq_from_se2_torch
    from new_experiment.core.hgdp import hgdp_verify
    from new_experiment.core.mode_index import ModeIndex,action_matrix
    from dataclasses import replace
    protocol=read(PREVIOUS/'protocol.json')
    plans=read(PREVIOUS/'graph_decomposition_plan.json')['cases']+read(PREVIOUS/'graph_decomposition_pitcher_plan.json')['cases']
    result={'complete':False,'objects':{},'scope':'Post-hoc failure mechanisms and local training-label replay, not population success rates'}
    for plan in plans:
        oid=plan['object_id'];record=read(PREVIOUS/'cases'/plan['record'])
        case=next(c for c in protocol['cases'] if (c['object_id'],c['task_id'],c['seed'])==(oid,plan['task_id'],plan['seed']))
        blob=read(ROOT/case['candidate_json']);by={c['candidate_id']:i for i,c in enumerate(blob['soft'])}
        with np.load(ROOT/case['candidate_npz']) as f:controls=f['soft_ctrl']
        with np.load(ROOT/case['bank_npz']) as f:pos0,rot0=f['pos0'],f['rot0']
        with np.load(ROOT/f'data/{oid}/datasets/fa/train.npz') as f:data={k:f[k] for k in f.files}
        rt,h,t=load_calibrated_runtime(str(ROOT/protocol['models'][oid]['new']['checkpoint']),torch.device('cpu'))
        normp=data['p'] if bool(data['inputs_normalized']) else (data['p']-data['p_mean'])/data['p_std']
        normg=data['grasps'] if bool(data['inputs_normalized']) else (data['grasps']-data['grasp_mean'])/data['grasp_std']
        tree=cKDTree(normp.astype(float))
        cfg=replace(make_repair_config(config(oid)),lambda_rg=.125,lambda_sw=.125)
        curves={cid:resample_once(controls[by[cid]],**cfg.resample_kwargs,degree=cfg.degree) for cid in plan['candidate_ids']}
        pool=GraspSlicePool(oid,'G40',2)
        report={'task_id':plan['task_id'],'seed':plan['seed'],'candidates':[],'training_pose_rechecks':[]}
        to_recheck=set()
        try:
            rows=pool.map([(cid,np.asarray(curves[cid].se2)) for cid in plan['candidate_ids']],pos0,rot0,cfg)
            mi=ModeIndex(20,8)
            for row in rows:
                cid=row['candidate_id'];valid=row['valid'][:,:160]
                hh=hgdp_verify(torch.as_tensor(valid),torch.as_tensor(row['drag_valid'][:,:160]),mi,
                    lambda rg,sw:action_matrix(mi,rg,sw,dtype=torch.float64),mu_rg=cfg.mu_rg,mu_sw=cfg.mu_sw,
                    lambda_rg=.125,lambda_sw=.125,compute_path_width=False)
                require_equal_graphs([record['verified_new_oracle_labels'][cid]],
                    [dict(candidate_id=cid,c_star=hh.c_star,j_shgdp=hh.j_shgdp,hard_pass=hh.hard_pass)])
                positions,rotations=real_pose_seq_from_se2_torch(torch.as_tensor(curves[cid].se2,dtype=torch.float32),
                    torch.as_tensor(pos0,dtype=torch.float32),torch.as_tensor(rot0,dtype=torch.float32))
                rawp=torch.cat([positions,rotations[:,:,:2].reshape(len(positions),6)],dim=-1)
                pnorm=(rawp.numpy()-data['p_mean'])/data['p_std']
                with torch.no_grad():
                    energy=rt.model.forward_dense(torch.as_tensor(pnorm),torch.as_tensor(normg)[None].expand(len(rawp),-1,-1)).numpy()[:,:20].reshape(len(rawp),160)
                margin=(energy-h)/t;predicted=energy<h
                common_pred=predicted.all(0);common_true=valid.all(0)
                subsets={'false_positive':predicted&~valid&common_pred[None,:],
                         'false_negative':~predicted&valid&common_true[None,:]}
                info={'candidate_id':cid,'role':'new_ESDP_rank_1' if cid==plan['candidate_ids'][0] else 'old_ESDP_selected_C0',
                      'true_common_modes':np.flatnonzero(common_true).tolist(),'predicted_common_modes':np.flatnonzero(common_pred).tolist(),
                      'error_points':{}}
                for kind,mask in subsets.items():
                    points=np.argwhere(mask)
                    if not len(points):continue
                    vals=margin[mask];chosen=int(np.argmin(vals) if kind=='false_positive' else np.argmax(vals))
                    wp,mode=map(int,points[chosen]);g,b=divmod(mode,8)
                    distances,indices=tree.query(pnorm[wp].astype(float),k=20)
                    with torch.no_grad():
                        near_e=rt.model.forward_dense(torch.as_tensor(normp[indices]),torch.as_tensor(normg)[None].expand(len(indices),-1,-1)).numpy()[:,g,b]
                    labs=data['labels'][indices,g,b];known=data['label_mask'][indices,g,b]
                    near_gt=labs[known];near_pred=near_e[known]<h
                    info['error_points'][kind]={'waypoint':wp,'grasp':g,'branch':b,'energy':float(energy[wp,mode]),
                        'margin':float(margin[wp,mode]),'p_feasible_alpha1':float(expit(-margin[wp,mode])),
                        'p_feasible_alpha32':float(expit(-32*margin[wp,mode])),
                        'training_mode_positive_count':int((data['labels'][:,g,b]&data['label_mask'][:,g,b]).sum()),
                        'nearest_20_normalized_pose_distances':distances.tolist(),'nearest_20_train_indices':indices.tolist(),
                        'nearest_20_known_labels':labs[known].tolist(),'nearest_20_energies':near_e[known].tolist(),
                        'nearest_20_false_positives':int((~near_gt&near_pred).sum()),
                        'nearest_20_false_negatives':int((near_gt&~near_pred).sum())}
                    to_recheck.update(map(int,indices[:3]))
                report['candidates'].append(info)
            # Freshly check nearby saved training poses with the deployment
            # oracle, not merely by reconstructing labels from saved IK roots.
            for index in sorted(to_recheck):
                raw=normp[index].astype(float)*data['p_std']+data['p_mean']
                pos,rot=pose_from_9(raw)
                pool.cache_epoch+=1
                checked=pool.map([('train_'+str(index),np.zeros((3,3)))],pos,rot,cfg)[0]['valid'][0].reshape(40,8)
                known=data['label_mask'][index];expected=data['labels'][index]
                mismatch=(checked!=expected)&known
                report['training_pose_rechecks'].append({'source_index':index,'known_labels':int(known.sum()),
                    'mismatch_count':int(mismatch.sum()),'mismatch_modes':np.argwhere(mismatch).tolist()})
            result['objects'][oid]=report
            save(D/'failure_probes.json',result)
            print('PROBE_DONE',oid,'fresh_training_poses',len(to_recheck),'label_mismatches',sum(x['mismatch_count'] for x in report['training_pose_rechecks']),flush=True)
        finally:pool.close()
    result['complete']=True
    save(D/'failure_probes.json',result)
    print('PROBES_COMPLETE',flush=True)


if __name__=='__main__':main()
