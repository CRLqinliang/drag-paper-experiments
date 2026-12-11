"""Bounded G20 label workers and unchanged 80-epoch training implementations."""
from pathlib import Path
import argparse
import os
import sys
import time
import numpy as np
from data import ROOT,PROJECT,OLD,activate,read,save,load,savez,sha,config

def fast_f1(energy,labels,n_grid=1000):
    """Same quantile thresholds, strict inequality and first-tie rule."""
    thresholds=np.unique(np.quantile(energy,np.linspace(.001,.999,n_grid)))
    order=np.argsort(energy,kind='stable');e=energy[order];y=labels[order].astype(np.int64)
    positive=np.r_[0,np.cumsum(y)];counts=np.searchsorted(e,thresholds,side='left')
    tp=positive[counts];denom=counts+int(y.sum())
    scores=np.divide(2*tp,denom,out=np.zeros(len(counts),float),where=denom!=0)
    best=int(np.argmax(scores));return float(thresholds[best]),float(scores[best])

def label(job,out):
    from native_memory_policy import configure
    configure()
    from new_experiment.ral_v2.attach_full40_masks import _load_robot_and_object
    from data_collection.feasiblegrasp4drag_family_aware import collect_branches_at_pose,object_hits_environment
    from experiment.branch_supervision import regular_root_supervision
    robot,obj,grasps,*_=_load_robot_and_object(job['object_id'])
    assert 'drag_wall_link' in [l.name for l in robot.body.lnk_list]
    z=load(ROOT/'data'/job['object_id']/'topup_poses.npz')
    ids=np.arange(job['start'],job['end']);lab=np.zeros((len(ids),20,8),bool);known=np.ones_like(lab)
    t0=time.time()
    for i,idx in enumerate(ids):
        pos,rot=z['pos'][idx],z['rot'][idx];obj.pos=pos.copy();obj.rotmat=rot.copy()
        blocked=object_hits_environment(robot,obj)
        for gid in range(20):
            q=np.empty((0,6)) if blocked else collect_branches_at_pose(robot,grasps[gid],pos,rot,obj,env_free=True)
            lab[i,gid],known[i,gid],_=regular_root_supervision(q)
        if i%25==0:
            save(out/'progress.json',{'poses':i+1,'total':len(ids),'updated_at':time.time(),'elapsed_s':time.time()-t0})
    savez(out/'labels.npz',indices=ids,labels=lab,label_mask=known,
          branch_convention=np.array(read(ROOT/'protocol.json')['branch_convention']))
    save(out/'metrics.json',{'poses':len(ids),'elapsed_s':time.time()-t0,
        'positive_nodes':int(lab.sum()),'masked_nodes':int((~known).sum()),'scene':'training_wall_scene_all_objects_v1'})

def evaluate_checkpoint(ckpt_path,oid,variant):
    import torch
    from family_aware_ebm.utils.checkpoint import build_model_from_checkpoint
    from experiment.branch_supervision import grasp_supervision
    from sklearn.metrics import average_precision_score,roc_auc_score
    z=load(ROOT/'data'/oid/'dataset/test.npz');ckpt=torch.load(ckpt_path,map_location='cpu',weights_only=False)
    model,stats=build_model_from_checkpoint(ckpt,torch.device('cuda'))
    grasp=np.load(ROOT/'data'/oid/'grasps.npy');g=(grasp-stats.grasp_mean)/stats.grasp_std
    values=[]
    with torch.inference_mode():
        for first in range(0,len(z['p_raw']),64):
            p=(z['p_raw'][first:first+64]-stats.p_mean)/stats.p_std
            pt=torch.as_tensor(p,dtype=torch.float32,device='cuda')
            gt=torch.as_tensor(g,dtype=torch.float32,device='cuda')[None].expand(len(p),-1,-1)
            values.append(model.forward_dense(pt,gt).cpu().numpy())
    energy=np.concatenate(values)
    labels=z['labels'];mask=z['label_mask']
    if variant=='go':
        labels,mask=grasp_supervision(torch.as_tensor(labels),torch.as_tensor(mask));labels=labels.numpy();mask=mask.numpy()
    e=energy[mask].astype(float);y=labels[mask].astype(bool);cal=ckpt['calibration'];h,t=cal['h_e'],cal['t_e']
    pred=e<h;tp=int((pred&y).sum());fp=int((pred&~y).sum());fn=int((~pred&y).sum());tn=int((~pred&~y).sum())
    result={'checkpoint_sha256':sha(ckpt_path),'epoch':ckpt['epoch'],'test_poses':len(z['p_raw']),
        'known_nodes':len(e),'tp':tp,'fp':fp,'fn':fn,'tn':tn,'precision':tp/max(tp+fp,1),
        'recall':tp/max(tp+fn,1),'f1':2*tp/max(2*tp+fp+fn,1),
        'auprc':float(average_precision_score(y,-e)),'auroc':float(roc_auc_score(y,-e)),
        'h_e':h,'t_e':t,'positive_rate':float(y.mean())}
    if variant=='fa':
        gate=(h-e)/t>=np.log(99)/32
        result['false_feasible_fraction_among_alpha32_gate_ge_099']=float((gate&~y).sum()/max(gate.sum(),1))
    del model
    torch.cuda.empty_cache()
    return result

def train(job,out):
    import torch,yaml
    torch.set_num_threads(1)
    oid,variant=job['object_id'],job['variant']
    ready=read(ROOT/'data'/oid/'dataset/ready.json');assert ready['protocol_sha256']==sha(ROOT/'protocol.json')
    for rel,expected in ready['exports'].items():assert sha(ROOT/rel)==expected
    cfg=read(ROOT/'data'/oid/'models'/variant/'train_template.json')
    # Rebase only filesystem paths for the SSH clone; preserve every value.
    cfg['data']['train_path']=str(ROOT/'data'/oid/'dataset/train.npz')
    cfg['data']['val_path']=str(ROOT/'data'/oid/'dataset/val.npz')
    modelroot=ROOT/'data'/oid/'models'/variant
    if (modelroot/'checkpoints/latest.pt').exists():
        archive=out/'previous_attempts'/str(time.time_ns());archive.mkdir(parents=True)
        (modelroot/'checkpoints').rename(archive/'checkpoints')
        for name in ('curve.jsonl','progress.json'):
            if (out/name).exists():(out/name).rename(archive/name)
    cfg['checkpoint']['save_dir']=str(modelroot/'checkpoints')
    assert cfg['optim']['epochs']==80 and 'patience' not in cfg['optim']
    cfgpath=modelroot/'train.yaml';cfgpath.write_text(yaml.safe_dump(cfg,sort_keys=False))
    from family_aware_ebm import train as module
    original=module.save_checkpoint
    def save_checkpoint(path,model,optimizer,epoch,metrics,norm_stats,model_cfg,**kwargs):
        original(path,model,optimizer,epoch,metrics,norm_stats,model_cfg,**kwargs)
        if Path(path).name=='latest.pt':
            save(out/'progress.json',{'epoch':epoch,'total_epochs':80,'metrics':metrics,'updated_at':time.time()})
            with (out/'curve.jsonl').open('a') as f:
                import json
                f.write(json.dumps({'epoch':epoch,**metrics})+'\n')
    module.save_checkpoint=save_checkpoint
    sys.argv=['train.py','--config',str(cfgpath),'--no_wandb']
    module.main()
    latest=torch.load(modelroot/'checkpoints/latest.pt',map_location='cpu',weights_only=False)
    assert latest['epoch']==80,'All models must finish 80 epochs'
    del latest
    from family_aware_ebm import calibrate as calibration
    from family_aware_ebm.utils.checkpoint import attach_calibration
    calibration.select_h_e_by_f1=fast_f1
    best=modelroot/'checkpoints/best.pt'
    report=calibration.calibrate(str(best),str(ROOT/'data'/oid/'dataset/cal.npz'),
        split_manifest_path=str(ROOT/'data'/oid/'dataset/split_manifest.json'),device_str='cuda')
    attach_calibration(str(best),report);save(modelroot/'calibration_report.json',report)
    new=evaluate_checkpoint(best,oid,variant)
    old=evaluate_checkpoint(OLD/'data'/oid/'models'/variant/'checkpoints/best.pt',oid,variant)
    save(out/'comparison.json',{'object_id':oid,'variant':variant,'new':new,'old_on_same_test':old,
        'f1_change':new['f1']-old['f1'],'auprc_change':new['auprc']-old['auprc'],
        'test_dataset_sha256':sha(ROOT/'data'/oid/'dataset/test.npz'),
        'best_epoch':new['epoch'],'completed_epochs':80,'calibration_split':'cal','checkpoint_selection_split':'val'})
    if variant=='fa':
        from refinement_probe import run
        run(oid,best,out)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--job',required=True);args=parser.parse_args()
    activate();job=read(ROOT/args.job);out=ROOT/job['output'];out.mkdir(parents=True,exist_ok=True)
    expected=job['protocol_sha256'];assert sha(ROOT/'protocol.json')==expected
    for rel,value in read(ROOT/'code_manifest.json').items():assert sha(ROOT/rel)==value
    for rel,value in job.get('expected_inputs',{}).items():assert sha(ROOT/rel)==value
    from new_experiment.ral_v2.analytic_rerun.__main__ import verify_sources
    from new_experiment.ral_v2.analytic_rerun.common import campaign_manifest
    verify_sources(OLD,campaign_manifest(OLD))
    t0=time.time()
    if job['stage']=='label':label(job,out)
    elif job['stage']=='train':train(job,out)
    else:raise ValueError(job['stage'])
    paths=[p for p in out.rglob('*') if p.is_file() and p.name not in ('done.json','stdout.log')]
    if job['stage']=='train':paths.extend(p for p in (ROOT/'data'/job['object_id']/'models'/job['variant']).rglob('*') if p.is_file())
    save(out/'done.json',{'job':job,'protocol_sha256':expected,'elapsed_s':time.time()-t0,
        'exports':{str(p.relative_to(ROOT)):sha(p) for p in paths},'finished_at':time.time()})
    print('COMPLETED',job['id'],time.time()-t0,flush=True)

if __name__=='__main__':main()
