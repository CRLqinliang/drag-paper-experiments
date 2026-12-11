"""Fixed G20 data, spatial separation, exact unique quotas and reusable labels."""
from pathlib import Path
from copy import deepcopy
import hashlib
import json
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
PROJECT=ROOT.parents[1]
OLD=PROJECT/'ral_v2/analytic_branch_v4_20261124'
SPLITS=('train','val','cal','test')
TARGET={'train':100000,'val':10000,'cal':10000,'test':20000}
ORDER=('pitcher','bottle','bunny','big_screwer','mug','long_bench','big_box')

def read(path):return json.loads(Path(path).read_text())

def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=True)+'\n');tmp.replace(path)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024**2),b''):h.update(block)
    return h.hexdigest()

def load(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}

def savez(path,**values):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,**values)
    tmp.replace(path)

def raw(z,key):
    value=np.asarray(z[key],dtype=np.float64)
    if bool(z.get('inputs_normalized',False)):
        prefix='p' if key=='p' else 'grasp';value=value*z[prefix+'_std']+z[prefix+'_mean']
    return value

def pose_keys(p):
    # Conservative deduplication also catches normalized float32 aliases.
    q=np.ascontiguousarray(np.rint(np.asarray(p)*1e5).astype('<i8'))
    return q.view(np.dtype((np.void,q.shape[1]*8))).ravel()

def cells(p):
    q=np.asarray(p,dtype=np.float64)[:,:2]/.05
    nearest=np.round(q)
    q=np.where(np.abs(q-nearest)<=1e-5/.05,nearest,q)
    return np.floor(q).astype(np.int64)

def assignments(p,seed):
    grid=cells(p);unique,inverse=np.unique(grid,axis=0,return_inverse=True)
    result=[]
    for x,y in unique:
        cid=(int(x)+1000000)*2000000+(int(y)+1000000)
        fraction=int.from_bytes(hashlib.blake2b(f'{seed}:{cid}'.encode(),digest_size=8).digest(),'big')/2**64
        result.append('test' if fraction<.1 else 'cal' if fraction<.2 else 'val' if fraction<.3 else 'train')
    return np.asarray(result)[inverse]

def activate():
    sys.path[:0]=[str(PROJECT.parents[2]),str(PROJECT),str(OLD)]
    from new_experiment.ral_v2.analytic_rerun.common import activate as original
    original(OLD)

def config(manifest,oid,variant,root=ROOT):
    cfg=deepcopy(manifest['datasets'][oid][variant]['train_config'])
    cfg['data'].update(train_path=str(root/'data'/oid/'dataset/train.npz'),
                       val_path=str(root/'data'/oid/'dataset/val.npz'),num_workers=2)
    cfg['optim']['epochs']=80;cfg['optim'].pop('patience',None)
    cfg['checkpoint']['save_dir']=str(root/'data'/oid/'models'/variant/'checkpoints')
    cfg.setdefault('wandb',{})['enabled']=False
    return cfg

def prepare_object(oid):
    activate()
    from native_memory_policy import configure
    configure()
    from family_aware_ebm.data.export_from_dpath import _load_grasp_features
    from new_experiment.ral_v2.objects import get_object
    from wrs.manipulation.placement.flatsurface import FSReferencePoses
    from wrs.modeling.collision_model import CollisionModel
    from wrs.basis.robot_math import rotmat_from_euler
    from scipy.stats import qmc
    import yaml
    spec=get_object(oid);dest=ROOT/'data'/oid;dest.mkdir(parents=True,exist_ok=True)
    marker=dest/'prepared.json'
    if marker.exists():
        info=read(marker)
        assert info['protocol_sha256']==sha(ROOT/'protocol.json')
        assert all(sha(ROOT/p)==v for p,v in info['exports'].items())
        return info
    manifest=read(OLD/'manifest.json');grasp=_load_grasp_features(str(spec.grasp_fps40_path))[:20]
    expected=read(OLD/'data'/oid/'grasp_manifest.json')['G20_indices'];assert expected==list(range(20))
    seeds={'bottle':101,'bunny':202,'big_screwer':303,'mug':404,'pitcher':505,'long_bench':707,'big_box':606}
    # LB/BX inherited augmentation mixed regions, so each original split is
    # filtered through the original base collection's seeded region rule.
    seed=seeds[oid];all_seen=set();selected={};audits={};inputs={}
    for split in SPLITS:
        source=OLD/'data'/oid/'datasets/fa'/f'{split}.npz';inputs[str(source.relative_to(OLD))]=sha(source)
        z=load(source);p=raw(z,'p');g=raw(z,'grasps')[:20]
        assert np.allclose(g,grasp,atol=2e-6,rtol=0)
        assert str(z['branch_convention'])==read(ROOT/'protocol.json')['branch_convention']
        keys=pose_keys(p);all_seen.update(k.tobytes() for k in keys)
        correct=assignments(p,seed)==split
        _,unique=np.unique(keys,return_index=True);unique=np.sort(unique)
        ids=unique[correct[unique]]
        # Record selection is independent of labels and model scores.
        rng=np.random.default_rng(20261126+seed+SPLITS.index(split)*100003)
        ids=np.sort(rng.choice(ids,min(TARGET[split],len(ids)),replace=False))
        labels=z['labels'][ids,:20].astype(bool)
        known=z.get('label_mask',np.ones_like(z['labels'],bool))[ids,:20].astype(bool)
        values={'p_raw':p[ids].astype(np.float32),'labels':labels,'label_mask':known,'source_index':ids}
        selected[split]=values
        savez(dest/'base'/f'{split}.npz',**values)
        audits[split]={'original_records':len(p),'region_eligible_unique_records':int((correct[unique]).sum()),
                       'reused_poses':len(ids),'new_poses_required':TARGET[split]-len(ids),
                       'known_labels':int(known.sum()),'positive_labels':int((labels&known).sum())}
    # No new pose may alias an old held-out pose (or any previously seen pose).
    stable=FSReferencePoses(obj_cmodel=CollisionModel(initor=str(spec.mesh_path)),gravity_ray_mode=spec.gravity_ray_mode)
    fs=list(stable._poses);new_p=[];new_pos=[];new_rot=[];new_split=[]
    for split in SPLITS:
        needed=audits[split]['new_poses_required'];rng=np.random.default_rng(2026112600+seed+100003*SPLITS.index(split))
        sampler=qmc.LatinHypercube(d=3,seed=int(rng.integers(2**31)))
        found=0
        while found<needed:
            n=max(1024,int((needed-found)*15))
            points=qmc.scale(sampler.random(n),[-.7,.1,0],[.7,1.,2*np.pi])
            points[:,:2]=np.round(points[:,:2],3);points[:,2]=np.round(points[:,2],2)
            mask=assignments(points,seed)==split
            stables=np.tile(np.arange(len(fs)),n//len(fs)+1)[:n];rng.shuffle(stables)
            for point,si in zip(points[mask],stables[mask]):
                pos=np.asarray(fs[int(si)][0]).copy();pos[:2]=point[:2]
                rot=rotmat_from_euler(0,0,float(point[2]))@np.asarray(fs[int(si)][1])
                p=np.r_[pos,rot[:,:2].reshape(-1)].astype(np.float32)
                key=pose_keys(p[None])[0].tobytes()
                if key in all_seen:continue
                all_seen.add(key);new_p.append(p);new_pos.append(pos);new_rot.append(rot);new_split.append(split);found+=1
                if found==needed:break
    path=dest/'topup_poses.npz'
    savez(path,p_raw=np.asarray(new_p,dtype=np.float32).reshape(-1,9),
          pos=np.asarray(new_pos).reshape(-1,3),rot=np.asarray(new_rot).reshape(-1,3,3),
          split=np.asarray(new_split,dtype='U5'),grasps=grasp)
    np.save(dest/'grasps.npy',grasp)
    configs={}
    for variant in ('fa','go'):
        cfg=config(manifest,oid,variant);target=dest/'models'/variant/'train_template.json'
        save(target,cfg);configs[variant]=str(target.relative_to(ROOT))
    exports={str(p.relative_to(ROOT)):sha(p) for p in dest.rglob('*') if p.is_file() and p!=marker}
    info={'object_id':oid,'complete':True,'protocol_sha256':sha(ROOT/'protocol.json'),
          'seed':seed,'stable_placements':len(fs),'grasp_count':20,'splits':audits,
          'new_pose_count':len(new_p),'inputs_sha256':inputs,'exports':exports,
          'config_templates':configs,'prepared_at':time.time()}
    save(marker,info);print('PREPARED',oid,info['new_pose_count'],audits,flush=True)
    return info

def assemble(oid,chunk_jobs):
    dest=ROOT/'data'/oid;prepared=read(dest/'prepared.json');z=load(dest/'topup_poses.npz')
    n=len(z['p_raw']);labels=np.zeros((n,20,8),bool);known=np.zeros_like(labels);covered=np.zeros(n,int)
    for job in chunk_jobs:
        out=ROOT/job['output'];done=read(out/'done.json');assert done['job']==job
        assert done['protocol_sha256']==sha(ROOT/'protocol.json')
        for rel,expected in done['exports'].items():assert sha(ROOT/rel)==expected
        lab=load(out/'labels.npz');indices=lab['indices'];covered[indices]+=1
        labels[indices]=lab['labels'];known[indices]=lab['label_mask']
    assert np.all(covered==1),'Missing or overlapping label chunks'
    results={};sets={};regions={}
    for split in SPLITS:
        base=load(dest/'base'/f'{split}.npz');ids=np.flatnonzero(z['split']==split)
        p=np.concatenate([base['p_raw'],z['p_raw'][ids]])
        lab=np.concatenate([base['labels'],labels[ids]]);mask=np.concatenate([base['label_mask'],known[ids]])
        assert len(p)==TARGET[split];assert np.all(assignments(p,prepared['seed'])==split)
        keys=pose_keys(p);assert len(np.unique(keys))==len(p),'Duplicate physical poses'
        sets[split]=set(k.tobytes() for k in keys);regions[split]=set(map(tuple,cells(p)))
        assert not (lab&~mask).any();results[split]=(p,lab,mask)
    import itertools
    for a,b in itertools.combinations(SPLITS,2):
        assert not sets[a]&sets[b];assert not regions[a]&regions[b],'Spatial split overlap'
    grasp=np.load(dest/'grasps.npy');tp=results['train'][0]
    stats=dict(p_mean=tp.mean(0),p_std=tp.std(0)+1e-6,
               grasp_mean=grasp.mean(0),grasp_std=grasp.std(0)+1e-6)
    protocol=read(ROOT/'protocol.json');manifest={'branch_convention':protocol['branch_convention'],
        'protocol_sha256':sha(ROOT/'protocol.json'),'n_samples':TARGET,
        'split_assignment_hash':hashlib.sha256(json.dumps({k:[list(map(int,cell)) for cell in sorted(v)] for k,v in regions.items()},sort_keys=True).encode()).hexdigest(),
        'cell_size_xy':.05,'spatial_cell_overlaps':0,'duplicate_poses':0,
        'normalization':'Computed from training poses and fixed G20 only',
        'sampling':'Legacy eligible unique rows plus pre-frozen LHS topups; no model-score-based sampling',
        'reuse':prepared['splits'],'split_metrics':{}}
    for split,(p,lab,mask) in results.items():
        savez(dest/'dataset'/f'{split}.npz',p=((p-stats['p_mean'])/stats['p_std']).astype(np.float32),
            p_raw=p,grasps=((grasp-stats['grasp_mean'])/stats['grasp_std']).astype(np.float32),
            labels=lab,label_mask=mask,has_positive=(lab&mask).any((1,2)),
            branch_convention=np.array(protocol['branch_convention']),inputs_normalized=np.array(True),**stats)
        manifest['split_metrics'][split]={'poses':len(p),'known_nodes':int(mask.sum()),
            'positive_nodes':int((lab&mask).sum()),'positive_pose_rate':float((lab&mask).any((1,2)).mean())}
    save(dest/'dataset/split_manifest.json',manifest)
    save(dest/'dataset/ready.json',{'protocol_sha256':sha(ROOT/'protocol.json'),
        'exports':{str(p.relative_to(ROOT)):sha(p) for p in (dest/'dataset').glob('*') if p.name!='ready.json'}})
    print('ASSEMBLED',oid,manifest['split_metrics'],flush=True)

if __name__=='__main__':
    activate()
    for oid in ORDER:prepare_object(oid)
