import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from data import assignments,cells,pose_keys,config,read,OLD
from worker import fast_f1

def test_boundary_normalization_aliases_share_cells():
    p=np.array([[-.1,.5,0],[-.100000003,.499999998,0],[-.099999998,.500000003,0]])
    assert np.array_equal(cells(p),np.array([[-2,10]]*3))
    assert len(set(assignments(p,101)))==1

def test_physical_pose_aliases_are_deduplicated():
    p=np.ones((3,9));p[1]+=1e-7;p[2,0]+=.001
    assert len(np.unique(pose_keys(p)))==2

def test_region_assignments_are_deterministic_and_group_whole_cells():
    p=np.random.default_rng(9).uniform([-.7,.1,0],[.7,1,1],size=(1000,3))
    a=assignments(p,101);assert np.array_equal(a,assignments(p,101))
    g=cells(p)
    assert set(a)=={'train','val','cal','test'}
    for key in np.unique(g,axis=0):assert len(set(a[np.all(g==key,axis=1)]))==1

@pytest.mark.parametrize('ties',[False,True])
def test_fast_calibration_preserves_actual_grid_and_strict_threshold(ties):
    from family_aware_ebm.calibrate import select_h_e_by_f1
    rng=np.random.default_rng(8);e=rng.normal(size=200);y=rng.random(200)<.2
    if ties:e=np.round(e,1)
    assert fast_f1(e,y,n_grid=50)==select_h_e_by_f1(e,y,n_grid=50)

def test_all_fourteen_configs_train_full_eighty_epochs():
    manifest=read(OLD/'manifest.json')
    for oid in manifest['objects']:
        for variant in ('fa','go'):
            cfg=config(manifest,oid,variant);old=manifest['datasets'][oid][variant]['train_config']
            assert cfg['optim']['epochs']==80 and 'patience' not in cfg['optim']
            assert cfg['model']==old['model'] and cfg['loss']==old['loss']
            assert cfg['seed']==old['seed']
            assert cfg['data']['train_path'].endswith(f'{oid}/dataset/train.npz')
            assert cfg['data']['val_path'].endswith(f'{oid}/dataset/val.npz')

def test_new_queue_respects_legacy_timing_and_cpu_memory_limits():
    from orchestrate import allowed
    label={'stage':'label'};train={'stage':'train'}
    timed={'running':{'fig7':'a6000'},'allocation':{}}
    assert not allowed(label,'a6000',[],timed)
    assert not allowed(train,'a6000',[],timed)
    assert not allowed(train,'local',[],{})
    active=[(train,'a6000'),(train,'a6000')]
    assert not allowed(train,'a6000',active,{})
    assert allowed(label,'a6000',active,{})
    old={'running':{'old':'local'},'allocation':{'local':{'cpu':24,'memory_gb':44}}}
    assert allowed(label,'local',[(label,'local')],old)
    assert not allowed(label,'local',[(label,'local')]*2,old)

def test_assembly_requires_complete_unique_labels_and_train_only_stats(tmp_path,monkeypatch):
    import data
    monkeypatch.setattr(data,'ROOT',tmp_path)
    monkeypatch.setattr(data,'TARGET',{'train':2,'val':1,'cal':1,'test':1})
    data.save(tmp_path/'protocol.json',{'branch_convention':'nova2_analytic_sew_v1'})
    dest=tmp_path/'data/example'
    data.save(dest/'prepared.json',{'seed':101,'splits':{}})
    p=np.zeros((1000,9),np.float32);p[:,:2]=np.random.default_rng(2).uniform([-.7,.1],[.7,1],(1000,2))
    role=data.assignments(p,101);selected={s:p[role==s][:data.TARGET[s]] for s in data.SPLITS}
    for s in data.SPLITS:
        base=selected[s][:1] if s=='train' else selected[s][:0]
        data.savez(dest/'base'/f'{s}.npz',p_raw=base,labels=np.zeros((len(base),20,8),bool),label_mask=np.ones((len(base),20,8),bool))
    top=np.concatenate([selected[s][1:] if s=='train' else selected[s] for s in data.SPLITS])
    data.savez(dest/'topup_poses.npz',p_raw=top,split=np.array(['train','val','cal','test']))
    np.save(dest/'grasps.npy',np.arange(200,dtype=np.float32).reshape(20,10))
    job={'id':'chunk','output':'artifacts/chunk'};out=tmp_path/job['output']
    data.savez(out/'labels.npz',indices=np.arange(4),labels=np.zeros((4,20,8),bool),label_mask=np.ones((4,20,8),bool))
    data.save(out/'done.json',{'job':job,'protocol_sha256':data.sha(tmp_path/'protocol.json'),
        'exports':{'artifacts/chunk/labels.npz':data.sha(out/'labels.npz')}})
    data.assemble('example',[job])
    z=data.load(dest/'dataset/test.npz')
    assert np.array_equal(z['p_mean'],selected['train'].mean(0))
    assert len(z['p'])==1 and z['labels'].shape==(1,20,8)
    with pytest.raises(AssertionError,match='Missing or overlapping'):
        data.assemble('example',[])
