"""Protocol, scheduling, and reproducibility tests, without WRS or CUDA."""
import json
from pathlib import Path

import numpy as np
import pytest

from new_experiment.ral_v2.analytic_rerun.common import digest, save, sha
from new_experiment.ral_v2.analytic_rerun.plan import build_jobs
from new_experiment.ral_v2.analytic_rerun.scheduler import fits, job_fingerprint, valid_done
from new_experiment.ral_v2.analytic_rerun.steps import pose_from_9, raw_features
from new_experiment.ral_v2.analytic_rerun.report import paired_bootstrap


def matrix():
    splits={s:{'input':s+'.npz','n':10001,'sha256':s} for s in ('train','val','cal','test')}
    return {'objects':['bottle'],'datasets':{'bottle':{'fa':{'splits':splits},'go':{'splits':splits}}},
            'tasks':{'bottle':{'rows':[{'task_id':f't{i}'} for i in range(140)]}},
            'ranking':{'bottle':[{'task_id':'ranking'}]},'score_pool':{'bottle':[{}]*45},
            'chunk_size':5000,'task_batch':5,'timing':{'host':'local'},
            'sensitivity':{'task_ids':[f's{i}' for i in range(30)]},'illustrations':{'cases':[]}}


def test_dag_complete_and_deduplicated():
    jobs=build_jobs(matrix())
    assert len([j for j in jobs.values() if j['stage']=='labels'])==4*3
    assert len([j for j in jobs.values() if j['stage']=='optimize'])==2*6*12
    assert len([j for j in jobs.values() if j['stage']=='expand'])==2*12
    assert len([j for j in jobs.values() if j['stage']=='sensitivity'])==30
    assert len([j for j in jobs.values() if j['stage']=='fig7'])==12
    done=set()
    while True:
        new={k for k,j in jobs.items() if set(j['deps'])<=done}-done
        if not new:break
        done|=new
    assert done==set(jobs), 'Dependency cycle or unknown dependency'
    for j in jobs.values():
        if j['stage'] in ('timing','fig7'):assert j['exclusive'] and j['host']=='local'
        if j['stage']=='fig7':assert 'timing_bottle_refinement' in j['deps']
        if j['stage']=='optimize' and j['args']['method']=='random_hgdp':
            assert j['gpu']==0 and len(j['deps'])==1


def test_resource_and_exclusive_timing():
    host={'name':'a6000','cpu':18,'gpu':2,'memory_gb':96}
    j={'cpu':7,'gpu':1,'memory_gb':6,'exclusive':False,'host':'a6000'}
    timing=dict(j,cpu=11,exclusive=True)
    assert fits(host,j,[])
    assert fits(host,j,[j])
    assert not fits(host,j,[j,j])
    assert not fits(host,timing,[j])
    assert not fits(host,j,[timing])
    assert not fits(dict(host,name='local'),j,[])


def test_resume_rejects_changed_artifact_and_dependency(tmp_path):
    job={'id':'one','output':'artifacts/one'}
    m={'manifest_hash':'v1'}
    fp=job_fingerprint(m,job,{'dep':'result_a'})
    assert fp!=job_fingerprint(m,job,{'dep':'result_b'})
    p=tmp_path/'artifacts/one/value.json';save(p,{'x':1})
    save(p.parent/'done.json',{'fingerprint':fp,'exports':{'artifacts/one/value.json':sha(p)}})
    assert valid_done(tmp_path,job,fp)
    save(p,{'x':2})
    with pytest.raises(RuntimeError,match='changed result'):valid_done(tmp_path,job,fp)


def test_normalized_pose_roundtrip_and_rotation_columns():
    theta=.7
    r=np.array([[np.cos(theta),-np.sin(theta),0],[np.sin(theta),np.cos(theta),0],[0,0,1.]])
    p=np.r_[.2,.4,.1,r[:,:2].reshape(-1)]
    stats={'p_mean':np.arange(9)*.01,'p_std':np.arange(1,10)*.1}
    z={'p':(p-stats['p_mean'])/stats['p_std'],'inputs_normalized':np.array(True),**stats}
    restored=raw_features(z,'p')
    pos,rot=pose_from_9(restored)
    assert np.allclose(pos,p[:3]) and np.allclose(rot,r)
    assert np.linalg.det(rot)==pytest.approx(1)


def test_paired_bootstrap_uses_tasks_and_macro_objects():
    result=paired_bootstrap({'a':[[1,0],[1,1]],'b':[[0,0]]},n=5000)
    assert result['difference']==pytest.approx(.25)
    assert result['ci95'][0]<=.25<=result['ci95'][1]


def test_portable_config_same_hash_on_two_hosts(tmp_path,monkeypatch):
    import yaml
    import new_experiment.paths as paths
    from new_experiment.common.config import load_config
    template={'object_id':'bottle','paths':{'family_aware_checkpoint':'@RAL@/bottle/models/fa/checkpoints/best.pt',
              'grasp_pickle':'@HU@/Shared_grasp_project/grasps/x.pickle'}}
    configdir=tmp_path/'configs';configdir.mkdir()
    f=configdir/'experiment_ral_v2_bottle.yaml';f.write_text(yaml.safe_dump(template))
    monkeypatch.setenv('DRAG_CONFIG_DIR',str(configdir))
    hashes=[]
    for name in ('local','remote'):
        project=tmp_path/name/'Drag_project'
        monkeypatch.setattr(paths,'DRAG_PROJECT_ROOT',project)
        monkeypatch.setenv('DRAG_RAL_ROOT',str(project/'ral_v2/campaign/data'))
        cfg=load_config(f)
        assert str(project) in cfg.paths.family_aware_checkpoint
        hashes.append(cfg.config_hash)
    assert hashes[0]==hashes[1]


def test_cma_seed_zero_is_repeatable_and_prefixes_measured(monkeypatch):
    from new_experiment.core.cmaes_baseline import run_cmaes_hard_oracle_rank,effective_cma_seed
    from new_experiment.tests.test_cmaes_hard_oracle import _h
    monkeypatch.setenv('DRAG_CMA_SEED_ZERO','20261124')
    assert effective_cma_seed(0)==20261124 and effective_cma_seed(1)==1
    ctrl=np.zeros((5,3));ctrl[:,1]=.5;mask=np.array([False,True,True,True,False])
    kw=dict(interior_mask=mask,verify_fn=lambda s:_h(True,j=float(s[:,0].sum())),
        resample_kwargs={'target_step_xy':.1,'target_step_theta':.2,'min_waypoints':5,'max_waypoints':20},
        degree=3,seed=0,sigma0=.5,opt_scale_xy=.05,opt_scale_theta=.3,popsize=4,n_generations=3)
    a,b=run_cmaes_hard_oracle_rank(ctrl,**kw),run_cmaes_hard_oracle_rank(ctrl,**kw)
    assert np.array_equal(np.stack([c.ctrl for c in a.candidates]),np.stack([c.ctrl for c in b.candidates]))
    assert len(a.generation_elapsed_s)==3
    assert 0<a.generation_elapsed_s[0]<a.generation_elapsed_s[1]<a.generation_elapsed_s[2]


def test_fig7_any_sequence_in_any_draw_succeeds():
    from new_experiment.ral_v2.analytic_rerun.protocol import fig7_rates
    failed={'draws':[[{'ok':False}]]*3}
    # Success occurs after the first sequence, only in the last draw.
    succeeded={'draws':[[{'ok':False}],[{'ok':False}],[{'ok':False},{'ok':True}]]}
    assert fig7_rates({'tau0':succeeded,'winner':failed,'selected_id':'candidate'})==[True,False,True,True]
    assert fig7_rates({'tau0':succeeded,'winner':None,'selected_id':'tau0'})==[True,True,True,False]


def test_refinement_cost_bound_and_original_fig9_denominator():
    from new_experiment.ral_v2.analytic_rerun.protocol import input_kind,sensitivity_panel_a
    assert [input_kind(c) for c in (0,1,4,5,np.inf)]==[None,'refinement','refinement',None,'repair']
    records=[{'task_id':str(i),'alpha':a} for i in range(30) for a in range(25)]
    kept=sensitivity_panel_a(records,{'panel_a_task_ids':[str(i) for i in range(29)]})
    assert len(kept)==29*25 and all(r['task_id']!='29' for r in kept)


def _frozen_tasks(tmp_path):
    from new_experiment.ral_v2.analytic_rerun.common import savez
    row={'task_id':'original','npz':'original.npz','g20_input_kind':'refinement',
         'g20_witness_stratum':'c0','witness_scores':{'G20':{'c_star':0}}}
    cohorts={'refinement_test':['original'],'repair_test':[],'optimizer_seeds':[0,1,2]}
    policy={'selected':{'Rf-P0':['original']}}
    m={'tasks':{'bottle':{'rows':[row],'original_cohorts':cohorts,'original_policy':policy}}}
    save(tmp_path/'artifacts/audit/rows.json',[row])
    savez(tmp_path/'inputs/bottle/audit/original.npz',straight_se2=np.zeros((3,3)),
          witness_se2=np.ones((3,3)),pos0=np.zeros(3),rot0=np.eye(3),start=np.zeros(3),goal=np.ones(3))
    out=tmp_path/'artifacts/freeze';out.mkdir()
    return m,row,out


def test_freeze_preserves_original_ids_splits_and_policy(tmp_path):
    from new_experiment.ral_v2.analytic_rerun.steps import freeze
    from new_experiment.ral_v2.analytic_rerun.common import read
    m,row,out=_frozen_tasks(tmp_path)
    freeze(tmp_path,m,{'object_id':'bottle','audits':['audit']},out)
    for key,name in [('original_cohorts','paired_cohorts'),('original_policy','full_plan_policy_manifest')]:
        assert read(tmp_path/f'data/bottle/{name}.json')==m['tasks']['bottle'][key]
    with np.load(tmp_path/'data/bottle/paired_straight_bank_v1/original.npz') as z:
        assert 'witness_se2' not in z and np.array_equal(z['se2'],np.zeros((3,3)))
    assert read(out/'migration_audit.json')['preexisting_policy_main_overlap']==['original']


def test_changed_branch_stratum_is_reported_as_missing_slot(tmp_path):
    from new_experiment.ral_v2.analytic_rerun.cohorts import reconcile
    m,row,out=_frozen_tasks(tmp_path)
    source=m['tasks']['bottle']
    mapping,missing=reconcile(source['rows'],[dict(row,g20_input_kind=None)],source['original_cohorts'],{'selected':{}})
    assert mapping=={} and missing[0]['task_id']=='original'


def test_dataset_keeps_original_rows_at_undefined_branches(tmp_path):
    from new_experiment.ral_v2.analytic_rerun.steps import dataset
    from new_experiment.ral_v2.analytic_rerun.common import savez
    p=np.arange(18).reshape(2,9)
    savez(tmp_path/'inputs/train.npz',p=p,labels=np.zeros((2,1,8)),grasps=np.zeros((1,16)))
    labels=np.zeros((2,1,8),bool);labels[0,0,3]=True
    savez(tmp_path/'artifacts/labels/labels.npz',source_indices=np.arange(2),
          labels=labels,label_mask=np.ones_like(labels),unknown=np.array([True,False]))
    m={'manifest_hash':'frozen','datasets':{'bottle':{'fa':{'splits':{
        'train':{'input':'inputs/train.npz','sha256':'source','n':2}}}}}}
    out=tmp_path/'artifacts/dataset';out.mkdir()
    dataset(tmp_path,m,{'object_id':'bottle','variant':'fa','split_jobs':{'train':['labels']}},out)
    with np.load(tmp_path/'data/bottle/datasets/fa/train.npz') as z:
        assert np.array_equal(z['p'],p) and np.array_equal(z['source_index'],[0,1])
        assert z['labels'][0,0,3] and z['undefined_branch_pose'][0]


def test_superseded_draft_cannot_start(tmp_path):
    from new_experiment.ral_v2.analytic_rerun.common import campaign_manifest
    save(tmp_path/'manifest.json',{'version':'analytic_branch_rerun_v1'})
    with pytest.raises(RuntimeError,match='Superseded draft'):
        campaign_manifest(tmp_path)


def test_missing_figure_provenance_blocks_only_dependent_work():
    from new_experiment.ral_v2.analytic_rerun.scheduler import select_jobs
    jobs=build_jobs(matrix())
    m={'unresolved_inputs':[{'study':'illustrations','object_id':'bottle'}]}
    with pytest.raises(RuntimeError,match='No experiments were started'):
        select_jobs(jobs,m)
    selected=select_jobs(jobs,m,['freeze'])
    assert {j['stage'] for j in selected.values()}=={'audit','freeze'}
    assert selected['freeze_bottle']==jobs['freeze_bottle']


def test_original_timing_includes_legacy_one_wave_records():
    from new_experiment.ral_v2.analytic_rerun.protocol import original_timing_available
    assert original_timing_available({'n_waves':1,'runtime_s':16.9},'cma_j_esdp')
    assert original_timing_available({'ks_runtime':{'10':2.5}},'cma_j_esdp')
    assert not original_timing_available({},'cma_j_esdp')
    assert original_timing_available({'wave_s':[1.]*11,'wave_n':[10]*11},'cma_hard')
    assert not original_timing_available({'wave_s':[1.]*10,'wave_n':[10]*10},'cma_hard')
