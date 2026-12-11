import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np

spec = importlib.util.spec_from_file_location('sampling_route_fix', Path(__file__).with_name('sampling_route_fix.py'))
fix = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fix)


def test_finite_p1_is_never_sent_to_positive_overlap_sampler():
    reqs = [{'stratum':'cge1','policy_cell':'Rp-P1'},
            {'stratum':None,'policy_cell':'Rf-P1'},
            {'stratum':'c0','policy_cell':None}]
    p1, ordinary = fix.routes(reqs)
    assert p1 == reqs[:2]
    assert ordinary == reqs[2:]


def setup_fake_environment(tmp_path, monkeypatch, shared_count=0):
    import torch
    from new_experiment.ral_v2 import generate_paired_endpoints as g
    import new_experiment.common.config as config
    import new_experiment.common.pool_utils as utils
    import new_experiment.ral_v2.objects as objects
    import new_experiment.ral_v2.grasp_manifest as manifest
    import new_experiment.ral_v2.straight_bank as bank
    pool = tmp_path/'pool'
    pool.mkdir()
    (pool/'tasks.jsonl').write_text('')
    accepted, calls = [], []
    req = {'task_id':'slot','kind':'repair','stratum':'cge1','policy_cell':'Rp-P1'}
    monkeypatch.setattr(fix, 'pending', lambda *a: [] if accepted else [req])
    monkeypatch.setattr(config, 'load_config', lambda *a,**kw: SimpleNamespace(straight_sampling=SimpleNamespace(step_xy=.1,step_theta=.1)))
    monkeypatch.setattr(utils, 'make_repair_config', lambda c: SimpleNamespace(family_joints=(0,1,2)))
    monkeypatch.setattr(objects, 'get_object', lambda o: SimpleNamespace(object_radius=1.))
    monkeypatch.setattr(manifest, 'load_grasp_manifest', lambda o: {})
    monkeypatch.setattr(manifest, 'subset_indices', lambda *a: [0])
    monkeypatch.setattr(g, '_load_env', lambda o: (None,None,None,None,None))
    monkeypatch.setattr(g, '_sample_pair', lambda *a:(np.zeros(3),np.array([1.,0,0]),0,torch.zeros(3),torch.eye(3)))
    monkeypatch.setattr(g, '_g10_gate', lambda *a: ('ok',0))
    monkeypatch.setattr(g, '_shared_endpoint_mode_counts', lambda *a: {k:shared_count for k in g.GRASP_SUBSETS})
    straight = np.array([[0.,0,0],[1.,0,0]])
    witness = np.array([[0.,0,0],[.5,.1,0],[1.,0,0]])
    monkeypatch.setattr(bank, 'build_straight_trajectory', lambda *a,**kw:{'se2':straight})
    hard = lambda c: SimpleNamespace(c_star=c,j_shgdp=c,hard_pass=np.isfinite(c),n_rg_star=None,n_sw_star=None,best_path=None)
    monkeypatch.setattr(g, '_score', lambda r,o,gr,ids,path,*a:hard(1. if len(path)==3 else float('inf')))
    def witness_search(*args):
        calls.append('finite_witness_search')
        return {'se2':witness,'source':'hard_bspline_mild','h':hard(1.),'h20':hard(1.)},0
    monkeypatch.setattr(g, '_witness', witness_search)
    monkeypatch.setattr(g, '_release_heap', lambda:None)
    settings={'p1_seed':7,'max_attempts':1,'max_iters':80,'n_modes':4,'n_candidates':24}
    m={'task_migration':{'x':settings},'tasks':{'x':{'rows':[]}}}
    def accept(row):
        from new_experiment.ral_v2.analytic_rerun.cohorts import eligible
        assert eligible(row,req)
        accepted.append(row)
        return True
    return pool,m,accept,accepted,calls


def test_zero_overlap_repair_p1_requires_and_saves_successful_witness(tmp_path, monkeypatch):
    import json
    pool,m,accept,accepted,calls=setup_fake_environment(tmp_path,monkeypatch)
    fix.collect_p1(tmp_path,m,'x',pool,accept)
    assert calls == ['finite_witness_search']
    assert len(accepted)==1
    row=accepted[0]
    assert row['straight_scores']['G20']['c_star']==float('inf')
    assert row['witness_scores']['G20']['c_star']==1.
    assert row['shared_endpoint_modes_by_subset']['G20']==0
    assert (pool/row['npz']).exists()
    assert json.loads((pool/'p1_route_state.json').read_text())['completed_attempts']==1
    fix.collect_p1(tmp_path,m,'x',pool,accept)
    assert len(accepted)==1, 'Resume must not duplicate an accepted task'


def test_shared_endpoints_cannot_fill_a_p1_slot(tmp_path, monkeypatch):
    pool,m,accept,accepted,calls=setup_fake_environment(tmp_path,monkeypatch,shared_count=1)
    fix.collect_p1(tmp_path,m,'x',pool,accept)
    assert not accepted and not calls


def test_corrected_ordinary_call_keeps_positional_api_and_excludes_p1_quota(tmp_path, monkeypatch):
    from new_experiment.ral_v2 import generate_paired_endpoints as g
    from new_experiment.ral_v2.analytic_rerun.common import save,read
    pool=tmp_path/'pool';pool.mkdir();(pool/'tasks.jsonl').write_text('')
    save(pool/'heartbeat.json',{'attempts':8000})
    save(pool/'summary.json',{'attempts':8000})
    reqs=[{'kind':'repair','stratum':'cge1','policy_cell':'Rp-P1'},
          {'kind':'refinement','stratum':'c0','policy_cell':None}]
    monkeypatch.setattr(fix,'pending',lambda *a:reqs)
    collected=[];generated=[]
    monkeypatch.setattr(fix,'collect_p1',lambda *a,**kw:collected.append(True))
    def original(object_id,n_refine,n_repair,seed,max_attempts,max_new_attempts,max_iters,n_modes,n_candidates,local_proposal_prob,out_dir,**kwargs):
        generated.append(kwargs['cell_targets'])
        return True
    monkeypatch.setattr(g,'generate',original)
    monkeypatch.setattr(g,'collect_unshared',g.collect_unshared)
    fix.install(tmp_path,{'task_migration':{'x':{'max_attempts':8000}}},'x')
    g.generate('x',70,70,1,8000,0,80,4,24,.9,pool,cell_targets={},accept_task=lambda r:True)
    assert collected==[True]
    assert generated==[{'refinement':{'c0':1,'cge1':0},'repair':{'c0':0,'cge1':0}}]
    assert (pool/'heartbeat.json.before_route_fix').exists()
    assert read(pool/'route_fix_protocol.json')['original_counters']['heartbeat.json']['attempts']==8000
