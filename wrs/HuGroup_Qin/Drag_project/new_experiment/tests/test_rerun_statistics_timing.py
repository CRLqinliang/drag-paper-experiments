"""Regression cases for censored failures, paired denominators and live timing."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from new_experiment.ral_v2.analytic_rerun.protocol import SCORE_METHODS, score_prefix_metrics, score_means


def traces(tids=('t',), n=12, attempted=10, success_at=None):
    return [{'task_id':t,'method':method,'replicate':0,'skeleton_id':str(rank),
             'skeleton_rank':rank,'n_skel_total':n,'counts_toward_budget':True,
             'skeleton_success':rank==success_at,'failure_reason':'ik_src_missing'}
            for t in tids for method in SCORE_METHODS for rank in range(1,attempted+1)]


def test_ik_failures_stay_in_same_paired_denominator():
    ids=[f't{i}' for i in range(30)]
    rs=score_prefix_metrics(traces(ids),ids)
    means=score_means(rs,ids)
    assert len(rs)==90
    assert all(x=={'success_at_10':0.,'n_finite':30,'n_cohort':30} for x in means.values())


def test_early_success_is_a_success_not_resampled_censored_prefix():
    rs=score_prefix_metrics(traces(attempted=3,success_at=3),['t'])
    assert all(r['success_at_10']==1. for r in rs)
    assert all(r['by_replicate'][0]['n_attempted']==3 for r in rs)


def test_short_sequence_set_and_missing_work_are_distinguished():
    assert score_prefix_metrics(traces(n=3,attempted=3),['t'])[0]['success_at_10']==0.
    with pytest.raises(ValueError,match='incomplete unsuccessful'):
        score_prefix_metrics(traces(attempted=9),['t'])
    with pytest.raises(ValueError,match='Missing or unexpected'):
        score_prefix_metrics(traces()[10:],['t'])
    bad=traces();bad[0]['counts_toward_budget']=False
    with pytest.raises(ValueError,match='including IK failures'):
        score_prefix_metrics(bad,['t'])
    bad=traces();bad[0]['skeleton_rank']=2
    with pytest.raises(ValueError,match='noncontiguous'):
        score_prefix_metrics(bad,['t'])


def test_summary_rejects_missing_duplicate_or_undetermined_cells():
    rs=score_prefix_metrics(traces(),['t'])
    with pytest.raises(ValueError,match='Incomplete or duplicate'):score_means(rs[:-1],['t'])
    with pytest.raises(ValueError,match='Incomplete or duplicate'):score_means(rs+[rs[0]],['t'])
    rs[0]['success_at_10']=None
    with pytest.raises(ValueError,match='Undetermined'):score_means(rs,['t'])


def test_timing_rejects_same_cost_but_different_exact_score():
    from new_experiment.ral_v2.analytic_rerun.timing import require_equal_graphs
    old=[{'candidate_id':'x','hard_pass':True,'c_star':1.,'j_shgdp':8.}]
    require_equal_graphs(old,[dict(old[0],j_shgdp=8.+1e-12)])
    with pytest.raises(RuntimeError,match=r'C\* or J'):
        require_equal_graphs(old,[dict(old[0],j_shgdp=7.)])
    with pytest.raises(RuntimeError,match='validity'):
        require_equal_graphs(old,[dict(old[0],hard_pass=False)])


def test_generation_prefix_clock_includes_cma_tell(monkeypatch):
    from new_experiment.core import cmaes_baseline as c
    from new_experiment.tests.test_cmaes_hard_oracle import _h
    import cma
    clock=[0.]
    class ES:
        def __init__(self,mean,sigma,opts):self.dim=len(mean)
        def ask(self):clock[0]+=2;return [np.zeros(self.dim),np.ones(self.dim)]
        def tell(self,xs,fitness):clock[0]+=7
    monkeypatch.setattr(cma,'CMAEvolutionStrategy',ES)
    monkeypatch.setattr(c.time,'perf_counter',lambda:clock[0])
    ctrl=np.zeros((5,3));ctrl[:,1]=.5
    result=c.run_cmaes_hard_oracle_rank(ctrl,interior_mask=np.array([False,True,True,True,False]),
        verify_fn=lambda s:_h(True,j=1.),resample_kwargs={'target_step_xy':.1,'target_step_theta':.2,
        'min_waypoints':5,'max_waypoints':20},degree=3,seed=1,sigma0=.5,
        opt_scale_xy=.05,opt_scale_theta=.3,popsize=2,n_generations=2)
    assert result.generation_elapsed_s==[9.,18.]


def test_hard_baseline_needs_no_ebm_and_no_extra_winner_verification(monkeypatch):
    import torch
    from new_experiment.ral_v2 import refinement_run as r
    from new_experiment.core.repair_v2 import RepairConfig
    from new_experiment.core.mode_index import ModeIndex
    from new_experiment.tests.test_cmaes_hard_oracle import _h
    ctrl=np.zeros((5,3));ctrl[:,0]=np.linspace(.2,.3,5);ctrl[:,1]=.5
    mask=np.array([False,True,True,True,False])
    weights=r.refinement_weights('cma_hard')
    rcfg=RepairConfig(weights=weights,S=10,opt_steps=10,n_ctrl=5,init_perturb_std=.5,
        resample_kwargs={'target_step_xy':.1,'target_step_theta':.2,'min_waypoints':5,'max_waypoints':20},
        se2_line=ctrl,object_radius=.1,stretch_max=2.)
    def no_model(*a):raise AssertionError('HGDP-CMA must not evaluate an EBM')
    prepared=dict(rcfg=rcfg,ctrl0=torch.as_tensor(ctrl),interior_mask=mask,mode_index=ModeIndex(1,8),
        cost_fn=no_model,weights=weights,tau0=SimpleNamespace(se2=ctrl),h0=_h(True,j=10.,c=2.),
        c_star0=2.,j0=10.,j0_025=10.,hard_cap=10)
    env=dict(grasp_by_id={0:None},grasp_ids=[0],pos0=torch.zeros(3),rot0=torch.eye(3),robot=None,obj_cmodel=None)
    checks=[]
    def verify(*args,**kw):
        checks.append(1);return _h(True,j=1.,c=1.),1.,None
    monkeypatch.setattr(r,'_verify_dual_lambda',verify)
    result=r.run_trial(env,prepared,'cma_hard',1)
    assert len(checks)==110 and result['selected_id']!='tau0'
    assert result['hres'].c_star==1. and result['selected_j_shgdp_025']==1.
    assert result['curve_runtime']['runtime_s'][-1]==result['runtime']


def test_fig3_ambiguity_can_only_export_invariant_quantities():
    from new_experiment.ral_v2.analytic_rerun.illustrations import quantities,require_invariant
    valid=np.ones((4,2),bool);drag=np.ones((3,2),bool)
    q=quantities(valid,drag,[.25,1.],families=2)
    assert q['W']==[2,4,2] and q['c_star']==0
    assert sum(q['S_by_Lambda'][0])==pytest.approx(1.)
    assert q['J_by_Lambda']==pytest.approx([0.,0.])
    assert require_invariant([q,dict(q)])==q
    with pytest.raises(ValueError,match='Ambiguous Fig.3'):
        require_invariant([q,dict(q,W=[3,4,2])])
    invalid=quantities(np.zeros((4,2),bool),drag,[.25,1.],families=2)
    assert require_invariant([invalid,dict(invalid)])['J_by_Lambda']==[float('inf')]*2


def test_timing_stage_runs_original_keys_locally_and_resumes_completed_prefixes(tmp_path,monkeypatch):
    from new_experiment.ral_v2.analytic_rerun import studies,protocol,timing
    from new_experiment.ral_v2 import refinement_run
    from new_experiment.common import pool_utils
    from new_experiment.ral_v2.analytic_rerun.common import save,savez,read
    samples=[{'task_id':'a','method':'cma_j_esdp','seed':2},
             {'task_id':'b','method':'cma_hard','seed':1}]
    calls=[]
    monkeypatch.setattr(protocol,'timing_samples',lambda *a:samples)
    monkeypatch.setattr(studies,'config',lambda o:None)
    monkeypatch.setattr(pool_utils,'make_repair_config',lambda c:None)
    for t in ('a','b'):
        savez(tmp_path/f'data/bottle/paired_straight_bank_v1/{t}.npz',pos0=np.zeros(3),rot0=np.eye(3))
    def run(oid,**kw):
        assert kw['trial_keys']=={('a','cma_j_esdp',2),('b','cma_hard',1)}
        assert kw['verification_parallelism']=='grasp_slice' and kw['cold_timing']
        rr=[]
        for s in samples:
            cid=s['task_id'];path=kw['out_dir']
            good={'candidate_id':'winner','c_star':0.,'j_shgdp':1.,'hard_pass':True}
            save(path/(cid+'.json'),{'verified':[dict(good,candidate_id='tau0',c_star=1.),good],
                 'hard':[good]*110,'curve_runtime':{'H':[10,30,60,110],'runtime_s':[2.,5.,10.,20.]}})
            savez(path/(cid+'.npz'),soft_ctrl=np.zeros((1,5,3)))
            rr.append(dict(s,candidate_json=cid+'.json',candidate_npz=cid+'.npz',initial_c_star=1.,
                           initial_j_shgdp=3.,runtime_s=21.,preverification_runtime_s=.5))
        (path/'trials.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rr))
    monkeypatch.setattr(refinement_run,'run_object',run)
    class Pool:
        def __init__(self,*a):pass
        def close(self):pass
    def replay(pool,*a):
        calls.append('replay');pool.shortlist_outcomes={}
        return {'3':4.,'10':21.},{'3':3,'10':10},{'3':'winner','10':'winner'}
    monkeypatch.setattr(timing,'GraspSlicePool',Pool)
    monkeypatch.setattr(timing,'replay_shortlists',replay)
    out=tmp_path/'artifacts/timing_bottle_refinement';out.mkdir(parents=True)
    for _ in range(2):studies.timing(tmp_path,{'campaign':'x'},{'object_id':'bottle','kind':'refinement'},out)
    assert calls==['replay']
    rs=read(out/'timing_rows.json')
    assert len(rs)==2 and all(r['env']=='optimization_wall' and r['includes_cma_updates'] for r in rs)
    assert rs[1]['ks_runtime']=={'10':2.,'30':5.,'60':10.,'110':20.}
    # No independent SSH numerical trial files exist in this fixture: timing
    # and outcomes must both have come from the local live optimizer.
    assert not (tmp_path/'data/bottle/results').exists()
