"""Branch migration must preserve known supervision, task slots and randomness."""
import json
import numpy as np
import pytest
import torch

from experiment.branch_supervision import regular_root_supervision,grasp_supervision
from experiment.ik_branch import BRANCH_CONVENTION
from family_aware_ebm.losses.ranking_losses import FamilyAwareEnergyLoss
from new_experiment.ral_v2.analytic_rerun.common import save,read
from new_experiment.ral_v2.analytic_rerun.cohorts import reconcile,apply_replacements

Q=np.array([.7,.4,.8,-.6,.9,-.5])


def test_regular_positive_survives_degenerate_root_and_unknown_is_not_negative():
    singular=Q.copy();singular[4]=0
    labels,known,unknown=regular_root_supervision([Q,singular])
    assert unknown and labels[7] and known[7]
    assert known.sum()==1
    labels,known,unknown=regular_root_supervision([singular])
    assert unknown and not labels.any() and not known.any()
    positive,valid=grasp_supervision(labels,known)
    assert not positive and not valid
    labels,known,unknown=regular_root_supervision([])
    assert not unknown and not labels.any() and known.all()


def test_export_preserves_pose_with_mask_and_loader_cannot_ignore_it(tmp_path,monkeypatch):
    import family_aware_ebm.data.export_from_dpath as ex
    from family_aware_ebm.data.dataset import DenseWindowDataset
    singular=Q.copy();singular[4]=0
    records=[{'meta':{'branch_convention':BRANCH_CONVENTION},'p0_pos':[i,0,0],
              'p0_rotmat':np.eye(3),'grasps':{0:{'Q0':np.array([Q,singular]),'Q0_branch_unknown':True}}}
             for i in range(2)]
    monkeypatch.setattr(ex,'iter_d_path_records',lambda _:iter(records))
    monkeypatch.setattr(ex,'_load_grasp_features',lambda _:np.zeros((1,10),np.float32))
    target=tmp_path/'data.npz';ex.export('records','grasps',str(target))
    with pytest.raises(ValueError,match='return_mask=True'):DenseWindowDataset(str(target))
    ds=DenseWindowDataset(str(target),return_mask=True)
    assert len(ds)==2 and ds[0][3].sum()==1 and ds[0][2][0,7]


def test_masked_energy_has_no_loss_or_gradient_including_ranking_and_regularization():
    criterion=FamilyAwareEnergyLoss(lambda_rank=.5,lambda_reg=.5)
    labels=torch.tensor([[[True,False,False]]]);known=torch.tensor([[[True,True,False]]])
    values=[]
    for unknown in (-1000.,1000.):
        e=torch.tensor([[[-1.,1.,unknown]]],requires_grad=True)
        torch.manual_seed(17);loss=criterion(e,labels,known);loss.backward()
        assert e.grad[0,0,2]==0
        values.append(float(loss))
    assert values[0]==values[1]
    e=torch.ones((1,1,3),requires_grad=True)
    criterion(e,labels,torch.zeros_like(known)).backward()
    assert torch.equal(e.grad,torch.zeros_like(e))


def test_grasp_only_calibration_excludes_unknown_only_grasp():
    from family_aware_ebm.calibrate import _collect_energies
    labels=torch.zeros((1,3,8),dtype=torch.bool);labels[0,0,7]=True
    known=torch.ones_like(labels);known[0,0]=labels[0,0];known[0,1]=False
    class Model(torch.nn.Module):
        def forward_dense(self,p,g):return torch.tensor([[-1.,-1000.,1.]])
    batch=(torch.zeros((1,9)),torch.zeros((1,3,10)),labels,known)
    energies,truth=_collect_energies(Model(),[batch],torch.device('cpu'),grasp_only=True)
    assert energies.tolist()==[-1.,1.] and truth.tolist()==[1,0]


def row(tid,kind='refinement',stratum='c0',shared=1):
    return {'task_id':tid,'g20_input_kind':kind,'g20_witness_stratum':stratum,
            'witness_scores':{'G20':{'c_star':0 if stratum=='c0' else 1}},
            'shared_endpoint_modes_by_subset':{'G20':shared},
            'straight_scores':{'G20':{'c_star':1 if kind=='refinement' else float('inf')}}}


def test_only_invalid_slot_is_replaced_and_every_alias_follows_it():
    old=[row('keep'),row('bad')]
    refreshed=[row('keep'),row('bad',kind='repair'),row('unused')]
    cohorts={'refinement_test':['keep','bad'],'refinement_calibration':[],
             'optimization_sensitivity_refinement':['bad'],'optimizer_seeds':[0,1,2],'split_hash':'original'}
    policy={'selected':{'Rf-P0':['bad']},'tasks':[{'task_id':'bad'}],'manifest_hash':'old'}
    mapping,missing=reconcile(old,refreshed,cohorts,policy)
    assert mapping=={'bad':'unused'} and missing==[]
    c,p=apply_replacements(cohorts,policy,mapping,refreshed)
    assert c['refinement_test']==['keep','unused']
    assert c['optimization_sensitivity_refinement']==['unused']
    assert p['selected']['Rf-P0']==['unused'] and p['tasks'][0]['task_id']=='unused'
    assert cohorts['refinement_test']==['keep','bad']


def test_policy_exact_endpoint_constraint_is_retained():
    old=[row('policy',stratum='cge1',shared=0)]
    refreshed=[row('policy',stratum='cge1',shared=2),row('wrong',stratum='cge1',shared=2),
               row('right',stratum='cge1',shared=0)]
    policy={'selected':{'Rf-P1':['policy']}}
    mapping,missing=reconcile(old,refreshed,{'optimizer_seeds':[0,1,2]},policy)
    assert mapping=={'policy':'right'} and missing==[]


def test_formerly_excluded_fig9_curve_returns_if_now_valid():
    from new_experiment.ral_v2.analytic_rerun.protocol import sensitivity_reporting
    protocol={'task_ids':['a','b'],'panel_a_excluded_ids':['b'],'alpha':[.5,1.], 'tau_deg':[10.,20.]}
    records=[{'task_id':t,'alpha':a,'tau_joint_deg':tau,'c_star':None if t=='b' else 1}
             for t in ['a','b'] for a in protocol['alpha'] for tau in protocol['tau_deg']]
    assert sensitivity_reporting(records,protocol)['denominator']==1
    records[-1]['c_star']=0
    result=sensitivity_reporting(records,protocol)
    assert result['denominator']==2 and result['restored_ids']==['b']
    with pytest.raises(ValueError,match='Incomplete'):sensitivity_reporting(records[:-1],protocol)


def test_shared_planning_preserves_legacy_seed_identities(tmp_path,monkeypatch):
    from new_experiment.ral_v2.analytic_rerun import studies
    from new_experiment.ral_v2 import supplement_connectivity as legacy
    captured=[]
    monkeypatch.setattr(studies,'graph',lambda *a,**k:({'c_star':1},{'valid':np.ones((2,8),bool),
        'drag_valid':np.ones((1,8),bool),'verification_s':1.}))
    def plan(job):
        captured.append(dict(job));return {'plan_ok':False,'success_rank':None}
    monkeypatch.setattr(legacy,'plan_job',plan)
    kw=dict(root=tmp_path,m={'manifest_hash':'new'},oid='bottle',tid='task',se2=np.zeros((2,3)),
            pos0=np.zeros(3),rot0=np.eye(3))
    studies.plan_shared(**kw,study='shortlist',candidate_id='candidate_7')
    studies.plan_shared(**kw,study='shortlist',candidate_id='candidate_7')
    studies.plan_shared(**kw,study='policy',candidate_id='policy_hybrid',sequence_seed=0)
    assert len(captured)==2
    assert captured[0]['study']=='shortlist' and captured[0]['candidate_id']=='candidate_7'
    assert captured[1]['sequence_seed']==0 and captured[1]['study']=='policy'
    assert 'shared_analytic' not in str(captured)


def test_all_known_loss_matches_original_path_exactly():
    e=torch.arange(16,dtype=torch.float32).reshape(1,2,8)/10
    labels=torch.zeros_like(e,dtype=torch.bool);labels[0,0,2]=True
    criterion=FamilyAwareEnergyLoss()
    torch.manual_seed(12);a=criterion(e,labels)
    torch.manual_seed(12);b=criterion(e,labels,torch.ones_like(labels))
    assert torch.equal(a,b)


@pytest.mark.parametrize('grasp_only',[False,True])
def test_training_and_validation_consume_masked_batches(grasp_only):
    from family_aware_ebm.train import train_epoch,evaluate
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__();self.energy=torch.nn.Parameter(torch.zeros((3,) if grasp_only else (3,8)))
        def forward_dense(self,p,g):return self.energy.unsqueeze(0).expand(len(p),*self.energy.shape)
    labels=torch.zeros((1,3,8),dtype=torch.bool);labels[0,0,7]=True
    known=torch.ones_like(labels);known[0,1]=False
    batch=(torch.zeros((1,9)),torch.zeros((1,3,10)),labels,known)
    model=Model();optimizer=torch.optim.SGD(model.parameters(),lr=.1)
    criterion=FamilyAwareEnergyLoss()
    loss=train_epoch(model,[batch],criterion,optimizer,None,torch.amp.GradScaler('cpu',enabled=False),
                     {'optim':{'use_amp':False}},torch.device('cpu'),grasp_only=grasp_only)
    assert np.isfinite(loss)
    assert torch.all(model.energy[1]==0)
    metrics=evaluate(model,[batch],criterion,torch.device('cpu'),(1,),grasp_only=grasp_only)
    assert metrics['val_n_supervised']==(2 if grasp_only else 16)


def test_fixed_m_adapter_keeps_original_ids_and_actual_ten_sequence_metric(tmp_path,monkeypatch):
    from new_experiment.ral_v2.analytic_rerun import studies
    from new_experiment.experiments.e08_downstream_robot import run_fixed_m
    ids=[f't{i}' for i in range(30)]
    pool=[{'task_id':t,'endpoint_id':t,'object_id':'bottle','split':'e08_calibration' if i<6 else 'e08_test',
           'pos0':[0,0,0],'rot0':np.eye(3).tolist()} for i,t in enumerate(ids)]
    candidates=[{'candidate_id':c,'c_star':1,'skeleton_stats':{'G10':{'n_skel_total':1}}} for c in ['a','b']]
    save(tmp_path/'artifacts/score_bottle_000/metrics.json',[{'task_id':t,'candidates':candidates} for t in ids])
    protocol={'task_ids':ids,'seed':101,'evaluation_objective':'quality','skeleton_budget':0,'scan_cap':256,
              'n_replicates':1,'mc_resamples':256,'mc_seed':20260921}
    m={'score_protocol':{'bottle':protocol},'score_pool':{'bottle':pool}}
    def run(args):
        tasks=read(tmp_path/'artifacts/select/pool/tasks.json')['tasks']
        assert [t['task_id'] for t in tasks]==ids
        assert tasks[0]['split']=='e08_calibration'
        assert (args.grasp_subsets,args.scan_cap,args.seed,args.evaluation_objective)==('G10',10,101,'existence')
        assert args.skeleton_budget==10 and args.count_all_sequences
        p=tmp_path/'artifacts/select/planning/e08_fixed_m_trials.jsonl';p.parent.mkdir(parents=True)
        p.write_text(''.join(json.dumps({'task_id':t,'method':method,'replicate':0,
            'skeleton_id':'one','skeleton_rank':1,'n_skel_total':1,
            'skeleton_success':False,'counts_toward_budget':True,'failure_reason':'ik_src_missing'})+'\n'
            for t in ids for method in ['Min-J-C1','Random-C1','Max-J-C1']))
    monkeypatch.setattr(run_fixed_m,'run',run)
    out=tmp_path/'artifacts/select';out.mkdir()
    studies.score_select(tmp_path,m,{'object_id':'bottle'},out)
    assert read(out/'cohort.json')['n_tasks']==30


def test_freeze_replaces_only_invalid_geometry_using_original_pool(tmp_path):
    from new_experiment.ral_v2.analytic_rerun.steps import freeze
    from new_experiment.ral_v2.analytic_rerun.common import savez
    original=[dict(row(t),npz=t+'.npz') for t in ['keep','bad','unused']]
    refreshed=[original[0],dict(original[1],g20_input_kind='repair',straight_scores={'G20':{'c_star':float('inf')}}),original[2]]
    cohorts={'refinement_test':['keep','bad'],'repair_test':[],'optimizer_seeds':[0,1,2],'split_hash':'old'}
    policy={'selected':{'Rf-P0':['bad']},'tasks':[{'task_id':'bad'}]}
    m={'tasks':{'bottle':{'rows':original,'original_cohorts':cohorts,'original_policy':policy}}}
    for i,r in enumerate(original):
        savez(tmp_path/'inputs/bottle/audit'/r['npz'],straight_se2=np.full((3,3),i),
              witness_se2=np.ones((3,3)),pos0=np.zeros(3),rot0=np.eye(3),start=np.zeros(3),goal=np.ones(3))
    save(tmp_path/'artifacts/audit/rows.json',refreshed)
    out=tmp_path/'artifacts/freeze';out.mkdir()
    freeze(tmp_path,m,{'object_id':'bottle','audits':['audit']},out)
    assert read(tmp_path/'data/bottle/paired_cohorts.json')['refinement_test']==['keep','unused']
    assert read(out/'migration_audit.json')['replacements']=={'bad':'unused'}
    with np.load(tmp_path/'data/bottle/paired_straight_bank_v1/unused.npz') as z:
        assert np.array_equal(z['se2'],np.full((3,3),2))
    assert not (out/'replacement_pool').exists()


def test_sampler_adds_only_missing_slot_and_exports_new_geometry(tmp_path,monkeypatch):
    from new_experiment.ral_v2.analytic_rerun.steps import freeze
    from new_experiment.ral_v2.analytic_rerun.common import savez
    from new_experiment.ral_v2 import generate_paired_endpoints as sampler
    original=[dict(row('bad'),npz='bad.npz')]
    cohorts={'refinement_test':['bad'],'repair_test':[],'optimizer_seeds':[0,1,2],'split_hash':'old'}
    m={'tasks':{'bottle':{'rows':original,'original_cohorts':cohorts,'original_policy':{'selected':{}}}},
       'task_migration':{'bottle':{'seed':9201,'max_attempts':8000,'max_iters':80,'n_modes':4,'n_candidates':24,'local_proposal_prob':.9}}}
    def geometry(path):
        savez(path,straight_se2=np.zeros((3,3)),witness_se2=np.ones((3,3)),pos0=np.zeros(3),
              rot0=np.eye(3),start=np.zeros(3),goal=np.ones(3))
    geometry(tmp_path/'inputs/bottle/audit/bad.npz')
    save(tmp_path/'artifacts/audit/rows.json',[dict(original[0],g20_input_kind=None)])
    def generate(*args,**kwargs):
        out=args[10]
        assert args[3:6]==(9201,8000,0)
        assert kwargs['cell_targets']['refinement']['c0']==1
        assert kwargs['cell_targets']['repair']['c0']==0
        assert kwargs['excluded_ids']=={'bad'}
        replacement=dict(row('generated'),npz='generated.npz')
        assert kwargs['accept_task'](replacement)
        geometry(out/'generated.npz')
        (out/'tasks.jsonl').write_text(json.dumps(replacement)+'\n')
        return True
    monkeypatch.setattr(sampler,'generate',generate)
    out=tmp_path/'artifacts/freeze';out.mkdir()
    freeze(tmp_path,m,{'object_id':'bottle','audits':['audit']},out)
    assert read(tmp_path/'data/bottle/paired_cohorts.json')['refinement_test']==['generated']
    assert (tmp_path/'data/bottle/paired_straight_bank_v1/generated.npz').exists()


def test_policy_only_p1_does_not_invent_a_finite_witness_requirement():
    p1=row('original',kind='repair',stratum='cge1',shared=0)
    p1['g20_witness_stratum']=None;p1['witness_scores']['G20']['c_star']=float('inf')
    mapping,missing=reconcile([p1],[p1],{'optimizer_seeds':[0,1,2]}, {'selected':{'Rp-P1':['original']}})
    assert mapping=={} and missing==[]
    # A proven connected replacement is also eligible for the same endpoint
    # constraint. The original policy never required the absence of a witness.
    changed=dict(p1,shared_endpoint_modes_by_subset={'G20':2})
    replacement=row('unused',kind='repair',stratum='cge1',shared=0)
    mapping,missing=reconcile([p1],[changed,replacement],{'optimizer_seeds':[0,1,2]}, {'selected':{'Rp-P1':['original']}})
    assert mapping=={'original':'unused'} and missing==[]
