"""Regression contracts for analytic roots, degeneracy, and stale artifacts."""
import json
from pathlib import Path
import numpy as np
import pytest

from experiment.ik_branch import (
    BRANCH_CONVENTION, BranchConventionError, branch_family_id_from_q,
    branch_ids_from_q, branch_factors_from_q, require_branch_convention,
)
from experiment.hard_check.branch_dp import family_indexed_Q, edge_switch_cost, k_star_from_per_pose_Qlist

ROOT = Path(__file__).resolve().parents[2]
Q = np.array([.7, .4, .8, -.6, .9, -.5])


def test_audited_distinct_shoulders_are_preserved():
    record = json.loads((ROOT / 'ral_v2/paper_audit_20261123/ik_family_counterexample.json').read_text())
    qs = np.array([record['q1'], record['q2']])
    assert branch_ids_from_q(qs).tolist() == [7, 3]
    slots = family_indexed_Q(qs)
    assert np.isfinite(slots).all(axis=1).sum() == 2


def test_joint_wrap_and_base_angle_are_not_branch_changes():
    qs = np.tile(Q, (8, 1))
    qs[:, 0] = [-np.pi - .001, -np.pi, -np.pi + .001, -.001, 0., .001, np.pi, np.pi + .001]
    np.testing.assert_array_equal(branch_ids_from_q(qs), np.full(8, 7))
    turns = np.random.default_rng(3).integers(-4, 5, size=qs.shape)
    np.testing.assert_array_equal(branch_ids_from_q(qs + 2 * np.pi * turns), branch_ids_from_q(qs))


@pytest.mark.parametrize('joint, value', [(2, 0.), (4, 0.), (4, np.pi)])
def test_degenerate_roots_never_index_the_last_slot(joint, value):
    q = Q.copy()
    q[joint] = value
    assert branch_family_id_from_q(q) == -1
    assert np.isnan(family_indexed_Q([q])).all()
    assert edge_switch_cost(q, -1, q, -1, .3) is None
    assert not np.isfinite(k_star_from_per_pose_Qlist([q[None, :]])[0])


def test_duplicate_slot_cannot_silently_discard_distinct_joints():
    q2 = Q.copy()
    q2[1] += .01
    assert branch_family_id_from_q(q2) == branch_family_id_from_q(Q)
    with pytest.raises(ValueError, match='Distinct IK solutions'):
        family_indexed_Q([Q, q2])
    assert np.isfinite(family_indexed_Q([Q, Q + 2 * np.pi])).all(axis=1).sum() == 1


def test_both_experiment_trees_share_the_same_classification():
    from new_experiment.hard_check.branch_dp import branch_family_id_from_q as other
    assert other is branch_family_id_from_q


def test_stale_labels_fail_before_they_can_be_used_for_training():
    from family_aware_ebm.data.export_from_dpath import _record_pose_labels
    r = {'grasps': {0: {'Q0_family': [7]}}}
    with pytest.raises(BranchConventionError):
        _record_pose_labels(r, 1)
    r['meta'] = {'branch_convention': BRANCH_CONVENTION}
    assert _record_pose_labels(r, 1)[0, 7]
    r['grasps'][0]['Q0_branch_unknown'] = True
    with pytest.raises(ValueError, match='Undefined branch'):
        _record_pose_labels(r, 1)


def test_stale_branch_aware_checkpoint_fails_explicitly():
    import torch
    from family_aware_ebm.utils.checkpoint import build_model_from_checkpoint
    with pytest.raises(BranchConventionError):
        build_model_from_checkpoint({'model_cfg': {}, 'model_state_dict': {'beta_embed.weight': torch.zeros(8, 8)}}, torch.device('cpu'))


def test_stale_mask_cache_fails_instead_of_reusing_sign_bins(tmp_path):
    from new_experiment.core.mask_cache import load_mask_entry, save_mask_entry
    args = dict(key='test', se2=np.zeros((2, 3)), valid=np.ones((2, 8), bool),
                drag_valid=np.ones((1, 8), bool), log_w_rs=np.zeros((1, 1)),
                tau_joint=.3, resample_kwargs={}, grasp_ids=[0])
    p = save_mask_entry(tmp_path / 'new.npz', **args)
    assert load_mask_entry(p)['valid'].shape == (2, 8)
    with np.load(p, allow_pickle=False) as z:
        payload = dict(z)
    payload['meta_json'] = np.array([json.dumps({'key': 'test', 'resample_kwargs': {}, 'meta': {}})])
    np.savez(tmp_path / 'old.npz', **payload)
    with pytest.raises(BranchConventionError):
        load_mask_entry(tmp_path / 'old.npz')


def test_new_dataset_and_checkpoint_round_trip(tmp_path):
    import torch
    from family_aware_ebm.data.synthetic import generate_synthetic_npz
    from family_aware_ebm.data.dataset import DenseWindowDataset
    from family_aware_ebm.models.ebm import FamilyAwareEBM
    from family_aware_ebm.utils.checkpoint import save_checkpoint, load_checkpoint, build_model_from_checkpoint
    data = generate_synthetic_npz(N=8, K=2, save_path=str(tmp_path / 'data.npz'))
    ds = DenseWindowDataset(data)
    p, g, labels = ds[0]
    cfg = dict(hidden_dim=8, num_layers=1, dropout=0.)
    model = FamilyAwareEBM(**cfg)
    optimizer = torch.optim.Adam(model.parameters())
    energy = model.forward_dense(p[None], g[None])
    energy.mean().backward()
    optimizer.step()
    ckpt = str(tmp_path / 'new.pt')
    save_checkpoint(ckpt, model, optimizer, 1, {}, None, cfg)
    loaded, _ = build_model_from_checkpoint(load_checkpoint(ckpt, torch.device('cpu')), torch.device('cpu'))
    assert loaded.forward_dense(p[None], g[None]).shape == (1, 2, 8)


def test_uncertified_negative_reuse_is_diagnostic_only(tmp_path):
    from new_experiment.ral_v2.relabel_analytic_branches import relabel
    with pytest.raises(ValueError, match='diagnostic-only'):
        relabel('bottle', tmp_path / 'source', tmp_path / 'output', reuse_empty=True)
