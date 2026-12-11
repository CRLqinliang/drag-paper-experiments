"""Small live integration check, not a replacement for paper statistics."""
from pathlib import Path
import json
import time
import numpy as np
import torch
from new_experiment.ral_v2.attach_full40_masks import _load_robot_and_object
from new_experiment.core.repair_v2 import RepairConfig, verify_se2_with_inputs, verify_se2_fast_binary
from new_experiment.core.proposal import ProposalWeights
from new_experiment.core.mode_index import ModeIndex
from new_experiment.core.release_planner import resolve_mode_joint, check_dense_drag_segment
from experiment.ik_branch import branch_family_id_from_q
from experiment.pipelines.core.shared import real_pose_seq_from_se2_torch

ROOT = Path(__file__).resolve().parents[2]
out = []
torch.set_num_threads(1)
for oid in ('bottle', 'big_box'):
    robot, obj, grasps, *_ = _load_robot_and_object(oid)
    gids = list(range(20))
    mi = ModeIndex(20, 8)
    cfg = RepairConfig(weights=ProposalWeights(1., 0., 0., 0.), tau_joint=.3)
    camp = 'paired_flat_v1_famgap' if oid == 'big_box' else 'paired_flat_v1'
    for kind in ('refinement', 'repair'):
        base = ROOT / 'ral_v2' / oid / f'results/RAL_paired_{camp}_G20_{kind}'
        row = next(json.loads(l) for l in (base / 'trials.jsonl').read_text().splitlines()
                   if json.loads(l).get('method') == 'cma_j_esdp' and json.loads(l).get('seed') == 0)
        with np.load(base / row['trajectory_npz']) as z, np.load(ROOT / 'ral_v2' / oid / 'paired_straight_bank_v1' / (row['task_id'] + '.npz')) as bank:
            se2 = z['initial_se2']
            p0, R0 = torch.as_tensor(bank['pos0'], dtype=torch.float32), torch.as_tensor(bank['rot0'], dtype=torch.float32)
            t0 = time.perf_counter()
            h, inputs = verify_se2_with_inputs(robot, obj, grasps, gids, se2, p0, R0, mi, cfg)
            fast = verify_se2_fast_binary(robot, obj, grasps, gids, se2, p0, R0, mi, cfg)
            assert bool(h.hard_pass) == bool(fast.hard_pass)
            p, R = real_pose_seq_from_se2_torch(torch.as_tensor(se2, dtype=torch.float32), p0, R0)
            p, R = p.numpy().astype(float), R.numpy().astype(float)
            checked = 0
            for layer, mode in zip(*np.where(inputs.valid.numpy())):
                gid, branch = mi.grasp_of(int(mode)), mi.family_of(int(mode))
                q = resolve_mode_joint(robot, obj, grasps[gid], p[layer], R[layer], branch)
                assert q is not None and branch_family_id_from_q(q) == branch
                checked += 1
                if checked == 3:
                    break
            out.append({'object_id': oid, 'kind': kind, 'task_id': row['task_id'], 'waypoints': len(se2),
                        'new_hard_pass': bool(h.hard_pass), 'new_c_star': float(h.c_star) if h.hard_pass else None,
                        'full_fast_agreement': True, 'resolved_mode_checks': checked, 'elapsed_s': time.perf_counter() - t0})
            print(out[-1], flush=True)
assert len(out) == 4
(Path(__file__).resolve().parent / 'smoke_graph.json').write_text(json.dumps({'all_passed': True, 'cases': out}, indent=2) + '\n')
