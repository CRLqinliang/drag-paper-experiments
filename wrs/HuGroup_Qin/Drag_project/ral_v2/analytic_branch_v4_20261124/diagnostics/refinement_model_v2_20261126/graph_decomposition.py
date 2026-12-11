"""Post-hoc mechanism checks on three explicit scoring-disagreement examples.

These examples do not estimate a success rate and never change experiment
inputs. All geometry is replayed with the corrected canonical hard oracle.
"""
from pathlib import Path
import json
import numpy as np

D = Path(__file__).resolve().parent
ROOT = D.parents[1]


def main(objects=('bottle', 'bunny', 'big_screwer'), tag=''):
    from new_experiment.ral_v2.analytic_rerun.common import activate, read, save, sha
    activate(ROOT)
    from native_memory_policy import configure, install_timing_initializer
    configure()
    install_timing_initializer()
    import torch
    torch.set_num_threads(1)
    from dataclasses import replace
    from new_experiment.ral_v2.analytic_rerun.steps import config
    from new_experiment.ral_v2.analytic_rerun.timing import GraspSlicePool, require_equal_graphs
    from new_experiment.common.pool_utils import make_repair_config
    from new_experiment.core.ebm_bridge import load_calibrated_runtime, load_grasp_features, make_local_cost_fn
    from new_experiment.core.mode_index import ModeIndex, action_matrix
    from new_experiment.core.bspline import resample_once, evaluate_bspline_torch
    from new_experiment.core.hgdp import hgdp_verify
    from new_experiment.ral_v2.objects import get_object
    from new_experiment.ral_v2.grasp_manifest import load_grasp_manifest
    protocol = read(D / 'protocol.json')
    plan_file = D / ('graph_decomposition' + tag + '_plan.json')
    if not plan_file.exists():
        cases = []
        for oid in objects:
            for f in sorted((D / 'cases').glob(oid + '_*.json')):
                record = read(f)
                if (record['refinement_eligible'] and record['outcomes']['old_esdp']['zero_release']
                        and not record['outcomes']['new_esdp']['zero_release']):
                    cases.append({'object_id': oid, 'task_id': record['task_id'], 'seed': record['seed'],
                                  'record': f.name, 'record_sha256': sha(f),
                                  'candidate_ids': [record['shortlists']['new_esdp'][0],
                                                    record['outcomes']['old_esdp']['selected_id']]})
                    break
            else:
                raise RuntimeError('Missing predeclared scoring-disagreement example for ' + oid)
        save(plan_file, {'post_hoc': True, 'scope': 'Mechanism illustration, not a rate estimate',
                         'selection': 'First sorted old-success/new-failure case per requested object',
                         'candidates': 'New ESDP rank 1 and old ESDP selected zero-release candidate',
                         'workers': 2, 'device': 'CPU', 'cases': cases})
    plan = read(plan_file)
    results = []
    for item in plan['cases']:
        oid = item['object_id']
        record_path = D / 'cases' / item['record']
        if sha(record_path) != item['record_sha256']:
            raise RuntimeError('Frozen example record changed')
        record = read(record_path)
        case = next(c for c in protocol['cases'] if (c['object_id'], c['task_id'], c['seed']) ==
                    (oid, item['task_id'], item['seed']))
        blob = read(ROOT / case['candidate_json'])
        with np.load(ROOT / case['candidate_npz']) as data:
            controls = np.asarray(data['soft_ctrl'])
        with np.load(ROOT / case['bank_npz']) as data:
            pos0, rot0 = np.asarray(data['pos0']), np.asarray(data['rot0'])
        cfg = replace(make_repair_config(config(oid)), lambda_rg=.125, lambda_sw=.125)
        mi = ModeIndex(20, 8)
        runtime, h, t = load_calibrated_runtime(str(ROOT / protocol['models'][oid]['new']['checkpoint']), torch.device('cpu'))
        features = torch.as_tensor(load_grasp_features(str(get_object(oid).grasp_fps40_path)), dtype=torch.float32)
        features = features[list(load_grasp_manifest(oid)['G20_indices'])]
        fn = make_local_cost_fn(runtime, features, list(range(20)),
                                torch.as_tensor(pos0, dtype=torch.float32),
                                torch.as_tensor(rot0, dtype=torch.float32), h, t, gamma_e=32)
        by_id = {c['candidate_id']: i for i, c in enumerate(blob['soft'])}
        curves = {cid: resample_once(controls[by_id[cid]], **cfg.resample_kwargs, degree=cfg.degree)
                  for cid in item['candidate_ids']}
        pool = GraspSlicePool(oid, 'G20', 2)
        try:
            measured = pool.map([(cid, np.asarray(curves[cid].se2)) for cid in item['candidate_ids']], pos0, rot0, cfg)
            require_equal_graphs([record['verified_new_oracle_labels'][cid] for cid in item['candidate_ids']], measured)
            for value in measured:
                cid = value['candidate_id']
                valid = torch.as_tensor(value['valid'])
                node_only_drag = valid[:-1] & valid[1:]
                node_only = hgdp_verify(valid, node_only_drag, mi,
                    lambda rg, sw: action_matrix(mi, rg, sw, dtype=torch.float64),
                    mu_rg=cfg.mu_rg, mu_sw=cfg.mu_sw, lambda_rg=.125, lambda_sw=.125,
                    compute_path_width=False)
                ctrl = torch.as_tensor(controls[by_id[cid]], dtype=torch.float64)
                p_bar = evaluate_bspline_torch(ctrl, curves[cid].s_values, degree=cfg.degree)
                with torch.no_grad():
                    _, margin = fn.cost_and_margin(p_bar)
                prediction = margin <= 0
                predicted_common = prediction.all(dim=0)
                true_common = valid.all(dim=0)
                false_positives = (prediction & ~valid).sum(dim=0)
                false_negatives = (~prediction & valid).sum(dim=0)
                result = {'object_id': oid, 'task_id': item['task_id'], 'seed': item['seed'],
                          'candidate_id': cid, 'surrogate_scores': record['candidate_scores']['new'][cid],
                          'full_graph': {k: value[k] for k in ('c_star', 'j_shgdp', 'hard_pass')},
                          'exact_nodes_without_continuation': {'c_star': float(node_only.c_star),
                              'j_shgdp': float(node_only.j_shgdp), 'hard_pass': bool(node_only.hard_pass)},
                          'waypoints': int(valid.shape[0]),
                          'true_common_modes': int(true_common.sum()),
                          'predicted_common_modes_at_h_e': int(predicted_common.sum()),
                          'false_positive_nodes_along_predicted_common_modes': false_positives[predicted_common].tolist(),
                          'false_negative_nodes_along_true_common_modes': false_negatives[true_common].tolist()}
                results.append(result)
                save(D / ('graph_decomposition' + tag + '.json'),
                     {'complete': len(results) == 2 * len(plan['cases']), 'plan_sha256': sha(plan_file), 'cases': results})
                print(json.dumps(result), flush=True)
        finally:
            pool.close()
    print('Completed', len(results), 'mechanism checks', flush=True)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--objects', nargs='+', default=['bottle', 'bunny', 'big_screwer'])
    parser.add_argument('--tag', default='')
    args = parser.parse_args()
    if args.tag and not args.tag.replace('_', '').isalnum():
        raise ValueError('Invalid artifact suffix')
    main(tuple(args.objects), args.tag)
