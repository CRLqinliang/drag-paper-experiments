"""Require the newly trained checkpoints, including embedded normalization/calibration."""
from pathlib import Path
import math
from new_experiment.ral_v2.analytic_rerun.common import read, sha, save

def validate(root, oid=None):
    root = Path(root).resolve()
    policy = read(root / 'model_binding.json')
    selected = policy['objects'] if oid is None else {oid: policy['objects'][oid]}
    allowed = {}
    for name, variants in selected.items():
        for variant, record in variants.items():
            path = (root / record['checkpoint']).resolve()
            if sha(path) != record['sha256']:
                raise RuntimeError('New EBM checkpoint mismatch: ' + str(path))
            allowed[str(path)] = record
    return policy, allowed

def install(root, job):
    policy, allowed = validate(root, job['args'].get('object_id'))
    from experiment.lib.models.family_aware_adapter import FamilyAwareRuntime
    original = FamilyAwareRuntime.from_checkpoint.__func__
    def guarded(cls, checkpoint_path, device=None):
        key = str(Path(checkpoint_path).resolve())
        if key not in allowed:
            raise RuntimeError('This campaign refuses an unbound/old EBM: ' + key)
        runtime = original(cls, checkpoint_path, device)
        record = allowed[key]
        if not (math.isclose(runtime.h_e, record['h_e'], abs_tol=1e-12) and
                math.isclose(runtime.t_e, record['t_e'], abs_tol=1e-12)):
            raise RuntimeError('New checkpoint calibration mismatch')
        return runtime
    FamilyAwareRuntime.from_checkpoint = classmethod(guarded)
    audit = {'policy_sha256': sha(root / 'model_binding.json'),
             'training_protocol_sha256': policy['training_protocol_sha256'],
             'checkpoints': {str(Path(k).relative_to(root)): v for k,v in allowed.items()},
             'normalization': 'embedded in the new checkpoint', 'old_model_fallback_allowed': False}
    if job['stage'] == 'ranking':
        # Fixed geometry and its exact oracle labels are independent of EBM.
        from new_experiment.ral_v2.analytic_rerun import studies
        oid = job['args']['object_id']; task = job['args']['task']
        source = root / 'baseline_rankings' / (job['id'] + '.json')
        records = read(source)
        assert [r['candidate_hash'] for r in records] == task['candidate_hashes']
        index = [0]
        def fixed_graph(*args, **kwargs):
            row = records[index[0]]; index[0] += 1
            return {'c_star': row['c_star'] if row['hard_pass'] else None,
                    'j_hgdp': row['j_shgdp'] if row['hard_pass'] else None}, {}
        studies.graph = fixed_graph
        audit['fixed_ranking_oracle'] = {'source': str(source.relative_to(root)), 'sha256': sha(source)}
    save(root / job['output'] / 'new_ebm_audit.json', audit)
    return audit
