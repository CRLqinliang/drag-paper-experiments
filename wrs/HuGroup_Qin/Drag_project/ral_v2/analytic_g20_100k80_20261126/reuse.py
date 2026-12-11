"""Explicit immutable imports, never treating old surrogate outputs as new."""
from pathlib import Path
import shutil
import time
from new_experiment.ral_v2.analytic_rerun.common import read, save, sha, digest

MODEL_INDEPENDENT = {'score', 'sensitivity', 'illustrations'}

def reusable(job):
    return (job['stage'] in MODEL_INDEPENDENT or
            job['stage'] == 'optimize' and job['args']['method'] in ('random_hgdp', 'cma_hard') or
            job['stage'] == 'score_select')

def import_result(root, parent, job, fingerprint, *, source=None, model_import=False):
    source = source or parent / job['output'] / 'done.json'
    if not source.exists():
        return None
    previous = read(source)
    origin = source.parents[2]
    # Verify all source bytes before committing the import marker.
    for rel, expected in previous['exports'].items():
        if sha(origin / rel) != expected:
            raise RuntimeError('Import source changed: ' + str(origin / rel))
    for rel in previous['exports']:
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(origin / rel, target)
    exports = {rel: sha(root / rel) for rel in previous['exports']}
    result = dict(previous, fingerprint=fingerprint, job_id=job['id'], stage=job['stage'],
                  manifest_hash=read(root / 'manifest.json')['manifest_hash'], exports=exports,
                  result_hash=digest(exports), imported_at=time.time(),
                  execution='pretrained_model_import' if model_import else 'model_independent_reuse',
                  reused_from={'done_json': str(source), 'done_sha256': sha(source),
                               'manifest_hash': previous.get('manifest_hash', previous.get('protocol_sha256'))})
    if job['stage'] == 'freeze':
        result['execution'] = 'frozen_pose_pair_import'
    save(root / job['output'] / 'done.json', result)
    return result
