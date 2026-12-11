"""Reuse unchanged numerical results, requeue only amended downstream jobs."""
from pathlib import Path
from new_experiment.ral_v2.analytic_rerun.common import read,sha
from new_experiment.ral_v2.analytic_rerun.scheduler import job_fingerprint as original
import deadline_scheduler as coordinator
from wall_scene import fingerprint

ROOT=Path(__file__).resolve().parent
POLICY_SHA=sha(ROOT/'downstream_wall_amendment.json')


def scene_fingerprint(manifest,job,dependencies):
    return fingerprint(manifest,job,dependencies,original,POLICY_SHA)


if __name__=='__main__':
    policy=read(ROOT/'downstream_wall_amendment.json')
    if not policy['enabled'] or sha(ROOT/'wall_scene.py')!=policy['adapter_sha256']:
        raise RuntimeError('Invalid all-wall policy')
    coordinator.job_fingerprint=scene_fingerprint
    coordinator.main()
