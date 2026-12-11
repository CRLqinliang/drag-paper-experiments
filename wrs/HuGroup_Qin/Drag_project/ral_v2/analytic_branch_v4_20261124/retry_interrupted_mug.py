"""Resume interrupted collection within the original 8000-attempt cap."""
from pathlib import Path
import time
from parallel_scheduler import execute_guarded
from new_experiment.ral_v2.analytic_rerun.common import read,save


def main():
    root=Path(__file__).resolve().parent
    key='freeze_mug'
    state=read(root/'status.json')
    if key in state['running'] or key not in state['failed']:
        raise RuntimeError('Expected failed, inactive Mug collection')
    jobs=read(root/'jobs.json');request=read(root/'requests'/f'{key}.json')
    host=dict(read(root/'hosts.json')['a6000'],name='a6000')
    host.update(read(root/'parallel_resources.json')['a6000'])
    path=root/'blocker_recovery_status.json'
    save(path,{'running':key,'started_at':time.time(),'same_frozen_job':True,
               'attempt_cap':8000,'restored_attempts':6185})
    try:
        result=execute_guarded(root,jobs,jobs[key],host,request['fingerprint'])
    except Exception as exc:
        save(path,{'running':None,'job':key,'finished_at':time.time(),
                   'error':str(exc),'attempt_cap':8000})
        raise
    save(path,{'running':None,'job':key,'finished_at':time.time(),
               'result_hash':result['result_hash'],'attempt_cap':8000})


if __name__=='__main__':main()
