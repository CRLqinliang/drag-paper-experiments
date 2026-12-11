"""Retry one failed independent job after the isolated-provenance repair."""
from pathlib import Path
from parallel_scheduler import execute_guarded
from new_experiment.ral_v2.analytic_rerun.common import read, save


def main():
    root = Path(__file__).resolve().parent
    key = 'score_select_big_screwer'
    state = read(root/'status.json')
    if key in state['running'] or key not in state['failed']:
        raise RuntimeError('Expected failed, inactive job before retry')
    jobs = read(root/'jobs.json')
    request = read(root/'requests'/f'{key}.json')
    host = dict(read(root/'hosts.json')['a6000'], name='a6000')
    host.update(read(root/'parallel_resources.json')['a6000'])
    result = execute_guarded(root, jobs, jobs[key], host, request['fingerprint'])
    save(root/'provenance_retry_done.json', result)
    print('Provenance retry completed:', key, flush=True)


if __name__ == '__main__':
    main()
