"""Run data repairs concurrently, with downstream scheduling explicitly closed."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import os
import shlex
import subprocess
import time

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
PYTHON = '/home/lqin/miniconda3/envs/wrs/bin/python'


def main():
    from new_experiment.ral_v2.analytic_rerun.common import read, save, locked, sha
    from new_experiment.ral_v2.analytic_rerun.scheduler import remote_root, transfer
    from parallel_scheduler import execute_guarded
    gate = read(ROOT/'repair_first_gate.json')
    if not gate['enabled'] or gate['allowed_stages'] != ['freeze']:
        raise RuntimeError('Repair-only scheduling gate must be closed')
    status_path = ROOT/'repair_inputs_status.json'
    hosts = {k: dict(v, name=k) for k, v in read(ROOT/'hosts.json').items()}
    for name, h in hosts.items():
        h.update(read(ROOT/'parallel_resources.before_repair_first.json')[name])
    jobs = read(ROOT/'jobs.json')
    remote = hosts['a6000']; rr = remote_root(ROOT, remote)
    helpers = ['sampling_route_fix.py', 'worker_launcher.py', 'repair_score_inputs.py',
               'score_repair_adapter.py', 'repair_first_gate.json', 'data_repair_protocol.json']
    # Derivative score sources include all historical exclusions and geometry.
    for oid in ('big_box', 'bottle', 'long_bench', 'pitcher'):
        helpers.extend(str(p.relative_to(ROOT)) for p in (ROOT/'score_input_repairs'/oid).glob('*.json'))
    transfer(remote, ROOT, rr, helpers)
    env = dict(os.environ, PYTHONPATH=f'{PROJECT.parents[2]}:{PROJECT}')
    outcomes, running = {}, {}

    def write():
        save(status_path, {'complete': len(outcomes) == 7 and all(v['ok'] for v in outcomes.values()),
                           'finished': outcomes, 'running': dict(running), 'updated_at': time.time(),
                           'downstream_gate_opened': False,
                           'protocol_sha256': sha(ROOT/'data_repair_protocol.json')})

    def freeze(oid, name):
        key = 'freeze_'+oid
        # The old scheduler has zero new-work capacity. Let its existing copy
        # drain before reusing the same job lock or sampler checkpoint.
        while key in read(ROOT/'status.json')['running']:
            time.sleep(10)
        if (ROOT/jobs[key]['output']/'done.json').exists():
            return {'ok': True, 'note': 'existing worker completed'}
        host = hosts[name]
        if name == 'a6000' and oid == 'mug':
            # Failed remote work was not automatically pulled. Restore its
            # latest committed checkpoint before execute_guarded pushes files.
            dest = ROOT/jobs[key]['output']/'replacement_pool'
            dest.mkdir(parents=True, exist_ok=True)
            subprocess.run(['rsync', '-a', '--protect-args',
                            f'{remote["ssh"]}:{rr/jobs[key]["output"]}/replacement_pool/', str(dest)+'/'], check=True)
        request = read(ROOT/'requests'/f'{key}.json')
        result = execute_guarded(ROOT, jobs, jobs[key], host, request['fingerprint'])
        return {'ok': True, 'result_hash': result['result_hash']}

    def score(oid, name):
        host = hosts[name]
        rroot = rr if name == 'a6000' else ROOT
        cmd = [PYTHON, str(rroot/'repair_score_inputs.py'), 'collect', oid]
        if name == 'a6000':
            cmd = ['ssh', '-o', 'BatchMode=yes', host['ssh'], shlex.join([
                'env', f'PYTHONPATH={Path(host["project"]).parents[2]}:{host["project"]}', *cmd])]
        out = ROOT/'score_input_repairs'/oid
        with (out/'collection.log').open('a') as log:
            result = subprocess.run(cmd, env=env, cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT)
        if name == 'a6000':
            # Pull even failed collection to preserve its exact checkpoint.
            subprocess.run(['rsync', '-a', '--protect-args',
                            f'{host["ssh"]}:{rroot}/score_input_repairs/{oid}/', str(out)+'/'], check=True)
        if result.returncode:
            raise RuntimeError(f'{oid}: score collector exit {result.returncode}, see collection.log')
        return {'ok': read(out/'migration.json')['complete']}

    with locked(ROOT/'repair_inputs_coordinator.lock', blocking=False), ThreadPoolExecutor(max_workers=7) as pool:
        assignments = [(freeze, 'big_box', 'local'), (freeze, 'bunny', 'local'),
                       (freeze, 'big_screwer', 'a6000'), (freeze, 'mug', 'a6000'),
                       (score, 'big_box', 'local'), (score, 'pitcher', 'local'),
                       (score, 'long_bench', 'a6000')]
        futures = {}
        for fn, oid, host in assignments:
            key = fn.__name__+'_'+oid
            running[key] = host
            futures[pool.submit(fn, oid, host)] = key
        write()
        for f in as_completed(futures):
            key = futures[f]; running.pop(key)
            try:
                outcomes[key] = f.result()
            except Exception as exc:
                outcomes[key] = {'ok': False, 'error': str(exc)}
            write()
            print(key, outcomes[key], flush=True)
    print('Repair pass finished. Downstream gate remains closed pending aggregate validation.', flush=True)
    from validate_input_repairs import main as validate
    validate()


if __name__ == '__main__':
    main()
