"""Scheduling-only controls for the user's 24-hour computation limit."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import time

ROOT = Path(__file__).resolve().parent
FIRST_TIMING = 'timing_big_box_refinement'


def read(path):
    return json.loads(Path(path).read_text())


def phase():
    return read(ROOT/'deadline_schedule.json')['phase']


def expired():
    from runtime_control import deadline_epoch
    deadline = deadline_epoch(ROOT, read(ROOT/'deadline_policy.json'))
    return deadline is not None and time.time() >= deadline


def placement(job, hostname):
    if job['stage'] in ('timing', 'fig7'):
        return hostname == 'a6000'
    if job['stage'] == 'summary':
        return hostname == 'local'
    return None


def capacity(job, hostname, active):
    if expired():
        return False
    stage = job['stage']
    mode = phase()
    if hostname == 'a6000':
        if mode == 'calibrate':
            return job['id'] == FIRST_TIMING
        if mode == 'fig7_recovery':
            return job['id'] == read(ROOT/'fig7_recovery.json')['pilot_job']
        if mode == 'ssh_timing' and stage not in ('timing', 'fig7'):
            return False
    if hostname == 'local':
        # Preserve CPU room for independent curve expansion and GPU proposals.
        if stage == 'expand':
            heavy = sum(j['stage'] == 'optimize' and j['args'].get('method') == 'cma_hard'
                        for j in active)
            limit = 6 if heavy >= 2 else (10 if heavy == 1 else 18)
            if sum(j['stage'] == 'expand' for j in active) >= limit:
                return False
        if stage == 'optimize' and job['args'].get('method') == 'cma_hard':
            if sum(j['stage'] == 'optimize' and j['args'].get('method') == 'cma_hard'
                   for j in active) >= 2:
                return False
    return True


def sort_key(job):
    stage = job['stage']
    priorities = {'merge': 85, 'downstream': 80, 'expand': 45, 'optimize': 40,
                  'timing': 100, 'fig7': 95, 'summary': -100}
    if stage == 'optimize':
        priorities['optimize'] = 60 if job['args'].get('method') in (
            'cma_j_pos','cma_j_best','cma_j_esdp','cma_j_esdp_without_beta') else 50
    if phase() == 'calibrate' and job['id'] == FIRST_TIMING:
        return (-110, 0, job['id'])
    # Frozen job dictionaries, budgets and dependency edges are never edited.
    return (-priorities.get(stage, job['priority']), -job['seconds'], job['id'])


def should_pilot(root, job):
    return job['id'] == FIRST_TIMING and not (root/'ssh_timing_calibration.json').exists()


def execute_pilot(root, jobs, job, host):
    from new_experiment.ral_v2.analytic_rerun.scheduler import ancestors, transfer, remote_root
    from new_experiment.ral_v2.analytic_rerun.common import read as load
    rroot = remote_root(root, host)
    files = []
    for dep in ancestors(jobs, job['id']):
        files.extend(load(root/jobs[dep]['output']/'done.json')['exports'])
    transfer(host, root, rroot, files)
    from runtime_control import deadline_epoch
    deadline = deadline_epoch(root, read(root/'deadline_policy.json'))
    runtime = [] if deadline is None else [
        '--property=RuntimeMaxSec='+str(max(1, int(deadline-time.time())))]
    uid = '1001'
    command = ['env', 'XDG_RUNTIME_DIR=/run/user/'+uid,
        'DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/'+uid+'/bus',
        'systemd-run', '--user', '--wait', '--pipe', '--collect', '--quiet',
        '--unit=drag-v4-ssh-timing-calibration', '--slice=drag-analytic-v4-workers.slice',
        '--property=MemoryMax=24G', '--property=MemorySwapMax=1G',
        *runtime, '--property=KillMode=control-group',
        '--working-directory='+host['project'],
        '--setenv=PYTHONPATH='+str(Path(host['project']).parents[2])+':'+host['project'],
        '--setenv=OMP_NUM_THREADS=1', '--setenv=OPENBLAS_NUM_THREADS=1',
        '/home/lqin/miniconda3/envs/wrs/bin/python', str(rroot/'deadline_protocol.py'), str(rroot)]
    with (root/'ssh_timing_calibration.log').open('a') as log:
        subprocess.run(['ssh', '-o', 'BatchMode=yes', host['ssh'], shlex.join(command)],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    transfer(host, rroot, root, ['ssh_timing_calibration.json'], pull=True)
    data = load(root/'ssh_timing_calibration.json')
    if not data['complete'] or data['hostname'] != read(root/'deadline_policy.json')['timing_hostname']:
        raise RuntimeError('SSH calibration did not complete on the authorized host')
    transfer(host, rroot, root, data['files'], pull=True)
    return {'pilot_only': True, 'elapsed_s': data['elapsed_s']}


def after_pilot(root, data):
    from new_experiment.ral_v2.analytic_rerun.common import save
    save(root/'deadline_schedule.json', {'phase': 'ssh_timing', 'updated_at': time.time(),
        'calibration_elapsed_s': data['elapsed_s'],
        'note': 'SSH exclusive timings overlap with local numerical work; full cohorts unchanged'})


def release_ssh_when_timing_complete(root, jobs, done):
    if phase() == 'fig7_recovery':
        recovery = read(root/'fig7_recovery.json')
        if recovery['pilot_job'] in done:
            from new_experiment.ral_v2.analytic_rerun.common import save
            save(root/'deadline_schedule.json', {'phase': 'ssh_timing',
                'updated_at': time.time(), 'fig7_recovery_pilot_passed': recovery['pilot_job']})
    if phase() == 'ssh_timing' and all(k in done for k,j in jobs.items()
                                      if j['stage'] in ('timing', 'fig7')):
        from new_experiment.ral_v2.analytic_rerun.common import save
        save(root/'deadline_schedule.json', {'phase': 'throughput', 'updated_at': time.time()})
