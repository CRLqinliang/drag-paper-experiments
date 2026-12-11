"""Operational scheduler overlay. Frozen jobs, inputs, and worker code stay intact.

The handoff interrupts only the old coordinator's scheduling loop. Its executor
waits for existing workers and transfers their artifacts normally. This process
adopts those jobs and never starts a second copy of an adopted job.
"""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from new_experiment.ral_v2.analytic_rerun.common import (
    campaign_manifest, digest, locked, read, save,
)
from new_experiment.ral_v2.analytic_rerun.scheduler import (
    execute_host, job_fingerprint, valid_done, transfer, remote_root,
)

import deadline_control as CONTROL

ROOT = Path(__file__).resolve().parent
COORDINATOR_LOCK = os.environ.get('DRAG_PARALLEL_LOCK', 'deadline_coordinator.lock')
HANDOFF_FILE = os.environ.get('DRAG_PARALLEL_HANDOFF', 'deadline_handoff_state.json')
OLD_SERVICE = os.environ.get('DRAG_PREDECESSOR_SERVICE', 'drag-analytic-v4-pipeline-20261125.service')
RESOURCE_DEFAULTS = {
    'local': {'cpu': 20, 'memory_gb': 44, 'gpu': 1, 'vram_gb': 8.5, 'ranking_limit': 12},
    'a6000': {'cpu': 18, 'memory_gb': 96, 'gpu': 2, 'vram_gb': 43, 'ranking_limit': 12},
}


def placement_allowed(job, hostname):
    decision = CONTROL.placement(job, hostname)
    if decision is not None:
        return decision
    if job['stage'] in ('timing', 'fig7') or job['exclusive']:
        return hostname == job['host']
    if job['stage'] == 'train':
        # The smaller GO dataset is a better fit for the older local GPU.
        return hostname == 'a6000' or job['args']['variant'] == 'go'
    if job['stage'] in ('ranking', 'optimize', 'downstream'):
        return True
    return job['host'] is None or hostname == job['host']


def charge(job, host=None):
    host = host or {}
    result = {k: job[k] for k in ('cpu', 'memory_gb', 'gpu')}
    # Ranking spends most of its time on CPU collision/IK checks, with short
    # GPU inference bursts. Reserve GPU memory instead of the whole device.
    if job['stage'] == 'ranking':
        result.update(gpu=0, vram_gb=.65)
    else:
        result['vram_gb'] = 2.5 if job['gpu'] else 0
    if job['stage'] == 'optimize':
        # Frozen estimates omitted growth across the six verifier processes.
        # Reserve a full job's observed footprint, never only its parent RSS.
        result['memory_gb'] = max(result['memory_gb'], host.get('optimize_memory_gb', 42))
        if host.get('mix_cpu_gpu_search'):
            if is_surrogate_search(job):
                # Most of a surrogate trial is a single GPU proposal process.
                # Its unchanged six-worker shortlist is a short CPU burst.
                result.update(cpu=host.get('surrogate_cpu', 2),
                              memory_gb=max(job['memory_gb'], host.get('surrogate_memory_gb', 8)))
            elif job['args'].get('method') == 'cma_hard':
                # Hard CMA only keeps the loaded model CUDA context. The
                # optimization itself invokes CPU geometric graph checks.
                result.update(gpu=0, vram_gb=.5)
    return result


def is_surrogate_search(job):
    return job['stage'] == 'optimize' and job['args'].get('method') in {
        'cma_j_pos', 'cma_j_esdp_without_beta', 'cma_j_best', 'cma_j_esdp'}


def can_place(job, hostname, host, active):
    if not CONTROL.capacity(job, hostname, active):
        return False
    if not placement_allowed(job, hostname):
        return False
    if (job['exclusive'] and active) or any(j['exclusive'] for j in active):
        return False
    if job['stage'] == 'ranking' and sum(j['stage'] == 'ranking' for j in active) >= host['ranking_limit']:
        return False
    if is_surrogate_search(job) and sum(is_surrogate_search(j) for j in active) >= host.get('surrogate_limit', 64):
        return False
    costs = [charge(j, host) for j in active] + [charge(job, host)]
    return all(sum(c[k] for c in costs) <= host[k]
               for k in ('cpu', 'memory_gb', 'gpu', 'vram_gb'))


def ready_jobs(jobs, done, active, failed):
    return [j for k, j in jobs.items()
            if k not in done and k not in active and k not in failed
            and all(d in done for d in j['deps'])]


def repair_gate_allows(root, job):
    path = root / 'repair_first_gate.json'
    if not path.exists():
        return True
    gate = read(path)
    return not gate.get('enabled', False) or job['stage'] in gate['allowed_stages']


def execute_guarded(root, jobs, job, host, fingerprint):
    with locked(root / '.execution_locks' / (job['id'] + '.lock'), blocking=False):
        if CONTROL.should_pilot(root, job):
            return CONTROL.execute_pilot(root, jobs, job, host)
        existing = valid_done(root, job, fingerprint)
        if existing:
            return existing
        if job['stage'] == 'freeze' and host.get('ssh'):
            # Preserve accepted samples and RNG checkpoints when the scheduler
            # moves an interrupted collector to another host.
            pool = root/job['output']/'replacement_pool'
            partial = [str(f.relative_to(root)) for f in pool.rglob('*') if f.is_file()]
            transfer(host,root,remote_root(root,host),partial)
        return execute_host(root, jobs, job, host, fingerprint)


def handoff(root):
    target = root / HANDOFF_FILE
    if target.exists():
        return read(target)
    # Send SIGINT while the old main thread sleeps, after its running-job
    # snapshot has been saved. ThreadPoolExecutor then drains existing work.
    until = time.monotonic() + 15
    while time.monotonic() < until:
        old = read(root / 'status.json')
        pid = old['pid']
        try:
            sleeping = Path(f'/proc/{pid}/wchan').read_text().strip() == 'hrtimer_nanosleep'
        except FileNotFoundError:
            raise RuntimeError('Old coordinator exited before handoff; inspect service state')
        if sleeping and time.time() - old['updated_at'] < 4:
            state = {'old_pid': pid, 'old_service': OLD_SERVICE,
                     'adopted': old['running'], 'requested_at': time.time(),
                     'frozen_manifest_hash': campaign_manifest(root)['manifest_hash']}
            save(target, state)
            os.kill(pid, signal.SIGINT)
            time.sleep(3)
            current = read(root / 'status.json')
            if current['updated_at'] != old['updated_at']:
                raise RuntimeError('Old scheduling loop did not stop cleanly')
            print('HANDOFF: old scheduling loop stopped; workers continue', state['adopted'], flush=True)
            return state
        time.sleep(.05)
    raise RuntimeError('Could not find a safe coordinator handoff point')


def wait_adopted(root, job, fingerprint, old_pid):
    absent_since = None
    while True:
        try:
            value = valid_done(root, job, fingerprint)
            if value:
                return value
        except RuntimeError as exc:
            # Remote done.json may arrive before its exported model/data files.
            if 'missing or changed result' not in str(exc):
                raise
        if not Path(f'/proc/{old_pid}').exists():
            absent_since = absent_since or time.monotonic()
            if time.monotonic() - absent_since > 180:
                raise RuntimeError(f'Adopted worker lost: {job["id"]}')
        time.sleep(2)


def main():
    root = ROOT
    manifest = campaign_manifest(root)
    jobs = read(root / 'jobs.json')
    if digest(jobs) != manifest['jobs_hash']:
        raise RuntimeError('Frozen job DAG changed')
    from new_experiment.ral_v2.analytic_rerun.__main__ import verify_sources
    verify_sources(root, manifest)
    recovery = read(root / 'score_recovery_status.json')
    if not recovery['complete'] or recovery['running']:
        raise RuntimeError('Finish independent score recovery before unified scheduling')
    hosts = {k: dict(v, name=k, **RESOURCE_DEFAULTS[k])
             for k, v in read(root / 'hosts.json').items()}
    config = root / 'parallel_resources.json'
    if not config.exists():
        save(config, {k: RESOURCE_DEFAULTS[k] for k in hosts})
    done, failed, active, retries = {}, {}, {}, {}
    attempts_log = root / 'parallel_attempts.jsonl'
    coordinator_lock = None
    with locked(root / COORDINATOR_LOCK, blocking=False), ThreadPoolExecutor(max_workers=64) as executor:
        # Restore strictly in dependency order and verify each export hash once.
        # Do expensive validation before stopping the old scheduling loop.
        changed = True
        while changed:
            changed = False
            for key, job in jobs.items():
                if key in done or not all(d in done for d in job['deps']):
                    continue
                fp = job_fingerprint(manifest, job, {d: done[d]['result_hash'] for d in job['deps']})
                value = valid_done(root, job, fp)
                if value:
                    done[key] = value
                    changed = True
        state = handoff(root)
        adopted = set(state['adopted'])
        old_alive = Path(f'/proc/{state["old_pid"]}').exists()
        # An old worker may have completed during the validation above.
        for key, job in jobs.items():
            if key in done or not all(d in done for d in job['deps']):
                continue
            fp = job_fingerprint(manifest, job, {d: done[d]['result_hash'] for d in job['deps']})
            value = valid_done(root, job, fp)
            if value:
                done[key] = value
        for key, hostname in state['adopted'].items():
            if key in done:
                continue
            if key in os.environ.get('DRAG_REQUEUE_CHECKPOINTS', '').split(','):
                adopted.discard(key)
                print('RESUME AUTHORIZED CHECKPOINT', key, flush=True)
                continue
            if not old_alive:
                # A drained retired coordinator has no worker left to await.
                # Requeue failed jobs normally, instead of reporting ghosts.
                adopted.discard(key)
                continue
            job = jobs[key]
            if not all(d in done for d in job['deps']):
                raise RuntimeError('Adopted job has incomplete dependencies')
            fp = job_fingerprint(manifest, job, {d: done[d]['result_hash'] for d in job['deps']})
            active[key] = (executor.submit(wait_adopted, root, job, fp, state['old_pid']), hostname)
        while True:
            if CONTROL.expired():
                save(root/'deadline_reached.json', {'time':time.time(), 'completed':len(done), 'running':{k:h for k,(_,h) in active.items()}})
                raise RuntimeError('User-authorized 24-hour computation limit reached; checkpoints retained')
            CONTROL.release_ssh_when_timing_complete(root, jobs, done)
            # Resource knobs are operational only: no job/dependency/seed edits.
            for name, override in read(config).items():
                hosts[name].update(override)
            for key in list(active):
                future, hostname = active[key]
                if not future.done():
                    continue
                del active[key]
                adopted.discard(key)
                try:
                    value = future.result()
                    if value.get('pilot_only'):
                        CONTROL.after_pilot(root, value)
                        print('CALIBRATION DONE', value, flush=True)
                        continue
                    done[key] = value
                    print(f'DONE {key} [{hostname}] {len(done)}/{len(jobs)}', flush=True)
                except Exception as exc:
                    retries[key] = retries.get(key, 0) + 1
                    with attempts_log.open('a') as stream:
                        stream.write(json.dumps({'job': key, 'host': hostname, 'time': time.time(),
                                                 'attempt': retries[key], 'error': str(exc)}) + '\n')
                    if retries[key] >= 2:
                        failed[key] = str(exc)
                    print('RETRY' if key not in failed else 'FAILED', key, str(exc), flush=True)
            # All old worker artifacts have been collected. Explicitly stop
            # its drained service to prevent its Restart=on-failure relaunch.
            if coordinator_lock is None and not (adopted & active.keys()):
                result = subprocess.run(['systemctl', '--user', 'stop', state['old_service']],
                                        text=True, capture_output=True)
                if result.returncode and 'not loaded' not in (result.stderr or ''):
                    raise RuntimeError('Could not stop retired service: '+(result.stderr or ''))
                coordinator_lock = (root / 'coordinator.lock').open('a')
                try:
                    fcntl.flock(coordinator_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    # A prior-generation coordinator can still be closing its
                    # executor after the last adopted export arrived. Keep the
                    # canonical lock exclusive across successive handoffs.
                    coordinator_lock.close()
                    coordinator_lock = None
                    time.sleep(.1)
                    continue
                print('HANDOFF: drained old service stopped; canonical lock acquired', flush=True)
            ready = ready_jobs(jobs, done, active, failed)
            ready.sort(key=CONTROL.sort_key)
            # Launch gradually: collision-heavy rankers share CUDA inference
            # memory, and starting many CUDA contexts at once causes spikes.
            launched = 0
            for job in ready:
                if not repair_gate_allows(root, job):
                    continue
                if launched >= 3:
                    break
                choices = []
                for hostname, host in hosts.items():
                    busy = [jobs[k] for k, (_, h) in active.items() if h == hostname]
                    if can_place(job, hostname, host, busy):
                        load = sum(j['cpu'] for j in busy) / host['cpu']
                        choices.append((load + job['seconds']/host['speed']/1e5, hostname))
                if not choices:
                    continue
                _, hostname = min(choices)
                fp = job_fingerprint(manifest, job, {d: done[d]['result_hash'] for d in job['deps']})
                active[job['id']] = (executor.submit(execute_guarded, root, jobs, job, hosts[hostname], fp), hostname)
                launched += 1
                print('START', job['id'], hostname, 'placement_override', hostname != job['host'] if job['host'] else False, flush=True)
            allocation = {name: {k: sum(charge(jobs[j], hosts[name])[k] for j, (_, h) in active.items() if h == name)
                                 for k in ('cpu', 'gpu', 'memory_gb', 'vram_gb')} for name in hosts}
            save(root / 'status.json', {
                'complete': len(done) == len(jobs), 'completed': len(done), 'total': len(jobs),
                'running': {k: h for k, (_, h) in active.items()}, 'failed': failed,
                'updated_at': time.time(), 'pid': os.getpid(), 'scheduler': 'deadline_24h_authorized_ssh_timing_v1',
                'adopted_running': sorted(adopted & active.keys()), 'allocation': allocation,
                'frozen_manifest_hash': manifest['manifest_hash']})
            if not active:
                break
            time.sleep(2)
    if coordinator_lock:
        coordinator_lock.close()
    if failed or len(done) != len(jobs):
        raise RuntimeError(f'Incomplete: {len(done)}/{len(jobs)}, failed={list(failed)}')


if __name__ == '__main__':
    main()
