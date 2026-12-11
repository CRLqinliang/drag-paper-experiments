"""Validated live scheduler handoff; existing job processes drain unchanged."""
from pathlib import Path
import os
import signal
import subprocess
import time

ROOT = Path(__file__).resolve().parent
PREDECESSOR = os.environ.get('DRAG_HANDOFF_SERVICE', 'drag-analytic-v4-parallel-20261124.service')
STATE_FILE = os.environ.get('DRAG_HANDOFF_STATE', 'efficiency_handoff_state.json')
RESUME_FILE = os.environ.get('DRAG_HANDOFF_RESUME', 'efficiency_resume.json')


def main():
    from new_experiment.ral_v2.analytic_rerun.common import read, save, sha, locked
    with locked(ROOT/'efficiency_handoff.lock', blocking=False):
        for name in ['independent_data_audit.json', 'independent_live_audit.json', 'crosshost_data_audit.json']:
            if not read(ROOT/name)['passed']:
                raise RuntimeError('Cannot release scheduling before successful '+name)
        if read(ROOT/'repair_first_gate.json')['enabled']:
            raise RuntimeError('Data repair gate is still closed')
        # Freeze only scheduling, never interrupt an existing worker process.
        resources = read(ROOT/'parallel_resources.json')
        if any(h['cpu'] != 0 for h in resources.values()):
            raise RuntimeError('Predecessor must have zero new scheduling capacity')
        service = subprocess.run(['systemctl', '--user', 'show', PREDECESSOR, '-p', 'MainPID'],
                                 check=True, text=True, capture_output=True)
        pid = int(service.stdout.strip().split('=')[1])
        until = time.monotonic()+20
        while pid and time.monotonic() < until:
            status = read(ROOT/'status.json')
            if status['pid'] != pid:
                raise RuntimeError('Service PID does not match the predecessor status')
            try:
                sleeping = Path(f'/proc/{pid}/wchan').read_text().strip() == 'hrtimer_nanosleep'
            except FileNotFoundError:
                pid = 0
                break
            if sleeping and time.time()-status['updated_at'] < 4:
                break
            time.sleep(.05)
        if pid and not sleeping:
            raise RuntimeError('Could not obtain a safe coordinator handoff point')
        status = read(ROOT/'status.json')
        if not pid and status['running']:
            raise RuntimeError('Coordinator is absent but workers are still reported; audit before adopting')
        state = {'old_pid': pid or -1, 'old_service': PREDECESSOR,
                 'adopted': status['running'], 'requested_at': time.time(),
                 'frozen_manifest_hash': read(ROOT/'manifest.json')['manifest_hash']}
        save(ROOT/STATE_FILE, state)
        if pid:
            previous = status['updated_at']
            os.kill(pid, signal.SIGINT)
            time.sleep(3)
            if read(ROOT/'status.json')['updated_at'] != previous:
                raise RuntimeError('Predecessor scheduling loop did not stop cleanly')
        resources = read(ROOT/'resources_before_independent_recheck.json')
        resources['local'].update(cpu=22, gpu=3, memory_gb=44, optimize_memory_gb=12)
        resources['a6000'].update(cpu=21, gpu=3, memory_gb=96, optimize_memory_gb=12)
        if os.environ.get('DRAG_MIX_CPU_GPU_SEARCH') == '1':
            for name, config in resources.items():
                config.update(cpu=24 if name == 'local' else 23, gpu=1,
                              mix_cpu_gpu_search=True, surrogate_cpu=2,
                              surrogate_memory_gb=8, surrogate_limit=1)
        save(ROOT/'parallel_resources.json', resources)
        save(ROOT/RESUME_FILE, {
            'time': time.time(), 'adopted': state['adopted'], 'resources': resources,
            'evidence': {name: sha(ROOT/name) for name in ['independent_data_audit.json',
                'independent_live_audit.json', 'crosshost_data_audit.json', 'headless_policy_spawn_validation.json']},
            'memory_bounds_GiB': {'per_job': 30, 'local_aggregate': 40, 'a6000_aggregate': 80},
            'cpu_capacity_note': 'Reservations account for mostly waiting hard-CMA coordinators and GPU-heavy surrogate proposal phases. Every original six-worker verifier and exclusive timing rule is unchanged.',
            'scientific_budgets_changed': False})
        print('Predecessor scheduling stopped. Adopt existing jobs:', state['adopted'], flush=True)


if __name__ == '__main__':
    main()
