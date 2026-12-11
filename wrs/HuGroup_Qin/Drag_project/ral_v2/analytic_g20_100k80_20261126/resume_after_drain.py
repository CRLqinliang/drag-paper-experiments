"""One bounded resume after current scheduler drains, never a second scheduler."""
import fcntl
import os
from pathlib import Path
import subprocess
import time

from new_experiment.ral_v2.analytic_rerun.common import locked, read, save

ROOT = Path(__file__).resolve().parent
UNIT = 'drag-analytic-v4-parallel-20261124.service'


def show():
    result = subprocess.run(['systemctl', '--user', 'show', UNIT,
                             '--property=ActiveState,MainPID,Result'],
                            check=True, text=True, capture_output=True)
    return dict(line.split('=', 1) for line in result.stdout.splitlines() if '=' in line)


def retry_active():
    result = subprocess.run(['systemctl', '--user', 'is-active',
                             'drag-analytic-v4-provenance-retry-20261125.service'],
                            text=True, capture_output=True)
    return result.stdout.strip() in ('active', 'activating', 'deactivating', 'reloading')


def main():
    marker = ROOT/'drained_resume_once.json'
    with locked(ROOT/'drained_resume_supervisor.lock', blocking=False):
        if marker.exists():
            return
        while True:
            service = show()
            if service['ActiveState'] in ('active', 'activating', 'deactivating', 'reloading'):
                time.sleep(15)
                continue
            if retry_active():
                time.sleep(15)
                continue
            state = read(ROOT/'status.json')
            if state['complete']:
                save(marker, {'time': time.time(), 'action': 'already_complete'})
                return
            # The scheduler writes an empty running set only after every
            # launched/adopted future has finished. Do not interrupt work.
            if state['running'] or int(service['MainPID']) != 0:
                raise RuntimeError('Scheduler exited with outstanding work; manual audit required')
            if Path(f'/proc/{state["pid"]}').exists():
                raise RuntimeError('Previous coordinator still exists')
            with (ROOT/'coordinator.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            save(marker, {'time': time.time(), 'action': 'resume_once_after_all_work_drained',
                          'previous_completed': state['completed'], 'previous_failed': state['failed'],
                          'note': 'Reload validated worker adapter and retry prior failures once. Scientific input gates remain strict.'})
            subprocess.run(['systemctl', '--user', 'start', UNIT], check=True)
            print('Resumed existing scheduler once after verified drain', flush=True)
            return


if __name__ == '__main__':
    main()
