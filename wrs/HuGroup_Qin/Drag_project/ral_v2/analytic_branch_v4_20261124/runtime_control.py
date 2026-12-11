"""Mutable runtime preference, separate from immutable timing provenance."""
import json


def automatic_stop_enabled(root):
    path = root/'runtime_control.json'
    return not path.exists() or json.loads(path.read_text()).get('automatic_stop_enabled', True)


def deadline_epoch(root, policy):
    if not policy.get('enabled') or not automatic_stop_enabled(root):
        return None
    return policy.get('deadline_epoch')


def cancel_active_timeouts(root):
    import os
    import subprocess
    import time
    if automatic_stop_enabled(root):
        raise RuntimeError('User cancellation must be recorded before removing active timeouts')
    runtime = '/run/user/'+str(os.getuid())
    os.environ.setdefault('XDG_RUNTIME_DIR', runtime)
    os.environ.setdefault('DBUS_SESSION_BUS_ADDRESS', 'unix:path='+runtime+'/bus')
    for unit in ('drag-v4-deadline-stop.timer','drag-v4-deadline-stop.service'):
        state = subprocess.run(['systemctl','--user','show',unit,'-p','LoadState','--value'],
                               text=True,capture_output=True).stdout.strip()
        if state == 'loaded':
            subprocess.run(['systemctl','--user','stop',unit],check=True)
    output = subprocess.run(['systemctl','--user','list-units','--all','--output=json',
        'drag-v4-*.service','drag-analytic-v4-*.service'],check=True,text=True,capture_output=True)
    changed = []
    pids = {}
    for item in json.loads(output.stdout):
        if item['active'] not in ('active','activating') or 'deadline-stop' in item['unit']:
            continue
        unit = item['unit']
        details = subprocess.run(['systemctl','--user','show',unit,'-p','ExecStart'],
                                  check=True,text=True,capture_output=True).stdout
        if str(root) not in details:
            continue
        pids[unit] = subprocess.run(['systemctl','--user','show',unit,'-p','MainPID','--value'],
                                   check=True,text=True,capture_output=True).stdout.strip()
        # RuntimeMaxUSec is not a live-settable DBus property in systemd 255.
        # A runtime drop-in and daemon-reload update service configuration
        # without restarting any experiment worker.
        directory = __import__('pathlib').Path(runtime)/'systemd/user'/(unit+'.d')
        directory.mkdir(parents=True,exist_ok=True)
        (directory/'90-cancel-automatic-stop.conf').write_text('[Service]\nRuntimeMaxSec=infinity\n')
        changed.append(unit)
    subprocess.run(['systemctl','--user','daemon-reload'],check=True)
    for unit in changed:
        value = subprocess.run(['systemctl','--user','show',unit,'-p','RuntimeMaxUSec','--value'],
                                check=True,text=True,capture_output=True).stdout.strip()
        if value != 'infinity':
            raise RuntimeError('Runtime limit still active: '+unit+' '+value)
    value = subprocess.run(['systemctl','--user','show','drag-v4-deadline-stop.timer',
                            '-p','ActiveState','--value'],text=True,capture_output=True).stdout.strip()
    if value == 'active':
        raise RuntimeError('Automatic stop timer is still active')
    result = {'time':time.time(),'automatic_stop_enabled':False,'stop_timer_state':value,
              'runtime_limits_removed_from':changed,'running_workers_interrupted':False,
              'memory_limits_preserved':True}
    (root/'automatic_stop_cancellation.json').write_text(json.dumps(result,indent=2))
    return result


if __name__ == '__main__':
    from pathlib import Path
    import sys
    print(json.dumps(cancel_active_timeouts(Path(sys.argv[1]).resolve())))
