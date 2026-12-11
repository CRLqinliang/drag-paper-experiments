"""Stop only this campaign's systemd services at the user's deadline."""
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parent


def main():
    from runtime_control import automatic_stop_enabled
    if not automatic_stop_enabled(ROOT):
        return
    policy = json.loads((ROOT/'deadline_policy.json').read_text())
    if time.time() < policy['deadline_epoch']-2:
        raise RuntimeError('Refusing to stop the campaign before its deadline')
    runtime = '/run/user/'+str(os.getuid())
    os.environ.setdefault('XDG_RUNTIME_DIR', runtime)
    os.environ.setdefault('DBUS_SESSION_BUS_ADDRESS', 'unix:path='+runtime+'/bus')
    result = subprocess.run(['systemctl','--user','list-units','--all','--output=json',
        'drag-v4-*.service','drag-analytic-v4-*.service'], check=True, text=True, capture_output=True)
    targets = []
    for item in json.loads(result.stdout):
        unit = item['unit']
        if 'deadline-stop' in unit:
            continue
        details = subprocess.run(['systemctl','--user','show',unit,'-p','ExecStart'],
                                  text=True, capture_output=True, check=True).stdout
        if str(ROOT) in details:
            targets.append(unit)
    # Preserve the stop record even if the coordinator is one of the targets.
    (ROOT/'deadline_stop.json').write_text(json.dumps({'time':time.time(),
        'deadline_epoch':policy['deadline_epoch'], 'units':targets,
        'reason':'User maximum of 24 hours; incomplete runs remain checkpoints'}, indent=2))
    if targets:
        subprocess.run(['systemctl','--user','stop',*targets],check=True)


if __name__ == '__main__':
    main()
