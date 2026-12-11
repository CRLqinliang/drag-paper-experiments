#!/home/lqin/miniconda3/envs/wrs/bin/python
"""Run heavy optimization inside an independent OS memory-limited scope."""
import json
import os
from pathlib import Path
import sys
import time
from runtime_control import deadline_epoch


def command(root, request, argv, pid):
    job = request['job']
    worker = str(root/'worker_launcher.py')
    policy_file = root/'deadline_policy.json'
    policy = json.loads(policy_file.read_text()) if policy_file.exists() else {}
    deadline = deadline_epoch(root, policy)
    if deadline is not None and time.time() >= deadline:
        raise RuntimeError('User-authorized computation deadline reached')
    if job['stage'] != 'optimize' and not policy.get('enabled'):
        return [worker, *argv]
    memory = '30G' if job['stage'] == 'optimize' else ('6G' if job['stage'] == 'expand' else '24G')
    extra = [] if deadline is None else [
        '--property=RuntimeMaxSec='+str(max(1, int(deadline-time.time()))),
        '--property=TimeoutStopSec=15s', '--property=KillMode=control-group']
    return ['systemd-run','--user','--wait','--pipe','--collect','--quiet',
            '--slice=drag-analytic-v4-workers.slice',
            '--unit='+f'drag-new-ebm-{job["id"].replace("_","-")}-{pid}',
            '--working-directory='+str(root.parent.parent),
            '--setenv=PYTHONPATH='+os.environ.get('PYTHONPATH',''),
            '--property=MemoryMax='+memory,'--property=MemorySwapMax=1G',
            '--property=OOMPolicy=kill',*extra,worker,*argv]


def main():
    argv=sys.argv[1:]
    root=Path(argv[argv.index('--root')+1]).resolve()
    request=json.loads((root/argv[argv.index('--request')+1]).read_text())
    runtime=Path('/run/user')/str(os.getuid())
    if (runtime/'bus').exists():
        os.environ.setdefault('XDG_RUNTIME_DIR',str(runtime))
        os.environ.setdefault('DBUS_SESSION_BUS_ADDRESS','unix:path='+str(runtime/'bus'))
    args=command(root,request,argv,os.getpid())
    os.execvp(args[0],args)


if __name__=='__main__':main()
