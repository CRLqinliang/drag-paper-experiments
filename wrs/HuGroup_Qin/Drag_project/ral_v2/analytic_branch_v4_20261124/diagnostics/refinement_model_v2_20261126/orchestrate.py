"""Drain SSH admissions, run one exclusive diagnostic, restore host capacity."""
from pathlib import Path
import json
import os
import shlex
import signal
import subprocess
import time

DIRECTORY=Path(__file__).resolve().parent
ROOT=DIRECTORY.parents[1]


def main():
    from new_experiment.ral_v2.analytic_rerun.common import read,save,locked
    protocol=read(DIRECTORY/'protocol.json')
    host=read(ROOT/'hosts.json')['a6000']
    def interrupt(signum, frame):
        raise KeyboardInterrupt('Diagnostic orchestration interrupted')
    signal.signal(signal.SIGTERM,interrupt)
    resource_file=ROOT/'parallel_resources.json'
    zero={'cpu':0,'gpu':0,'memory_gb':0,'vram_gb':0}
    with locked(ROOT/'.ssh_diagnostic_reservation.lock',blocking=False):
        resources=read(resource_file)
        previous={k:resources['a6000'][k] for k in zero}
        if any(v<=0 for v in previous.values()):
            raise RuntimeError('Another reservation already holds SSH capacity')
        save(DIRECTORY/'ssh_capacity_before.json',previous)
        resources['a6000'].update(zero)
        save(resource_file,resources)
        remote_started=False
        def state(status,**kwargs):
            save(DIRECTORY/'orchestration.json',{'status':status,'updated_at':time.time(),
                'pid':os.getpid(),'automatic_stop_enabled':False,**kwargs})
        try:
            state('draining_current_ssh_shard')
            while True:
                status=read(ROOT/'status.json')
                if time.time()-status['updated_at']>30:
                    raise RuntimeError('Coordinator status is stale; cannot establish SSH exclusivity')
                active=[k for k,h in status['running'].items() if h=='a6000']
                if not active:break
                time.sleep(2)
            remote_root=Path(host['project'])/ROOT.relative_to(ROOT.parents[1])
            remote_directory=remote_root/DIRECTORY.relative_to(ROOT)
            command=['env','XDG_RUNTIME_DIR=/run/user/1001',
                'DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1001/bus',
                'systemd-run','--user','--wait','--pipe','--collect','--quiet',
                '--unit=drag-v4-refinement-model-contrast-20261126',
                '--slice=drag-analytic-v4-workers.slice',
                '--property=MemoryMax=24G','--property=MemorySwapMax=1G',
                '--property=KillMode=control-group',
                '--working-directory='+host['project'],
                '--setenv=OMP_NUM_THREADS=1','--setenv=OPENBLAS_NUM_THREADS=1',
                '--setenv=PYTHONPATH='+str(Path(host['project']).parents[2])+':'+host['project']+':'+str(remote_root),
                '/home/lqin/miniconda3/envs/wrs/bin/python','-u',str(remote_directory/'contrast.py'),
                '--root',str(remote_root),'--directory',str(remote_directory)]
            state('running_exclusive_ssh_model_contrast',ssh=host['ssh'])
            remote_started=True
            with (DIRECTORY/'ssh_run.log').open('a') as log:
                subprocess.run(['ssh','-o','BatchMode=yes',host['ssh'],shlex.join(command)],
                    stdout=log,stderr=subprocess.STDOUT,check=True)
            subprocess.run(['rsync','-a','--protect-args',
                host['ssh']+':'+str(remote_directory/'cases')+'/',str(DIRECTORY/'cases')+'/'],check=True)
            subprocess.run(['rsync','-a','--protect-args',
                *[host['ssh']+':'+str(remote_directory/name) for name in ('summary.json','progress.json')],
                str(DIRECTORY)+'/'],check=True)
            if not read(DIRECTORY/'summary.json')['complete']:
                raise RuntimeError('SSH returned an incomplete diagnostic')
            state('complete',cases=read(DIRECTORY/'progress.json')['completed'])
        except BaseException as exc:
            state('failed',error=repr(exc))
            raise
        finally:
            safe=True
            if remote_started:
                # A disconnected SSH client can leave its transient service
                # alive. Confirm cleanup before admitting timed jobs again.
                command=['env','XDG_RUNTIME_DIR=/run/user/1001',
                    'DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1001/bus',
                    'systemctl','--user','stop','drag-v4-refinement-model-contrast-20261126.service']
                check=subprocess.run(['ssh','-o','BatchMode=yes',host['ssh'],shlex.join(command)],
                    capture_output=True,text=True)
                safe=check.returncode==0 or (check.returncode!=255 and 'not loaded' in check.stderr)
            resources=read(resource_file)
            if safe and all(resources['a6000'].get(k)==v for k,v in zero.items()):
                resources['a6000'].update(previous)
                save(resource_file,resources)
                save(DIRECTORY/'capacity_restored.json',{'restored_at':time.time(),'a6000':previous})
            else:
                save(DIRECTORY/'capacity_restore_conflict.json',{'time':time.time(),
                    'reason':'SSH service cleanup unconfirmed or capacity changed independently',
                    'remote_cleanup_confirmed':safe})


if __name__=='__main__':main()
