"""Local parallel geometry preparation, short exclusive SSH clock, local review."""
from pathlib import Path
import fcntl
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
OLD=HERE.parent
ROOT=OLD.parent
PROJECT=ROOT.parents[1]
REMOTE=Path('/home/lqin/drag_analytic_runs/analytic_branch_v4_20261124/wrs/wrs/HuGroup_Qin/Drag_project')
RHERE=REMOTE/'ral_v2'/ROOT.name/OLD.name/HERE.name
SSH=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','wrs-a6000']
def save(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def phase(name):save(HERE/'status.json',dict(phase=name,updated_at=time.time()))


def main():
    lock=(HERE/'orchestrate.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    phase('waiting_for_complete_group_drain')
    while not (HERE/'DRAINED.json').exists():time.sleep(3)
    phase('parallel_local_untimed_geometry_preparation')
    subprocess.run([sys.executable,str(HERE/'experiment.py'),'prepare'],check=True,cwd=PROJECT)
    phase('deploying_exact_graph_handoff_benchmark')
    subprocess.run(['rsync','-a','--exclude=*.lock',str(HERE)+'/',f'wrs-a6000:{RHERE}/'],check=True)
    env='export XDG_RUNTIME_DIR=/run/user/1001 DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1001/bus; '
    state=subprocess.check_output([*SSH,env+'systemctl --user show drag-fig7-graph-handoff-clock-20261128.service -p ActiveState'],text=True)
    assert 'ActiveState=active' not in state,'Another bookkeeping measurement is active'
    command=['systemd-run','--user','--unit=drag-fig7-graph-handoff-clock-20261128','--wait','--pipe',
       '--property=CPUQuota=1100%','--property=MemoryMax=4G',f'--working-directory={REMOTE}',
       '--setenv=XDG_RUNTIME_DIR=/run/user/1001','--setenv=DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1001/bus',
       f'--setenv=PYTHONPATH={REMOTE.parents[2]}:{REMOTE}',
       '--setenv=CUDA_VISIBLE_DEVICES=','--setenv=OMP_NUM_THREADS=1','--setenv=OPENBLAS_NUM_THREADS=1',
       '--setenv=MKL_NUM_THREADS=1','/home/lqin/miniconda3/envs/wrs/bin/python',str(RHERE/'experiment.py'),'clock']
    phase('short_exclusive_ssh_bookkeeping_measurement')
    subprocess.run([*SSH,env+shlex.join(command)],check=True)
    phase('verifying_and_summarizing_on_local_host')
    subprocess.run(['rsync','-a',f'wrs-a6000:{RHERE}/',str(HERE)+'/'],check=True)
    subprocess.run([sys.executable,str(HERE/'experiment.py'),'review'],check=True,cwd=PROJECT)
    phase('review_ready_no_paper_overwrite')
    save(HERE/'COMPLETE.json',dict(finished_at=time.time(),
         prepared_sha256=sha(HERE/'PREPARED.json'),clock_complete_sha256=sha(HERE/'CLOCK_COMPLETE.json'),
         review_ready_sha256=sha(HERE/'REVIEW_READY.json'),original_paper_preserved=True))


if __name__=='__main__':
    try:main()
    except Exception as exc:
        save(HERE/'FAILED.json',dict(time=time.time(),error=repr(exc)))
        phase('failed_requires_inspection')
        raise
