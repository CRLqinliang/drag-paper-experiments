"""Finish the in-flight group, then stop the redundant full rerun at its ACK gate."""
from pathlib import Path
import fcntl
import hashlib
import json
import shlex
import subprocess
import time

HERE=Path(__file__).resolve().parent
OLD=HERE.parent
ROOT=OLD.parent
REMOTE=Path('/home/lqin/drag_analytic_runs/analytic_branch_v4_20261124/wrs/wrs/HuGroup_Qin/Drag_project')
RROOT=REMOTE/'ral_v2'/ROOT.name
RDIR=RROOT/OLD.name
SSH=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','wrs-a6000']
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
def remote(command):return subprocess.check_output([*SSH,command],text=True,timeout=60)
def pull(src,dst):
    dst.mkdir(parents=True,exist_ok=True)
    subprocess.run(['rsync','-a',f'wrs-a6000:{src}/',str(dst)+'/'],check=True)


def main():
    lock=(HERE/'drain.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while True:
        code=f"from pathlib import Path;print(Path({str(RDIR/'status.json')!r}).read_text())"
        state=json.loads(remote('python3 -c '+shlex.quote(code)))
        save(HERE/'drain_status.json',state)
        if state['phase']=='failed':raise RuntimeError('Source worker failed, inspect before changing scope')
        if state['phase']=='awaiting_transfer':break
        if state['phase']=='complete':break
        time.sleep(5)
    command=('export XDG_RUNTIME_DIR=/run/user/1001 DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1001/bus; '
             'systemctl --user stop drag-fig7-graph-reuse-20261128.service; '
             'systemctl --user show drag-fig7-graph-reuse-20261128.service -p MainPID -p ActiveState -p SubState')
    stopped=remote(command)
    assert 'MainPID=0' in stopped and 'ActiveState=inactive' in stopped,stopped
    pull(RDIR/'accepted',OLD/'accepted')
    verified={};rows=0;changes=[]
    for t in sorted((OLD/'accepted').glob('*.json')):
        ticket=read(t);out=ROOT/ticket['output']
        pull(RROOT/ticket['output'],out)
        assert ticket['protocol_sha256']==sha(OLD/'protocol.json')
        assert sha(out/'done.json')==ticket['study_done_sha256']
        assert sha(out/'resource_audit.json')==ticket['resource_audit_sha256']
        assert read(out/'resource_audit.json')['clean']
        for rel,h in read(out/'done.json')['exports'].items():assert sha(ROOT/rel)==h,rel
        verified[t.stem]=sha(t)
        if t.stem!='equivalence':
            rows+=len(read(out/'rows.json'))
            changes+=read(out/'input_comparison.json')['planning_outcome_changes']
    save(HERE/'DRAINED.json',dict(stopped_at=time.time(),stopped_unit_state=stopped,
         source_protocol_sha256=sha(OLD/'protocol.json'),completed_group_tickets=verified,
         completed_timing_rows=rows,planning_outcome_changes=changes,
         stopped_at_complete_group_ack_gate=True,all_original_and_completed_results_preserved=True,
         scope='Retain fresh groups as validation. Reuse uniformly the original clean same-host components for the main figure.'))
    print('DRAINED',rows,'timing rows,',len(changes),'planning outcome changes',flush=True)


if __name__=='__main__':main()
