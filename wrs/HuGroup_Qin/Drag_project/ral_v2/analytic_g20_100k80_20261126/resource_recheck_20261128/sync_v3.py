"""Pull and verify each completed recheck only during an explicit transfer gap."""
from pathlib import Path
import subprocess
import shlex
import hashlib
import json
import time
import fcntl

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
REMOTE_PROJECT=Path('/home/lqin/drag_analytic_runs/analytic_branch_v4_20261124/wrs/wrs/HuGroup_Qin/Drag_project')
REMOTE_ROOT=REMOTE_PROJECT/'ral_v2'/ROOT.name
REMOTE=REMOTE_ROOT/HERE.name
SSH=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','wrs-a6000']


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def save(p,value):
    p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_name(p.name+'.tmp');q.write_text(json.dumps(value,indent=2)+'\n');q.replace(p)
def pull(remote,local):
    local.mkdir(parents=True,exist_ok=True)
    subprocess.run(['rsync','-a','--partial',f'wrs-a6000:{remote}/',str(local)+'/'],check=True)


def main():
    lock=(HERE/'sync.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    expected=sha(HERE/'protocol_v3.json');verified={}
    while True:
        code=f"import json,pathlib;p=pathlib.Path({str(REMOTE)!r});s=p/'status.json';print(s.read_text() if s.exists() else json.dumps({{'phase':'starting'}}))"
        try:
            result=subprocess.run([*SSH,'python3 -c '+shlex.quote(code)],capture_output=True,text=True,timeout=30,check=True)
            status=json.loads(result.stdout)
            save(HERE/'remote_status.json',status)
            phase=status['phase']
            if phase=='awaiting_transfer':
                job=status['current_job']
                pull(REMOTE/'accepted',HERE/'accepted')
                ticket=HERE/'accepted'/f'{job}.json';d=read(ticket)
                assert d['protocol_sha256']==expected and d['clean']
                out=ROOT/d['output'];pull(REMOTE_ROOT/d['output'],out)
                marker=out/'study_done.json'
                assert sha(marker)==d['study_done_sha256']
                assert sha(out/'resource_audit.json')==d['resource_audit_sha256']
                assert read(out/'resource_audit.json')['clean']
                for rel,h in read(marker)['exports'].items():assert sha(ROOT/rel)==h,rel
                verified[job]=dict(accepted_sha256=sha(ticket),study_done_sha256=sha(marker))
                save(HERE/'sync_status.json',dict(phase='verified_transfer',verified=verified,updated_at=time.time()))
                ack=dict(job=job,accepted_sha256=sha(ticket),protocol_sha256=expected,verified_at=time.time())
                target=REMOTE/'transfer_acks'/f'{job}.json'
                code=f"import pathlib,sys,json;p=pathlib.Path({str(target)!r});p.parent.mkdir(parents=True,exist_ok=True);d=json.load(sys.stdin);q=p.with_suffix('.tmp');q.write_text(json.dumps(d));q.replace(p)"
                subprocess.run([*SSH,'python3 -c '+shlex.quote(code)],input=json.dumps(ack),text=True,check=True,timeout=30)
            elif phase=='complete':
                # Everything is idle here. Pull monitor records and terminal
                # metadata once; accepted data have already passed their hashes.
                for name in ['COMPLETE.json','status.json','resource_observations.jsonl']:
                    subprocess.run(['rsync','-a',f'wrs-a6000:{REMOTE/name}',str(HERE/name)],check=True)
                complete=read(HERE/'COMPLETE.json');assert complete['protocol_sha256']==expected
                for name,h in complete['accepted'].items():
                    ticket=HERE/'accepted'/name;assert sha(ticket)==h
                    d=read(ticket);out=ROOT/d['output']
                    if not (out/'study_done.json').exists():pull(REMOTE_ROOT/d['output'],out)
                    assert sha(out/'study_done.json')==d['study_done_sha256']
                    for rel,expected_hash in read(out/'study_done.json')['exports'].items():assert sha(ROOT/rel)==expected_hash
                save(HERE/'LOCAL_VERIFIED.json',dict(completed_at=time.time(),jobs=len(complete['jobs']),
                    protocol_sha256=expected,all_exports_and_clean_resource_audits_verified=True,
                    original_campaign_outputs_preserved=True))
                return
            elif phase=='failed':
                subprocess.run(['rsync','-a',f'wrs-a6000:{REMOTE/"FAILED.json"}',str(HERE/'FAILED.json')],check=False)
                if (HERE/'FAILED.json').exists():
                    failure=read(HERE/'FAILED.json')
                    if failure.get('log'):
                        folder=Path(failure['log']).parent
                        pull(REMOTE_ROOT/folder,ROOT/folder)
                save(HERE/'sync_status.json',dict(phase='worker_failed',remote_status=status,updated_at=time.time()))
                raise RuntimeError('Remote recheck worker failed; diagnostics pulled.')
            time.sleep(10)
        except (subprocess.SubprocessError,OSError,ValueError) as exc:
            save(HERE/'sync_error.json',dict(time=time.time(),error=str(exc)))
            time.sleep(15)


if __name__=='__main__':main()
