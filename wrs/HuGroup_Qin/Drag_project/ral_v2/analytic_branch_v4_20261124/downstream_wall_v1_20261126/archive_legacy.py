"""Reversibly archive scene-dependent outputs before amended scheduling."""
from pathlib import Path
import argparse
import json
import hashlib
import socket
import time

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args();root=args.root.resolve()
    from wall_scene import affected
    policy=root/'downstream_wall_amendment.json'
    policy_sha=hashlib.sha256(policy.read_bytes()).hexdigest()
    audit=json.loads((root/'downstream_wall_v1_20261126/scene_audit.json').read_text())
    assert audit['passed'] and audit['policy_sha256']==policy_sha
    jobs=json.loads((root/'jobs.json').read_text())
    status=root/'status.json'
    if status.exists():
        running=json.loads(status.read_text())['running']
        assert not any(affected(jobs[k]) for k in running), 'Changed downstream job still active'
    dest=root/'downstream_wall_v1_20261126/legacy_outputs'
    dest.mkdir(parents=True,exist_ok=True)
    inventory=[]
    for key,job in jobs.items():
        if not affected(job):continue
        source=root/job['output'];target=dest/job['output']
        if source.exists():
            assert not target.exists(), 'Refusing to overwrite archived output '+key
            target.parent.mkdir(parents=True,exist_ok=True)
            source.rename(target)
        if not target.exists():continue
        request=root/'requests'/f'{key}.json'
        saved_request=dest/'requests'/request.name
        if request.exists() and not saved_request.exists():
            saved_request.parent.mkdir(parents=True,exist_ok=True)
            saved_request.write_bytes(request.read_bytes())
        done=target/'done.json'
        entry={'job_id':key,'stage':job['stage'],'object_id':job['args']['object_id'],
               'archive':str(target.relative_to(root)),'completed':done.exists()}
        if done.exists():entry['old_done']=json.loads(done.read_text())
        inventory.append(entry)
    report={'complete':True,'host':socket.gethostname(),'created_at':time.time(),
            'policy_sha256':policy_sha,'jobs':inventory,
            'archived_directories':len(inventory),
            'archived_completed_jobs':sum(x['completed'] for x in inventory)}
    (dest/'inventory.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='jobs'}),flush=True)

if __name__=='__main__':main()
