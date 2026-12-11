"""Deploy the frozen supplementary cohort once; transfer only between timings."""
from pathlib import Path
import fcntl
import hashlib
import json
import shlex
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent.parent
PROJECT=ROOT.parents[1]
OUT=HERE/'c2_supplement'
REMOTE=Path('/home/lqin/drag_analytic_runs/analytic_branch_v4_20261124/wrs/wrs/HuGroup_Qin/Drag_project')
RROOT=REMOTE/'ral_v2'/ROOT.name
RHERE=RROOT/HERE.relative_to(ROOT)
ROUT=RHERE/'c2_supplement'
SSH=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','wrs-a6000']
ENV='export XDG_RUNTIME_DIR=/run/user/1001 DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1001/bus; '
UNIT='drag-c2-supplement-timing-20261128.service'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.tmp')
    q.write_text(json.dumps(x,indent=2)+'\n');q.replace(p)
def phase(s,**kw):save(OUT/'orchestration_status.json',dict(phase=s,updated_at=time.time(),**kw))
def ssh(cmd):return subprocess.check_output([*SSH,ENV+cmd],text=True)

def main():
    lock=(OUT/'orchestration.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    phase('waiting_for_frozen_initial_C2_cohort')
    while not (OUT/'READY.json').exists():time.sleep(5)
    assert (HERE/'COMPLETE.json').exists(),'Prior short handoff clock must finish first'
    ready=read(OUT/'READY.json')
    assert ready['all_initial_graphs_checked_before_optimization']
    assert sha(OUT/'cohorts.json')==ready['cohorts_sha256']
    if not (OUT/'timing_amendment.json').exists():
        files=[HERE/'c2_worker.py',HERE/'c2_driver.py',Path(__file__),HERE.parent/'experiment.py',
            ROOT/'resource_recheck_20261128/driver_v3.py',ROOT/'model_binding.py',ROOT/'wall_scene.py',
            PROJECT/'new_experiment/core/verified_graph.py']
        # Shared project files are relative to ROOT for an identical portable
        # path resolution on both machines, including the helper outside ROOT.
        import os
        hashes={os.path.relpath(p,ROOT):sha(p) for p in files}
        (OUT/'desktop_baseline_v2.json').write_bytes((HERE/'desktop_baseline_v2.json').read_bytes())
        save(OUT/'timing_amendment.json',dict(ready_sha256=sha(OUT/'READY.json'),
            tasks=ready['unique_tasks'],all_admitted_tasks_included=True,seeds=[0,1,2],
            ks=3,soft_proposals=110,lambda_total=.25,alpha_e=32.,verification_workers=10,
            host='WRS-A6000',exclusive=True,source_model_policy='all fourteen bound new models',
            initial_class='fitted initial spline C*=2 before optimization',
            timing_stratum='Only selected C*=1 transitions, fixed before either downstream plan. All other optimization results retained without planning claims.',
            timing_stratum_selected_by_success_or_runtime=False,
            graph_handoff='live immutable graph from Top3; no downstream graph recomputation',
            initial_graph_preparation='common to both methods and excluded, matching original Fig7',
            sequence_draws=3,sequence_attempts_per_draw=10,release_rrt_max_time_s=30.,
            original_experiment_parameters_unchanged=True,execution_hashes=hashes,
            created_at=time.time()))
    phase('deploying_frozen_cohort',tasks=ready['unique_tasks'])
    active=ssh('systemctl --user list-units --type=service --state=running --plain --no-legend '+shlex.quote('drag-*'))
    if active.strip():raise RuntimeError('SSH research units must drain before supplementary timing: '+active)
    subprocess.run(['rsync','-a','--exclude=*.lock',str(HERE)+'/',f'wrs-a6000:{RHERE}/'],check=True)
    command=['systemd-run','--user','--unit='+UNIT.removesuffix('.service'),
        '--property=CPUQuota=1100%','--property=MemoryMax=24G','--property=MemorySwapMax=1G',
        '--property=TimeoutStopSec=60',f'--working-directory={REMOTE}',
        f'--setenv=PYTHONPATH={REMOTE.parents[2]}:{REMOTE}',
        '--setenv=OMP_NUM_THREADS=1','--setenv=OPENBLAS_NUM_THREADS=1','--setenv=MKL_NUM_THREADS=1',
        '/home/lqin/miniconda3/envs/wrs/bin/python',str(RHERE/'c2_driver.py')]
    ssh(shlex.join(command));phase('exclusive_ssh_timing',tasks=ready['unique_tasks'])
    pulled=set()
    while True:
        raw=ssh('cat '+shlex.quote(str(ROUT/'timing_status.json'))+' 2>/dev/null || true')
        if raw.strip():
            status=json.loads(raw);save(OUT/'timing_status_remote.json',status)
            if status['phase']=='failed_requires_inspection':
                subprocess.run(['rsync','-a',f'wrs-a6000:{ROUT}/',str(OUT)+'/'],check=True)
                raise RuntimeError('SSH supplement failed; see preserved attempt log')
            if status['phase']=='awaiting_transfer':
                key=status['current_job']
                if key not in pulled:
                    # The driver cannot start the next timed group before ACK.
                    subprocess.run(['rsync','-a',f'wrs-a6000:{ROUT}/',str(OUT)+'/'],check=True)
                    t=read(OUT/'accepted'/f'{key}.json');marker=ROOT/t['output']/'done.json'
                    assert sha(marker)==t['done_sha256']
                    for rel,h in read(marker)['exports'].items():assert sha(ROOT/rel)==h,rel
                    assert sha(ROOT/t['resource_audit'])==t['resource_audit_sha256']
                    assert read(ROOT/t['resource_audit'])['clean']
                    ack=OUT/'transfer_acks'/f'{key}.json'
                    save(ack,dict(accepted_sha256=sha(OUT/'accepted'/f'{key}.json'),verified_at=time.time()))
                    ssh('mkdir -p '+shlex.quote(str(ROUT/'transfer_acks')))
                    subprocess.run(['rsync','-a',str(ack),f'wrs-a6000:{ROUT}/transfer_acks/'],check=True)
                    pulled.add(key)
            if status['phase']=='complete':break
        unit=ssh('systemctl --user show '+UNIT+' -p ActiveState -p Result')
        if 'ActiveState=failed' in unit:raise RuntimeError('Supplementary timing service failed: '+unit)
        time.sleep(8)
    subprocess.run(['rsync','-a',f'wrs-a6000:{ROUT}/',str(OUT)+'/'],check=True)
    phase('fresh_measurements_complete_pending_statistical_review',tasks=ready['unique_tasks'])
    save(OUT/'SYNC_COMPLETE.json',dict(timing_complete_sha256=sha(OUT/'TIMING_COMPLETE.json'),
        accepted_tasks=len(list((OUT/'accepted').glob('*.json'))),finished_at=time.time()))

if __name__=='__main__':
    try:main()
    except Exception as exc:
        save(OUT/'ORCHESTRATION_FAILED.json',dict(error=repr(exc),time=time.time()))
        phase('failed_requires_inspection',error=repr(exc));raise
