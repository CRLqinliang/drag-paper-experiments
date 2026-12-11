"""Pull the authorized SSH repair and validate it locally without running experiments."""
from pathlib import Path
import json
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parents[1]
sys.path.insert(0,str(PROJECT))
from new_experiment.ral_v2.analytic_rerun.common import read,save,sha,locked
from new_experiment.ral_v2.analytic_rerun.scheduler import transfer,remote_root,valid_done
from repair_score_inputs import allocate,qualified
import run_v3

def main():
    host=read(ROOT/'hosts.json')['a6000'];remote=remote_root(ROOT,host)
    rel='score_wall_repairs/pitcher_v1'
    pulled_ready=False
    with locked(ROOT/'pitcher_wall_sync.lock',blocking=False):
        while True:
            cmd=['ssh',host['ssh'],'cat '+str(remote/rel/'ACTIVATED.json')]
            result=subprocess.run(cmd,text=True,capture_output=True)
            if result.returncode==0 and not pulled_ready:
                # Do not pull partially generated pools before atomic activation.
                out=ROOT/rel;out.mkdir(parents=True,exist_ok=True)
                subprocess.run(['rsync','-a','--protect-args',host['ssh']+':'+str(remote/rel)+'/',str(out)+'/'],check=True)
                transfer(host,remote,ROOT,['score_input_repairs/pitcher/source.json',
                    'score_input_repairs/pitcher/migration.json'],pull=True)
                for path,h in read(out/'mask_hashes.json').items():assert sha(ROOT/path)==h
                source=read(ROOT/'score_input_repairs/pitcher/source.json')
                generated=read(ROOT/'score_input_repairs/pitcher/accepted.json')
                tasks,mapping,missing=allocate(source['original'],source['scored'],source['reserves']+generated)
                assert not missing and len(tasks)==30 and len({t['task_id'] for t in tasks})==30
                assert len(mapping)==16 and all(qualified(t) for t in tasks)
                migration=read(ROOT/'score_input_repairs/pitcher/migration.json')
                assert mapping==migration['replacements'] and sha(ROOT/'score_input_repairs/pitcher/source.json')==migration['source_sha256']
                save(ROOT/'pitcher_wall_repair_sync.json',{'phase':'data_validated_locally','tasks':30,
                    'retained':14,'replaced':16,'updated_at':time.time(),'migration_sha256':sha(ROOT/'score_input_repairs/pitcher/migration.json')})
                pulled_ready=True
                print('DATA VERIFIED locally, 30 tasks with 16 replacements',flush=True)
            result=subprocess.run(['ssh',host['ssh'],'cat '+str(remote/rel/'COMPLETE.json')],text=True,capture_output=True)
            if result.returncode==0:
                transfer(host,remote,ROOT,[rel+'/COMPLETE.json'],pull=True)
                raw=subprocess.check_output(['ssh',host['ssh'],'cat '+str(remote/'artifacts/score_select_pitcher/done.json')],text=True)
                done=json.loads(raw)
                transfer(host,remote,ROOT,[*done['exports'],'artifacts/score_select_pitcher/done.json'],pull=True)
                for path,h in done['exports'].items():assert sha(ROOT/path)==h
                cohort=read(ROOT/'artifacts/score_select_pitcher/cohort.json');assert cohort['n_tasks']==30
                save(ROOT/'pitcher_wall_repair_sync.json',{'phase':'complete','completed_at':time.time(),
                    'tasks':30,'retained':14,'replaced':16,'result_hash':done['result_hash'],
                    'all_exports_verified':True,'coordinator_note':'Existing v3 failed set requires a safe later resume to collect this valid result; do not alter status.json or restart active tasks.'})
                print('COMPLETE repair, downstream comparison and local export verification',flush=True)
                return
            time.sleep(30)

if __name__=='__main__':main()
