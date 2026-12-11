"""Derive a new experiment campaign, preserving all original task/seed/budget choices."""
from pathlib import Path
from copy import deepcopy
import json
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
PARENT = PROJECT / 'ral_v2/analytic_branch_v4_20261124'
TRAIN = PROJECT / 'ral_v2/ebm_g20_100ktrain_20ktest_20261126'
sys.path.insert(0, str(PROJECT))
from new_experiment.ral_v2.analytic_rerun.common import read, save, sha, digest
from new_experiment.ral_v2.analytic_rerun.scheduler import job_fingerprint
from reuse import import_result, reusable

def copy_file(source, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, dest)

def main():
    assert not (ROOT / 'manifest.json').exists(), 'Already initialized; do not overwrite a running campaign'
    assert read(TRAIN / 'completion_verification.json')['passed']
    parent = read(PARENT / 'manifest.json'); jobs = read(PARENT / 'jobs.json')
    # Relabeling and training have finished and must not be re-executed here.
    removed = {k for k,j in jobs.items() if j['stage'] in ('labels', 'dataset', 'audit')}
    jobs = {k:deepcopy(j) for k,j in jobs.items() if k not in removed}
    for job in jobs.values():
        job['deps'] = [] if job['stage'] in ('freeze', 'train') else [d for d in job['deps'] if d not in removed]
    for name in ('inputs', 'configs', 'data', 'score_input_repairs'):
        subprocess.run(['cp', '-a', '--reflink=auto', str(PARENT / name), str(ROOT / name)], check=True)
    # Start with no legacy merged results, model checkpoints, or optimizer caches.
    for oid in parent['objects']:
        for name in ('results', 'cache', 'models'):
            shutil.rmtree(ROOT / 'data' / oid / name, ignore_errors=True)
    for source in PARENT.glob('*.py'):
        copy_file(source, ROOT / source.name)
    for name in ('hosts.json','deadline_policy.json','runtime_control.json','downstream_wall_amendment.json',
                 'timing_sampling_amendment.json','historical_ranking_metadata.json','data_repair_protocol.json'):
        copy_file(PARENT / name, ROOT / name)
    launcher = ROOT / 'worker_launcher.py'
    text = launcher.read_text().replace("    job = read(root/request)['job']", "    job = read(root/request)['job']\n    from model_binding import install as install_model_binding\n    install_model_binding(root, job)")
    launcher.write_text(text)
    # Guarded runtime binding uses actual trained bytes, not an alias to mutable old models.
    summary = read(TRAIN / 'summary.json')
    binding = {'version':'new_ebm_g20_100k80_v1', 'parent_manifest_hash':parent['manifest_hash'],
               'training_protocol_sha256':sha(TRAIN / 'protocol.json'), 'objects':{},
               'unchanged':['pose pairs','grasp IDs','optimizer seeds','CMA budgets','lambda=0.25',
                            'wall scene','graph oracle','planning limits','timing samples'],
               'all_models_new':True, 'epochs_completed_each':80}
    for oid in parent['objects']:
        binding['objects'][oid] = {}
        for variant in ('fa','go'):
            result = summary['models'][oid][variant]
            rel = f'data/{oid}/models/{variant}/checkpoints/best.pt'
            copy_file(TRAIN / rel, ROOT / rel)
            assert sha(ROOT / rel) == result['new']['checkpoint_sha256']
            binding['objects'][oid][variant] = {
                'checkpoint':rel,'sha256':sha(ROOT / rel), 'best_epoch':result['best_epoch'],
                'completed_epochs':80,'h_e':result['new']['h_e'],'t_e':result['new']['t_e']}
    save(ROOT / 'model_binding.json', binding)
    save(ROOT / 'jobs.json', jobs)
    manifest = deepcopy(parent); manifest.pop('manifest_hash')
    manifest['campaign'] = 'new_ebm_g20_100k80_20261126'
    manifest['jobs_hash'] = digest(jobs)
    manifest['parent_manifest_hash'] = parent['manifest_hash']
    manifest['model_binding_sha256'] = sha(ROOT / 'model_binding.json')
    manifest['datasets_role'] = 'Historical relabeling provenance only; all actual training is imported from training_campaign'
    manifest['training_campaign'] = {'path':str(TRAIN.relative_to(PROJECT)),
        'protocol_sha256':sha(TRAIN / 'protocol.json'),'summary_sha256':sha(TRAIN / 'summary.json'),
        'train':100000,'val':10000,'cal':10000,'test':20000,'epochs':80,'grasps':20}
    # Save all old rank oracle rows separately, then rerun learned scoring only.
    for key, job in jobs.items():
        if job['stage']=='ranking':
            copy_file(PARENT / job['output'] / 'rows.json', ROOT / 'baseline_rankings' / (key+'.json'))
    frozen = manifest['frozen_files']
    for name in ('model_binding.json','worker_launcher.py','model_binding.py','reuse.py','run.py',
                 'deadline_protocol.py','timing_sampling.py','wall_scene.py','native_memory_policy.py',
                 'verification_heap.py','bounded_worker.py','isolated_provenance.py'):
        frozen[name] = sha(ROOT / name)
    for variants in binding['objects'].values():
        for record in variants.values():frozen[record['checkpoint']] = record['sha256']
    for path in (ROOT / 'baseline_rankings').glob('*.json'):frozen[str(path.relative_to(ROOT))] = sha(path)
    manifest['manifest_hash'] = digest(manifest)
    save(ROOT / 'manifest.json', manifest)
    for path in (ROOT / 'score_input_repairs').glob('*/migration.json'):
        d=read(path);d['parent_manifest_hash']=d['manifest_hash'];d['manifest_hash']=manifest['manifest_hash'];save(path,d)
    save(ROOT / 'repair_first_gate.json', {'enabled':False,'reason':'All fourteen new models verified and bound'})
    save(ROOT / 'runtime_control.json', {'automatic_stop_enabled':False,'reason':'User cancelled automatic stopping'})
    resources=read(PARENT / 'parallel_resources.json')
    resources['local'].update(surrogate_limit=1,surrogate_memory_gb=12)
    resources['a6000'].update(surrogate_limit=2,surrogate_memory_gb=12)
    for name in resources:resources[name]['python']=str(Path(read(ROOT/'hosts.json')[name]['project']) / ROOT.relative_to(PROJECT) / 'bounded_worker.py')
    save(ROOT / 'parallel_resources.json', resources)
    done={}; imports=[]
    while True:
        changed=False
        for key,job in jobs.items():
            if key in done or not all(d in done for d in job['deps']):continue
            fp=job_fingerprint(manifest,job,{d:done[d]['result_hash'] for d in job['deps']})
            source=None
            if job['stage']=='train':source=TRAIN / job['output'] / 'done.json'
            elif job['stage']!='freeze' and not reusable(job):continue
            if job['stage']=='score_select':
                # Only existing all-wall results qualify; first-five wall reruns are not yet complete.
                if job['args']['object_id'] not in ('big_box','long_bench'):continue
            result=import_result(ROOT,PARENT,job,fp,source=source,model_import=job['stage']=='train')
            if result:
                done[key]=result;imports.append(key);changed=True
        if not changed:break
    # The train imports copied their original exports; check bindings again after copying.
    from model_binding import validate
    validate(ROOT)
    save(ROOT / 'initialization.json', {'created_at':time.time(),'imported_jobs':imports,
        'pending_jobs':len(jobs)-len(done),'total_jobs':len(jobs),'new_models':14,
        'old_model_dependent_results_imported':False,'parent_root':str(PARENT)})
    print('INITIALIZED',len(done),'imports;',len(jobs)-len(done),'pending',flush=True)

if __name__=='__main__':main()
