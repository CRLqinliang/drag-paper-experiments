"""Compare and publish accepted resource rechecks without changing raw results."""
from pathlib import Path
from collections import defaultdict
import hashlib
import importlib.util
import json
import math
import sys

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
ROOT = PROJECT/'ral_v2/analytic_g20_100k80_20261126'
RECHECK = ROOT/'resource_recheck_20261128'
OUT = PROJECT/'paper/updates/20261128_recheck_final'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    def convert(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(type(x))
    path.write_text(json.dumps(value,indent=2,default=convert)+'\n')


def load_plotter():
    spec=importlib.util.spec_from_file_location('original_fig7_plot',PROJECT/'paper/imgs_program/task_time_c.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    protocol=read(RECHECK/'protocol_v3.json')
    completion=read(RECHECK/'COMPLETE.json')
    local=read(RECHECK/'LOCAL_VERIFIED.json')
    assert local['jobs']==23 and local['all_exports_and_clean_resource_audits_verified']
    assert completion['protocol_sha256']==local['protocol_sha256']==sha(RECHECK/'protocol_v3.json')
    assert set(completion['jobs'])=={s['id'] for s in protocol['jobs']}
    manifest=read(ROOT/'manifest.json')
    assert sha(ROOT/'manifest.json')==protocol['parent_manifest_sha256']
    assert sha(ROOT/'model_binding.json')==protocol['model_binding_sha256']
    effective,verified_files={},{}
    for spec in protocol['jobs']:
        job=spec['id'];ticket_path=RECHECK/'accepted'/f'{job}.json'
        assert sha(ticket_path)==completion['accepted'][ticket_path.name]
        ticket=read(ticket_path);base=ROOT/ticket['output']
        assert ticket['clean'] and ticket['protocol_sha256']==sha(RECHECK/'protocol_v3.json')
        assert sha(base/'study_done.json')==ticket['study_done_sha256']
        assert sha(base/'resource_audit.json')==ticket['resource_audit_sha256']
        audit=read(base/'resource_audit.json')
        assert audit['clean'] and not audit['dirty_samples'] and audit['returncode']==0
        done=read(base/'study_done.json')
        assert done['model_binding_sha256']==protocol['model_binding_sha256']
        assert done['original_done_sha256']==spec['original_done_sha256']
        assert sha(ROOT/spec['original_job']['output']/'done.json')==spec['original_done_sha256']
        for rel,expected in done['exports'].items():
            if rel not in verified_files:
                assert sha(ROOT/rel)==expected,rel
                verified_files[rel]=expected
        comparison=read(base/'input_comparison.json')
        assert comparison['identities_match']
        if spec['original_job']['stage']=='timing':
            assert comparison['all_prefix_selected_ids_and_graph_outcomes_match']
            assert comparison['both_methods_fresh'] and not comparison['hgdp_timing_reused']
        else:
            assert comparison['selected_geometries_and_graph_counts_match']
        effective[job]=base

    def source(job,name):
        base=effective.get(job,ROOT/'artifacts'/job)
        if job not in effective:
            assert sha(base/name)==read(base/'done.json')['exports'][str((base/name).relative_to(ROOT))]
        return read(base/name)

    sampling=read(ROOT/'timing_sampling_amendment.json')
    timing_old,timing_new,curve_by,clock={}, {}, {}, {}
    for oid in manifest['objects']:
        for kind in ('refinement','repair'):
            job=f'timing_{oid}_{kind}'
            old=read(ROOT/'artifacts'/job/'timing_rows.json')
            fresh=source(job,'timing_rows.json')
            index={(r['original_task_id'],r['seed'],r['method']):r for r in fresh}
            oldindex={(r['original_task_id'],r['seed'],r['method']):r for r in old}
            assert len(index)==len(fresh) and set(index)==set(oldindex)
            keys=[(s['task_id'],s['seed'],s['method']) for s in sampling['records'][oid][kind]]
            assert len(keys)==60
            for method,ks in [('cma_j_esdp',[10]),('cma_hard',[10,30,60,110])]:
                matched=[k for k in keys if k[2]==method]
                for k in ks:
                    label=f'{oid}:{kind}:{method}:{k}'
                    timing_old[label]=float(np.mean([oldindex[x]['ks_runtime'][str(k)] for x in matched]))
                    timing_new[label]=float(np.mean([index[x]['ks_runtime'][str(k)] for x in matched]))
            if kind=='refinement':
                clock[oid]={(r['task_id'],r['seed']):r for r in fresh if r['method']=='cma_j_esdp'}
                trials=[index[k] for k in keys if k[2]=='cma_j_esdp']
                assert len(trials)==30
                curve_by[oid]=[float(np.mean([r['ks_runtime'][str(k)] for r in trials])) for k in [1,3,5,10]]

    jobs=read(ROOT/'jobs.json')
    old_rows,new_rows,planning_changes=[],[],[]
    for job,definition in jobs.items():
        if definition['stage']!='fig7':
            continue
        old=read(ROOT/definition['output']/'rows.json')
        fresh=source(job,'rows.json')
        oldindex={(r['task_id'],r['seed']):r for r in old}
        assert len(fresh)==15 and {(r['task_id'],r['seed']) for r in fresh}==set(oldindex)
        for raw in fresh:
            row=dict(raw);oid=row['object_id'];identity=(row['task_id'],row['seed']);previous=oldindex[identity]
            assert row.get('skip')==previous.get('skip')
            if not row.get('skip'):
                for field in ('selected_id','selected_c','tau0_c','ks'):
                    assert row[field]==previous[field]
                t=clock[oid][identity]
                assert t['ks_selected_id']['3']==row['selected_id']
                # Include the clean K3 timing also for reused planning groups.
                row['t_opt']=t['ks_runtime']['3']
                row['optimization_preverification_s']=t['proposal_s']
                assert row['t_opt']>=row['optimization_preverification_s']>=0
            old_rows.append(previous)
            new_rows.append(row)
    assert len(new_rows)==1260
    assert len({(r['object_id'],r['task_id'],r['seed']) for r in new_rows})==1260
    assert sum(not r.get('skip') for r in new_rows)==1254
    from new_experiment.ral_v2.analytic_rerun.protocol import fig7_rates
    for previous,row in zip(old_rows,new_rows):
        if not row.get('skip') and fig7_rates(previous)!=fig7_rates(row):
            planning_changes.append(dict(object_id=row['object_id'],task_id=row['task_id'],seed=row['seed'],
                                         old_rates=fig7_rates(previous),new_rates=fig7_rates(row)))
    def by_object(rows):
        return {oid:np.mean([fig7_rates(r) for r in rows if r['object_id']==oid and not r.get('skip')],axis=0).tolist()
                for oid in manifest['objects']}
    old_success,new_success=by_object(old_rows),by_object(new_rows)
    timing_comparison={job:{'old':{k:v for k,v in timing_old.items() if k.startswith(job.removeprefix('timing_').replace('_refinement',':refinement').replace('_repair',':repair')+':')},
                            'new':{k:v for k,v in timing_new.items() if k.startswith(job.removeprefix('timing_').replace('_refinement',':refinement').replace('_repair',':repair')+':')}}
                       for job in effective if job.startswith('timing_')}
    # Retain the original Fig.7 aggregation and bar definitions.
    jsonl=OUT/'fig7_effective_rows.jsonl'
    jsonl.write_text(''.join(json.dumps(r)+'\n' for r in new_rows))
    plot=load_plotter();plot.DATA_C=jsonl
    bars=plot._bar_stats();outcomes=plot._outcome_stats()
    assert outcomes['n_trial']==1254
    assert np.isclose(outcomes['selected']['mean'],np.mean(list(new_success.values()),axis=0)[1])
    assert np.isclose(outcomes['star']['mean'],np.mean(list(new_success.values()),axis=0)[2])
    ready=read(PROJECT/'paper/updates/20261128_ready_results/figure_data.json')
    rates={'dec':ready['figure7'][0],'r0':ready['figure7'][1]}
    times=np.array(list(curve_by.values()))
    topt=dict(mean=times.mean(0).tolist(),lo=times.min(0).tolist(),hi=times.max(0).tolist())
    report=dict(jobs=23,verified_export_files=len(verified_files),resource_audits_clean=True,
                original_files_preserved=True,all_inputs_and_selected_geometries_unchanged=True,
                planning_outcome_changes=planning_changes,planning_outcome_changed_trials=len(planning_changes),
                fig7_original_trials=1260,fig7_retained_trials=1254,
                fig7_success_old=old_success,fig7_success_new=new_success,
                fig7_success_mean_old=np.mean(list(old_success.values()),axis=0),
                fig7_success_mean_new=np.mean(list(new_success.values()),axis=0),
                timing_comparison=timing_comparison,fig7_topt_vs_ks=topt,fig7_time_by_object=curve_by,
                fig7_outcomes=outcomes,fig7_bars={f'{a}-{b}':v for (a,b),v in bars.items()},
                protocol_sha256=sha(RECHECK/'protocol_v3.json'),script_sha256=sha(Path(__file__)))
    save(OUT/'comparison.json',report)
    print(json.dumps({k:v for k,v in report.items() if k in ['jobs','verified_export_files','planning_outcome_changed_trials','fig7_success_mean_old','fig7_success_mean_new','fig7_topt_vs_ks']},default=lambda x:x.tolist(),indent=2))

    # Original physical geometry: top row of three panels plus bottom two.
    import matplotlib.pyplot as plt
    plot._style()
    fig=plt.figure(figsize=(plot.PAGE_W/72,plot.TOP_H/72))
    gs=fig.add_gridspec(1,3,wspace=.48,left=.09,right=.985,top=.90,bottom=.36)
    time_limit=max(2,math.ceil(max(topt['hi'])/2)*2)
    for i,(d,label,title,ylim,ticks) in enumerate([
        (rates['dec'],r'$R_{\mathrm{dec}}$','(a)',(0,1),[0,.5,1]),
        (rates['r0'],r'$R_0$','(b)',(0,1),[0,.5,1]),
        (topt,r'$T_{\mathrm{opt}}$ (s)','(c)',(0,time_limit),[0,time_limit/2,time_limit])]):
        ax=fig.add_subplot(gs[0,i]);plot._line(ax,np.array([1,3,5,10]),d,label,title,ylim,ticks)
        ax.axvline(3,ls='--',color='.55',lw=.6)
    top=OUT/'fig7_top.pdf';fig.savefig(top,facecolor='white',edgecolor='none');plt.close(fig)
    bottom=plot._bottom_panel(bars,outcomes)
    plot.OUT=PROJECT/'paper/imgs/task_time_rechecked_20261128.pdf'
    plot._compose(top,bottom)
    print('Fig7 time groups:',[(k,v['n_obj'],v['n_trial'],(v['mean'][0]+v['mean'][1]),sum(v['mean'][2:])) for k,v in bars.items()])


if __name__=='__main__':
    main()
