"""Exact completeness gates and publication-independent result tables."""
from __future__ import annotations

import math
import numpy as np

from .common import METHODS, digest, read, rows, save
from .studies import prefix_success
from .protocol import fig7_rates, sensitivity_reporting, score_means


def rate_metrics(rs, a0):
    if not rs:
        raise ValueError('Empty comparison cell')
    return {'n':len(rs), 'R_pass':float(np.mean([r['final_hard_pass'] for r in rs])),
            'R0':float(np.mean([r['final_c_star']==0 for r in rs])),
            'R_dec':float(np.mean([r['final_c_star']<r['initial_c_star'] for r in rs])),
            'R0_A0':float(np.mean([r['final_c_star']==0 for r in rs if r['task_id'] in a0]))}


def paired_bootstrap(by_object, n=5000):
    rng=np.random.default_rng(20261123)
    effects=[];point=[]
    for oid, values in by_object.items():
        a=np.asarray(values,float)
        if a.ndim!=2 or a.shape[1]!=2 or not len(a):
            raise ValueError(f'Invalid paired task records for {oid}')
        diff=a[:,0]-a[:,1]
        point.append(diff.mean())
        effects.append(diff[rng.integers(0,len(diff),(n,len(diff)))].mean(axis=1))
    boot=np.mean(effects,axis=0)
    return {'difference':float(np.mean(point)),'ci95':np.quantile(boot,[.025,.975]).tolist(),
            'resamples':n,'unit':'task within object, random draws averaged within task'}


def summary(root,m,args,out):
    from new_experiment.ral_v2.refinement_run import _curve_vs_b, _curve_vs_h
    allmetrics={};ranking={};curves={};downstream={};paired={};score={};times={};fig7={}
    for oid in m['objects']:
        cohorts=read(root/'data'/oid/'paired_cohorts.json')
        audit=rows(root/'data'/oid/'paired_audit_v1/tasks.jsonl')
        a0={r['task_id'] for r in audit if r['g20_witness_stratum']=='c0'}
        allmetrics[oid]={};curves[oid]={}
        for kind in ('refinement','repair'):
            base=root/'data'/oid/'results'/f"RAL_paired_{m['campaign']}_G20_{kind}"
            rr=rows(base/'trials.jsonl')
            expected={(tid,method,seed) for tid in cohorts[kind+'_test'] for method in METHODS for seed in (0,1,2)}
            actual={(r['task_id'],r['method'],r['seed']) for r in rr}
            if actual!=expected or len(rr)!=len(expected):
                raise RuntimeError(f'{oid}:{kind}: missing, duplicate, or unexpected optimization trials')
            allmetrics[oid][kind]={method:rate_metrics([r for r in rr if r['method']==method],a0) for method in METHODS}
            curves[oid][kind]=[]
            for row in rr:
                if row['method'] not in ('cma_j_esdp','cma_hard'):continue
                b=read(base/row['candidate_json'])
                vs=b.get('verified_anytime') or b['verified']
                curves[oid][kind].append({'task_id':row['task_id'],'seed':row['seed'],'method':row['method'],
                    'shortlist_curve':_curve_vs_h(lambda h:vs[:1+h],row['initial_c_star'],row['initial_j_shgdp'],
                            hs=(1,3,5,10,30,60,110) if row['method']=='cma_j_esdp' else (10,30,60,110)),
                    'deformation_curve':_curve_vs_b(vs,row['initial_c_star'],row['initial_j_shgdp']),
                    'initial_c_star':row['initial_c_star'],'A0':row['task_id'] in a0})
        rank=[read(p) for p in sorted((root/'artifacts').glob(f'rank_{oid}_*/metrics.json'))]
        if len(rank)!=len(m['ranking'][oid]):raise RuntimeError('Incomplete ranking test')
        ranking[oid]={}
        for method in ('j_pos','j_esdp_without_beta','j_best','j_esdp'):
            vals=[r['scores'][method]['rank_vs_j_shgdp']['spearman'] for r in rank]
            ranking[oid][method]={'spearman':float(np.nanmean(vals)),'groups':len(vals),
                                  'finite_groups':int(np.isfinite(vals).sum())}
        ds=read(root/f'artifacts/downstream_{oid}/rows.json')
        if len(ds)!=40:raise RuntimeError('Incomplete downstream cohort')
        def outcome(row,name,budget=50):
            key=row['assignments'].get(name)
            return False if key is None else prefix_success(row['outcomes'][key],budget)
        downstream[oid]={name:float(np.mean([outcome(r,name) for r in ds]))
                         for name in ('fixed_mode','path_only','hybrid')}
        paired[oid]=[[float(outcome(r,'min_j')),np.mean([outcome(r,f'random_{i}') for i in range(3)])] for r in ds]
        ss=read(root/f'artifacts/score_select_{oid}/rows.json')
        cohort=read(root/f'artifacts/score_select_{oid}/cohort.json')
        if cohort['n_tasks']!=30:raise RuntimeError('Incomplete score-selection cohort')
        score[oid]=score_means(ss,cohort['task_ids'])
        times[oid]={kind:read(root/f'artifacts/timing_{oid}_{kind}/timing_rows.json')
                    for kind in ('refinement','repair')}
        f7=[r for p in sorted((root/'artifacts').glob(f'fig7_{oid}_*/rows.json')) for r in read(p)]
        if len(f7)!=180 or len({(r['task_id'],r['seed']) for r in f7})!=180:
            raise RuntimeError('Incomplete Fig.7 cohort')
        usable=[r for r in f7 if not r.get('skip')]
        if not usable:raise RuntimeError('No usable Fig.7 trials')
        rates=[fig7_rates(r) for r in usable]
        fig7[oid]=dict(zip(('tau0','selected','with_fallback','successful_fallback'),np.mean(rates,axis=0).tolist()))
        fig7[oid].update(n_original=len(f7),n_retained=len(usable),
            excluded=[{'task_id':r['task_id'],'seed':r['seed'],'reason':r['skip']} for r in f7 if r.get('skip')])
    result={'complete':True,'manifest_hash':m['manifest_hash'],'optimization':allmetrics,
        'ranking':ranking,'score_selection':score,'downstream_policies':downstream,
        'shortlist_paired':paired_bootstrap(paired),'timing_protocol':m['timing'],
        'timing_platform':read(root/'hosts.json')[m['timing']['host']],
        'fig7_success':fig7,
        'illustration_provenance':m.get('illustrations',{}).get('provenance')}
    if m.get('sensitivity'):
        sr=[r for p in sorted((root/'artifacts').glob('sensitivity_*/rows.json')) for r in read(p)]
        if len(sr)!=750:raise RuntimeError('Fig.9 requires all 30 x 25 evaluations')
        save(out/'sensitivity_rows.json',sr)
        denominator=sensitivity_reporting(sr,m['sensitivity'])
        panel_a=[r for r in sr if r['task_id'] in denominator['task_ids']]
        save(out/'sensitivity_panel_a_rows.json',panel_a)
        save(out/'sensitivity_denominators.json',denominator)
        save(out/'sensitivity_all30_rows.json',sr)
    if m.get('illustrations'):
        save(out/'illustration_rows.json',read(root/'artifacts/illustrations/rows.json'))
    save(out/'results.json',result);save(out/'curves.json',curves);save(out/'timing_rows.json',times)
    lines=['Object,kind,method,n,R_pass,R0,R_dec,R0_A0']
    for oid,ks in allmetrics.items():
        for kind,ms in ks.items():
            for method,values in ms.items():
                lines.append(','.join(map(str,[oid,kind,method,*values.values()])))
    (out/'optimization.csv').write_text('\n'.join(lines)+'\n')
    # A compact table fragment can be reviewed before replacing manuscript cells.
    tex=[];fulltex=[]
    for oid in m['objects']:
        vals=[ranking[oid][x]['spearman'] for x in ('j_pos','j_esdp_without_beta','j_best','j_esdp')]
        for kind,metric in [('repair','R_pass'),('refinement','R0')]:
            vals.extend(allmetrics[oid][kind][x][metric] for x in METHODS[:4])
        tex.append(oid+' & '+' & '.join(f'{v:.3f}' for v in vals)+r' \\')
        extra=[]
        for method in ('cma_j_esdp','random_hgdp'):
            for kind,first in (('repair','R_pass'),('refinement','R_dec')):
                extra.extend([allmetrics[oid][kind][method][first],allmetrics[oid][kind][method]['R0_A0']])
        fulltex.append(oid+' & '+' & '.join(f'{v:.3f}' for v in vals+extra)+r' \\')
    (out/'table_I_abc.tex').write_text('\n'.join(tex)+'\n')
    (out/'table_I.tex').write_text('\n'.join(fulltex)+'\n')
    plot_preview(result,out)
    return []


def plot_preview(result,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    objects=list(result['optimization'])
    fig,axes=plt.subplots(1,3,figsize=(12,3.4),layout='constrained')
    x=np.arange(len(objects));width=.19
    for i,method in enumerate(METHODS[:4]):
        for ax,kind,metric in [(axes[0],'repair','R_pass'),(axes[1],'refinement','R0')]:
            ax.bar(x+(i-1.5)*width,[result['optimization'][o][kind][method][metric] for o in objects],
                   width,label=method.removeprefix('cma_'))
    for i,name in enumerate(('fixed_mode','path_only','hybrid')):
        axes[2].bar(x+(i-1)*.24,[result['downstream_policies'][o][name] for o in objects],.24,label=name)
    for ax,title in zip(axes,('Repair','Zero-release refinement','Downstream success')):
        ax.set(title=title,ylim=(0,1));ax.set_xticks(x,[o.replace('big_screwer','Pentagon') for o in objects],rotation=35,ha='right')
        ax.legend(fontsize=6)
    fig.savefig(out/'result_preview.png',dpi=180);plt.close(fig)
