"""Audit the completed fixed-pool alpha sweep and render standalone curves."""
from pathlib import Path
import csv
import json
import math
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import run as study
from new_experiment.ral_v2.analytic_rerun.common import read,save,sha

ROOT=Path(__file__).resolve().parent
KEYS=('rho_j','ap','s10','g10','z10')
LABELS={'bottle':'Bottle','bunny':'Bunny','big_screwer':'Big screwer','mug':'Mug',
    'pitcher':'Pitcher','long_bench':'Long bench','big_box':'Big box'}


def finite_mean(a,axis=0):
    a=np.asarray(a,float);counts=np.isfinite(a).sum(axis=axis)
    result=np.full(np.shape(counts),np.nan,dtype=float)
    np.divide(np.nansum(a,axis=axis),counts,out=result,where=counts>0)
    return result


def main():
    p=study.protocol();study.status('reporting',n_tasks=p['n_tasks'])
    per_task=[];error=[];independent=[];all_hashes={};geometries=0
    for x in p['tasks']:
        job=x['job_id']
        for stage in ('geometry','energy','scores'):
            out=ROOT/stage/job
            assert study.marker_valid(out,stage,x)
            for rel,h in read(out/'done.json')['exports'].items():all_hashes[str((out/rel).relative_to(ROOT))]=h
        assert sha(ROOT/x['hard_labels'])==x['hard_labels_sha256']
        assert sha(Path(x['source_rows']))==x['hard_labels_sha256']
        assert sha(Path(x['source_rows']).parent/'done.json')==x['source_done_sha256']
        assert sha(Path(x['source_rows']).parent/'new_ebm_audit.json')==x['source_audit_sha256']
        model=read(ROOT/'energy'/job/'model_audit.json');expected=p['model_binding']['objects'][x['object_id']]['fa']
        assert model['checkpoint_sha256']==expected['sha256']==sha(Path(model['checkpoint']))
        assert model['h_e']==expected['h_e'] and model['t_e']==expected['t_e']
        assert model['model_binding_sha256']==p['model_binding_sha256']
        v=read(ROOT/'scores'/job/'verification.json')
        assert v['energy_done_sha256']==sha(ROOT/'energy'/job/'done.json')
        assert v['geometry_done_sha256']==sha(ROOT/'geometry'/job/'done.json')
        error.append(v['alpha32_max_error']);independent.append(v['independent_dp_max_error'])
        r=read(ROOT/'scores'/job/'metrics.json')
        assert [a['alpha_e'] for a in r['by_alpha']]==p['alphas']
        assert len(x['task']['candidate_hashes'])==31
        per_task.append(r);geometries+=31
    assert len(per_task)==261 and geometries==8091
    summary={'protocol_sha256':sha(ROOT/'protocol.json'),'n_tasks':261,'n_candidates':8091,'n_scores':56637,
        'alphas':p['alphas'],'objects':{},'macro':{},
        'interpretation':'Fixed-candidate ranking and retrieval only. S10 is graph-valid candidate retrieval, not full planning or new CMA success.',
        'G10_denominator':'Conditional on a finite hard-valid Top10 candidate; n_g10 and S10 are always reported.'}
    by_oid={o:[r for r in per_task if r['object_id']==o] for o in p['objects']}
    summary['oracle_pool_ceilings']={o:{
        's10':float(np.mean([r['by_alpha'][0]['n_hard_valid']>0 for r in rs])),
        'z10':float(np.mean([r['by_alpha'][0]['n_c0_available']>0 for r in rs]))}
        for o,rs in by_oid.items()}
    summary['oracle_macro_ceilings']={k:float(np.mean([d[k] for d in summary['oracle_pool_ceilings'].values()])) for k in ('s10','z10')}
    rng=np.random.default_rng(20261127)
    boot={k:[] for k in KEYS}
    for oid,rs in by_oid.items():
        n=len(rs);indices=rng.integers(0,n,size=(5000,n));summary['objects'][oid]={'n_tasks':n,'by_alpha':[]}
        mats={k:np.asarray([[r['by_alpha'][j][k] for j in range(7)] for r in rs],float) for k in KEYS}
        for k,mat in mats.items():boot[k].append(finite_mean(mat[indices],axis=1))
        for j,alpha in enumerate(p['alphas']):
            row={'alpha_e':alpha,'n_tasks':n}
            for k,mat in mats.items():row[k]=float(finite_mean(mat[:,j]));row['n_'+k]=int(np.isfinite(mat[:,j]).sum())
            summary['objects'][oid]['by_alpha'].append(row)
    for j,alpha in enumerate(p['alphas']):
        row={'alpha_e':alpha,'objects':7}
        for k in KEYS:
            row[k]=float(np.mean([summary['objects'][o]['by_alpha'][j][k] for o in p['objects']]))
            b=np.asarray(boot[k])[:,:,j]
            keep=np.isfinite(b).all(axis=0);macro=b[:,keep].mean(axis=0)
            row[k+'_ci95']=np.quantile(macro,[.025,.975]).tolist()
            row[k+'_bootstrap_valid']=int(keep.sum())
            row['n_'+k]=sum(summary['objects'][o]['by_alpha'][j]['n_'+k] for o in p['objects'])
        summary['macro'][str(alpha)]=row
    save(ROOT/'per_task.json',per_task);save(ROOT/'summary.json',summary)
    with (ROOT/'summary.csv').open('w') as f:
        columns=['object','alpha_e','n_tasks',*KEYS,*['n_'+k for k in KEYS]]
        writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader()
        for oid,d in summary['objects'].items():
            for row in d['by_alpha']:writer.writerow({'object':oid,**row})
    verified=dict(verified_at=time.time(),n_tasks=261,n_candidates=8091,n_scores=56637,
        independent_alpha_dp_checks=261*7,all_alpha32_reference_checks=8091,
        alpha32_max_absolute_error=max(error),independent_dp_max_absolute_error=max(independent),
        export_hashes_verified=len(all_hashes),same_geometries_and_hard_labels_all_alphas=True,
        all_seven_new_FA_models_verified=True,no_hseq_offset=True,
        protocol_sha256=sha(ROOT/'protocol.json'),summary_sha256=sha(ROOT/'summary.json'),report_sha256=sha(Path(__file__)))
    save(ROOT/'VERIFIED.json',verified)
    for f in Path('/usr/share/fonts/truetype/msttcorefonts').glob('Times_New_Roman*.ttf'):font_manager.fontManager.addfont(str(f))
    plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman'],'mathtext.fontset':'stix',
        'font.size':10,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    alphas=np.array(p['alphas']);keys=('rho_j','ap','s10','g10')
    ylabel=(r'Spearman $\rho$ vs. $J_{\rm hgdp}$','Graph-valid AP',r'Top-10 graph-valid hit rate $S_{10}$',r'Best Top-10 $J_{\rm hgdp}$ (finite hits only)')
    fig,axes=plt.subplots(2,2,figsize=(8,5.3),layout='constrained')
    for ax,k,lab in zip(axes.flat,keys,ylabel):
        yy=np.array([summary['macro'][str(a)][k] for a in alphas]);ci=np.array([summary['macro'][str(a)][k+'_ci95'] for a in alphas])
        ax.fill_between(alphas,ci[:,0],ci[:,1],color='#3B6FA0',alpha=.18)
        ax.plot(alphas,yy,'-o',color='#3B6FA0',lw=1.4,ms=4)
        ax.axvline(32,color='.45',ls='--',lw=.9)
        if k=='s10':
            ax.axhline(summary['oracle_macro_ceilings']['s10'],color='.4',ls=':',lw=.9,label='Pool availability ceiling')
            ax.legend(loc='upper left',frameon=False,fontsize=8)
        ax.set(xscale='log',xlabel=r'$\alpha_e$',ylabel=lab)
        ax.set_xticks(alphas,[f'{a:g}' for a in alphas]);ax.grid(alpha=.25)
        if k in ('ap','s10'):ax.set_ylim(max(0,float(ci[:,0].min())-.04),min(1.02,float(ci[:,1].max())+.04))
    fig.suptitle('New EBM sensitivity on fixed candidate pools\nSeven-object means and paired task-bootstrap 95% intervals',fontsize=11)
    for ext in ('pdf','png'):fig.savefig(ROOT/f'alpha_e_sensitivity_new_ebm.{ext}',dpi=250,bbox_inches='tight')
    plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(8.5,5.7),layout='constrained')
    colors=['#3B6FA0','#C43C3C','#7F568E','#E1A100','#2E8B57','#8B4513','#111111']
    for ax,k,lab in zip(axes.flat,keys,ylabel):
        for oid,col in zip(p['objects'],colors):
            ax.plot(alphas,[r[k] for r in summary['objects'][oid]['by_alpha']],'-o',lw=1.1,ms=3,color=col,label=LABELS[oid])
        ax.axvline(32,color='.5',ls='--',lw=.8)
        ax.set(xscale='log',xlabel=r'$\alpha_e$',ylabel=lab);ax.set_xticks(alphas,[f'{a:g}' for a in alphas]);ax.grid(alpha=.2)
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='outside lower center',ncol=4,frameon=False,fontsize=9)
    fig.suptitle('New EBM sensitivity by object — identical fixed pools at every setting',fontsize=11)
    for ext in ('pdf','png'):fig.savefig(ROOT/f'alpha_e_sensitivity_per_object.{ext}',dpi=250,bbox_inches='tight')
    plt.close(fig)
    export_files=['protocol.json','summary.json','summary.csv','per_task.json','VERIFIED.json',
        'alpha_e_sensitivity_new_ebm.pdf','alpha_e_sensitivity_new_ebm.png','alpha_e_sensitivity_per_object.pdf','alpha_e_sensitivity_per_object.png']
    save(ROOT/'COMPLETE.json',dict(completed_at=time.time(),exports={f:sha(ROOT/f) for f in export_files},
        visual_review_pending=True,n_scores=56637,all_seven_objects_complete=True))
    study.status('complete',n_tasks=261,n_candidates=8091,n_scores=56637)
    print('COMPLETE',verified,flush=True)
    for alpha,row in summary['macro'].items():print(alpha,{k:row[k] for k in KEYS},flush=True)


if __name__=='__main__':main()
