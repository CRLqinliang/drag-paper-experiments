"""Restore the original Fig.6(e-n) shortlist-only deformation-budget analysis.

Read existing new-EBM trials. No optimization, inference or hard checks run.
The separate all-110 analysis is preserved in the preceding publication record.
"""
from pathlib import Path
import hashlib
import json
import math

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.transforms import Bbox
from pypdf import PdfReader
import numpy as np

from new_experiment.core.bspline import resample_once
from new_experiment.common.config import load_config
from new_experiment.common.pool_utils import make_repair_config

P=Path(__file__).resolve().parents[2]
R=P/'ral_v2/analytic_g20_100k80_20261126'
OUT=P/'paper/updates/20261128_fig6_fig7_setup_audit'
B=[0,.025,.05,.1,.2,.4,.8,1.6,3.2]
OBJECTS=['bottle','bunny','big_screwer','mug','pitcher','long_bench','big_box']
LABEL=dict(zip(OBJECTS,['Bt','Bn','Pg','Mg','Pt','Lb','Bx']))
COLORS=['#3A8FB7','#E1A100','#2E8B57','#D55E00','#7A68A6','#8B4513','#111111']


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def select(vs,budget):
    good=[c for c in vs if c['hard_pass'] and math.isfinite(c['c_star'])
          and math.isfinite(c['j_shgdp']) and c['j_dev']<=budget+1e-12]
    return min(good,key=lambda c:(c['c_star'],c['j_shgdp'],str(c['candidate_id']))) if good else None


def panel(ax):
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(length=2,width=.5,pad=1,labelsize=6)
    ax.grid(axis='y',color='.88',lw=.45)
    ax.set_axisbelow(True)


def savefig(fig,stem,old_name):
    # Keep the preceding assets' physical sizes while changing only the data.
    box=PdfReader(OUT/old_name).pages[0].mediabox
    width,height=float(box.width)/72,float(box.height)/72
    # Different selected trajectories can change tick-label extents. Fit the
    # axes inside the fixed page without scaling their fonts or cropping labels.
    for _ in range(8):
        fig.canvas.draw()
        content=fig.get_tightbbox(fig.canvas.get_renderer())
        if content.width<=width and content.height<=height:
            break
        fw,fh=fig.get_size_inches()
        fig.set_size_inches(fw*min(1,.99*width/content.width),
                            fh*min(1,.99*height/content.height))
    assert content.width<=width+.001 and content.height<=height+.001,(stem,content.width,content.height,width,height)
    bbox=Bbox.from_bounds((content.x0+content.x1-width)/2,(content.y0+content.y1-height)/2,width,height)
    for ext in ['pdf','png']:
        fig.savefig(P/f'paper/imgs/{stem}.{ext}',dpi=300,bbox_inches=bbox,pad_inches=0)
    plt.close(fig)


def main():
    manifest=read(R/'manifest.json')
    sources,curves,illustrative,counts={},{},{},{}
    for oid in OBJECTS:
        curves[oid]={}
        a0={r['task_id'] for r in map(json.loads,(R/f'data/{oid}/paired_audit_v1/tasks.jsonl').read_text().splitlines())
            if r['g20_witness_stratum']=='c0'}
        for kind in ['refinement','repair']:
            base=R/f'data/{oid}/results'/f"RAL_paired_{manifest['campaign']}_G20_{kind}"
            rs=[r for r in map(json.loads,(base/'trials.jsonl').read_text().splitlines()) if r['method']=='cma_j_esdp']
            assert len(rs)==180 and len({(r['task_id'],r['seed']) for r in rs})==180
            samples=[];changed=0
            for row in rs:
                path=base/row['candidate_json'];blob=read(path)
                sources[str(path.relative_to(R))]=sha(path)
                vs=blob['verified'];all_vs=blob['verified_anytime']
                assert len(vs)==11 and len(all_vs)==111
                all_index={c['candidate_id']:c for c in all_vs}
                for c in vs:
                    assert all_index[c['candidate_id']]['c_star']==c['c_star']
                    assert all_index[c['candidate_id']]['j_shgdp']==c['j_shgdp']
                ss=[select(vs,b) for b in B]
                cs=np.array([math.inf if s is None else s['c_star'] for s in ss])
                samples.append(dict(a0=row['task_id'] in a0,passed=np.isfinite(cs),
                                    dec=cs<row['initial_c_star'],zero=cs==0))
                all_pick=select(all_vs,B[-1]);new_pick=ss[-1]
                changed+=int((None if all_pick is None else all_pick['candidate_id'])!=
                             (None if new_pick is None else new_pick['candidate_id']))
                if row['seed']==0:
                    illustrative[oid,kind,row['task_id']]=(base,row,blob)
            assert sum(s['a0'] for s in samples)==90
            curves[oid][kind]=dict(passed=np.mean([s['passed'] for s in samples],axis=0).tolist(),
                dec=np.mean([s['dec'] for s in samples],axis=0).tolist(),
                zero_a0=np.mean([s['zero'] for s in samples if s['a0']],axis=0).tolist())
            counts[f'{oid}:{kind}']=dict(tasks=60,seeds=[0,1,2],runs=180,
                proposals_in_selection=10,initial_included=True,
                final_selected_id_changes_from_all110=changed)
    for font in Path('/usr/share/fonts/truetype/msttcorefonts').glob('Times_New_Roman*.ttf'):
        font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','Times'],
        'mathtext.fontset':'stix','font.size':7,'pdf.fonttype':42,'ps.fonttype':42,'axes.linewidth':.6})
    fig,axes=plt.subplots(1,4,figsize=(5.19,1.08))
    for ax,(kind,key,ylabel) in zip(axes,[('refinement','dec',r'$R_{\rm dec}$'),
        ('refinement','zero_a0',r'$R_0(\mathcal{A}_0)$'),('repair','passed',r'$R_{\rm pass}$'),
        ('repair','zero_a0',r'$R_0(\mathcal{A}_0)$')]):
        for oid,col in zip(OBJECTS,COLORS):
            ax.plot(range(len(B)),curves[oid][kind][key],'-o',color=col,lw=1,ms=2,label=LABEL[oid])
        ax.set(ylim=(0,1.03),ylabel=ylabel,xlabel=r'$B_{\rm def}$')
        ax.set_xticks([0,2,4,6,8],['0','.05','.2','.8','3.2']);ax.set_yticks([0,.5,1]);panel(ax)
    fig.subplots_adjust(left=.065,right=.995,bottom=.37,top=.85,wspace=.53)
    fig.text(.27,.98,'(e)-(f) Refinement',ha='center',va='top',fontsize=7)
    fig.text(.78,.98,'(g)-(h) Repair',ha='center',va='top',fontsize=7)
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=7,loc='lower center',bbox_to_anchor=(.52,-.08),
               frameon=False,fontsize=6,handlelength=1.2,columnspacing=.9)
    savefig(fig,'dev_budget_new_ebm','before_dev_budget_all110.pdf')

    choices=[('refinement','mug','d3549251'),('refinement','bunny','9a864230'),
             ('refinement','big_screwer','8ca186e6'),('repair','bottle','48ab17d1'),
             ('repair','big_screwer','c3b2366f'),('repair','mug','46234e89')]
    fig,axes=plt.subplots(2,6,figsize=(5.19,1.96),
                         gridspec_kw={'height_ratios':[3.4,.85],'hspace':.67,'wspace':.85})
    chosen=[];cmap=plt.get_cmap('winter')
    for i,(kind,oid,prefix) in enumerate(choices):
        migration=read(R/f'artifacts/freeze_{oid}/migration_audit.json')['replacements']
        ids=[tid for o,k,tid in illustrative if o==oid and k==kind and tid.startswith(prefix)]
        if not ids:
            ids=[v for k,v in migration.items() if k.startswith(prefix)]
        assert len(ids)==1,(oid,prefix,ids)
        base,row,blob=illustrative[oid,kind,ids[0]]
        with np.load(base/row['candidate_npz']) as z:
            init=z['initial_se2'];ctrls=z['soft_ctrl']
        index={c['candidate_id']:j for j,c in enumerate(blob['soft'])}
        cfg=make_repair_config(load_config(R/f'configs/experiment_ral_v2_{oid}.yaml'))
        ax,bx=axes[:,i];ax.plot(init[:,0],init[:,1],color='.55',lw=.7)
        js=[];picks=[]
        for j,b in enumerate(B):
            s=select(blob['verified'],b)
            js.append(np.nan if s is None else s['j_shgdp']);picks.append(None if s is None else s['candidate_id'])
            if s is None:
                continue
            se2=init if s['candidate_id']=='tau0' else np.asarray(resample_once(ctrls[index[s['candidate_id']]],
                **cfg.resample_kwargs,degree=cfg.degree).se2)
            color=cmap(.15+.75*j/8);ax.plot(se2[:,0],se2[:,1],color=color,lw=.9)
            pts=se2[::max(1,len(se2)//6)];scale=max(np.ptp(se2[:,:2],axis=0).max()*.11,.02)
            ax.quiver(pts[:,0],pts[:,1],scale*np.cos(pts[:,2]),scale*np.sin(pts[:,2]),
                      angles='xy',scale_units='xy',scale=1,color=color,width=.01)
        ax.scatter(init[[0,-1],0],init[[0,-1],1],color='k',s=7,zorder=5)
        last=select(blob['verified'],B[-1]);cf=math.inf if last is None else last['c_star']
        fmt=lambda x:r'\infty' if math.isinf(x) else f'{x:g}'
        ax.text(.98,.98,rf'${fmt(row["initial_c_star"])}\to{fmt(cf)}$',transform=ax.transAxes,
                ha='right',va='top',fontsize=6)
        ax.set_title(f'({chr(105+i)}) {LABEL[oid]}',loc='left',pad=2,fontsize=7)
        ax.set_aspect('equal',adjustable='datalim');ax.set_xlabel('$x$',labelpad=0)
        if i==0:
            ax.set_ylabel('$y$',labelpad=0)
        bx.plot(range(9),js,'-o',color='#368fa0',lw=.7,ms=2)
        bx.set_xticks([0,4,8],['0','.2','3.2']);bx.set_xlabel(r'$B_{\rm def}$',labelpad=0,fontsize=6)
        if i==0:
            bx.set_ylabel(r'$J_{\rm hgdp}$',labelpad=0,fontsize=6)
        panel(ax);panel(bx)
        chosen.append(dict(object_id=oid,kind=kind,task_id=row['task_id'],original_prefix=prefix,
                           seed=0,selected_ids=picks,initial_c_star=row['initial_c_star'],final_c_star=cf))
    fig.subplots_adjust(left=.06,right=.99,bottom=.16,top=.94)
    savefig(fig,'b_traj_row_new_ebm','before_b_traj_all110.pdf')
    # A generous budget must reproduce the actual Top-10 optimization metrics.
    results=read(R/'artifacts/summary/results.json')
    for oid in OBJECTS:
        for kind in ['refinement','repair']:
            expected=results['optimization'][oid][kind]['cma_j_esdp']
            for key,metric in [('passed','R_pass'),('dec','R_dec'),('zero_a0','R0_A0')]:
                assert np.isclose(curves[oid][kind][key][-1],expected[metric],atol=1e-12)
    record=dict(candidate_policy='tau0 plus the original ten graph-verified shortlisted proposals',
                selection_key=['c_star','j_shgdp','candidate_id'],budgets=B,counts=counts,
                curves=curves,illustrations=chosen,source_sha256=sources,raw_experiments_unchanged=True,
                no_new_optimization_inference_or_hard_checks=True,script_sha256=sha(Path(__file__)))
    (OUT/'fig6_top10_data.json').write_text(json.dumps(record,indent=2)+'\n')
    print('Restored Top-10 selection for 2520 runs and the original six seed-0 examples.')


if __name__=='__main__':
    main()
