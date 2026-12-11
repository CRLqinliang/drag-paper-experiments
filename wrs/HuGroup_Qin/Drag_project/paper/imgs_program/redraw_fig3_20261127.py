"""Restore Fig.3's original dual-axis + 3D layout with current graph data."""
from pathlib import Path
import argparse
import math
import sys
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D

PROJECT=Path(__file__).resolve().parents[2]
ROOT=PROJECT/'ral_v2/analytic_g20_100k80_20261126'
OUT=PROJECT/'paper/updates/20261127_fig3_original_layout'
IMG=PROJECT/'paper/imgs'
sys.path.insert(0,str(ROOT))
from new_experiment.ral_v2.analytic_rerun.common import read, rows, save, savez, sha, digest, activate


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'selection.json').exists():return
    original=read(ROOT/'artifacts/illustrations/rows.json')
    manifest=read(ROOT/'manifest.json')
    audit=sorted(rows(ROOT/'data/bottle/paired_audit_v1/tasks.jsonl'),key=lambda r:r['task_id'])
    selected=[]
    for cstar in (0,1,2):
        keep=[r for r in original if r['c_star']==cstar]
        for r in keep:
            case=manifest['illustrations']['cases'][r['case_index']]
            assert len(case['candidates'])==1
            selected.append({'class':cstar,'kind':'original','case_index':r['case_index'],
                'source':case['candidates'][0]['input'],
                'source_sha256':sha(ROOT/case['candidates'][0]['input']),
                'mask':f"artifacts/illustrations/case_{r['case_index']}_0.npz"})
        needed=3-len(keep)
        assert needed>=0
        for r in [r for r in audit if r['straight_scores']['G20']['c_star']==cstar][:needed]:
            source=f"data/bottle/paired_straight_bank_v1/{r['task_id']}.npz"
            selected.append({'class':cstar,'kind':'supplement','task_id':r['task_id'],
                'source':source,'source_sha256':sha(ROOT/source)})
    assert len(selected)==9 and [r['class'] for r in selected]==[0]*3+[1]*3+[2]*3
    save(OUT/'selection.json',{'frozen_at':time.time(),'selection':'Keep all seven graph-valid original cases, regroup by current C*. Fill one C0 and one C2 slot using the first lexicographic task ID in the existing paired straight bank with that hard label. No J values or planning outcomes used to select supplements.',
        'purpose':'Illustrative score mechanism only. No numerical experiment cohorts or denominators changed.',
        'reference_notebook':'paper/imgs_program/exp_bars/draw.ipynb',
        'reference_notebook_sha256':sha(PROJECT/'paper/imgs_program/exp_bars/draw.ipynb'),
        'Lambda':manifest['illustrations']['Lambda'],'cases':selected,'grasp_subset':'G20','environment':'wall',
        'branch_convention':manifest['branch_convention'],'no_ebm_used':True})


def data():
    prepare();selection=read(OUT/'selection.json')
    if (OUT/'data.json').exists():
        d=read(OUT/'data.json');assert d['selection_sha256']==sha(OUT/'selection.json')
        for rel,h in d['mask_sha256'].items():assert sha(OUT/rel)==h
        return d['rows']
    activate(ROOT)
    from native_memory_policy import configure
    configure()
    from new_experiment.ral_v2.analytic_rerun.steps import graph
    from new_experiment.ral_v2.analytic_rerun.illustrations import quantities
    from new_experiment.ral_v2.supplement_connectivity import graph_metrics
    manifest=read(ROOT/'manifest.json');old=read(ROOT/'artifacts/illustrations/rows.json')
    canonical_done=read(ROOT/'artifacts/illustrations/done.json')
    result=[];mask_hashes={}
    for index,c in enumerate(selection['cases']):
        assert sha(ROOT/c['source'])==c['source_sha256']
        if c['kind']=='original':
            assert sha(ROOT/c['mask'])==canonical_done['exports'][c['mask']]
            with np.load(ROOT/c['mask']) as z:v,d=z['valid'],z['drag_valid']
        else:
            with np.load(ROOT/c['source']) as z:
                _,g=graph(ROOT,manifest,'bottle',z['se2'],z['pos0'],z['rot0'],cache=False)
                v,d=g['valid'],g['drag_valid']
        assert v.shape[1]==20*8
        q=quantities(v,d,selection['Lambda'])
        assert q['c_star']==c['class']
        assert graph_metrics(v,d)['c_star']==c['class']
        if c['kind']=='original':
            previous=old[c['case_index']]
            assert q['W']==previous['W'] and q['M']==previous['M']
            assert np.allclose(q['J_by_Lambda'],previous['J_by_Lambda'],atol=1e-12,rtol=1e-12)
        path=OUT/'masks'/f'case_{index}.npz'
        savez(path,valid=v,drag_valid=d)
        mask_hashes[str(path.relative_to(OUT))]=sha(path)
        result.append(dict(index=index,source=c,**q))
        print('case',index,'C*',q['c_star'],'W',q['W'],'M',q['M'],flush=True)
    save(OUT/'data.json',{'selection_sha256':sha(OUT/'selection.json'),'rows':result,'mask_sha256':mask_hashes,
        'code_sha256':{'illustrations.py':sha(PROJECT/'new_experiment/ral_v2/analytic_rerun/illustrations.py')}})
    return result


def clean(ax):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='.87',lw=.6)
    ax.tick_params(length=3,width=.65,pad=2)


def draw():
    original_records=data()
    records=sorted(original_records,key=lambda r:(r['c_star'],r['J_by_Lambda'][r['Lambda'].index(.25)],r['index']))
    default_scores=[r['J_by_Lambda'][r['Lambda'].index(.25)] for r in records]
    assert len(records)==9 and {r['index'] for r in records}=={r['index'] for r in original_records}
    assert [r['c_star'] for r in records]==[0]*3+[1]*3+[2]*3
    assert np.all(np.diff(default_scores)>=0)
    save(OUT/'display_order.json',{'data_sha256':sha(OUT/'data.json'),
        'rule':'Within each C* class, increasing J_hgdp at Lambda=0.25. Same order and renumbering in all three panels.',
        'source_row_indices':[r['index'] for r in records],
        'default_J_hgdp':default_scores,'same_nine_trajectories':True,
        'numerical_values_unchanged':True,'global_monotonicity_verified_for_these_examples':True})
    for p in Path('/usr/share/fonts/truetype/msttcorefonts').glob('Times_New_Roman*.ttf'):
        font_manager.fontManager.addfont(str(p))
    plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman'],
        'mathtext.fontset':'stix','font.size':12,'axes.labelsize':12,
        'xtick.labelsize':10,'ytick.labelsize':10,'axes.linewidth':.65,
        'pdf.fonttype':42,'ps.fonttype':42,'text.usetex':False})
    x=np.arange(9)*1.5;bar_width=.45
    labels=[rf'$\tau_{{{i%3+1}}}^{{{i//3}}}$' for i in range(9)]
    W=np.array([r['W'] for r in records],float).T
    S=np.array([r['S_by_Lambda'][r['Lambda'].index(.25)] for r in records],float).T
    J=np.array([r['J_by_Lambda'][r['Lambda'].index(.25)] for r in records])
    M=np.array([r['M'] for r in records])
    cmap=LinearSegmentedColormap.from_list('original_score',['#2F8F4E','#E8C84A'])
    norm=Normalize(0,28)
    colors=['#3B6FA0','#7F568E','#C43C3C']
    fig=plt.figure(figsize=(7,3.4))
    axa=fig.add_axes([.075,.59,.355,.34])
    axb=fig.add_axes([.075,.13,.355,.34])
    axc=fig.add_axes([.485,.06,.475,.90],projection='3d')
    for ax,values,ylabel in [(axa,W,r'$W_r$'),(axb,S,r'$S_r$')]:
        for k,color in enumerate(colors):
            ax.bar(x+(k-1)*bar_width,np.where(values[k]>0,values[k],np.nan),bar_width,
                color=color,label=rf'$r{{=}}{k}$',zorder=2)
        ax.set_yscale('log');ax.set_ylabel(ylabel,labelpad=2)
        ax.set_xticks(x,labels);ax.set_xlim(-1,13)
        clean(ax)
    axa.set_ylim(.8,max(2e6,float(W.max())*2));axa.set_yticks([1e1,1e3,1e5])
    axb.set_ylim(min(1e-9,float(S[S>0].min())*.6),.05);axb.set_yticks([1e-9,1e-7,1e-5,1e-3])
    axm=axa.twinx();axm.plot(x,M,'-o',color='.15',lw=1.05,ms=2.7,mfc='white',mec='.15',mew=.6)
    axm.set(ylim=(0,max(140,math.ceil(float(M.max())/20)*20)),ylabel='$M$')
    axm.set_yticks([0,50,100]);axm.spines['top'].set_visible(False)
    axm.tick_params(length=3,width=.65,pad=2,labelsize=10)
    axj=axb.twinx();xf=np.linspace(x[0],x[-1],120);jf=np.interp(xf,x,J)
    lines=np.stack([np.column_stack([xf[:-1],jf[:-1]]),np.column_stack([xf[1:],jf[1:]])],axis=1)
    lc=LineCollection(lines,cmap=cmap,norm=Normalize(float(J.min()),float(J.max())),linewidth=1.4)
    lc.set_array(jf[:-1]);axj.add_collection(lc)
    axj.scatter(x,J,c=J,cmap=cmap,norm=Normalize(float(J.min()),float(J.max())),s=15,edgecolors='.3',linewidths=.5,zorder=4)
    axj.set(ylim=(0,28),ylabel=r'$J_{\rm hgdp}$');axj.set_yticks([0,14,28])
    axj.spines['top'].set_visible(False);axj.tick_params(length=3,width=.65,pad=2,labelsize=10)
    handles,leglabels=axb.get_legend_handles_labels()
    handles.append(Line2D([],[],color=cmap(.5),marker='o',lw=1.2,ms=3,mec='.3',mew=.4))
    leglabels.append(r'$J_{\rm hgdp}(\Lambda=0.25)$')
    fig.legend(handles,leglabels,loc='lower left',bbox_to_anchor=(.069,-.01),ncol=4,frameon=False,
        fontsize=8.5,columnspacing=.55,handlelength=.9,handletextpad=.25)
    lams=np.array([.25,.5,1,2,5,10]);ylog=np.log10(lams)
    jmat=np.array([[r['J_by_Lambda'][r['Lambda'].index(float(lam))] for r in records] for lam in lams])
    yf=np.linspace(ylog[0],ylog[-1],40)
    jf=np.vstack([np.interp(yf,ylog,jmat[:,j]) for j in range(9)]).T
    axc.computed_zorder=False
    for a,b in [(0,3),(3,6),(6,9)]:
        xx,yy=np.meshgrid(x[a:b],yf)
        axc.plot_surface(xx,yy,jf[:,a:b],cmap=cmap,norm=norm,linewidth=0,
            antialiased=True,alpha=.92,shade=False)
        for j in range(a,b):axc.plot(np.full(len(yf),x[j]),yf,jf[:,j],color='.4',lw=.25,alpha=.6)
        for i,lam in enumerate(lams):
            axc.plot(x[a:b],np.full(b-a,ylog[i]),jmat[i,a:b],color='.35',
                lw=.8 if lam==.25 else .4,marker='o',ms=2.2,
                mfc=cmap(norm(float(jmat[i,a:b].mean()))),mec='.3',mew=.2)
    # The old composite was exported after rotating the interactive panel:
    # put the trajectory-class axis along the front, as in that final image.
    axc.view_init(elev=20,azim=-75);axc.set_proj_type('persp')
    axc.set_box_aspect((1.55,1.75,1.25),zoom=.88)
    axc.set(xlim=(x[0]-.4,x[-1]+.4),ylim=(ylog[0],ylog[-1]),zlim=(0,28))
    axc.set_xticks([x[1],x[4],x[7]],[r'$\tau^0$',r'$\tau^1$',r'$\tau^2$'])
    axc.set_yticks(np.log10([.25,1,10]),[r'$0.25$',r'$1$',r'$10$'])
    axc.set_zticks([0,7,14,21,28]);axc.set_ylabel(r'$\Lambda$',labelpad=-2)
    axc.tick_params(axis='x',pad=-1,labelsize=11)
    axc.tick_params(axis='y',pad=0,labelsize=11)
    axc.tick_params(axis='z',pad=0,labelsize=10)
    for axis in (axc.xaxis,axc.yaxis,axc.zaxis):
        axis.pane.fill=False;axis.pane.set_edgecolor('.8')
        axis._axinfo['grid'].update(color=(.8,.8,.8,.8),linewidth=.4)
    cax=fig.add_axes([.947,.19,.012,.62])
    bar=fig.colorbar(plt.cm.ScalarMappable(cmap=cmap,norm=norm),cax=cax)
    bar.set_label(r'$J_{\rm hgdp}$',fontsize=12,labelpad=1)
    bar.set_ticks([0,7,14,21,28]);bar.ax.tick_params(labelsize=10,length=2,pad=2)
    for ax,label in [(axa,'(a)'),(axb,'(b)')]:ax.text(-.16,1.07,label,transform=ax.transAxes,fontsize=14,ha='left',va='bottom')
    fig.text(.485,.94,'(c)',fontsize=14,ha='left',va='bottom')
    stem='Jshgdp_exp_analytic_redraw_20261127'
    for ext in ('pdf','png'):fig.savefig(IMG/f'{stem}.{ext}',dpi=300,bbox_inches='tight',pad_inches=.025)
    plt.close(fig)
    save(OUT/'draw.json',{'created_at':time.time(),'script_sha256':sha(Path(__file__)),
        'data_sha256':sha(OUT/'data.json'),'selection_sha256':sha(OUT/'selection.json'),
        'display_order_sha256':sha(OUT/'display_order.json'),
        'original_layout_restored':True,'original_colors_restored':True,'dual_axes_M_and_J_restored':True,
        'class_counts':[3,3,3],'new_figure':f'paper/imgs/{stem}.pdf'})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare-only',action='store_true');a=parser.parse_args()
    if a.prepare_only:prepare()
    else:draw()
