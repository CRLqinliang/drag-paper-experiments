"""Publish completed new-EBM results without invoking the running campaign summary.

Read-only campaign access. Timing and Fig.7 are deliberately excluded.
Run from Drag_project with its normal WRS Python environment and PYTHONPATH.
"""
from pathlib import Path
import importlib.util
import json
import math
import hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

from new_experiment.ral_v2.analytic_rerun.common import read, rows, save
from new_experiment.ral_v2.analytic_rerun.report import paired_bootstrap
from new_experiment.ral_v2.analytic_rerun.protocol import score_means, sensitivity_reporting
from new_experiment.ral_v2.analytic_rerun.studies import prefix_success
from new_experiment.core.bspline import resample_once
from new_experiment.common.config import load_config
from new_experiment.common.pool_utils import make_repair_config

P = Path(__file__).resolve().parents[2]
R = P/'ral_v2/analytic_g20_100k80_20261126'
OUT = P/'paper/updates/20261127_completed'
IMG = P/'paper/imgs'
OUT.mkdir(parents=True, exist_ok=True)
M = read(R/'manifest.json')
TABLE = read(R/'table_I_ready/results.json')
OBJECTS = M['objects']
LABEL = dict(zip(('bottle','bunny','big_screwer','mug','pitcher','long_bench','big_box'),
                 ('Bt','Bn','Pg','Mg','Pt','Lb','Bx')))
COLORS = ['#3A8FB7','#E1A100','#2E8B57','#D55E00','#7A68A6','#8B4513','#111111']
B = [0,.025,.05,.1,.2,.4,.8,1.6,3.2]
for p in Path('/usr/share/fonts/truetype/msttcorefonts').glob('Times_New_Roman*.ttf'):
    font_manager.fontManager.addfont(str(p))
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','Times'],
    'mathtext.fontset':'stix','font.size':7,'pdf.fonttype':42,'ps.fonttype':42,'axes.linewidth':.6})

def savefig(fig, stem):
    for ext in ('pdf','png'):
        fig.savefig(IMG/f'{stem}.{ext}', dpi=300, bbox_inches='tight', pad_inches=.025)
    plt.close(fig)

def panel(ax):
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(length=2, width=.5, pad=1, labelsize=6)
    ax.grid(axis='y', color='.88', lw=.45)
    ax.set_axisbelow(True)

def select(vs, budget=math.inf):
    good=[c for c in vs if c['hard_pass'] and math.isfinite(c['c_star'])
          and math.isfinite(c['j_shgdp']) and c['j_dev']<=budget+1e-12]
    return min(good,key=lambda c:(c['c_star'],c['j_shgdp'],str(c['candidate_id']))) if good else None

# Preserve the manuscript's table layout, including exact ties and object means.
def table_values(d):
    v=[d['ranking'][x] for x in ('j_pos','j_esdp_without_beta','j_best','j_esdp')]
    for kind,metric in [('repair','R_pass'),('refinement','R0')]:
        v += [d[kind][x][metric] for x in ('cma_j_pos','cma_j_esdp_without_beta','cma_j_best','cma_j_esdp')]
    for method in ('cma_j_esdp','random_hgdp'):
        for kind,metric in [('repair','R_pass'),('refinement','R_dec')]:
            v += [d[kind][method][metric],d[kind][method]['R0_A0']]
    return v

vals=[table_values(TABLE['objects'][o]) for o in OBJECTS]
vals.append(np.mean(vals,axis=0).tolist())
tex=[]
for lab,v in zip([LABEL[o] for o in OBJECTS]+['Mean'],vals):
    good=set()
    for a,b in ((0,4),(4,8),(8,12)):
        good.update(i for i in range(a,b) if np.isclose(v[i],max(v[a:b]),atol=1e-12,rtol=0))
    for i in range(12,16):
        if v[i]>=v[i+4]-1e-12:good.add(i)
        if v[i+4]>=v[i]-1e-12:good.add(i+4)
    cell=[(r'\good{$'+f'{x:.3f}'+r'$}') if i in good else '$'+f'{x:.3f}'+'$' for i,x in enumerate(v)]
    if lab=='Mean':tex.append(r'    \midrule')
    tex.append('    '+lab+' & '+' & '.join(cell)+r' \\')
(OUT/'table_rows.tex').write_text('\n'.join(tex)+'\n')

# Full completed Fig.8, using the canonical outcome protocol and paired bootstrap.
down={'objects':OBJECTS,'panel_a':{},'panel_b':{}}
paired={};mismatches=[]
for oid in OBJECTS:
    ss=read(R/f'artifacts/score_select_{oid}/rows.json')
    cohort=read(R/f'artifacts/score_select_{oid}/cohort.json')
    assert cohort['n_tasks']==30
    sm=score_means(ss,cohort['task_ids'])
    down['panel_a'][oid]={'n_tasks':30,'methods':{label:sm[key] for key,label in
        [('min_j','Min-J-C1'),('random','Random-C1'),('max_j','Max-J-C1')]}}
    ds=read(R/f'artifacts/downstream_{oid}/rows.json')
    assert len(ds)==40 and len({r['task_id'] for r in ds})==40
    audit={r['task_id']:r for r in rows(R/f'data/{oid}/paired_audit_v1/tasks.jsonl')}
    def result(row,name):return row['outcomes'].get(row['assignments'].get(name))
    def success(row,name):
        v=result(row,name)
        return bool(v and prefix_success(v,50))
    policies={}
    for name,lab in [('fixed_mode','Fix'),('path_only','ESDP-Stay'),('hybrid','ESDP-Both')]:
        if name=='fixed_mode':graph=[bool(audit[r['task_id']]['straight_scores']['G20']['hard_pass']) for r in ds]
        elif name=='path_only':graph=[bool(r['path_only_graph_valid']) for r in ds]
        else:graph=[r['saved_c_star'] is not None and math.isfinite(r['saved_c_star']) for r in ds]
        policies[lab]={'graph_pass':float(np.mean(graph)),
                      'full_plan_success':float(np.mean([success(r,name) for r in ds]))}
    down['panel_b'][oid]={'n_tasks':40,'policies':policies}
    paired[oid]=[[float(success(r,'min_j')),float(np.mean([success(r,f'random_{i}') for i in range(3)]))] for r in ds]
    mismatches += [{'object_id':oid,'task_id':r['task_id'],'candidate':key}
        for r in ds for key,v in r['outcomes'].items() if v['graph_mismatch']]
effect=paired_bootstrap(paired)
selection={'shortlist':{'n_objects':7,'n_tasks':280,'paired_effects':{'min_j_minus_random':effect}}}
save(OUT/'downstream_summary.json',down)
save(OUT/'selection_summary.json',selection)
spec=importlib.util.spec_from_file_location('downstream_draw',P/'paper/imgs_program/downstream_bars.py')
draw=importlib.util.module_from_spec(spec);spec.loader.exec_module(draw)
draw.SUMMARY=OUT/'downstream_summary.json';draw.SELECTION_SUMMARY=OUT/'selection_summary.json'
# The original plot limits assumed an older, smaller positive effect.
orig_subplots=plt.subplots
def subplots(*args,**kwargs):
    fig,axes=orig_subplots(*args,**kwargs)
    old_save=fig.savefig
    def save(path,*a,**kw):
        gain=100*effect['difference'];lo,hi=np.array(effect['ci95'])*100
        axes[2].set_ylim(min(-.3,lo-.8),max(4.5,hi+.8))
        axes[2].set_yticks(np.arange(0,max(4.5,hi+.8),2))
        return old_save(IMG/('downstream_bars_new_ebm'+Path(path).suffix),*a,**kw)
    fig.savefig=save
    return fig,axes
plt.subplots=subplots
draw.main()
plt.subplots=orig_subplots

# Budget curves from all 110 independently graph-verified proposals per run.
curves={};illustrative={}
for oid in OBJECTS:
    curves[oid]={}
    a0={r['task_id'] for r in rows(R/f'data/{oid}/paired_audit_v1/tasks.jsonl') if r['g20_witness_stratum']=='c0'}
    for kind in ('refinement','repair'):
        base=R/f'data/{oid}/results'/f"RAL_paired_{M['campaign']}_G20_{kind}"
        rs=[r for r in rows(base/'trials.jsonl') if r['method']=='cma_j_esdp']
        assert len(rs)==180
        samples=[]
        for row in rs:
            blob=read(base/row['candidate_json']);vs=blob['verified_anytime']
            assert len(vs)==111
            ss=[select(vs,b) for b in B];cs=np.array([math.inf if s is None else s['c_star'] for s in ss])
            samples.append({'a0':row['task_id'] in a0,'pass':np.isfinite(cs),'dec':cs<row['initial_c_star'],'zero':cs==0})
            if row['seed']==0:illustrative[oid,kind,row['task_id']]=(base,row,blob)
        curves[oid][kind]={'pass':np.mean([s['pass'] for s in samples],axis=0).tolist(),
            'dec':np.mean([s['dec'] for s in samples],axis=0).tolist(),
            'zero_a0':np.mean([s['zero'] for s in samples if s['a0']],axis=0).tolist()}
fig,axes=plt.subplots(1,4,figsize=(5.19,1.08))
for ax,(kind,key,ylabel) in zip(axes,[('refinement','dec',r'$R_{\rm dec}$'),('refinement','zero_a0',r'$R_0(\mathcal{A}_0)$'),('repair','pass',r'$R_{\rm pass}$'),('repair','zero_a0',r'$R_0(\mathcal{A}_0)$')]):
    for oid,col in zip(OBJECTS,COLORS):ax.plot(range(len(B)),curves[oid][kind][key],'-o',color=col,lw=1,ms=2,label=LABEL[oid])
    ax.set(ylim=(0,1.03),ylabel=ylabel,xlabel=r'$B_{\rm def}$')
    ax.set_xticks([0,2,4,6,8],['0','.05','.2','.8','3.2']);ax.set_yticks([0,.5,1]);panel(ax)
fig.subplots_adjust(left=.065,right=.995,bottom=.37,top=.85,wspace=.53)
fig.text(.27,.98,'(e)-(f) Refinement',ha='center',va='top',fontsize=7)
fig.text(.78,.98,'(g)-(h) Repair',ha='center',va='top',fontsize=7)
fig.legend(*axes[0].get_legend_handles_labels(),ncol=7,loc='lower center',bbox_to_anchor=(.52,-.08),frameon=False,fontsize=6,handlelength=1.2,columnspacing=.9)
savefig(fig,'dev_budget_new_ebm')

# Keep the original six illustrative task choices, following their frozen migrations.
choices=[('refinement','mug','d3549251'),('refinement','bunny','9a864230'),('refinement','big_screwer','8ca186e6'),('repair','bottle','48ab17d1'),('repair','big_screwer','c3b2366f'),('repair','mug','46234e89')]
fig,axes=plt.subplots(2,6,figsize=(5.19,1.96),gridspec_kw={'height_ratios':[3.4,.85],'hspace':.67,'wspace':.85})
chosen=[];cmap=plt.get_cmap('winter')
for i,(kind,oid,prefix) in enumerate(choices):
    migration=read(R/f'artifacts/freeze_{oid}/migration_audit.json')['replacements']
    ids=[tid for o,k,tid in illustrative if o==oid and k==kind and tid.startswith(prefix)]
    if not ids:ids=[v for k,v in migration.items() if k.startswith(prefix)]
    assert len(ids)==1,(oid,prefix,ids)
    base,row,blob=illustrative[oid,kind,ids[0]]
    z=np.load(base/row['candidate_npz']);init=z['initial_se2'];index={c['candidate_id']:i for i,c in enumerate(blob['soft'])}
    cfg=make_repair_config(load_config(P/f'new_experiment/configs/experiment_ral_v2_{oid}.yaml'))
    ax,bx=axes[:,i];ax.plot(init[:,0],init[:,1],color='.55',lw=.7)
    js=[];picks=[]
    for j,b in enumerate(B):
        s=select(blob['verified_anytime'],b);js.append(np.nan if s is None else s['j_shgdp']);picks.append(None if s is None else s['candidate_id'])
        if s is None:continue
        se2=init if s['candidate_id']=='tau0' else np.asarray(resample_once(z['soft_ctrl'][index[s['candidate_id']]],**cfg.resample_kwargs,degree=cfg.degree).se2)
        color=cmap(.15+.75*j/8);ax.plot(se2[:,0],se2[:,1],color=color,lw=.9)
        pts=se2[::max(1,len(se2)//6)];scale=max(np.ptp(se2[:,:2],axis=0).max()*.11,.02)
        ax.quiver(pts[:,0],pts[:,1],scale*np.cos(pts[:,2]),scale*np.sin(pts[:,2]),angles='xy',scale_units='xy',scale=1,color=color,width=.01)
    ax.scatter(init[[0,-1],0],init[[0,-1],1],color='k',s=7,zorder=5)
    last=select(blob['verified_anytime'],B[-1]);cf=math.inf if last is None else last['c_star']
    fmt=lambda x:r'\infty' if math.isinf(x) else f'{x:g}'
    ax.text(.98,.98,rf'${fmt(row["initial_c_star"])}\to{fmt(cf)}$',transform=ax.transAxes,ha='right',va='top',fontsize=6)
    ax.set_title(f'({chr(105+i)}) {LABEL[oid]}',loc='left',pad=2,fontsize=7)
    ax.set_aspect('equal',adjustable='datalim');ax.set_xlabel('$x$',labelpad=0)
    if i==0:ax.set_ylabel('$y$',labelpad=0)
    bx.plot(range(9),js,'-o',color='#368fa0',lw=.7,ms=2)
    bx.set_xticks([0,4,8],['0','.2','3.2']);bx.set_xlabel(r'$B_{\rm def}$',labelpad=0,fontsize=6)
    if i==0:bx.set_ylabel(r'$J_{\rm hgdp}$',labelpad=0,fontsize=6)
    panel(ax);panel(bx)
    chosen.append({'object_id':oid,'kind':kind,'task_id':row['task_id'],'original_prefix':prefix,'seed':0,'selected_ids':picks})
fig.subplots_adjust(left=.06,right=.99,bottom=.16,top=.94)
savefig(fig,'b_traj_row_new_ebm')

# New analytic-branch discretization sensitivity, preserving the frozen reporting gate.
sr=[r for p in sorted((R/'artifacts').glob('sensitivity_*/rows.json')) for r in read(p)]
assert len(sr)==750
denom=sensitivity_reporting(sr,M['sensitivity']);aa=M['sensitivity']['alpha'];tt=M['sensitivity']['tau_deg']
hard=np.empty((5,5));cs=np.empty((5,5))
for i,t in enumerate(tt):
    for j,a in enumerate(aa):
        cell=[r for r in sr if r['alpha']==a and r['tau_joint_deg']==t]
        pa=[r for r in cell if r['task_id'] in denom['task_ids']]
        finite=[r['c_star'] for r in cell if r['c_star'] is not None and math.isfinite(r['c_star'])]
        hard[i,j]=sum(r['c_star'] is not None and math.isfinite(r['c_star']) for r in pa)/len(pa)
        cs[i,j]=np.mean(finite)
fig,axes=plt.subplots(1,2,figsize=(3.5,1.4),layout='constrained')
for ax,z,title in zip(axes,[hard,cs],['(a) Graph validity',r'(b) Mean $C^\star$']):
    im=ax.imshow(z,origin='lower',aspect='auto',cmap='RdBu_r',alpha=.65)
    ax.set_xticks(range(5),[f'{x:g}' for x in aa],fontsize=6);ax.set_yticks(range(5),[f'{x:g}' for x in tt],fontsize=6)
    ax.set(xlabel=r'$\eta$',ylabel=r'$\Delta q_{\max}$ (deg)',title=title)
    for i in range(5):
        for j in range(5):
            y=i+.34 if (i,j)==(3,2) else i
            ax.text(j,y,f'{z[i,j]:.2f}',ha='center',va='center',fontsize=6,color='white')
    ax.plot(2,(np.rad2deg(.3)-tt[0])/(tt[1]-tt[0]),marker='*',color='white',markeredgecolor='black',ms=6)
    fig.colorbar(im,ax=ax,fraction=.047,pad=.03).ax.tick_params(labelsize=6)
savefig(fig,'discretization_sensitivity_new_ebm')

# Nine frozen hard-score examples also changed with the corrected branch oracle.
ill=read(R/'artifacts/illustrations/rows.json')
fig,axes=plt.subplots(3,1,figsize=(3.5,3.2),gridspec_kw={'hspace':.65})
x=np.arange(9);width=.24
for k,color in enumerate(COLORS[:3]):
    axes[0].bar(x+(k-1)*width,[r['W'][k] for r in ill],width,color=color,label=f'$r={k}$')
    axes[1].bar(x+(k-1)*width,[r['S_by_Lambda'][r['Lambda'].index(.25)][k] for r in ill],width,color=color)
axes[0].set_yscale('symlog',linthresh=1);axes[0].set_ylabel('$W_r$');axes[0].legend(ncol=3,frameon=False,fontsize=6,loc='upper left')
axes[1].set_yscale('symlog',linthresh=1e-8);axes[1].set_ylabel('$S_r$')
for i,r in enumerate(ill):
    if r['c_star'] is None or not math.isfinite(r['c_star']):continue
    keep=[j for j,l in enumerate(r['Lambda']) if .25<=l<=10]
    axes[2].plot([r['Lambda'][j] for j in keep],[r['J_by_Lambda'][j] for j in keep],'-o',ms=2,lw=.8,color=plt.get_cmap('tab10')(i),label=str(i+1))
axes[2].set(xscale='log',xlabel=r'$\Lambda$',ylabel=r'$J_{\rm hgdp}$');axes[2].set_xticks([.25,1,10],['.25','1','10'])
axes[2].legend(ncol=5,fontsize=5,frameon=False,loc='upper left')
for ax in axes:panel(ax)
for ax in axes[:2]:
    costs=[r'\infty' if r['c_star'] is None or not math.isfinite(r['c_star']) else str(int(r['c_star'])) for r in ill]
    ax.set_xticks(x,[rf'${i+1}^{{{c}}}$' for i,c in enumerate(costs)],fontsize=6)
axes[0].set_title('(a) Valid sequence counts',loc='left',pad=2,fontsize=7)
axes[1].set_title(r'(b) Class probabilities ($\Lambda=0.25$)',loc='left',pad=2,fontsize=7)
axes[2].set_title('(c) Score versus release prior',loc='left',pad=2,fontsize=7)
fig.subplots_adjust(left=.15,right=.98,bottom=.1,top=.95)
savefig(fig,'Jshgdp_exp_new_ebm')

save(OUT/'completed_results.json',{'campaign':str(R),'manifest_hash':M['manifest_hash'],
    'table':TABLE,'downstream':down,'paired_effect':effect,
    'min_j_success':float(np.mean([v[0] for a in paired.values() for v in a])),
    'random_success':float(np.mean([v[1] for a in paired.values() for v in a])),
    'graph_mismatches':mismatches,'deformation_budgets':B,'deformation_curves':curves,
    'trajectory_illustrations':chosen,'sensitivity_denominators':denom,
    'sensitivity_validity_range':[float(hard.min()),float(hard.max())],
    'timing_and_fig7_included':False})
print('COMPLETE: publication update data only; running campaign untouched')
print('paired effect',effect,'sensitivity',denom)
