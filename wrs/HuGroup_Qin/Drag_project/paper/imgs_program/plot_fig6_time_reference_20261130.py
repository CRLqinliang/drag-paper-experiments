"""Restore Fig.6's time axis using matched timing cohorts and accepted rechecks.

Missing clean rechecks produce placeholders, never old flagged measurements.
No research computation or SSH access is performed by this plotting script.
"""
from pathlib import Path
import hashlib
import json
import math

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
ROOT = PROJECT / 'ral_v2/analytic_g20_100k80_20261126'
RECHECK = ROOT / 'resource_recheck_20261128'
OUT = PROJECT / 'paper/updates/20261130_fig6_esdp_reference'
FLAGGED = {'timing_bottle_repair', 'timing_bunny_refinement',
           'timing_bunny_repair', 'timing_big_screwer_refinement'}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    manifest = read(ROOT/'manifest.json')
    objects = manifest['objects']
    sampling = read(ROOT/'timing_sampling_amendment.json')
    sync = read(RECHECK/'sync_status.json').get('verified', {})
    protocol = read(RECHECK/'protocol_v3.json')
    expected = {s['id']:s for s in protocol['jobs']}
    source_hashes, cohort, pending = {}, {}, []
    for kind in ('refinement', 'repair'):
        missing = [f'timing_{oid}_{kind}' for oid in objects
                   if f'timing_{oid}_{kind}' in FLAGGED
                   and f'timing_{oid}_{kind}' not in sync]
        if missing:
            pending.extend(missing)
            continue
        cohort[kind] = {}
        for oid in objects:
            job = f'timing_{oid}_{kind}'
            if job in FLAGGED:
                ticket_path = RECHECK/'accepted'/f'{job}.json'
                ticket = read(ticket_path)
                assert sha(ticket_path) == sync[job]['accepted_sha256']
                assert ticket['protocol_sha256'] == sha(RECHECK/'protocol_v3.json')
                assert ticket['clean']
                base = ROOT/ticket['output']
                assert sha(base/'study_done.json') == ticket['study_done_sha256']
                assert sha(base/'resource_audit.json') == ticket['resource_audit_sha256']
                assert read(base/'resource_audit.json')['clean']
                done = read(base/'study_done.json')
                assert done['original_done_sha256'] == expected[job]['original_done_sha256']
                comparison = read(base/'input_comparison.json')
                assert comparison['identities_match']
                assert comparison['all_prefix_selected_ids_and_graph_outcomes_match']
            else:
                base = ROOT/'artifacts'/job
                done = read(base/'done.json')
            path = base/'timing_rows.json'
            assert sha(path) == done['exports'][str(path.relative_to(ROOT))]
            source_hashes[str(path.relative_to(ROOT))] = sha(path)
            rows = read(path)
            bykey = {(r['original_task_id'],r['seed'],r['method']):r for r in rows}
            assert len(bykey) == len(rows)
            wanted = sampling['records'][oid][kind]
            selected = [bykey[(s['task_id'],s['seed'],s['method'])] for s in wanted]
            assert len(selected) == 60
            cohort[kind][oid] = {}
            for method,ks in [('cma_j_esdp',[10]),('cma_hard',[10,30,60,110])]:
                trials = [r for r in selected if r['method'] == method]
                assert len(trials) == 30
                assert len({r['task_id'] for r in trials}) == 10
                assert {r['seed'] for r in trials} == {0,1,2}
                values = {'time':[], 'R_dec':[], 'R0':[], 'R_pass':[]}
                for k in ks:
                    outcomes = [r['ks_outcomes'][str(k)] for r in trials]
                    valid = [x is not None and bool(x['hard_pass'])
                             and x['c_star'] is not None and math.isfinite(x['c_star'])
                             for x in outcomes]
                    values['time'].append(float(np.mean([r['ks_runtime'][str(k)] for r in trials])))
                    values['R_pass'].append(float(np.mean(valid)))
                    values['R0'].append(float(np.mean([ok and x['c_star']==0 for ok,x in zip(valid,outcomes)])))
                    values['R_dec'].append(float(np.mean([
                        ok and x['c_star']<(math.inf if r['initial_c_star'] is None else r['initial_c_star'])
                        for ok,x,r in zip(valid,outcomes,trials)])))
                cohort[kind][oid][method] = dict(K=ks, **values)

    for font in Path('/usr/share/fonts/truetype/msttcorefonts').glob('Times_New_Roman*.ttf'):
        font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman'],
                        'mathtext.fontset':'stix','pdf.fonttype':42,'axes.linewidth':.6})
    fig,axes=plt.subplots(4,1,figsize=(1.85,2.62))
    fig.subplots_adjust(left=.23,right=.98,bottom=.10,top=.98,hspace=.70)
    panels=[('refinement','R_dec',r'$R_{\mathrm{dec}}$','(a) Refinement'),
            ('refinement','R0',r'$R_0$','(b) Refinement'),
            ('repair','R_pass',r'$R_{\mathrm{pass}}$','(c) Repair'),
            ('repair','R0',r'$R_0$','(d) Repair')]
    plot_data=[]
    for ax,(kind,metric,ylabel,title) in zip(axes,panels):
        ax.set_title(title,loc='left',fontsize=7,pad=.5)
        ax.set_ylabel(ylabel,fontsize=7,labelpad=1)
        ax.set_ylim(0,1)
        ax.set_yticks([0,.5,1])
        ax.spines[['top','right']].set_visible(False)
        ax.tick_params(length=2.5,width=.5,labelsize=6)
        ax.tick_params(axis='x',pad=.4)
        ax.grid(axis='y',color='.88',lw=.45)
        ax.set_axisbelow(True)
        if kind not in cohort:
            ax.set_xlim(0,1)
            ax.set_xticks([0])
            ax.text(.52,.5,'Timing under verification',fontsize=5.7,color='.45',
                    transform=ax.transAxes,ha='center',va='center')
            plot_data.append(dict(kind=kind,metric=metric,status='pending_clean_rechecks'))
            continue
        data={}
        for method,color,ls in [('cma_j_esdp','#006400','-'),('cma_hard','#3A8FB7','-')]:
            xs=np.array([cohort[kind][o][method]['time'] for o in objects])
            ys=np.array([cohort[kind][o][method][metric] for o in objects])
            x,y,lo,hi=xs.mean(0),ys.mean(0),ys.min(0),ys.max(0)
            ax.fill_between([0,*x],[0,*lo],[0,*hi],color=color,alpha=.35,lw=0)
            ax.plot([0,*x],[0,*y],ls=ls,color=color,lw=1.25)
            ax.plot(x,y,'o',color=color,ms=3.5,markeredgecolor='white',markeredgewidth=.35)
            data[method]=dict(x=x.tolist(),mean=y.tolist(),lo=lo.tolist(),hi=hi.tolist())
        ax.set_xlim(left=0)
        limits=ax.get_xlim()
        esdp=data['cma_j_esdp']
        ax.hlines(esdp['mean'][0],esdp['x'][0],limits[1],
                  colors='#006400',linestyles=(0,(3,2)),linewidth=.8,zorder=2.5)
        ax.set_xlim(limits)
        plot_data.append(dict(kind=kind,metric=metric,status='verified',**data))
    axes[-1].set_xlabel(r'Mean $T_{\mathrm{opt}}$ (s)',fontsize=6.5,labelpad=.5)
    fig.canvas.draw()
    pos=axes[-1].get_position()
    y_leg=axes[-1].xaxis.get_label().get_window_extent(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted()).y0-.004
    fig.legend(handles=[Line2D([0],[0],color=c,ls=ls,marker='o',lw=1.25,ms=3.5,
                    markeredgecolor='white',markeredgewidth=.35,label=label)
                for c,ls,label in [('#006400','-','ESDP-CMA'),('#3A8FB7','-','HGDP-CMA')]],
        frameon=False,loc='upper center',ncol=2,bbox_to_anchor=((pos.x0+pos.x1)/2,y_leg),
        handlelength=1.5,handletextpad=.25,fontsize=6.5,columnspacing=.6)
    fig.canvas.draw()
    content=fig.get_tightbbox(fig.canvas.get_renderer())
    width,height=124.28/72,209.18251/72
    assert content.width<=width and content.height<=height
    box=Bbox.from_bounds((content.x0+content.x1-width)/2,(content.y0+content.y1-height)/2,width,height)
    for ext in ('pdf','png'):
        fig.savefig(PROJECT/f'paper/imgs/verification_time_recheck_20261128.{ext}',
                    bbox_inches=box,pad_inches=0,dpi=300)
    plt.close(fig)
    record=dict(pending_jobs=pending,per_object=cohort,panels=plot_data,
                matched_task_time_and_rate_cohorts=True,tasks_per_object=10,seeds=[0,1,2],
                equal_object_means=True,display_anchor=[0,0],anchor_is_measured=False,
                esdp_horizontal_reference="From measured ESDP mean to right axis boundary",
                source_hashes=source_hashes,protocol_sha256=sha(RECHECK/'protocol_v3.json'),
                script_sha256=sha(Path(__file__)))
    (OUT/'figure_data.json').write_text(json.dumps(record,indent=2)+'\n')
    print('Pending clean timing jobs:',pending)


if __name__=='__main__':
    main()
