"""Publish full-cohort, untimed prefix rates while resource checks are pending."""
from pathlib import Path
import json
import hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox

PROJECT = Path(__file__).resolve().parents[2]
ROOT = PROJECT / 'ral_v2/analytic_g20_100k80_20261126'
OUT = PROJECT / 'paper/updates/20261128_fig6_origin_anchor'


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    summary = ROOT / 'artifacts/summary'
    done = read(summary / 'done.json')
    for name in ('curves.json', 'results.json'):
        p = summary / name
        assert sha(p) == done['exports'][str(p.relative_to(ROOT))]
    curves, results = read(summary / 'curves.json'), read(summary / 'results.json')
    objects = read(ROOT / 'manifest.json')['objects']
    per = {}
    source_hashes = {}
    for oid in objects:
        per[oid] = {}
        for kind in ('refinement', 'repair'):
            base = ROOT / 'data' / oid / 'results' / f'RAL_paired_{read(ROOT / "manifest.json")["campaign"]}_G20_{kind}'
            trials = [json.loads(line) for line in (base / 'trials.jsonl').read_text().splitlines() if line.strip()]
            bykey = {(x['task_id'], x['seed'], x['method']): x for x in trials}
            per[oid][kind] = {}
            for method in ('cma_j_esdp', 'cma_hard'):
                rows = [x for x in curves[oid][kind] if x['method'] == method]
                assert len(rows) == 180 and len({(x['task_id'], x['seed']) for x in rows}) == 180
                hs = rows[0]['shortlist_curve']['H']
                metrics = {key: [] for key in ('R0', 'R_dec', 'R_pass')}
                for row in rows:
                    trial = bykey[row['task_id'], row['seed'], method]
                    path = base / trial['candidate_json']
                    blob = read(path)
                    source_hashes[str(path.relative_to(ROOT))] = sha(path)
                    candidates = {x['candidate_id']: x for x in (blob.get('verified_anytime') or blob['verified'])}
                    prefix = row['shortlist_curve']
                    assert prefix['H'] == hs
                    cs = [None if cid is None else candidates[cid] for cid in prefix['selected_ids']]
                    computed_r0 = [float(x is not None and x['c_star'] == 0) for x in cs]
                    assert computed_r0 == prefix['R0']
                    metrics['R0'].append(computed_r0)
                    metrics['R_pass'].append([float(x is not None and x['hard_pass']) for x in cs])
                    metrics['R_dec'].append([float(x is not None and x['c_star'] < row['initial_c_star']) for x in cs])
                per[oid][kind][method] = dict(H=hs, n=180,
                    **{key: np.mean(value, axis=0).tolist() for key, value in metrics.items()})
                i = hs.index(10 if method == 'cma_j_esdp' else 110)
                for key in metrics:
                    assert np.isclose(per[oid][kind][method][key][i], results['optimization'][oid][kind][method][key], atol=1e-12)
    def aggregate(kind, method, metric, ks):
        y = np.array([[per[o][kind][method][metric][per[o][kind][method]['H'].index(k)] for k in ks] for o in objects])
        return dict(x=ks, mean=y.mean(axis=0).tolist(), lo=y.min(axis=0).tolist(), hi=y.max(axis=0).tolist())
    for f in Path('/usr/share/fonts/truetype/msttcorefonts').glob('Times_New_Roman*.ttf'):
        font_manager.fontManager.addfont(str(f))
    plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman'],
        'mathtext.fontset':'stix','font.size':6.5,'pdf.fonttype':42,'axes.linewidth':.6})
    def style(ax):
        ax.spines[['top','right']].set_visible(False)
        ax.tick_params(length=2,width=.5,pad=.8,labelsize=5.8)
        ax.grid(axis='y',color='.88',lw=.45)
        ax.set_axisbelow(True)
    def save(fig, name, **kwargs):
        for ext in ('pdf','png'):
            fig.savefig(PROJECT / f'paper/imgs/{name}.{ext}',dpi=300, **kwargs)
        plt.close(fig)
    panels = [('refinement','R_dec',r'$R_{\rm dec}$','(a) Refinement'),
              ('refinement','R0',r'$R_0$','(b) Refinement'),
              ('repair','R_pass',r'$R_{\rm pass}$','(c) Repair'),
              ('repair','R0',r'$R_0$','(d) Repair')]
    # Original anytime_cost.py geometry, typography, palette and shared legend.
    fig, axes = plt.subplots(4,1,figsize=(1.85,2.62))
    fig.subplots_adjust(left=.23,right=.98,bottom=.10,top=.98,hspace=.70)
    figure6 = []
    for ax,(kind,metric,label,title) in zip(axes,panels):
        hard = aggregate(kind,'cma_hard',metric,[10,30,60,110])
        soft = aggregate(kind,'cma_j_esdp',metric,[10])
        # Origin is a display anchor, not an additional measured rate.
        ax.fill_between([0,*hard['x']],[0,*hard['lo']],[0,*hard['hi']],color='#3A8FB7',alpha=.35,lw=0)
        ax.plot([0,*hard['x']],[0,*hard['mean']],'--',color='#3A8FB7',lw=1.25)
        ax.plot(hard['x'],hard['mean'],'o',color='#3A8FB7',ms=3.5,
                markeredgecolor='white',markeredgewidth=.35)
        ax.fill_between([0,*soft['x']],[0,*soft['lo']],[0,*soft['hi']],color='#006400',alpha=.35,lw=0)
        ax.plot([0,*soft['x']],[0,*soft['mean']],'-',color='#006400',lw=1.25)
        ax.errorbar(soft['x'],soft['mean'],yerr=[np.subtract(soft['mean'],soft['lo']),np.subtract(soft['hi'],soft['mean'])],
                    color='#006400',fmt='o',ms=3.5,lw=.8,capsize=1.5,
                    markeredgecolor='white',markeredgewidth=.35)
        ax.set(xlim=(0,116),ylim=(0,1),xticks=[0,10,30,60,110],yticks=[0,.5,1])
        ax.set_ylabel(label,fontsize=7,labelpad=1)
        ax.set_title(title,fontsize=7,pad=.5,loc='left')
        style(ax)
        ax.tick_params(axis='y',labelsize=6)
        ax.tick_params(length=2.5)
        ax.tick_params(axis='x',labelsize=6,pad=.4)
        figure6.append(dict(kind=kind,metric=metric,hard=hard,soft=soft))
    axes[-1].set_xlabel(r'$N_{\rm ver}$',fontsize=6.5,labelpad=.5)
    fig.canvas.draw()
    pos=axes[-1].get_position()
    y_leg=axes[-1].xaxis.get_label().get_window_extent(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted()).y0-.004
    fig.legend(handles=[
        Line2D([0],[0],color='#006400',marker='o',lw=1.25,ms=3.5,markeredgecolor='white',markeredgewidth=.35,label='ESDP-CMA'),
        Line2D([0],[0],color='#3A8FB7',ls='--',marker='o',lw=1.25,ms=3.5,markeredgecolor='white',markeredgewidth=.35,label='HGDP-CMA')],
        frameon=False,loc='upper center',ncol=2,bbox_to_anchor=((pos.x0+pos.x1)/2,y_leg),
        handlelength=1.5,handletextpad=.25,fontsize=6.5,columnspacing=.6)
    fig.canvas.draw()
    content=fig.get_tightbbox(fig.canvas.get_renderer())
    # Preserve the original cropped PDF page without rescaling fonts or axes.
    old_w,old_h=124.28/72,209.18251/72
    bounds=Bbox.from_bounds((content.x0+content.x1-old_w)/2,
                           (content.y0+content.y1-old_h)/2,old_w,old_h)
    assert content.width<=old_w and content.height<=old_h
    save(fig,'verification_budget_ready_20261128',bbox_inches=bounds,pad_inches=0)
    # task_time_c.py's original 216.139375 x 138.78448625 pt canvas.
    page_w, top_h = 216.139375, 60.
    ax_h = 1.5*.5*(.47*166.7645)
    bottom_h = ax_h+20.
    page_h = top_h+bottom_h
    fig=plt.figure(figsize=(page_w/72,page_h/72))
    gs=fig.add_gridspec(1,3,wspace=.48,left=.09,right=.985,
        top=(bottom_h+.90*top_h)/page_h,bottom=(bottom_h+.36*top_h)/page_h)
    axes=[fig.add_subplot(gs[0,i]) for i in range(3)]
    figure7 = []
    for ax, metric,label,title in zip(axes,['R_dec','R0'],[r'$R_{\rm dec}$',r'$R_0$'],['(a)','(b)']):
        a=aggregate('refinement','cma_j_esdp',metric,[1,3,5,10])
        ax.fill_between(a['x'],a['lo'],a['hi'],color='#B7D3EA',alpha=.55,lw=0)
        ax.plot(a['x'],a['mean'],'o-',color='black',lw=1.15,ms=3,
                markeredgecolor='white',markeredgewidth=.35)
        ax.axvline(3,ls='--',color='.55',lw=.6)
        ax.set(xlim=(.2,11),ylim=(0,1),xticks=[1,3,5,10],yticks=[0,.5,1])
        ax.set_xlabel(r'$K_s$',fontsize=6.5,labelpad=1)
        ax.set_ylabel(label,fontsize=6.5,labelpad=.5)
        ax.set_title(title,loc='left',fontsize=7,pad=.5)
        style(ax)
        figure7.append(dict(metric=metric,**a))
    def pending(ax,title,text):
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color('.75')
            spine.set_linewidth(.5)
        ax.set_title(title,loc='left',fontsize=7,pad=2)
        ax.text(.5,.5,text,transform=ax.transAxes,ha='center',va='center',
                fontsize=5 if title=='(c)' else 6,color='.4')
    pending(axes[2],'(c)','Optimization time\npending verification')
    pending(fig.add_axes([20/page_w,10/page_h,.235,ax_h/page_h]),'(d)',
            'Full-plan success\npending verification')
    pending(fig.add_axes([.46,10/page_h,.525,ax_h/page_h]),'(e)',
            'Task-time breakdown\npending verification')
    save(fig,'shortlist_rates_ready_20261128')
    record=dict(source_summary_sha256=sha(summary/'results.json'), source_curves_sha256=sha(summary/'curves.json'),
        original_geometry_sha256=source_hashes, per_object=per, figure6=figure6, figure7=figure7,
        all_rates_full_60_tasks_3_seeds=True, equal_object_means=True, range_over_objects=True,
        figure6_display_anchor=[0,0], figure6_anchor_is_measured=False,
        timed_or_planning_results_published=False, no_new_experiments_run=True,
        script_sha256=sha(Path(__file__)))
    (OUT/'figure_data.json').write_text(json.dumps(record,indent=2)+'\n')
    print('Published untimed full-cohort rates. Fig7 K=3:',[x['mean'][1] for x in figure7])


if __name__ == '__main__':
    main()
