"""Render completed dense-reference sensitivity data and update only Fig.9 in the manuscript."""
from pathlib import Path
import hashlib
import json
import math
import re
import shutil
import subprocess
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parents[1]
PAPER=PROJECT/'paper'
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    if (ROOT/'PUBLISHED.json').exists():
        print('Already published; preserving subsequent manuscript edits',flush=True)
        return
    done=read(ROOT/'COMPLETE.json')
    for rel,h in done['exports'].items():assert sha(ROOT/rel)==h,rel
    summary=read(ROOT/'summary.json');protocol=read(ROOT/'protocol.json')
    verified=read(ROOT/'VERIFIED.json')
    assert verified['summary_sha256']==sha(ROOT/'summary.json') and verified['all_sample_collisions_rechecked']
    assert summary['n_tasks']==30 and summary['n_evaluations']==750 and summary['dense_reference_all_passed']
    aa=protocol['alpha'];tt=protocol['tau_deg'];grid=summary['grid']
    for p in Path('/usr/share/fonts/truetype/msttcorefonts').glob('Times_New_Roman*.ttf'):
        font_manager.fontManager.addfont(str(p))
    plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','Times'],
        'mathtext.fontset':'stix','font.size':7,'pdf.fonttype':42,'ps.fonttype':42,'axes.linewidth':.6})
    zero=np.array([[next(r['R0'] for r in grid if r['alpha']==a and r['tau_joint_deg']==t) for a in aa] for t in tt])
    cost=np.array([[next(r['mean_c_star'] for r in grid if r['alpha']==a and r['tau_joint_deg']==t) for a in aa] for t in tt],float)
    fig,axes=plt.subplots(1,2,figsize=(3.5,1.4),layout='constrained')
    for ax,z,title,limits in zip(axes,[zero,cost],['(a) Zero-release rate',r'(b) Mean $C^\star$'],[(0,1),(0,max(1.,float(np.nanmax(cost))))]):
        im=ax.imshow(z,origin='lower',aspect='auto',cmap='RdBu_r',alpha=.65,vmin=limits[0],vmax=limits[1])
        ax.set_xticks(range(5),[f'{x:g}' for x in aa],fontsize=6)
        ax.set_yticks(range(5),[f'{x:g}' for x in tt],fontsize=6)
        ax.set(xlabel=r'$\eta$',ylabel=r'$\Delta q_{\max}$ (deg)',title=title)
        for i in range(5):
            for j in range(5):
                label='--' if not np.isfinite(z[i,j]) else f'{z[i,j]:.2f}'
                ax.text(j,i+.34 if (i,j)==(3,2) else i,label,ha='center',va='center',fontsize=6,color='white')
        ax.plot(2,(np.rad2deg(.3)-tt[0])/(tt[1]-tt[0]),marker='*',color='white',markeredgecolor='black',ms=6)
        fig.colorbar(im,ax=ax,fraction=.047,pad=.03).ax.tick_params(labelsize=6)
    stem='discretization_dense_c0_sensitivity_20261127'
    for ext in ('pdf','png'):fig.savefig(PAPER/'imgs'/f'{stem}.{ext}',dpi=300,bbox_inches='tight',pad_inches=.025)
    plt.close(fig)
    text=(PAPER/'main.tex').read_text()
    backup=ROOT/'paper_before_publication';backup.mkdir(exist_ok=True)
    shutil.copy2(PAPER/'main.tex',backup/'main.tex')
    old='imgs/discretization_c0_sensitivity_20261127.pdf'
    assert text.count(old)==1,'Fig.9 include changed; review required before manuscript update'
    text=text.replace(old,f'imgs/{stem}.pdf')
    label=text.index(r'\label{fig:discretization_sensitivity}')
    begin=text.rindex(r'\caption{',0,label)
    caption=(r'\caption{Discretization sensitivity of $30$ dense-validated zero-release Bottle splines. '
        r'(a)~Zero-release rate $R_0$ over all $30$ trajectories. '
        r'(b)~Mean $C^\star$ over graph-valid trajectories. Stars: $\eta=1$, $\Delta q_{\max}=0.3$\,rad.}'+'\n')
    text=text[:begin]+caption+text[label:]
    section=text.index(r'\label{sec:appendix_discretization}')
    begin=text.index(r'$\eta$ scales',section)
    end=text.index('A transfer is checked',begin)
    rate_min,rate_max=100*float(zero.min()),100*float(zero.max())
    failures=sum(r['graph_invalid_count'] for r in grid)
    if np.isclose(rate_min,rate_max):finding=f'Zero-release rate is ${rate_min:.1f}\\%$ throughout the grid.'
    else:finding=f'Zero-release rate ranges from ${rate_min:.1f}\\%$ to ${rate_max:.1f}\\%$ across the grid.'
    paragraph=(r'$\eta$ scales the resampling steps in Sec.~\ref{sec:experiments}. '
        r'With the robot and scene fixed, we use Bottle as a representative object. '
        r'We freeze $30$ cubic B-splines admitting a collision-free drag under one FPS20 grasp and analytic branch on nested $1$\,mm/$0.005$\,rad and $0.5$\,mm/$0.0025$\,rad grids, with a fixed $0.05$\,rad joint-step bound. '
        r'Figure~\ref{fig:discretization_sensitivity} varies $\eta$ and $\Delta q_{\max}$ while keeping the continuous curves fixed. '
        + r'\rev{'+finding+'} '
        + ('All $750$ sampled graphs remain valid.' if not failures else '')+'\n')
    text=text[:begin]+paragraph+text[end:]
    (PAPER/'main.tex').write_text(text)
    with (ROOT/'latex_build.log').open('w') as log:
        subprocess.run(['latexmk','-pdf','-interaction=nonstopmode','-halt-on-error','main.tex'],cwd=PAPER,stdout=log,stderr=subprocess.STDOUT,check=True)
    log=(PAPER/'main.log').read_text()
    assert 'Overfull' not in log and 'undefined' not in log,'Review LaTeX warnings'
    # Save the actual Fig.9 page for the agent's visual review.
    output=subprocess.check_output(['pdftotext','-layout',str(PAPER/'main.pdf'),'-'],text=True)
    page=next(i+1 for i,s in enumerate(output.split('\f')) if 'Fig. 9.' in s)
    subprocess.run(['pdftoppm','-f',str(page),'-l',str(page),'-r','110','-png',str(PAPER/'main.pdf'),str(ROOT/'paper_review')],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    save={'published_at':time.time(),'protocol_sha256':sha(ROOT/'protocol.json'),'summary_sha256':sha(ROOT/'summary.json'),
        'main_tex_sha256':sha(PAPER/'main.tex'),'main_pdf_sha256':sha(PAPER/'main.pdf'),
        'figure_pdf_sha256':sha(PAPER/'imgs'/f'{stem}.pdf'),'figure_png_sha256':sha(PAPER/'imgs'/f'{stem}.png'),
        'R0_min':float(zero.min()),'R0_max':float(zero.max()),'graph_invalid_evaluations':failures,
        'dense_reference':True,'verified_sha256':sha(ROOT/'VERIFIED.json'),'n_tasks':30,'n_evaluations':750,'white_cell_values':True,'visual_review_pending':True,'review_page':page}
    (ROOT/'PUBLISHED.json').write_text(json.dumps(save,indent=2)+'\n')
    print('Published new C0 Fig.9:',save,flush=True)


if __name__=='__main__':main()
