"""Plot the frozen Fig.6 examples with a budget color bar and stable poses."""
from pathlib import Path
import hashlib
import json
import math
import subprocess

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
MARKERS=P/'paper/updates/20261130_fig6_broken_waypoints'
FIGURE_UPDATE=P/'paper/updates/20261130_fig6_red_marker_edges'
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
    # Keep the manuscript's JPEG-only asset directory. Intermediate vector and
    # raster files belong to the update record, at the existing 600 dpi.
    FIGURE_UPDATE.mkdir(parents=True,exist_ok=True)
    vector=FIGURE_UPDATE/'figure.pdf'
    fig.savefig(vector,dpi=300,bbox_inches=bbox,pad_inches=0)
    subprocess.run(['pdftoppm','-r','600','-singlefile','-png',str(vector),
                    str(FIGURE_UPDATE/'figure')],check=True)
    from PIL import Image
    with Image.open(FIGURE_UPDATE/'figure.png') as image:
        image.convert('RGB').save(P/'paper/imgs/fig06_trajectory_examples.jpg',
            quality=98,subsampling=0,optimize=True,dpi=(600,600))
    plt.close(fig)


def main():
    manifest=read(R/'manifest.json')
    illustrative={}
    frozen=read(OUT/'fig6_top10_data.json')
    for item in frozen['illustrations']:
        oid,kind,tid=item['object_id'],item['kind'],item['task_id']
        base=R/f'data/{oid}/results'/f"RAL_paired_{manifest['campaign']}_G20_{kind}"
        rows=[json.loads(line) for line in (base/'trials.jsonl').read_text().splitlines()]
        row=next(r for r in rows if r['method']=='cma_j_esdp' and r['seed']==0 and r['task_id']==tid)
        candidate=base/row['candidate_json']
        assert sha(candidate)==frozen['source_sha256'][str(candidate.relative_to(R))]
        illustrative[oid,kind,tid]=(base,row,read(candidate))
    for font in Path('/usr/share/fonts/truetype/msttcorefonts').glob('Times_New_Roman*.ttf'):
        font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','Times'],
        'mathtext.fontset':'stix','font.size':7,'pdf.fonttype':42,'ps.fonttype':42,'axes.linewidth':.6})
    choices=[('refinement','mug','d3549251'),('refinement','bunny','9a864230'),
             ('refinement','big_screwer','8ca186e6'),('repair','bottle','48ab17d1'),
             ('repair','big_screwer','c3b2366f'),('repair','mug','46234e89')]
    fig,axes=plt.subplots(2,6,figsize=(5.19,1.96),
                         gridspec_kw={'height_ratios':[3.4,.85],'hspace':.67,'wspace':.85})
    chosen=[];cmap=plt.get_cmap('winter')
    broken_records=read(MARKERS/'broken_waypoints.json')['panels']
    plotted_markers=[]
    pose_contexts=[]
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
        js=[];picks=[];path_extents=[init[:,:2]]
        for j,b in enumerate(B):
            s=select(blob['verified'],b)
            js.append(np.nan if s is None else s['j_shgdp']);picks.append(None if s is None else s['candidate_id'])
            if s is None:
                continue
            se2=init if s['candidate_id']=='tau0' else np.asarray(resample_once(ctrls[index[s['candidate_id']]],
                **cfg.resample_kwargs,degree=cfg.degree).se2)
            color=cmap(.15+.75*j/8);ax.plot(se2[:,0],se2[:,1],color=color,lw=.9)
            pts=se2[::max(1,len(se2)//6)];scale=max(np.ptp(se2[:,:2],axis=0).max()*.11,.02)
            path_extents.extend([se2[:,:2], pts[:,:2]+scale*np.column_stack([np.cos(pts[:,2]),np.sin(pts[:,2])])])
            ax.quiver(pts[:,0],pts[:,1],scale*np.cos(pts[:,2]),scale*np.sin(pts[:,2]),
                      angles='xy',scale_units='xy',scale=1,color=color,width=.01)
        broken=np.array([],dtype=int)
        if kind=='repair':
            record=next(r for r in broken_records if r['object_id']==oid and r['task_id']==row['task_id'])
            assert sha(base/row['candidate_npz'])==record['candidate_sha256']
            mask_path=Path(record['mask_path'])
            assert sha(mask_path)==record['mask_sha256']
            with np.load(mask_path) as masks:
                assert np.array_equal(masks['se2'],init)
                broken=np.flatnonzero(~masks['valid'].any(axis=1))
                assert broken.tolist()==record['broken_indices']
            ax.scatter(init[broken,0],init[broken,1],s=9,color='#d62728',
                       edgecolors='#d62728',linewidths=.25,zorder=7)
        else:
            assert row['initial_hard_pass']
        plotted_markers.append(dict(panel=chr(105+i),object_id=oid,kind=kind,
                                    task_id=row['task_id'],broken_indices=broken.tolist()))
        ax.scatter(init[[0,-1],0],init[[0,-1],1],color='k',s=7,zorder=8)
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
        pose_contexts.append(dict(object_id=oid,task_id=row['task_id'],path_extents=path_extents))
    fig.subplots_adjust(left=.06,right=.88,bottom=.16,top=.94)
    from paper.imgs_program import fig6_stable_pose_insets as stable_poses
    stable_poses.OUT=FIGURE_UPDATE/'stable_poses'
    stable_poses.decorate(fig,axes,pose_contexts)
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from matplotlib.cm import ScalarMappable
    palette=ListedColormap([cmap(.15+.75*j/8) for j in range(9)])
    norm=BoundaryNorm(np.arange(-.5,9,1),9)
    cax=fig.add_axes([.91,.16,.013,.78])
    cb=fig.colorbar(ScalarMappable(norm=norm,cmap=palette),cax=cax,ticks=range(9))
    cb.set_ticklabels(['0','.025','.05','.1','.2','.4','.8','1.6','3.2'])
    cb.ax.tick_params(labelsize=5.5,length=2,pad=1)
    cb.set_label(r'$B_{\rm def}$',fontsize=7,labelpad=2)
    frozen=read(OUT/'fig6_top10_data.json')['illustrations']
    assert chosen==frozen, 'Selected trajectories must be unchanged'
    (FIGURE_UPDATE/'plotted_markers.json').write_text(json.dumps(plotted_markers,indent=2)+'\n')
    savefig(fig,'b_traj_row_new_ebm','before_b_traj_all110.pdf')

if __name__=='__main__':
    main()
