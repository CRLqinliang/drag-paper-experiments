"""Standalone training overview from audited, unchanged checkpoints."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

D=Path(__file__).resolve().parent
a=json.loads((D/'results.json').read_text())
objects=['bottle','bunny','big_screwer','mug','pitcher','long_bench','big_box']
names=['Bottle','Bunny','Big screwer','Mug','Pitcher','Long bench*','Big box*']
colors=plt.cm.tab10(np.arange(7))
fig,axes=plt.subplots(1,2,figsize=(13,4.9),gridspec_kw={'width_ratios':[1.1,1]})
for oid,name,color in zip(objects,names,colors):
    o=a['objects'][oid];curve=o['training_curve'];ep=[x['epoch'] for x in curve];ap=[x['val_auprc'] for x in curve]
    axes[0].plot(ep,ap,label=name,color=color,lw=1.7,ls='--' if oid in ['long_bench','big_box'] else '-')
    best=o['best_epoch'];axes[0].scatter([best],[curve[best-1]['val_auprc']],color=color,s=60,marker='*',zorder=4)
axes[0].set(xlabel='Epoch',ylabel='Validation AUPRC',title='Training convergence (star = saved best checkpoint)',ylim=(.45,1.005))
axes[0].grid(alpha=.2);axes[0].legend(fontsize=8,ncol=2,loc='lower right')
x=np.arange(7);w=.36
train=[a['objects'][o]['evaluation']['train']['G20']['f1'] for o in objects]
test=[a['objects'][o]['evaluation']['test']['G20']['f1'] for o in objects]
axes[1].bar(x-w/2,train,w,label='Train: fixed 2048-pose subset',color='#93b6d5')
bars=axes[1].bar(x+w/2,test,w,label='Test: complete saved split',color='#255a89')
axes[1].bar_label(bars,labels=[f'{v:.3f}' for v in test],padding=3,fontsize=8)
axes[1].set(xticks=x,xticklabels=names,ylabel='Node F1 on deployment G20',title='Training and test performance',ylim=(0,1.03))
axes[1].tick_params(axis='x',rotation=35);axes[1].grid(axis='y',alpha=.2);axes[1].set_axisbelow(True)
axes[1].legend(fontsize=8,loc='lower right')
fig.text(.5,.015,'* Long bench and Big box have spatial grid overlap between splits. Test rows are distinct, but not strict spatial holdouts.\nAll thresholds and checkpoints are frozen. No retraining or tuning was performed for this audit.',ha='center',fontsize=9)
fig.tight_layout(rect=[0,.11,1,1]);fig.savefig(D/'training_overview.png',dpi=180);plt.close(fig)
print(D/'training_overview.png')
