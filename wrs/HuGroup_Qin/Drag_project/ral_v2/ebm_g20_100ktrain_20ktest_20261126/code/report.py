"""Report completed training only after both variants of every object pass."""
import json
import os
import numpy as np
from data import ROOT,ORDER,read,save,sha

def main():
    models={};probes={};curves={}
    for oid in ORDER:
        models[oid]={}
        for variant in ('fa','go'):
            out=ROOT/'artifacts'/f'train_{oid}_{variant}'
            done=read(out/'done.json');assert done['protocol_sha256']==sha(ROOT/'protocol.json')
            for rel,expected in done['exports'].items():assert sha(ROOT/rel)==expected
            result=read(out/'comparison.json');assert result['completed_epochs']==80
            models[oid][variant]=result
            curves[(oid,variant)]=[json.loads(line) for line in (out/'curve.jsonl').read_text().splitlines() if line.strip()]
        probes[oid]=read(ROOT/'artifacts'/f'train_{oid}_fa'/'refinement_probe.json')
        assert probes[oid]['complete']
    save(ROOT/'summary.json',{'complete':True,'models':models,'refinement_probes':probes,
        'training_poses_each':100000,'validation_poses_each':10000,'calibration_poses_each':10000,
        'test_poses_each':20000,'grasp_count':20,'epochs_each':80,'protocol_sha256':sha(ROOT/'protocol.json')})
    lines=['七物体 EBM 训练报告','', '统一 FPS20，训练100k、验证10k、校准10k、测试20k不同位姿，全部完成80 epochs。',
        '各模型按验证集 AUPRC 选择最佳 checkpoint，校准仅使用校准集。',
        '新旧模型在完全相同的本轮20k测试集上评价。FA评价抓取—branch节点，GO评价抓取节点，两者指标不直接横比。','',
        '物体 | FA最佳epoch | FA旧F1 -> 新F1 | FA旧AP -> 新AP | GO旧F1 -> 新F1']
    for oid in ORDER:
        fa=models[oid]['fa'];go=models[oid]['go'];o=fa['old_on_same_test'];n=fa['new']
        lines.append(f"{oid} | {fa['best_epoch']} | {o['f1']:.4f} -> {n['f1']:.4f} | {o['auprc']:.4f} -> {n['auprc']:.4f} | {go['old_on_same_test']['f1']:.4f} -> {go['new']['f1']:.4f}")
    lines+=['','Refinement固定候选池诊断：','统计已被硬检查确认的C*=0候选是否进入Top10。新Top10中尚未检查的候选单独计数，因此以下不是新优化实验的R0。']
    for oid in ORDER:
        p=probes[oid];s=p['scores']['esdp'];lines.append(f"{oid}: 已知C0命中 {s['old_known_C0_hits']} -> {s['new_known_C0_hits']} / {p['eligible_cases']}, 新Top10尚未验证候选数 {s['new_unverified_top10_candidates']}")
    lines+=['','本轮模型尚未替换旧主实验中的模型，需后续使用新模型重新生成优化候选才能报告新的主表Refinement结果。']
    (ROOT/'training_report.txt').write_text('\n'.join(lines)+'\n')
    os.environ.setdefault('MPLCONFIGDIR','/tmp/drag_g20_mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(13,4.7))
    for oid in ORDER:
        curve=curves[(oid,'fa')];axes[0].plot([r['epoch'] for r in curve],[r['val_auprc'] for r in curve],label=oid)
    axes[0].set(xlabel='Epoch',ylabel='Validation AUPRC',title='G20 / 100k training poses / 80 epochs')
    axes[0].legend(fontsize=8);axes[0].grid(alpha=.2)
    x=np.arange(len(ORDER));axes[1].bar(x-.18,[models[o]['fa']['old_on_same_test']['f1'] for o in ORDER],.36,label='Previous model')
    axes[1].bar(x+.18,[models[o]['fa']['new']['f1'] for o in ORDER],.36,label='New model')
    axes[1].set(xticks=x,xticklabels=ORDER,ylabel='FA node F1',title='Both models on the same 20k test poses',ylim=(0,1))
    axes[1].tick_params(axis='x',rotation=35);axes[1].legend();axes[1].grid(axis='y',alpha=.2)
    fig.tight_layout();fig.savefig(ROOT/'training_comparison.png',dpi=180);plt.close(fig)
    print('\n'.join(lines),flush=True)

if __name__=='__main__':main()
