"""Publish verified graph-handoff timing and the completed C2 supplement.

Panels a-c use the frozen published top panel. Panel d retains the original
cohort. Only panel e combines its original paired observations with the
prospectively frozen supplement, under the same object-equal aggregation.
"""
from pathlib import Path
import hashlib
import importlib.util
import json
import shutil
import subprocess

PAPER=Path(__file__).resolve().parents[1]
PROJECT=PAPER.parent
ROOT=PROJECT/'ral_v2/analytic_g20_100k80_20261126'
SOURCE=ROOT/'fig7_graph_reuse_20261128/component_reuse_v3'
SUPP=SOURCE/'c2_supplement'
OUT=PAPER/'updates/20261128_fig7_graph_reuse'
FIG=PAPER/'imgs/task_time_graph_reuse_20261128.pdf'

def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
def task_count(rows):return len({(r['object_id'],r['task_id']) for r in rows})
def both_success(r):
    return all(any(x.get('ok') for g in (r.get(side) or {}).get('draws',[]) for x in g)
        for side in ('tau0','winner'))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    # Backups are never refreshed by rerunning this generator.
    for src,name in [(PAPER/'main.tex','before_main.tex'),(PAPER/'main.pdf','before_main.pdf'),
                     (PAPER/'imgs/task_time_rechecked_20261128.pdf','before_fig7.pdf')]:
        if not (OUT/name).exists():shutil.copy2(src,OUT/name)
    for folder in (SOURCE,SUPP):
        for rel,h in read(folder/'REVIEW_READY.json')['exports'].items():assert sha(folder/rel)==h,rel
    assert read(SUPP/'COMPLETE.json')['all_three_services_exited_successfully']
    original=[json.loads(s) for s in (SOURCE/'paired_time_rows.jsonl').read_text().splitlines() if s.strip()]
    supplement=read(SUPP/'all_optimization_and_planning_rows.json')
    assert len(original)==343 and len(supplement)==60
    supplementary_timed=[dict(r,supplementary_cohort='frozen_unused_initial_C2_20_tasks')
                         for r in supplement if r['planning_performed']]
    assert len(supplementary_timed)==19
    assert all(r['tau0_c']==2 and r['selected_c']==1 for r in supplementary_timed)
    assert sum(both_success(r) for r in supplementary_timed)==3
    assert task_count([r for r in supplementary_timed if both_success(r)])==1
    original_ids={(r['object_id'],r['task_id']) for r in original}
    assert not original_ids & {(r['object_id'],r['task_id']) for r in supplement}
    combined=original+supplementary_timed
    data=OUT/'fig7e_combined_rows.jsonl'
    data.write_text(''.join(json.dumps(r)+'\n' for r in combined))
    spec=importlib.util.spec_from_file_location('original_fig7_plot',PAPER/'imgs_program/task_time_c.py')
    plot=importlib.util.module_from_spec(spec);spec.loader.exec_module(plot)
    plot.DATA_C=data;bars=plot._bar_stats()
    original_full=SOURCE.parent/'frozen_previous_rows.jsonl'
    plot.DATA_C=original_full;outcomes=plot._outcome_stats()
    assert outcomes==read(SOURCE/'results.json')['outcomes']
    expected={('1','0'):(212,80),('2','1'):(6,2),('2','0'):(23,9),('1','1'):(102,51)}
    groups={}
    for key,(n,tasks) in expected.items():
        rs=[r for r in combined if both_success(r) and not r.get('skip') and
            r.get('executed_id') not in (None,'tau0') and
            (plot._bin(r['tau0_c']),plot._bin(r['executed_c']))==key]
        assert len(rs)==n and task_count(rs)==tasks
        s=bars[key]
        assert s['n_trial']==n
        groups['->'.join(key)]=dict(n_task_seed_runs=n,n_independent_tasks=tasks,
            n_objects=s['n_obj'],mean_components_s=s['mean'].tolist(),
            baseline_total_s=float(sum(s['mean'][:2])),optimized_total_s=float(sum(s['mean'][2:])),
            object_range_baseline_s=[float(s['total_lo'][0]),float(s['total_hi'][0])],
            object_range_optimized_s=[float(s['total_lo'][1]),float(s['total_hi'][1])])
    top=PAPER/'updates/20261128_recheck_final/fig7_top.pdf'
    bottom=plot._bottom_panel(bars,outcomes)
    plot.OUT=FIG;plot._compose(top,bottom)
    from pypdf import PdfReader
    previous=PdfReader(str(OUT/'before_fig7.pdf')).pages[0]
    current=PdfReader(str(FIG)).pages[0]
    assert tuple(previous.mediabox)==tuple(current.mediabox),'Original figure size must be preserved'
    subprocess.run(['pdftoppm','-png','-singlefile','-scale-to','1800',str(FIG),str(OUT/'fig7-preview')],check=True)
    sources=[SOURCE/'COMPLETE.json',SOURCE/'REVIEW_READY.json',SOURCE/'PREPARED.json',
        SOURCE/'paired_time_rows.jsonl',SUPP/'COMPLETE.json',SUPP/'REVIEW_READY.json',
        SUPP/'all_optimization_and_planning_rows.json',SUPP/'READY.json',top,
        PAPER/'imgs_program/task_time_c.py',Path(__file__)]
    save(OUT/'figure_data.json',dict(groups=groups,panel_d=outcomes,
        timing_components='Uniform audited original same-SSH components with freshly measured graph retention/handoff, plus fresh supplementary optimization and planning.',
        averaging='Equal weight to represented objects, preserving original Fig7(e) aggregation.',
        supplementary_cohort='20 frozen unused initial-C2 tasks, 3 seeds each. Only C2->C1 transitions received downstream planning. Three paired-success runs from one Pitcher task enter panel e.',
        supplementary_data_added_to_panels=['e'],original_top_panel_preserved=True,
        original_panel_d_cohort_and_values_preserved=True,
        page_size_pt=[float(current.mediabox.width),float(current.mediabox.height)],
        sources_sha256={str(p.relative_to(PROJECT)):sha(p) for p in sources},
        exports_sha256={str(p.relative_to(PROJECT)):sha(p) for p in [FIG,data,OUT/'fig7-preview.png']}))
    print(json.dumps(groups,indent=2))

if __name__=='__main__':main()
