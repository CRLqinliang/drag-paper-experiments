"""Local-only completion review. Leaves the manuscript and old figures intact."""
from pathlib import Path
from collections import defaultdict
import hashlib
import importlib.util
import json
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PROJECT=ROOT.parents[1]
sys.path.insert(0,str(PROJECT))
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2)+'\n')


def review():
    import numpy as np
    complete=read(HERE/'COMPLETE.json');verified=read(HERE/'LOCAL_VERIFIED.json')
    assert verified['jobs']==85 and verified['all_exports_and_clean_resource_audits_verified']
    assert complete['protocol_sha256']==verified['protocol_sha256']==sha(HERE/'protocol.json')
    prot=read(HERE/'protocol.json');rows=[];changes=[];proofs=0
    for job in prot['order']:
        p=HERE/'accepted'/f'{job}.json';assert sha(p)==complete['accepted'][p.name]
        ticket=read(p);out=ROOT/ticket['output']
        assert sha(out/'done.json')==ticket['study_done_sha256']
        assert sha(out/'resource_audit.json')==ticket['resource_audit_sha256']
        assert read(out/'resource_audit.json')['clean']
        for rel,h in read(out/'done.json')['exports'].items():assert sha(ROOT/rel)==h,rel
        if job=='equivalence':
            eq=read(out/'equivalence.json')
            assert eq['all_seven_contexts_equal'] and eq['all_28_graph_masks_bitwise_equal']
            continue
        measured=read(out/'rows.json');expected=prot['jobs'][job]['cases']
        assert {r['key'] for r in measured}=={c['key'] for c in expected}
        by={c['key']:c['previous'] for c in expected}
        for r in measured:
            old=by[r['key']];assert r.get('skip')==old.get('skip')
            if r.get('skip'):continue
            for field in ['selected_id','selected_c','tau0_c','ks']:
                assert r[field]==old[field],(r['key'],field)
            assert r['frozen_proposal_clock_reused'] and not r['graph_recomputed_downstream']
            assert r['optimization_preverification_s']==old['optimization_preverification_s']
            assert np.isclose(r['t_opt'],r['optimization_preverification_s']+r['fresh_top3_verification_s'])
            assert r['downstream_verification_s']==r['graph_handoff_s']>=0
            assert sha(ROOT/r['graph_proof']['mask_file'])==r['graph_proof']['mask_sha256']
            proofs+=1
        rows+=measured
        changes+=read(out/'input_comparison.json')['planning_outcome_changes']
    assert len(rows)==1260 and len({r['key'] for r in rows})==1260 and proofs==1254
    merged=HERE/'effective_rows.jsonl';merged.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    spec=importlib.util.spec_from_file_location('original_fig7_plot',PROJECT/'paper/imgs_program/task_time_c.py')
    plot=importlib.util.module_from_spec(spec);spec.loader.exec_module(plot);plot.DATA_C=merged
    bars=plot._bar_stats();outcomes=plot._outcome_stats();clusters=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    for r in rows:
        if r.get('skip') or r.get('executed_id') in (None,'tau0') or r.get('winner') is None:continue
        a=plot._ok(r['tau0']['draws']);b=plot._ok(r['winner']['draws'])
        if a is None or b is None:continue
        g=(plot._bin(r['tau0_c']),plot._bin(r['executed_c']))
        delta=sum(a)-(r['t_opt']+sum(b)+r['graph_handoff_s'])
        clusters[g][r['object_id']][r['task_id']].append(delta)
    rng=np.random.default_rng(20261128);results={}
    for group,s in bars.items():
        m=s['mean'];entry=dict(n_objects=s['n_obj'],n_task_seed_rows=s['n_trial'],
            n_unique_tasks=sum(len(ts) for ts in clusters[group].values()),
            component_means_s=m.tolist(),baseline_total_s=float(sum(m[:2])),optimized_total_s=float(sum(m[2:])),
            mean_time_saved_s=float(sum(m[:2])-sum(m[2:])),
            per_object={oid:dict(tasks=len(tasks),task_seed_rows=sum(map(len,tasks.values())))
                        for oid,tasks in clusters[group].items()})
        if entry['n_unique_tasks']<2:
            entry['paired_task_bootstrap_95ci_s']=None
            entry['statistical_limit']='One independent task. Repeated seeds cannot establish between-task uncertainty.'
        else:
            boot=np.zeros(5000)
            for tasks in clusters[group].values():
                parts=list(tasks.values());sums=np.array([sum(x) for x in parts]);counts=np.array([len(x) for x in parts])
                idx=rng.integers(0,len(parts),size=(5000,len(parts)))
                boot+=sums[idx].sum(axis=1)/counts[idx].sum(axis=1)
            boot/=len(clusters[group])
            entry['paired_task_bootstrap_95ci_s']=np.quantile(boot,[.025,.975]).tolist()
        results['->'.join(group)]=entry
    bottom=plot._bottom_panel(bars,outcomes)
    plot.OUT=HERE/'fig7_graph_reuse_review.pdf'
    # Panels a-c are a separate, unchanged optimization-budget measurement.
    plot._compose(PROJECT/'paper/updates/20261128_recheck_final/fig7_top.pdf',bottom)
    subprocess.run(['pdftoppm','-scale-to','1800','-png','-singlefile',str(plot.OUT),
                    str(HERE/'fig7_graph_reuse_review')],check=True)
    report=dict(protocol_sha256=sha(HERE/'protocol.json'),all_85_jobs_verified=True,
        rows=1260,eligible_rows=1254,live_handoff_mask_proofs=proofs,
        planning_outcome_changes=changes,groups=results,outcomes=outcomes,
        proposal_clock='Original new-EBM same-SSH clock explicitly reused. Verification and both plans freshly timed.',
        aggregation='Equal represented-object means. Bootstrap resamples independent tasks within object, retaining all their seed rows together.',
        paper_updated=False,completed_at=time.time())
    save(HERE/'review_results.json',report)
    lines=['Fresh once-only graph verification + graph reuse review. Original figure/manuscript preserved.',
           'All 85 jobs, 1260 identities and 1254 live graph handoffs verified.',
           f'Planning outcome changes in fresh RRT executions: {len(changes)}.',
           'Transition | independent tasks | objects | old total s | optimized total s | saved s']
    for g,r in results.items():
        lines.append(f"{g} | {r['n_unique_tasks']} | {r['n_objects']} | {r['baseline_total_s']:.3f} | {r['optimized_total_s']:.3f} | {r['mean_time_saved_s']:.3f}")
    (HERE/'review_report.txt').write_text('\n'.join(lines)+'\n')
    save(HERE/'REVIEW_READY.json',dict(protocol_sha256=sha(HERE/'protocol.json'),
        exports={p.name:sha(p) for p in [merged,HERE/'review_results.json',HERE/'review_report.txt',
                  HERE/'fig7_graph_reuse_review.pdf',HERE/'fig7_graph_reuse_review.png']},
        original_paper_unchanged=True))


if __name__=='__main__':
    while not (HERE/'LOCAL_VERIFIED.json').exists():
        if (HERE/'remote_status.json').exists() and read(HERE/'remote_status.json').get('phase')=='failed':
            raise RuntimeError('Remote measurement failed. Do not publish partial results.')
        time.sleep(10)
    review()
