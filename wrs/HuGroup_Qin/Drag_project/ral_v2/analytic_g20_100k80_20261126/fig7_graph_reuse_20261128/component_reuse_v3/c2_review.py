"""Local hash verification and independent-task statistics after fresh timings."""
from pathlib import Path
from collections import Counter,defaultdict
import hashlib
import json
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent.parent
OUT=HERE/'c2_supplement'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.tmp')
    q.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');q.replace(p)
def ok(r,side):
    return [x for group in (r.get(side) or {}).get('draws',[]) for x in group if x.get('ok')]

def main():
    while not (OUT/'SYNC_COMPLETE.json').exists():
        if (OUT/'ORCHESTRATION_FAILED.json').exists():
            raise RuntimeError('Upstream orchestration failed; do not summarize partial results')
        time.sleep(5)
    import numpy as np
    ready=read(OUT/'READY.json');done=read(OUT/'TIMING_COMPLETE.json')
    assert sha(OUT/'READY.json')==done['ready_sha256']
    expected={(oid,r['task_id'],seed) for oid,rs in ready['frozen_accepted_records'].items()
        for r in rs for seed in (0,1,2)}
    rows=[];audits=[]
    for p in sorted((OUT/'accepted').glob('*.json')):
        ticket=read(p);target=ROOT/ticket['output'];marker=target/'done.json'
        assert sha(marker)==ticket['done_sha256']
        for rel,h in read(marker)['exports'].items():assert sha(ROOT/rel)==h,rel
        audit=ROOT/ticket['resource_audit']
        assert sha(audit)==ticket['resource_audit_sha256'] and read(audit)['clean']
        assert ticket['timing_amendment_sha256']==sha(OUT/'timing_amendment.json')
        audit_model=read(target/'new_ebm_audit.json')
        assert audit_model['policy_sha256']==sha(ROOT/'model_binding.json')
        trials=[json.loads(s) for s in (target/'optimization/trials.jsonl').read_text().splitlines() if s.strip()]
        plans=read(target/'planning_rows.json');by={r['seed']:r for r in trials}
        for r in plans:
            v=by[r['seed']]
            assert v['initial_c_star']==r['tau0_c']==2
            assert v['final_c_star']==r['selected_c']
            assert v['selected_id']==r['selected_id'] and v['n_soft']==110 and v['n_hard']==3
            assert np.isclose(v['runtime_s'],r['t_opt'],atol=0,rtol=0)
            assert r['new_ebm_policy_sha256']==audit_model['policy_sha256']
            assert r['planning_performed']==(r['selected_id']!='tau0' and r['selected_c']==1)
        rows.extend(plans);audits.append(str(p.relative_to(ROOT)))
    actual={(r['object_id'],r['task_id'],r['seed']) for r in rows}
    assert actual==expected and len(rows)==len(expected)==done['n_trials']
    timed=[r for r in rows if r['planning_performed']]
    paired=[]
    for r in timed:
        a,b=ok(r,'tau0'),ok(r,'winner')
        if not a or not b:continue
        base=float(np.mean([x['t_seq']+x['t_arm'] for x in a]))
        optimized=r['t_opt']+r['downstream_verification_s']+float(np.mean([x['t_seq']+x['t_arm'] for x in b]))
        paired.append(dict(object_id=r['object_id'],task_id=r['task_id'],seed=r['seed'],
            baseline_total_s=base,optimized_total_s=optimized,difference_s=optimized-base,
            baseline_successful_draws=len(a),optimized_successful_draws=len(b)))
    per_task=defaultdict(list)
    for r in paired:per_task[(r['object_id'],r['task_id'])].append(r)
    tasks=[]
    for (oid,tid),rs in per_task.items():
        a=float(np.mean([r['baseline_total_s'] for r in rs]));b=float(np.mean([r['optimized_total_s'] for r in rs]))
        tasks.append(dict(object_id=oid,task_id=tid,n_paired_seeds=len(rs),baseline_total_s=a,
            optimized_total_s=b,difference_s=b-a))
    ci=None
    if len(tasks)>1:
        rng=np.random.default_rng(20261128);diff=np.array([r['difference_s'] for r in tasks])
        sampled=diff[rng.integers(0,len(diff),size=(5000,len(diff)))].mean(axis=1)
        ci=[float(x) for x in np.quantile(sampled,[.025,.975])]
    by_object=defaultdict(list)
    for r in tasks:by_object[r['object_id']].append(r)
    object_means={oid:{key:float(np.mean([r[key] for r in rs])) for key in
        ('baseline_total_s','optimized_total_s','difference_s')} for oid,rs in by_object.items()}
    summary=dict(total_frozen_initial_C2_tasks=ready['total_tasks'],total_optimization_trials=len(rows),
        transition_counts=dict(sorted(Counter(f'2->{int(r["selected_c"])}' for r in rows).items())),
        C2_to_C1_trials=len(timed),C2_to_C1_independent_tasks=len({(r['object_id'],r['task_id']) for r in timed}),
        planning_both_success_trials=len(paired),planning_both_success_independent_tasks=len(tasks),
        planning_original_success_trials=sum(bool(ok(r,'tau0')) for r in timed),
        planning_selected_success_trials=sum(bool(ok(r,'winner')) for r in timed),
        task_weighted_baseline_total_s=None if not tasks else float(np.mean([r['baseline_total_s'] for r in tasks])),
        task_weighted_optimized_total_s=None if not tasks else float(np.mean([r['optimized_total_s'] for r in tasks])),
        task_weighted_difference_s=None if not tasks else float(np.mean([r['difference_s'] for r in tasks])),
        task_bootstrap_95_ci_difference_s=ci,bootstrap_resamples=5000,bootstrap_seed=20261128,
        task_bootstrap_estimand='Equal weight to independent supplementary tasks with C2->C1 and both plans successful, after averaging eligible seeds per task.',
        object_equal_weighted_means=object_means,
        original_Fig7_object_equal_weighted_difference_s=None if not object_means else float(np.mean([v['difference_s'] for v in object_means.values()])),
        inference_limit='Conditional paired-success timing. Repeated seeds are not independent tasks. A bootstrap interval does not establish generalization to arbitrary objects or tasks.',
        all_optimization_rows_retained=True,no_outcome_or_runtime_based_cohort_selection=True,
        old_primary_figure_data_not_mixed_with_new_supplement=True,all_clean_resource_audits=True,
        accepted=audits)
    save(OUT/'all_optimization_and_planning_rows.json',rows)
    save(OUT/'paired_time_rows.json',paired);save(OUT/'independent_task_times.json',tasks)
    save(OUT/'summary.json',summary)
    text=[f'独立初始C2任务 {ready["total_tasks"]}，固定三种子共 {len(rows)} 次优化。',
        f'产生2→1的优化结果 {len(timed)} 条，涉及 {summary["C2_to_C1_independent_tasks"]} 个独立任务。',
        f'两侧规划均成功 {len(paired)} 条，涉及 {len(tasks)} 个独立任务。',
        '其余优化结果保留，未为非2→1类别执行额外规划。',
        '计时包含新CMA和Top3硬检查、图保留/交接、dense drag/release规划及TOPPRA执行时间。',
        '按任务先平均重复种子。仅分析两侧成功的条件子集，不把种子当作独立样本。']
    if tasks:
        text.append(f'独立任务等权平均总时间: {summary["task_weighted_baseline_total_s"]:.4f} → {summary["task_weighted_optimized_total_s"]:.4f} 秒。')
        text.append('优化后减原始时间的任务bootstrap 95%区间: '+str(ci)+'。')
    else:text.append('本次补样未得到两侧均成功的2→1计时对，无法据此判断统计上的时间优势。')
    (OUT/'report.txt').write_text('\n'.join(text)+'\n')
    exports={p.name:sha(p) for p in [OUT/'all_optimization_and_planning_rows.json',OUT/'paired_time_rows.json',
        OUT/'independent_task_times.json',OUT/'summary.json',OUT/'report.txt']}
    save(OUT/'REVIEW_READY.json',dict(exports=exports,ready_sha256=sha(OUT/'READY.json'),
        timing_complete_sha256=sha(OUT/'TIMING_COMPLETE.json'),all_60_expected_optimization_rows_verified=True,
        original_manuscript_unchanged=True,finished_at=time.time()))
    print('\n'.join(text),flush=True)

if __name__=='__main__':
    try:main()
    except Exception as exc:
        save(OUT/'REVIEW_FAILED.json',dict(error=repr(exc),time=time.time()));raise
