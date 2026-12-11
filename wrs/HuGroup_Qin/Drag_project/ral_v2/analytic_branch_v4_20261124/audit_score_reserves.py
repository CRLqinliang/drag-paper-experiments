"""Revalidate unused historical score-pool tasks, without changing the cohort."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing as mp
from pathlib import Path
import time


def one(oid):
    from new_experiment.ral_v2.analytic_rerun.common import activate,read,save,sha
    root=Path(__file__).resolve().parent;activate(root)
    from native_memory_policy import configure
    configure()
    from new_experiment.ral_v2.analytic_rerun.common import PROJECT
    from new_experiment.ral_v2.analytic_rerun.studies import score
    m=read(root/'manifest.json');source=m['score_protocol'][oid]['geometry_sources'][0]
    path=PROJECT/source['pool']
    if sha(path)!=source['sha256']:raise RuntimeError('Historical reserve pool changed')
    used=set(m['score_protocol'][oid]['task_ids'])
    reserve=[r for r in read(path)['tasks'] if r['task_id'] not in used]
    out=root/'blocker_score_reserve'/oid;out.mkdir(parents=True,exist_ok=True)
    save(out/'provenance.json',{'source':source,'task_ids':[r['task_id'] for r in reserve],
        'cohort_changed':False,'use_downstream_planning_outcomes':False})
    local=dict(m);local['score_pool']={oid:reserve}
    score(root,local,{'object_id':oid,'start':0,'end':len(reserve)},out)
    report=[]
    for row in read(out/'metrics.json'):
        good=[c for c in row['candidates'] if c['c_star']==1 and c['skeleton_stats']['G10']['n_skel_total']>0]
        report.append({'task_id':row['task_id'],'split':row['split'],'eligible_candidates':len(good),
                       'qualified':len(good)>=2 and max((c['j_hgdp'] for c in good),default=0)>min((c['j_hgdp'] for c in good),default=0)})
    save(out/'qualification.json',report)
    return {'object':oid,'checked':len(report),'qualified':sum(r['qualified'] for r in report)}


def main():
    from new_experiment.ral_v2.analytic_rerun.common import save
    root=Path(__file__).resolve().parent;path=root/'blocker_score_reserve/status.json';results=[]
    save(path,{'started_at':time.time(),'complete':False,'results':results,'cohort_changed':False})
    with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context('spawn')) as pool:
        futures=[pool.submit(one,oid) for oid in ('big_box','bottle','long_bench','pitcher')]
        for f in as_completed(futures):
            result=f.result();results.append(result)
            save(path,{'complete':False,'results':results,'cohort_changed':False})
            print(result,flush=True)
    save(path,{'complete':True,'results':results,'cohort_changed':False,'finished_at':time.time()})


if __name__=='__main__':main()
