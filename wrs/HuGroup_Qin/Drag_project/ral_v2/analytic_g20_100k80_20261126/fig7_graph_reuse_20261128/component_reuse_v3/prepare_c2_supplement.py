"""Prospective C2 cohort from every unused frozen endpoint pair.

Only the fitted initial graph is examined. No optimization, motion planning or
runtime-based admission is performed. Existing experiment/calibration pairs
and duplicate endpoint geometries are excluded before graph checking.
"""
from pathlib import Path
import hashlib
import importlib.util
import json
import os
import sys
import time

HERE=Path(__file__).resolve().parent
OLD=HERE.parent
ROOT=OLD.parent
PROJECT=ROOT.parents[1]
OUT=HERE/'c2_supplement'
sys.path[:0]=[str(PROJECT),str(ROOT)]
os.environ.update(DRAG_RAL_ROOT=str(ROOT/'data'),DRAG_CONFIG_DIR=str(ROOT/'configs'),
                  OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.tmp')
    q.write_text(json.dumps(x,indent=2,allow_nan=True)+'\n');q.replace(p)


def geometry_key(path):
    import numpy as np
    with np.load(path,allow_pickle=False) as z:
        # Directional endpoints with their stable face, not the interpolated path.
        values=[np.asarray(z['se2'])[[0,-1]],z['pos0'],z['rot0']]
        return hashlib.sha256(b''.join(np.ascontiguousarray(v,dtype=np.float64).tobytes() for v in values)).hexdigest()


def main():
    import numpy as np
    from new_experiment.core.bspline import fit_initial_spline,resample_once
    from new_experiment.ral_v2.analytic_rerun.timing import GraspSlicePool
    spec=importlib.util.spec_from_file_location('frozen_c2_handoff',OLD/'experiment.py')
    old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old);f=old.setup()
    from new_experiment.ral_v2.analytic_rerun.__main__ import verify_sources
    from new_experiment.ral_v2.analytic_rerun.common import campaign_manifest
    verify_sources(ROOT,campaign_manifest(ROOT))
    objects=read(ROOT/'manifest.json')['objects']
    if (OUT/'READY.json').exists():return
    inputs={};exclusions={}
    for oid in objects:
        cohort=ROOT/f'data/{oid}/paired_cohorts.json';bank=ROOT/f'data/{oid}/paired_straight_bank_v1'
        data=read(cohort);used={tid for v in data.values() if isinstance(v,list) for tid in v if isinstance(tid,str)}
        seen={geometry_key(bank/f'{tid}.npz') for tid in used}
        # The entire candidate set is frozen before any new graph is examined.
        cases=[];duplicate=0
        for row in sorted(read(bank/'endpoints.json'),key=lambda r:r['task_id']):
            tid=row['task_id'];path=bank/f'{tid}.npz'
            if tid in used:continue
            key=geometry_key(path)
            if key in seen:duplicate+=1;continue
            seen.add(key);cases.append(dict(task_id=tid,input=str(path.relative_to(ROOT)),sha256=sha(path),geometry_key=key))
        inputs[oid]=cases;exclusions[oid]=dict(used_task_ids=sorted(used),duplicate_unused_geometries=duplicate,
            cohort_sha256=sha(cohort),endpoint_catalog_sha256=sha(bank/'endpoints.json'))
    frozen=dict(rule='All unused unique directed pose pairs from the frozen parent bank. Admit iff fitted initial G20 graph has C*=2, prior to optimization or planning.',
        objects=inputs,exclusions=exclusions,seeds=[0,1,2],ks=3,lambda_total=.25,
        all_wall=True,branch_policy=read(ROOT/'manifest.json')['branch_convention'],
        preparation_script_sha256=sha(Path(__file__)),model_binding_sha256=sha(ROOT/'model_binding.json'),
        admitted_by_optimization_or_planning_outcome=False,created_at=time.time())
    if (OUT/'INPUTS.json').exists():
        previous=read(OUT/'INPUTS.json');assert previous['objects']==inputs
    else:save(OUT/'INPUTS.json',frozen)
    accepted={};all_results={}
    for oid,cases in inputs.items():
        path=OUT/f'{oid}_graphs.json';prior=read(path) if path.exists() else []
        done={r['task_id']:r for r in prior};cfg=f._rcfg(oid)
        pool=None
        try:
            for case in cases:
                tid=case['task_id']
                if tid in done:continue
                assert sha(ROOT/case['input'])==case['sha256']
                with np.load(ROOT/case['input'],allow_pickle=False) as z:
                    raw,pos0,rot0=z['se2'].copy(),z['pos0'].copy(),z['rot0'].copy()
                ctrl=fit_initial_spline(raw,cfg.n_ctrl,degree=cfg.degree)
                initial=np.asarray(resample_once(ctrl,**cfg.resample_kwargs,degree=cfg.degree).se2)
                if pool is None:pool=GraspSlicePool(oid,'G20',6)
                pool.cache_epoch+=1
                row=pool.map([('tau0',initial)],pos0,rot0,cfg)[0]
                item=dict(case,c_star=float(row['c_star']),j_hgdp=float(row['j_shgdp']),hard_pass=bool(row['hard_pass']),
                          fitted_layers=len(initial),admitted=bool(row['hard_pass']) and row['c_star']==2)
                if item['admitted']:
                    out=OUT/'initial_graphs'/f'{oid}_{tid}.npz';out.parent.mkdir(exist_ok=True)
                    np.savez_compressed(out,ctrl0=ctrl,initial_se2=initial,pos0=pos0,rot0=rot0,
                                        valid=row['valid'],drag=row['drag_valid'])
                    item.update(graph_npz=str(out.relative_to(ROOT)),graph_sha256=sha(out))
                done[tid]=item;save(path,list(done.values()))
                save(OUT/'status.json',dict(phase='initial_geometry_only',object_id=oid,
                    checked_current_object=len(done),total_current_object=len(cases),
                    admitted_current_object=sum(x['admitted'] for x in done.values()),
                    finished_objects={k:len(v) for k,v in accepted.items()},updated_at=time.time()))
        finally:
            if pool is not None:pool.close()
        all_results[oid]=list(done.values());accepted[oid]=[r for r in done.values() if r['admitted']]
        print('C2 COHORT',oid,len(accepted[oid]),'/',len(cases),flush=True)
    save(OUT/'cohorts.json',{oid:[r['task_id'] for r in rows] for oid,rows in accepted.items()})
    save(OUT/'READY.json',dict(inputs_sha256=sha(OUT/'INPUTS.json'),cohorts_sha256=sha(OUT/'cohorts.json'),
         unique_tasks={k:len(v) for k,v in accepted.items()},total_tasks=sum(map(len,accepted.values())),
         all_initial_graphs_checked_before_optimization=True,no_planning_or_optimization_performed=True,
         frozen_accepted_records=accepted,finished_at=time.time()))


if __name__=='__main__':main()
