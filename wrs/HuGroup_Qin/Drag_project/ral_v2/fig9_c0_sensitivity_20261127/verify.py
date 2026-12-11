"""Independent min-plus audit of the completed C0 Fig.9 amendment."""
from pathlib import Path
import json
import math
import time
import hashlib
import numpy as np

ROOT=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()


def minimum_releases(valid,distance,threshold):
    active=valid[:-1]&valid[1:]&(distance<=threshold)
    if not active.any(axis=1).all():return None
    unreachable=len(active)+1
    cost=np.where(active[0],0,unreachable)
    for row in active[1:]:cost=np.where(row,np.minimum(cost,int(cost.min())+1),unreachable)
    return int(cost.min())


def main():
    p=read(ROOT/'protocol.json');c=read(ROOT/'cohort.json');s=read(ROOT/'summary.json')
    assert c['protocol_sha256']==sha(ROOT/'protocol.json')
    assert s['protocol_sha256']==sha(ROOT/'protocol.json') and s['cohort_sha256']==sha(ROOT/'cohort.json')
    assert len(c['task_ids'])==len(set(c['task_ids']))==30
    inputs={x['task_id']:x for x in p['candidates']}
    first=[];geometry=set();checks=0;direct_checks=0;endpoint_hashes=set();exports={}
    for tid in c['screened_task_ids']:
        x=inputs[tid];n=read(ROOT/'screen'/tid/'nominal.json')
        if n['c_star']==0 and x['geometry_hash'] not in geometry:
            geometry.add(x['geometry_hash']);first.append(tid)
    assert first[:30]==c['task_ids'],'Admission order or selection changed'
    rs=read(ROOT/'all_rows.json');assert len(rs)==750
    for tid in c['task_ids']:
        x=inputs[tid];assert sha(ROOT/x['input'])==x['input_sha256']
        assert sha(Path(x['source']))==x['source_sha256']
        z=np.load(ROOT/x['input']);ep=np.concatenate([z['controls'][0],z['controls'][-1],z['pos0'],z['rot0'].ravel()])
        endpoint_hashes.add(hashlib.sha256(ep.tobytes()).hexdigest())
        for stage in ('screen','sweep'):
            out=ROOT/stage/tid;d=read(out/'done.json')
            for rel,h in d['exports'].items():
                assert sha(out/rel)==h,(tid,rel)
                exports[str((out/rel).relative_to(ROOT))]=h
            v=read(out/'reuse_validation.json');assert v['all_matched'];direct_checks+=v['direct_edge_checks']
        nominal=np.load(ROOT/'screen'/tid/'alpha_1.npz')
        assert minimum_releases(nominal['valid'],nominal['edge_joint_distance'],.3)==0
        for alpha in p['alpha']:
            path=ROOT/('screen' if alpha==1 else 'sweep')/tid/f'alpha_{alpha:g}.npz'
            if alpha!=1:assert path.stat().st_mtime>=c['frozen_at'],'Grid produced before cohort freeze'
            z=np.load(path)
            for deg in p['tau_deg']:
                value=minimum_releases(z['valid'],z['edge_joint_distance'],math.radians(deg))
                row=[r for r in rs if r['task_id']==tid and r['alpha']==alpha and r['tau_joint_deg']==deg]
                assert len(row)==1 and row[0]['c_star']==value,(tid,alpha,deg)
                checks+=1
    for g in s['grid']:
        cell=[r for r in rs if r['alpha']==g['alpha'] and r['tau_joint_deg']==g['tau_joint_deg']]
        assert len(cell)==30 and {r['task_id'] for r in cell}==set(c['task_ids'])
        assert g['R0']==sum(r['c_star']==0 for r in cell)/30
        finite=[r['c_star'] for r in cell if r['c_star'] is not None]
        assert g['graph_invalid_count']==30-len(finite)
        assert g['mean_c_star']==(float(np.mean(finite)) if finite else None)
    output={'verified_at':time.time(),'n_tasks':30,'n_settings':25,'independent_min_plus_checks':checks,
        'direct_finite_threshold_edge_checks':direct_checks,'unique_endpoint_pairs':len(endpoint_hashes),
        'unique_curve_hashes':len(set(c['geometry_hashes'].values())),
        'baseline_all_C0':True,'fixed_denominators_verified':True,'admission_order_verified':True,
        'cohort_frozen_before_grid':True,'export_hashes_verified':len(exports),
        'protocol_sha256':sha(ROOT/'protocol.json'),'summary_sha256':sha(ROOT/'summary.json')}
    (ROOT/'VERIFIED.json').write_text(json.dumps(output,indent=2)+'\n')
    print('PASS',output,flush=True)


if __name__=='__main__':main()
