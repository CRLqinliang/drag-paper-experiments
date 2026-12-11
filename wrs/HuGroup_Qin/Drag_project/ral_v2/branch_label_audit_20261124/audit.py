"""Read-only IK-label audit. Writes only the audit directory, never source results."""
from pathlib import Path
import argparse, collections, concurrent.futures, json, multiprocessing, pickle, time
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
OIDS=('bottle','bunny','big_screwer','mug','pitcher','long_bench','big_box')
def save(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');tmp.replace(path)
def collection(oid):
    folder='collection_100k_g20' if oid in ('long_bench','big_box') else 'collection_100k'
    files=sorted((ROOT/'ral_v2'/oid/folder/'chunks').glob('*.pkl'))
    ids=set(json.loads((ROOT/'ral_v2'/oid/'grasp_manifest.json').read_text())['G20_indices'])
    c=collections.Counter();examples=[]
    for p in files:
        with p.open('rb') as f:rs=pickle.load(f)
        for r in rs:
            hit=False;c['poses']+=1
            for gid,g in r['grasps'].items():
                if int(gid) not in ids:continue
                labels=[int(b) for b in g['Q0_family']]
                c['pose_grasp_pairs']+=1;c['nonempty_pairs']+=bool(labels);c['solutions']+=len(labels)
                bins=collections.Counter(labels);n_extra=sum(n-1 for n in bins.values())
                c['extra_solutions_in_occupied_bins']+=n_extra;c['occupied_bins']+=len(bins)
                c['repeated_label_bins']+=sum(n>1 for n in bins.values())
                if n_extra:
                    hit=True;c['collision_pairs']+=1
                    if len(examples)<5:examples.append({'pose_id':int(r['pose_id']),'grasp_id':int(gid),'labels':labels,'source':str(p.relative_to(ROOT))})
            c['poses_with_collision']+=hit
    out={'object_id':oid,'scope':'All base 100k pose-domain collection records, G20 only. Labels retain one entry per collected collision-free IK solution. Bx/Lb hard-negative and later additions are excluded.','files':len(files),'counts':dict(c),'examples':examples}
    for num,den,name in [('collision_pairs','pose_grasp_pairs','pair_fraction_all'),('collision_pairs','nonempty_pairs','pair_fraction_nonempty'),('extra_solutions_in_occupied_bins','solutions','collapsed_solution_fraction'),('poses_with_collision','poses','pose_fraction')]:out[name]=c[num]/c[den] if c[den] else None
    save(OUT/f'collection_{oid}.json',out);print('collection',oid,dict(c),flush=True);return out

def live(oid,n_points):
    import torch
    from new_experiment.ral_v2.attach_full40_masks import _load_robot_and_object
    from experiment.pipelines.core.shared import real_pose_seq_from_se2_torch
    from data_collection.feasiblegrasp4drag_family_aware import collect_branches_at_pose
    from experiment.hard_check.branch_dp import branch_family_id_from_q,joint_linf_dist_periodic
    torch.set_num_threads(1)
    robot,obj,grasps,_,_,_=_load_robot_and_object(oid)
    gids=json.loads((ROOT/'ral_v2'/oid/'grasp_manifest.json').read_text())['G20_indices']
    camp='paired_flat_v1_famgap' if oid in ('long_bench','big_box') else 'paired_flat_v1'
    c=collections.Counter();examples=[];task_hits=set();cache={};t0=time.perf_counter();task_rows=[]
    def duplicates(qs):
        bins=collections.defaultdict(list)
        for q in qs:
            if not np.isfinite(q).all():continue
            b=branch_family_id_from_q(q)
            if all(joint_linf_dist_periodic(q,prev)>1e-3 for prev in bins[b]):bins[b].append(q)
        return {b:qs for b,qs in bins.items() if len(qs)>1}
    def check(pos,rot,gid):
        key=(gid,pos.tobytes(),rot.tobytes())
        if key in cache:return cache[key]
        g=grasps[gid]
        raw=robot.ik(tgt_pos=pos+rot@g.ac_pos,tgt_rotmat=rot@g.ac_rotmat,option='multiple')
        raw=np.empty((0,6)) if raw is None else np.asarray(raw).reshape(-1,6)
        rawdup=duplicates(raw)
        gooddup={}
        if rawdup:
            good=collect_branches_at_pose(robot,g,pos,rot,obj)
            gooddup=duplicates(good)
        result=(bool(len(raw)),bool(rawdup),{str(b):[q.tolist() for q in qs] for b,qs in gooddup.items()})
        cache[key]=result;return result
    for kind in ('refinement','repair'):
        base=ROOT/'ral_v2'/oid/f'results/RAL_paired_{camp}_G20_{kind}'
        rows=[json.loads(l) for l in (base/'trials.jsonl').read_text().splitlines() if l.strip()]
        rows=[r for r in rows if r.get('method')=='cma_j_esdp' and int(r.get('seed',-1))==0]
        assert len(rows)==60,(oid,kind,len(rows))
        for r in sorted(rows,key=lambda r:r['task_id']):
            tid=r['task_id'];z=np.load(base/r['trajectory_npz']);bank=np.load(ROOT/'ral_v2'/oid/'paired_straight_bank_v1'/f'{tid}.npz')
            task_hit=False
            for role in ('initial','final'):
                if role=='final' and r.get('selected_id') is None:continue
                se2=z[f'{role}_se2'];pos,rot=real_pose_seq_from_se2_torch(torch.as_tensor(se2,dtype=torch.float32),torch.as_tensor(bank['pos0'],dtype=torch.float32),torch.as_tensor(bank['rot0'],dtype=torch.float32))
                pos=pos.numpy().astype(np.float64);rot=rot.numpy().astype(np.float64)
                ix=np.unique(np.rint(np.linspace(0,len(se2)-1,n_points)).astype(int));c['trajectories']+=1;c[f'{role}_trajectories']+=1;role_hit=False
                for l in ix:
                    c['pose_observations']+=1
                    for gid in gids:
                        c['pose_grasp_observations']+=1;c[f'{role}_observations']+=1
                        nonempty,rawdup,gooddup=check(pos[l],rot[l],gid)
                        c['raw_ik_nonempty']+=nonempty;c['raw_ik_duplicate_label']+=rawdup
                        if gooddup:
                            c['collision_free_duplicate_label']+=1;c[f'{role}_duplicate_label']+=1;role_hit=True;task_hit=True
                            if len(examples)<8:examples.append({'task_id':tid,'kind':kind,'role':role,'layer':int(l),'grasp_id':gid,'groups':gooddup,'pos':pos[l].tolist(),'rot':rot[l].tolist()})
                c[f'{role}_trajectories_with_collision']+=role_hit
            c['tasks']+=1;c['tasks_with_collision']+=task_hit
            task_rows.append({'task_id':tid,'kind':kind,'duplicate_label_observed':task_hit})
            if c['tasks']%10==0:
                save(OUT/f'live_progress_{oid}.json',{'counts':dict(c),'elapsed_s':time.perf_counter()-t0})
                print('live',oid,'tasks',c['tasks'],'duplicates',c['collision_free_duplicate_label'],'elapsed',round(time.perf_counter()-t0),flush=True)
    out={'object_id':oid,'scope':f'All 120 Table I task IDs, initial and accepted seed-0 final trajectories, {n_points} evenly spaced waypoint indices per trajectory, all G20 grasps. Counts are sampled observations, not an exhaustive waypoint or planning-impact rate. Optimization wall environment retained.','points_per_trajectory':n_points,'counts':dict(c),'unique_pose_grasp_checks':len(cache),'examples':examples,'task_rows':task_rows,'elapsed_s':time.perf_counter()-t0}
    out['pair_fraction_all']=c['collision_free_duplicate_label']/c['pose_grasp_observations'];out['task_fraction_sampled']=c['tasks_with_collision']/c['tasks']
    save(OUT/f'live_{oid}.json',out);print('DONE live',oid,dict(c),flush=True);return out

def main():
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=('collection','live','summary'));ap.add_argument('--workers',type=int,default=4);ap.add_argument('--points',type=int,default=3);a=ap.parse_args()
    if a.mode=='summary':
        out={}
        for mode in ('collection','live'):
            rs=[json.loads((OUT/f'{mode}_{oid}.json').read_text()) for oid in OIDS if (OUT/f'{mode}_{oid}.json').exists()]
            total=collections.Counter()
            for r in rs:total.update(r['counts'])
            out[mode]={'n_objects':len(rs),'counts':dict(total),'objects':rs}
        save(OUT/'summary.json',out);print(json.dumps({k:{'n_objects':v['n_objects'],'counts':v['counts']} for k,v in out.items()},indent=2));return
    fn=collection if a.mode=='collection' else live
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn')) as ex:
        futs=[ex.submit(fn,oid,*(() if a.mode=='collection' else (a.points,))) for oid in OIDS]
        for f in concurrent.futures.as_completed(futs):f.result()
if __name__=='__main__':main()
