"""Fresh K3 verification and planning with an immutable in-memory graph handoff.

Original proposal geometries AND their already-audited same-host proposal clocks
are frozen. Hard verification, handoff and both motion plans are measured anew.
No optimization, timing or planning artifact in the parent campaign is changed.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import socket
import sys
import time
import zlib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PROJECT = ROOT.parents[1]
sys.path[:0] = [str(ROOT), str(PROJECT), str(HERE)]
os.environ.update(DRAG_RAL_ROOT=str(ROOT/'data'), DRAG_CONFIG_DIR=str(ROOT/'configs'),
                  OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                  MPLBACKEND='Agg', MPLCONFIGDIR='/tmp/drag-graph-reuse')
_PROTOCOL = None


def read(p): return json.loads(Path(p).read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p, value):
    p=Path(p);p.parent.mkdir(parents=True, exist_ok=True)
    q=p.with_name(p.name+'.tmp');q.write_text(json.dumps(value, indent=2, allow_nan=True)+'\n');q.replace(p)


def plain(x):
    import numpy as np
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {str(k):plain(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [plain(v) for v in x]
    return x


def setup():
    import torch
    torch.set_num_threads(1)
    from native_memory_policy import configure, install_timing_initializer
    from wall_scene import install_factory
    from new_experiment.ral_v2 import run_fig7_cd as f
    configure();install_timing_initializer();install_factory()
    f.KS=3
    from wall_scene import initialize_fig7_worker
    f._init_worker=initialize_fig7_worker
    return f


def same_score(a,b):
    import numpy as np
    return float(a)==float(b) or bool(np.isclose(a,b,atol=1e-10,rtol=1e-10))


def context(oid, robot, gmap, cfg):
    """Physical/semantic context, compared across the two live factories."""
    from dataclasses import asdict
    from experiment.ik_branch import BRANCH_CONVENTION, BRANCH_POLICY
    global _PROTOCOL
    if _PROTOCOL is None:_PROTOCOL=read(HERE/'protocol.json')
    spec=_PROTOCOL
    import numpy as np
    body=[]
    for lnk in robot.body.lnk_list:
        cm=lnk.cmodel
        body.append(None if cm is None else dict(
            primitive_transform=np.asarray(cm.cdprim.getMat().getRows()),
            mesh_position=list(cm.cdmesh.getPosition()),mesh_quaternion=list(cm.cdmesh.getQuaternion())))
    return plain(dict(object_id=oid,num_modes=160,wall_scene='training_wall_scene_all_objects_v1',
        branch_convention=BRANCH_CONVENTION,branch_policy=BRANCH_POLICY,
        config=asdict(cfg),home_conf=robot.home_conf,robot_base_pos=robot.pos,
        robot_base_rotmat=robot.rotmat,arm_mount=robot.body.gl_flange_pose_list[0],
        grasps=[dict(id=gid,ee_values=g.ee_values,ac_pos=g.ac_pos,ac_rotmat=g.ac_rotmat)
                for gid,g in gmap.items()],
        # Compare exact values ACTUALLY used by Panda/ODE for static obstacles.
        # 0.68+0.2 and 0.88 have different float64 source representations but
        # identical backend transforms. No tolerance is applied to a pose/key.
        body_collision_backends=body,
        scientific_files=spec['scientific_files'],frozen_assets=spec['asset_context'],
        downstream_wall_policy_sha256=spec['wall_policy_sha256']))


def load_case(case,f):
    import numpy as np
    for rel,expected in case['inputs'].items():
        assert sha(ROOT/rel)==expected,rel
    blob=read(ROOT/case['candidate_json'])
    with np.load(ROOT/case['candidate_npz'],allow_pickle=False) as z:
        z={k:z[k] for k in z.files}
    with np.load(ROOT/case['bank_npz'],allow_pickle=False) as z0:
        pos0,rot0=z0['pos0'].copy(),z0['rot0'].copy()
    cfg=f._rcfg(case['object_id'])
    return blob,z,pos0,rot0,cfg


def audit(prot,out,f):
    """Independent factories: bitwise masks, graph scores and exact input identity."""
    import multiprocessing as mp
    import numpy as np
    from new_experiment.ral_v2.analytic_rerun.timing import GraspSlicePool
    reports=[]
    for case in prot['audit_cases']:
        oid=case['object_id'];blob,z,pos0,rot0,cfg=load_case(case,f)
        top,tau0=f._top5(blob,z,cfg)
        batch=[('tau0',z['initial_se2'])]+[(c['id'],c['se2']) for c in top]
        pool=GraspSlicePool(oid,'G20',10)
        try:
            pool.cache_epoch+=1
            measured=pool.map(batch,pos0,rot0,cfg)
            ctx0=context(oid,pool.env[0],pool.env[2],pool.env[4])
        finally:pool.close()
        robot,cm,gmap,mi,cfg1=f._robot(oid)
        assert ctx0==context(oid,robot,gmap,cfg1),'Live factory context differs: '+oid
        p=mp.get_context('spawn').Pool(10,initializer=f._init_worker,initargs=(oid,))
        try:
            elapsed,other=f._score_wave(p,[(cid,s,0) for cid,s in batch],pos0,rot0,cfg1)
        finally:p.close();p.join()
        by={r[0]:r for r in other}
        checks=[]
        expected={'tau0':tau0,**{r['id']:r for r in top}}
        for row in measured:
            cid=row['candidate_id'];old=by[cid];saved=expected[cid]
            assert np.array_equal(row['valid'],old[4]),(oid,cid,'valid')
            assert np.array_equal(row['drag_valid'],old[5]),(oid,cid,'drag')
            assert same_score(row['c_star'],old[1]) and same_score(row['j_shgdp'],old[2])
            assert bool(row['hard_pass'])==bool(old[3])==bool(saved['hard_pass'])
            assert same_score(row['c_star'],saved['c']) and same_score(row['j_shgdp'],saved['j'])
            checks.append(dict(candidate_id=cid,layers=row['valid'].shape[0],
                 valid_sha256=hashlib.sha256(row['valid'].tobytes()).hexdigest(),
                 drag_sha256=hashlib.sha256(row['drag_valid'].tobytes()).hexdigest(),
                 c_star=row['c_star'],j_hgdp=row['j_shgdp'],bitwise_equal=True))
        reports.append(dict(object_id=oid,task_id=case['task_id'],context_sha256=
            hashlib.sha256(json.dumps(ctx0,sort_keys=True).encode()).hexdigest(),
            live_context_equal=True,graphs=checks))
        save(out/'audit_progress.json',dict(completed_objects=len(reports),objects=reports))
        print('AUDIT PASS',oid,len(checks),'graphs',flush=True)
        from new_experiment.ral_v2.analytic_rerun import steps
        steps._ENV.clear()
        del robot,cm,gmap,pool,p
    save(out/'equivalence.json',dict(all_seven_contexts_equal=True,all_28_graph_masks_bitwise_equal=True,
         expected_original_scores_equal=True,objects=reports))


def run_cases(cases,out,f,prot):
    import numpy as np
    from new_experiment.core.verified_graph import VerifiedGraph
    from new_experiment.ral_v2.analytic_rerun.timing import GraspSlicePool
    from new_experiment.core.mode_index import ModeIndex,action_matrix
    oid=cases[0]['object_id']
    pool=GraspSlicePool(oid,'G20',10)
    ctx0=context(oid,pool.env[0],pool.env[2],pool.env[4])
    output=[]
    try:
        for case in cases:
            key=case['key'];previous=case['previous'];started=time.time()
            if previous.get('skip'):
                output.append(dict(previous,graph_reuse='existing_initial_C0_exclusion'))
                continue
            blob,z,pos0,rot0,cfg=load_case(case,f)
            tau0_se2=z['initial_se2']
            # The common initial graph remains outside both methods' totals.
            pool.cache_epoch+=1
            g0=pool.map([('tau0',tau0_se2)],pos0,rot0,cfg)[0]
            initial=dict(id='tau0',c=g0['c_star'],j=g0['j_shgdp'],hard_pass=g0['hard_pass'])
            assert g0['hard_pass'] and g0['c_star']>0 and same_score(g0['c_star'],previous['tau0_c'])
            initial_graph=VerifiedGraph.capture(ctx0,tau0_se2,pos0,rot0,g0['valid'],g0['drag_valid'],
                          g0['c_star'],g0['j_shgdp'],g0['hard_pass'])
            # Timed exactly once: resampling, live Top3 hard checks, immutable
            # retention and lexicographic selection. No prior mask is loaded.
            t=time.perf_counter();top,tau0=f._top5(blob,z,cfg)
            assert same_score(initial['c'],tau0['c']) and same_score(initial['j'],tau0['j'])
            pool.cache_epoch+=1
            hard=pool.map([(c['id'],c['se2']) for c in top],pos0,rot0,cfg)
            by={r['candidate_id']:r for r in hard};retained={};checked=[]
            for c in top:
                h=by[c['id']]
                assert same_score(h['c_star'],c['c']) and same_score(h['j_shgdp'],c['j'])
                assert h['hard_pass']==c['hard_pass']
                graph=VerifiedGraph.capture(ctx0,c['se2'],pos0,rot0,h['valid'],h['drag_valid'],
                      h['c_star'],h['j_shgdp'],h['hard_pass'])
                retained[c['id']]=graph
                checked.append(dict(c,c=graph.c_star,j=graph.j_hgdp,hard_pass=graph.hard_pass))
            selected=f._lex([initial]+checked)
            verification_s=time.perf_counter()-t
            assert selected is not None and selected['id']==previous['selected_id'],key
            assert same_score(selected['c'],previous['selected_c']),key
            robot,planner,cm,gmap,mi,cfg_p=f._load_parent(oid)
            planner_context=context(oid,robot,gmap,cfg_p)
            assert planner_context==ctx0,'Planner context changed before handoff'
            # Both plans actually run again, with the original sequence sampler,
            # random seed, dense drag checks, RRT budget and fallback policy.
            rng=np.random.default_rng(zlib.adler32(key.encode()) & 0xffffffff)
            cost=action_matrix(ModeIndex(20,8),cfg.mu_rg,cfg.mu_sw).cpu().numpy()
            pos,rot=f._poses(tau0_se2,pos0,rot0)
            gi=initial_graph.require(planner_context,tau0_se2,pos0,rot0)
            tau_plan=f._plan_graph(robot,planner,cm,gmap,mi,pos,rot,float(cfg_p.tau_joint),
                                  gi.valid,gi.drag,cost,rng,reuse=False)
            winner=None;fallback=False;executed=initial;handoff_s=0.
            if selected['id']!='tau0':
                t=time.perf_counter()
                graph=retained[selected['id']].require(planner_context,selected['se2'],pos0,rot0)
                handoff_s=time.perf_counter()-t
                pos_c,rot_c=f._poses(selected['se2'],pos0,rot0)
                winner=f._plan_graph(robot,planner,cm,gmap,mi,pos_c,rot_c,float(cfg_p.tau_joint),
                           graph.valid,graph.drag,cost,rng,reuse=graph.c_star==0)
                if f._draws_ok(winner['draws']):executed=selected
                else:fallback=True
            row=dict(previous,t_opt=case['proposal_s']+verification_s,
                optimization_preverification_s=case['proposal_s'],proposal_s=case['proposal_s'],
                wave_s=verification_s,downstream_verification_s=handoff_s,
                graph_handoff_s=handoff_s,graph_recomputed_downstream=False,
                graph_reuse='live_single_verification_immutable_handoff_v1',
                frozen_proposal_clock_reused=True,fresh_top3_verification_s=verification_s,
                selected_id=selected['id'],selected_c=selected['c'],executed_id=executed['id'],
                executed_c=executed['c'],fallback=fallback,tau0=tau_plan,winner=winner,
                graph_context_sha256=hashlib.sha256(json.dumps(ctx0,sort_keys=True).encode()).hexdigest(),
                measurement_hostname=socket.gethostname())
            # Save hard masks outside all reported clocks for independent review.
            cache=out/'verified_graphs'/f'{case["task_id"]}_{case["seed"]}.npz'
            cache.parent.mkdir(exist_ok=True)
            data={'tau0_valid':gi.valid,'tau0_drag':gi.drag}
            keys={'tau0':gi.input_key}
            for i,c in enumerate(top):
                graph=retained[c['id']];data[f'top{i}_valid']=graph.valid;data[f'top{i}_drag']=graph.drag
                keys[c['id']]=graph.input_key
            np.savez_compressed(cache,**data)
            row['graph_proof']=dict(candidate_ids=['tau0']+[c['id'] for c in top],input_keys=keys,
                                    mask_file=str(cache.relative_to(ROOT)),mask_sha256=sha(cache))
            output.append(row)
            with (out/'rows.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')
            save(out/'progress.json',dict(completed=len(output),total=len(cases),last_key=key,
                  last_case_wall_s=time.time()-started))
            print('FRESH',key,'C',initial['c'],'->',selected['c'],'Tver',round(verification_s,4),
                  'handoff',round(handoff_s,6),'fallback',fallback,flush=True)
            del robot,planner,cm,gmap
    finally:pool.close()
    assert len(output)==len(cases)
    save(out/'rows.json',output)
    def ok(r,side):return any(d.get('ok') for g in (r.get(side) or {}).get('draws',[]) for d in g)
    changes=[]
    for case,row in zip(cases,output):
        if row.get('skip'):continue
        old=case['previous']
        before=(ok(old,'tau0'),ok(old,'winner'),old['executed_id'],old['fallback'])
        after=(ok(row,'tau0'),ok(row,'winner'),row['executed_id'],row['fallback'])
        if before!=after:changes.append(dict(key=case['key'],before=before,after=after))
    save(out/'input_comparison.json',dict(identities_and_selected_graphs_unchanged=True,
         fresh_both_side_planning=True,frozen_same_host_proposal_clock_reused=True,
         masks_computed_once_in_optimization_context=True,planning_outcome_changes=changes))


def main():
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);p.add_argument('--attempt',type=int,required=True)
    args=p.parse_args();prot=read(HERE/'protocol.json')
    assert socket.gethostname()==prot['hostname']
    assert sha(ROOT/'manifest.json')==prot['manifest_sha256']
    assert sha(ROOT/'model_binding.json')==prot['model_binding_sha256']
    for rel,h in prot['execution_files'].items():assert sha(PROJECT/rel)==h,rel
    f=setup();out=HERE/'attempts'/args.job/f'{args.attempt:03d}';out.mkdir(parents=True,exist_ok=True)
    if (out/'done.json').exists():raise RuntimeError('Attempt already finished')
    from model_binding import validate
    validate(ROOT)
    from new_experiment.ral_v2.analytic_rerun.__main__ import verify_sources
    from new_experiment.ral_v2.analytic_rerun.common import campaign_manifest
    verify_sources(ROOT,campaign_manifest(ROOT))
    start=time.time()
    if args.job=='equivalence':audit(prot,out,f)
    else:
        ticket=read(HERE/'accepted/equivalence.json')
        proof=ROOT/ticket['output']/'equivalence.json'
        assert read(proof)['all_28_graph_masks_bitwise_equal']
        assert sha(ROOT/ticket['output']/'done.json')==ticket['study_done_sha256']
        run_cases(prot['jobs'][args.job]['cases'],out,f,prot)
    exports={str(p.relative_to(ROOT)):sha(p) for p in out.rglob('*') if p.is_file()
             and p.name not in ('done.json','stdout.log')}
    save(out/'done.json',dict(job=args.job,protocol_sha256=sha(HERE/'protocol.json'),
        model_binding_sha256=prot['model_binding_sha256'],host=socket.gethostname(),
        started_at=start,elapsed_s=time.time()-start,exports=exports))


if __name__=='__main__':main()
