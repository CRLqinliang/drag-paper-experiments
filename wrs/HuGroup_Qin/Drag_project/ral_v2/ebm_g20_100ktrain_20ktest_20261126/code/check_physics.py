"""Replay positive and negative retained training poses with the label oracle."""
import resource
import numpy as np
from data import ROOT,ORDER,activate,load,save

def main():
    activate()
    from native_memory_policy import configure
    configure()
    from new_experiment.ral_v2.attach_full40_masks import _load_robot_and_object
    from new_experiment.ral_v2.analytic_rerun.steps import pose_from_9
    from data_collection.feasiblegrasp4drag_family_aware import collect_branches_at_pose,object_hits_environment
    from experiment.branch_supervision import regular_root_supervision
    report={'complete':False,'objects':{},'known_labels_checked':0,'mismatches':0}
    for oid in ORDER:
        robot,obj,grasps,*_=_load_robot_and_object(oid)
        assert 'drag_wall_link' in [l.name for l in robot.body.lnk_list]
        z=load(ROOT/'data'/oid/'base/train.npz');positive=z['labels'].any((1,2))
        ids=np.r_[np.flatnonzero(positive)[:3],np.flatnonzero(~positive)[:1]]
        checked=0;errors=0
        for idx in ids:
            pos,rot=pose_from_9(z['p_raw'][idx]);obj.pos=pos.copy();obj.rotmat=rot.copy()
            blocked=object_hits_environment(robot,obj)
            for gid in range(20):
                q=np.empty((0,6)) if blocked else collect_branches_at_pose(robot,grasps[gid],pos,rot,obj,env_free=True)
                lab,known,_=regular_root_supervision(q);mask=z['label_mask'][idx,gid]&known
                checked+=int(mask.sum());errors+=int(((lab!=z['labels'][idx,gid])&mask).sum())
        report['objects'][oid]={'poses':len(ids),'known_labels':checked,'mismatches':errors}
        report['known_labels_checked']+=checked;report['mismatches']+=errors
        print('PHYSICS',oid,checked,errors,flush=True)
    report.update(complete=True,passed=report['mismatches']==0,peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2)
    save(ROOT/'physics_validation.json',report)
    assert report['passed'],report

if __name__=='__main__':main()
