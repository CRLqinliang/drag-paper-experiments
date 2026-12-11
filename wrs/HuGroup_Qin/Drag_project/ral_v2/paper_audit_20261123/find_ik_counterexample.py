import json, numpy as np
from pathlib import Path
from new_experiment.experiments.e08_downstream_robot.run import _load_robot_env
from experiment.hard_check.branch_dp import branch_family_id_from_q,joint_linf_dist_periodic
robot,*_=_load_robot_env('bottle')
rng=np.random.default_rng(4311)
rg=np.asarray(robot.jnt_ranges)
for n in range(300):
    q=rng.uniform(rg[:,0],rg[:,1]);pos,rot=robot.fk(q)
    sols=robot.ik(tgt_pos=pos,tgt_rotmat=rot,option='multiple')
    if sols is None: continue
    for i in range(len(sols)):
        for j in range(i):
            if branch_family_id_from_q(sols[i])==branch_family_id_from_q(sols[j]) and joint_linf_dist_periodic(sols[i],sols[j])>0.05:
                out={'sample':n,'target_pos':pos.tolist(),'target_rotmat':rot.tolist(),'family':branch_family_id_from_q(sols[i]),'q1':sols[i].tolist(),'q2':sols[j].tolist(),'periodic_linf':joint_linf_dist_periodic(sols[i],sols[j])}
                Path('/tmp/drag_paper_audit_ik_general_collision.json').write_text(json.dumps(out,indent=2));print(json.dumps(out));raise SystemExit
print('no duplicate family in 300 FK targets')
