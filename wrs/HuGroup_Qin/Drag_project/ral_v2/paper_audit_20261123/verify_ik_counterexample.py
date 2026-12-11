import json,numpy as np
from pathlib import Path
from new_experiment.experiments.e08_downstream_robot.run import _load_robot_env
r,*_=_load_robot_env('bottle');p=Path('/tmp/drag_paper_audit_ik_general_collision.json');d=json.loads(p.read_text());checks=[]
for k in ('q1','q2'):
    q=np.array(d[k]);pos,rot=r.fk(q)
    checks.append({'q':k,'in_joint_limits':bool(r.are_jnts_in_ranges(q)),'fk_position_error':float(np.max(np.abs(pos-d['target_pos']))),'fk_rotation_error':float(np.max(np.abs(rot-d['target_rotmat']))),'jacobian_min_singular_value':float(np.linalg.svd(r.jacobian(q),compute_uv=False)[-1])})
d['verification']=checks;p.write_text(json.dumps(d,indent=2));print(json.dumps(checks))
