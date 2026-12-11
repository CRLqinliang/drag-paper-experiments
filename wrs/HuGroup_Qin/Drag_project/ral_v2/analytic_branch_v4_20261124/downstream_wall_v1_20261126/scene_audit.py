"""Inspect actual parent and spawned robot scenes before releasing planning."""
from pathlib import Path
import multiprocessing as mp
import numpy as np

ROOT=Path(__file__).resolve().parent.parent


def inspect(robot):
    names=[link.name for link in robot.body.lnk_list]
    assert 'drag_wall_link' in names
    wall=robot.body.lnk_list[names.index('drag_wall_link')]
    pos=np.asarray(robot.body.gl_flange_pose_list[0][0])
    assert np.allclose(wall.loc_pos,[0,.88,0])
    assert np.allclose(pos,[0,0,.03])
    return {'robot_class':type(robot).__module__,'wall_position':wall.loc_pos.tolist(),
            'arm_base_position':pos.tolist(),'body_links':names,'home':robot.home_conf.tolist()}


def spawned(oid):
    from wall_scene import initialize_fig7_worker
    from new_experiment.ral_v2 import run_fig7_cd
    initialize_fig7_worker(oid)
    return inspect(run_fig7_cd._W['robot'])


def main():
    from new_experiment.ral_v2.analytic_rerun.common import activate,save,read,sha
    activate(ROOT)
    from native_memory_policy import configure
    configure()
    from wall_scene import install_factory
    install_factory()
    from new_experiment.ral_v2 import run_fig7_cd
    from new_experiment.experiments.e08_downstream_robot.run import _load_robot_env
    from new_experiment.ral_v2.analytic_rerun.steps import geometry_env
    result={'complete':False,'policy_sha256':sha(ROOT/'downstream_wall_amendment.json'),'objects':{}}
    for oid in read(ROOT/'manifest.json')['objects']:
        planning=_load_robot_env(oid)[0]
        fig7=run_fig7_cd._robot(oid)[0]
        optimization=geometry_env(oid,downstream=False)[0]
        result['objects'][oid]={'downstream':inspect(planning),'fig7_parent':inspect(fig7),
                                'collection_scene':inspect(optimization)}
        print('SCENE_OK',oid,flush=True)
    ctx=mp.get_context('spawn')
    with ctx.Pool(1) as pool:
        result['spawned_fig7_worker']=dict(zip(['bottle','pitcher'],pool.map(spawned,['bottle','pitcher'])))
    result.update(complete=True,passed=True)
    save(ROOT/'downstream_wall_v1_20261126/scene_audit.json',result)
    print('ALL_SCENES_AND_SPAWN_PASSED',flush=True)


if __name__=='__main__':main()
