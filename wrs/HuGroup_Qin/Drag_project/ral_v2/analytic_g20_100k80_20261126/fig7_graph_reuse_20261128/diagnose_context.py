from pathlib import Path
import importlib.util

spec=importlib.util.spec_from_file_location('graph_handoff_diagnostic',Path(__file__).with_name('experiment.py'))
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
HERE,context,save,setup=module.HERE,module.context,module.save,module.setup


def diff(a,b,path=''):
    if isinstance(a,dict) and isinstance(b,dict):
        return [v for k in a for v in diff(a[k],b[k],path+'/'+k)]
    if isinstance(a,list) and isinstance(b,list):
        if len(a)!=len(b):return [dict(path=path,left=a,right=b)]
        return [v for i,(x,y) in enumerate(zip(a,b)) for v in diff(x,y,path+'/'+str(i))]
    return [] if a==b else [dict(path=path,optimizer=a,downstream=b)]


def physical(robot):
    import numpy as np
    return [dict(primitive=np.asarray(lnk.cmodel.cdprim.getMat().getRows()).tolist(),
                 mesh_position=list(lnk.cmodel.cdmesh.getPosition()),
                 mesh_quaternion=list(lnk.cmodel.cdmesh.getQuaternion()))
            for lnk in robot.body.lnk_list if lnk.cmodel is not None]


if __name__=='__main__':
    f=setup()
    from new_experiment.ral_v2.analytic_rerun.steps import geometry_env
    records={}
    for oid in ('long_bench','big_box'):
        r,o,g,mi,cfg,_=geometry_env(oid,'G20',downstream=False)
        r1,o1,g1,mi1,cfg1=f._robot(oid)
        records[oid]=dict(raw_context_differences=diff(context(oid,r,g,cfg),context(oid,r1,g1,cfg1)),
                          collision_backend_differences=diff(physical(r),physical(r1)),
                          optimizer_backend=physical(r),downstream_backend=physical(r1))
    save(HERE/'context_diff.json',records)
    print({oid:{k:v for k,v in d.items() if k.endswith('differences')} for oid,d in records.items()})
