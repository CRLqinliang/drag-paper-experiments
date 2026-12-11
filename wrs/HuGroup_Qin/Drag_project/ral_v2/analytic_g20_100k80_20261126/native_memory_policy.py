"""Panda state lifetime policy for headless experimental workers.

Same policy as Regrasp_generation_project's r21_native_memory.py. Deferred
native state collection normally advances on render frames, which these
offline verification workers never run. Scientific geometry is unchanged.
"""
_timing_initializer = None


def configure():
    from panda3d.core import loadPrcFileData,TransformState,RenderState
    loadPrcFileData('drag-headless-native-memory-v1','garbage-collect-states false')
    TransformState.garbage_collect()
    RenderState.garbage_collect()
    return {'policy':'reference_counted_headless_states_v1',
            'transform_states':TransformState.get_num_states(),
            'render_states':RenderState.get_num_states()}


def initialize_verifier(spec):
    configure()
    from new_experiment.ral_v2.anytime_pool import _init_worker
    _init_worker(spec)


def initialize_grasp_worker(*args,**kwargs):
    configure()
    if _timing_initializer is not None:
        return _timing_initializer(*args,**kwargs)
    # Spawned children load the frozen module afresh, without parent patches.
    from new_experiment.ral_v2.analytic_rerun.timing import init_worker
    return init_worker(*args,**kwargs)


def install_timing_initializer():
    global _timing_initializer
    from new_experiment.ral_v2.analytic_rerun import timing
    if timing.init_worker is not initialize_grasp_worker:
        _timing_initializer=timing.init_worker
        timing.init_worker=initialize_grasp_worker
