import native_memory_policy as policy


def test_policy_disables_deferred_state_collection_idempotently():
    from panda3d.core import ConfigVariableBool
    first=policy.configure();second=policy.configure()
    assert not ConfigVariableBool('garbage-collect-states').get_value()
    assert first['policy']==second['policy']=='reference_counted_headless_states_v1'


def test_verifier_configures_native_memory_before_loading_scene(monkeypatch):
    from new_experiment.ral_v2 import anytime_pool
    events=[]
    monkeypatch.setattr(policy,'configure',lambda:events.append('configure'))
    monkeypatch.setattr(anytime_pool,'_init_worker',lambda spec:events.append(('scene',spec)))
    policy.initialize_verifier({'object_id':'bottle'})
    assert events==['configure',('scene',{'object_id':'bottle'})]


def test_timing_initializer_preserves_readiness_arguments(monkeypatch):
    from new_experiment.ral_v2.analytic_rerun import timing
    events=[]
    ready=object()
    def original(*args,**kwargs):
        events.append((args,kwargs));return 'initialized'
    monkeypatch.setattr(policy,'configure',lambda:events.append('configure'))
    monkeypatch.setattr(policy,'_timing_initializer',None)
    monkeypatch.setattr(timing,'init_worker',original)
    policy.install_timing_initializer()
    assert timing.init_worker('bottle','G20',ready)=='initialized'
    assert events==['configure',(('bottle','G20',ready),{})]
