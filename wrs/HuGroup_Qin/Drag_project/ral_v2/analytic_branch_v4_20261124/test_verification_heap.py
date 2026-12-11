import pytest
import verification_heap as helper


def test_worker_returns_original_arrays_and_releases_heap(monkeypatch):
    import new_experiment.ral_v2.anytime_pool as pool
    result = {'valid': object(), 'c_star': 2}
    events=[]
    monkeypatch.setattr(pool,'_worker_verify',lambda item: events.append(item) or result)
    monkeypatch.setattr(helper,'release_heap',lambda:events.append('released'))
    assert helper.verify_candidate(('original',)) is result
    assert events==[('original',),'released']


def test_worker_failure_still_releases_heap(monkeypatch):
    import new_experiment.ral_v2.anytime_pool as pool
    events=[]
    def broken(item):
        raise ValueError('verification failed')
    monkeypatch.setattr(pool,'_worker_verify',broken)
    monkeypatch.setattr(helper,'release_heap',lambda:events.append('released'))
    with pytest.raises(ValueError):
        helper.verify_candidate(None)
    assert events==['released']
