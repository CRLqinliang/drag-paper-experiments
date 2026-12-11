"""Release unreachable collision-check objects between numerical candidates.

Used only for untimed optimization. Neither candidate arrays nor verification
outputs are changed. Spawned workers import this module by its stable name.
"""
import ctypes
import gc
import multiprocessing as mp
import os

_libc = ctypes.CDLL(None)


def release_heap():
    gc.collect()
    trim = getattr(_libc, 'malloc_trim', None)
    if trim is not None:
        trim(0)


def verify_candidate(item):
    from new_experiment.ral_v2.anytime_pool import _worker_verify
    try:
        return _worker_verify(item)
    finally:
        release_heap()


class PoolAdapter:
    """Delegate worker initialization while selecting a spawn-safe callback."""
    @staticmethod
    def install():
        from new_experiment.ral_v2.anytime_pool import AnytimePool
        from native_memory_policy import initialize_verifier

        def init(self, object_id, subset, workers):
            self.workers = int(workers)
            self.cache_epoch = 0
            self.pool = mp.get_context('spawn').Pool(
                processes=self.workers, initializer=initialize_verifier,
                initargs=({'object_id':object_id,'subset':subset},),
                maxtasksperchild=16,
            )

        def map_candidates(self, items, pos0, rot0, rcfg):
            return self.pool.map(verify_candidate, self._payload(items,pos0,rot0,rcfg), chunksize=1)

        def map_rest(self, items, pos0, rot0, rcfg):
            return self.pool.map_async(verify_candidate, self._payload(items,pos0,rot0,rcfg), chunksize=1)

        AnytimePool.__init__ = init
        AnytimePool.map = map_candidates
        AnytimePool.map_rest = map_rest


def install():
    from new_experiment.ral_v2 import refinement_run
    original = refinement_run._verify_dual_lambda

    def verify(*args, **kwargs):
        try:
            return original(*args, **kwargs)
        finally:
            release_heap()

    refinement_run._verify_dual_lambda = verify
    PoolAdapter.install()
