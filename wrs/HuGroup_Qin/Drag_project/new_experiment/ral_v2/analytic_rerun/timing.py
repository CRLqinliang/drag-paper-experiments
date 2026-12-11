"""Local optimization timing with the optimization scene and ten grasp workers."""
from __future__ import annotations

import multiprocessing as mp
import time

import numpy as np

_ENV = {}


def init_worker(oid, subset, ready=None):
    import os
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    from .steps import geometry_env
    robot, obj, gmap, mi, _, _ = geometry_env(oid, subset, downstream=False)
    _ENV.update(robot=robot, obj=obj, gmap=gmap, mi=mi)
    if ready is not None:
        ready.put(os.getpid())


def grasp_job(item):
    from new_experiment.core.repair_v2 import grasp_slice_masks, _pose_qlist_cache
    wave, index, gid, pos, rot, blocked, rcfg, epoch = item
    if _ENV.get('epoch') != epoch:
        _pose_qlist_cache.clear()
        _ENV['epoch'] = epoch
    valid, drag = grasp_slice_masks(_ENV['robot'], _ENV['obj'], _ENV['gmap'][gid], gid,
                                     pos, rot, rcfg, blocked)
    return index, gid, valid, drag


class GraspSlicePool:
    """The optimizer receives exact live masks, not a replay in a different scene."""
    def __init__(self, object_id, subset, workers):
        from .steps import geometry_env
        self.env = geometry_env(object_id, subset, downstream=False)
        self.cache_epoch = 0
        self.waves = []
        ctx = mp.get_context('spawn')
        ready = ctx.Queue()
        self.pool = ctx.Pool(workers, initializer=init_worker,
                             initargs=(object_id, subset, ready))
        try:
            # Worker/scene initialization is outside T_opt for every method
            # and K, rather than being charged only to the first small K.
            initialized = {ready.get(timeout=60) for _ in range(workers)}
            if len(initialized) != workers:
                raise RuntimeError('Timing workers did not initialize uniquely')
        except BaseException:
            self.pool.terminate()
            self.pool.join()
            raise
        finally:
            ready.close()

    def map(self, items, pos0, rot0, rcfg):
        import torch
        from experiment.pipelines.core.shared import real_pose_seq_from_se2_torch
        from new_experiment.core.repair_v2 import env_blocked_along
        from new_experiment.core.hgdp import hgdp_verify
        from new_experiment.core.mode_index import action_matrix
        from new_experiment.ral_v2.refinement_run import _j_at_lambda
        t0 = time.perf_counter()
        robot, obj, gmap, mi, _, _ = self.env
        jobs = []
        wave = time.perf_counter_ns()
        for i, (_, se2) in enumerate(items):
            p, r = real_pose_seq_from_se2_torch(torch.as_tensor(se2, dtype=torch.float32),
                torch.as_tensor(pos0, dtype=torch.float32), torch.as_tensor(rot0, dtype=torch.float32))
            pos, rot = p.numpy().astype(np.float64), r.numpy().astype(np.float64)
            blocked = env_blocked_along(robot, obj, pos, rot)
            jobs.extend((wave, i, gid, pos, rot, blocked, rcfg, self.cache_epoch) for gid in gmap)
        parts = self.pool.map(grasp_job, jobs, chunksize=1)
        by = {}
        for i, gid, valid, drag in parts:
            by.setdefault(i, {})[gid] = (valid, drag)
        result = []
        for i, (cid, _) in enumerate(items):
            valid = np.concatenate([by[i][gid][0] for gid in gmap], axis=1)
            drag = np.concatenate([by[i][gid][1] for gid in gmap], axis=1)
            h = hgdp_verify(torch.as_tensor(valid), torch.as_tensor(drag), mi,
                lambda rg, sw: action_matrix(mi, rg, sw, dtype=torch.float64),
                mu_rg=rcfg.mu_rg, mu_sw=rcfg.mu_sw, lambda_rg=rcfg.lambda_rg,
                lambda_sw=rcfg.lambda_sw, stay_only=rcfg.stay_only, compute_path_width=False)
            if rcfg.lambda_rg + rcfg.lambda_sw == .25:
                j025 = h.j_shgdp
            else:
                from new_experiment.core.hgdp_from_qlists import QlistHgdpInputs
                inp = QlistHgdpInputs(mi, torch.as_tensor(valid), torch.as_tensor(drag))
                j025 = _j_at_lambda(inp, mi, .25, stay_only=rcfg.stay_only)
            result.append({'candidate_id': cid, 'c_star': float(h.c_star),
                'j_shgdp': float(h.j_shgdp), 'j_shgdp_025': float(j025), 'hard_pass': bool(h.hard_pass),
                'n_rg_star': h.n_rg_star, 'n_sw_star': h.n_sw_star,
                'valid': valid, 'drag_valid': drag})
        elapsed = time.perf_counter()-t0
        self.waves.append({'candidate_ids': [cid for cid, _ in items], 'runtime_s': elapsed})
        for row in result:
            row['hard_runtime_s'] = elapsed/max(1, len(items))
        return result

    def close(self):
        self.pool.close()
        self.pool.join()


def require_equal_graphs(saved, measured):
    """A timing oracle mismatch invalidates the job, including equal-C/different-J."""
    by = {r['candidate_id']: r for r in measured}
    if len(by) != len(measured):
        raise RuntimeError('Duplicate timing verification result')
    for old in saved:
        new = by.get(old['candidate_id'])
        if new is None or bool(old['hard_pass']) != bool(new['hard_pass']):
            raise RuntimeError('Optimization/timing graph validity differs')
        if old['c_star'] != new['c_star'] or not np.isclose(old['j_shgdp'],new['j_shgdp'],atol=1e-10,rtol=1e-10):
            raise RuntimeError('Optimization/timing C* or J differs. Do not report the timing.')


def replay_shortlists(pool, blob, arrays, pos0, rot0, rcfg, row, ks=(1,3,5,10,30,60,110)):
    """Frozen local proposals, independent cold wave for each shortlist size."""
    from new_experiment.core.bspline import resample_once
    from new_experiment.ral_v2.refinement_run import _select_j_shgdp
    ranked = sorted((c for c in blob['soft'] if c['eligible']),
                    key=lambda c: (c['j_pr'], str(c['candidate_id'])))
    indices = {c['candidate_id']: i for i, c in enumerate(blob['soft'])}
    reference = {c['candidate_id']: c for c in blob['verified']}
    initial = reference['tau0']
    times, counts, selections = {}, {}, {}
    pool.shortlist_outcomes = {}
    for k in ks:
        if k == 10:
            times[str(k)] = float(row['runtime_s'])
            counts[str(k)] = len(blob['verified'])-1
            selections[str(k)] = row['selected_id']
            selected = _select_j_shgdp(blob['verified'])
            pool.shortlist_outcomes[str(k)] = None if selected is None else {key:selected[key] for key in ('candidate_id','c_star','j_shgdp','hard_pass')}
            continue
        t0 = time.perf_counter()
        # Resampling, dispatch, mask assembly and final selection all belong
        # to T_opt. Proposal search is measured once, unchanged for every K.
        chosen = ranked[:k]
        items = [(c['candidate_id'], np.asarray(resample_once(arrays['soft_ctrl'][indices[c['candidate_id']]],
                   **rcfg.resample_kwargs, degree=rcfg.degree).se2)) for c in chosen]
        pool.cache_epoch += 1
        got = pool.map(items, pos0, rot0, rcfg)
        require_equal_graphs([reference[cid] for cid, _ in items if cid in reference],got)
        selected = _select_j_shgdp([initial, *got])
        selections[str(k)] = None if selected is None else selected['candidate_id']
        pool.shortlist_outcomes[str(k)] = None if selected is None else {key:selected[key] for key in ('candidate_id','c_star','j_shgdp','hard_pass')}
        times[str(k)] = float(row['preverification_runtime_s']) + time.perf_counter()-t0
        counts[str(k)] = len(chosen)
    return times, counts, selections
