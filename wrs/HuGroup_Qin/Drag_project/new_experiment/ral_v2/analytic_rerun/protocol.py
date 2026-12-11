"""Preserve experimental identities while auditing changed branch labels."""
from __future__ import annotations

import math


SCORE_METHODS = ('Min-J-C1', 'Random-C1', 'Max-J-C1')


def score_prefix_metrics(records, task_ids, *, budget=10, n_replicates=1):
    """Actual random prefix, including IK failures, on the complete paired cohort.

    A success can terminate a prefix early. An unsuccessful prefix must contain
    all min(budget, n_skel_total) graph sequences. Missing logs are never failures
    or silently removed observations.
    """
    from collections import defaultdict
    buckets = defaultdict(list)
    for row in records:
        buckets[(row['task_id'], row['method'], int(row.get('replicate') or 0))].append(row)
    expected = {(t, method, rep) for t in task_ids for method in SCORE_METHODS
                for rep in range(n_replicates)}
    if set(buckets) != expected:
        raise ValueError('Missing or unexpected score-selection task/method/replicate records')
    result = []
    for tid in task_ids:
        for method in SCORE_METHODS:
            replicas = []
            for rep in range(n_replicates):
                rs = sorted(buckets[(tid, method, rep)], key=lambda r: int(r['skeleton_rank']))
                n_skel = {int(r['n_skel_total']) for r in rs}
                if len(n_skel) != 1 or min(n_skel) <= 0:
                    raise ValueError(f'{tid}:{method}: invalid graph sequence count')
                target = min(budget, next(iter(n_skel)))
                ranks = [int(r['skeleton_rank']) for r in rs]
                if ranks != list(range(1, len(rs)+1)) or len(rs) > target:
                    raise ValueError(f'{tid}:{method}: noncontiguous or oversized sequence prefix')
                if len({r['skeleton_id'] for r in rs}) != len(rs):
                    raise ValueError(f'{tid}:{method}: duplicate graph sequence')
                if any(r.get('counts_toward_budget') not in (True, 1, '1', 'True', 'true') for r in rs):
                    raise ValueError('Every attempted graph sequence must count, including IK failures')
                ok = any(r.get('skeleton_success') in (True, 1, '1', 'True', 'true') for r in rs)
                if not ok and len(rs) != target:
                    raise ValueError(f'{tid}:{method}: incomplete unsuccessful prefix')
                replicas.append({'replicate': rep, 'success': ok, 'n_attempted': len(rs),
                                 'n_skel_total': next(iter(n_skel))})
            result.append({'task_id': tid, 'method': method,
                           'success_at_10': sum(r['success'] for r in replicas)/n_replicates,
                           'n_replicates': n_replicates, 'by_replicate': replicas,
                           'metric': 'actual_random_graph_sequence_prefix_v1'})
    return result


def score_means(records, task_ids):
    """Reject partial/duplicate cohorts rather than changing method denominators."""
    expected = {(t, method) for t in task_ids for method in SCORE_METHODS}
    if len(records) != len(expected) or {(r['task_id'], r['method']) for r in records} != expected:
        raise ValueError('Incomplete or duplicate paired score-selection cohort')
    out = {}
    for label, method in [('min_j', 'Min-J-C1'), ('max_j', 'Max-J-C1'), ('random', 'Random-C1')]:
        vals = [r['success_at_10'] for r in records if r['method'] == method]
        if any(v is None or not math.isfinite(v) or not 0 <= v <= 1 for v in vals):
            raise ValueError('Undetermined score-selection result: complete the prefix before reporting')
        out[label] = {'success_at_10': sum(vals)/len(vals), 'n_finite': len(vals), 'n_cohort': len(task_ids)}
    return out


def input_kind(cost):
    if cost is None or math.isinf(cost):
        return 'repair'
    return 'refinement' if 0 < cost <= 4 else None


def cohort_changes(original, refreshed, cohorts, policy):
    old = {r['task_id']: r for r in original}
    new = {r['task_id']: r for r in refreshed}
    required = set()
    for key, ids in cohorts.items():
        if isinstance(ids, list) and key != 'optimizer_seeds':
            required.update(ids)
    required.update(t for ids in policy['selected'].values() for t in ids)
    changes = []
    for tid in sorted(required):
        if tid not in old or tid not in new:
            changes.append({'task_id': tid, 'reason': 'missing original or refreshed geometry'})
            continue
        a, b = old[tid], new[tid]
        for key in ('g20_input_kind', 'g20_witness_stratum'):
            if a.get(key) != b.get(key) or b.get(key) is None:
                changes.append({'task_id': tid, 'field': key,
                                'original': a.get(key), 'refreshed': b.get(key)})
    return changes


def fig7_rates(row):
    """A trial succeeds if any sequence in any of its three draws succeeds."""
    def ok(plan):
        return bool(plan) and any(d.get('ok', False) for g in plan['draws'] for d in g)
    direct = ok(row['tau0'])
    selected = direct if row['selected_id'] == 'tau0' else ok(row['winner'])
    return [direct, selected, direct or selected, direct and not selected]


def sensitivity_panel_a(records, protocol):
    ids = set(protocol['panel_a_task_ids'])
    return [r for r in records if r['task_id'] in ids]


def original_timing_available(row, method):
    # Match anytime_cost._budgets, including the older one-wave ESDP format.
    if method == 'cma_j_esdp':
        saved=row.get('ks_runtime')
        if saved:
            return 10 in {int(k) for k in saved}
        return int(row.get('n_waves') or 0)==1 and row.get('runtime_s') is not None
    return bool(row.get('wave_s') and sum(row.get('wave_n',[]))>=110)


def timing_samples(root,m,oid,kind):
    from .common import read
    mapping=read(root/f'artifacts/freeze_{oid}/migration_audit.json').get('replacements',{})
    return [dict(r,task_id=mapping.get(r['task_id'],r['task_id']),original_task_id=r['task_id'])
            for r in m['timing']['records'][oid][kind]]


def sensitivity_reporting(records, protocol):
    expected={(a,t) for a in protocol['alpha'] for t in protocol['tau_deg']}
    byid={tid:[r for r in records if r['task_id']==tid] for tid in protocol['task_ids']}
    for tid,rs in byid.items():
        if len(rs)!=len(expected) or {(r['alpha'],r['tau_joint_deg']) for r in rs}!=expected:
            raise ValueError(f'Incomplete sensitivity grid for {tid}')
    excluded=[];restored=[]
    for tid in protocol.get('panel_a_excluded_ids',[]):
        if any(r['c_star'] is not None and math.isfinite(r['c_star']) for r in byid[tid]):restored.append(tid)
        else:excluded.append(tid)
    ids=[tid for tid in protocol['task_ids'] if tid not in excluded]
    return {'task_ids':ids,'denominator':len(ids),'excluded_still_always_fail':excluded,
            'restored_ids':restored,'all_input_count':len(protocol['task_ids'])}
