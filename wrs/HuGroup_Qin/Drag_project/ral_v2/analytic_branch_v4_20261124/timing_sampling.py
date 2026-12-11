"""Outcome-independent paired timing subsample explicitly approved by the user."""
from copy import deepcopy


def freeze_selection(manifest):
    selected = {}
    for oid, kinds in manifest['timing']['records'].items():
        selected[oid] = {}
        for kind, records in kinds.items():
            hard = {(r['task_id'], r['seed']) for r in records if r['method'] == 'cma_hard'}
            soft = {(r['task_id'], r['seed']) for r in records if r['method'] == 'cma_j_esdp'}
            # Historical hard timing used ten tasks with all three seeds.
            # Bottle additionally had seed-0-only timings. Exclude those extras
            # by identity alone, never by any observed success or runtime.
            tasks = []
            for row in records:
                tid = row['task_id']
                if row['method'] != 'cma_hard' or tid in tasks:
                    continue
                if all((tid, seed) in hard & soft for seed in (0, 1, 2)):
                    tasks.append(tid)
            if len(tasks) != 10:
                raise RuntimeError(f'{oid}:{kind}: expected ten historically paired timing tasks')
            selected[oid][kind] = [dict(task_id=tid, seed=seed, method=method)
                for tid in tasks for seed in (0, 1, 2)
                for method in ('cma_j_esdp', 'cma_hard')]
    return {'version':'paired_timing_10tasks_3seeds_v1', 'records':selected,
        'tasks_per_object_per_kind':10, 'seeds':[0,1,2], 'runs_per_method_per_cell':30,
        'selection':'Ten historical hard-timing tasks with all three seeds, same identities for both methods',
        'selection_uses_new_outcomes':False,
        'authorization':'User selected 10 tasks x 3 seeds per object and cohort on 2026-11-25',
        'full_numerical_cohorts_unchanged':True, 'full_fig7_cohort_unchanged':True,
        'supplemental_fig7_timing':'All 180 refinement ESDP trials retain actual K=3 timings on SSH',
        'frozen_manifest_hash':manifest['manifest_hash']}


def effective_selection(root, manifest, oid, kind, amendment):
    from new_experiment.ral_v2.analytic_rerun.common import read
    mapping = read(root/f'artifacts/freeze_{oid}/migration_audit.json').get('replacements', {})
    return [dict(row, task_id=mapping.get(row['task_id'], row['task_id']),
                 original_task_id=row['task_id']) for row in amendment['records'][oid][kind]]


def execution_samples(root, manifest, oid, kind, amendment, original):
    selected = effective_selection(root, manifest, oid, kind, amendment)
    if kind == 'repair':
        return selected
    # Fig.7 retains all 60 x 3 original refinement observations.
    full = original(root, manifest, oid, kind)
    return [row for row in full if row['method'] == 'cma_j_esdp'] + [
        row for row in selected if row['method'] == 'cma_hard']


def is_curve_sample(row, selected):
    return (row['task_id'], row['seed'], row['method']) in {
        (s['task_id'], s['seed'], s['method']) for s in selected}
