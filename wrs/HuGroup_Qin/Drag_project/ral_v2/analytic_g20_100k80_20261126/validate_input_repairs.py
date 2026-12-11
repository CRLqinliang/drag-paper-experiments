"""Aggregate data-readiness audit. Does not release the downstream gate."""
from collections import Counter
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parent


def main():
    from new_experiment.ral_v2.analytic_rerun.common import read, save, campaign_manifest, sha, digest
    from new_experiment.ral_v2.analytic_rerun.scheduler import valid_done, job_fingerprint
    from new_experiment.ral_v2.analytic_rerun.cohorts import requirements, eligible
    from repair_score_inputs import allocate, qualified
    m = campaign_manifest(ROOT); jobs = read(ROOT/'jobs.json')
    report = {'manifest_hash': m['manifest_hash'], 'checked_at': time.time(),
              'main': {}, 'score': {}, 'ready': False, 'gate_opened': False}
    for oid in m['objects']:
        key = 'freeze_'+oid; job = jobs[key]
        try:
            deps = {d: read(ROOT/jobs[d]['output']/'done.json')['result_hash'] for d in job['deps']}
            done = valid_done(ROOT, job, job_fingerprint(m, job, deps))
            if not done:
                raise RuntimeError('No completed and verified freeze artifact')
            source = m['tasks'][oid]
            audit = read(ROOT/job['output']/'migration_audit.json')
            if audit['unfilled_slots']:
                raise RuntimeError('Main slots still unfilled')
            rows_path = ROOT/'data'/oid/'paired_audit_v1/tasks.jsonl'
            import json
            rows = {r['task_id']: r for r in map(json.loads, rows_path.read_text().splitlines()) if r}
            mapping = audit['replacements']
            for req in requirements(source['rows'], source['original_cohorts'], source['original_policy']):
                if not eligible(rows[mapping.get(req['task_id'], req['task_id'])], req):
                    raise RuntimeError('A main replacement violates its original slot eligibility')
            original = source['original_cohorts']; current = read(ROOT/'data'/oid/'paired_cohorts.json')
            for split, ids in original.items():
                if isinstance(ids, list) and split != 'optimizer_seeds':
                    if current[split] != [mapping.get(t, t) for t in ids]:
                        raise RuntimeError('Main split or task order changed outside replacement mapping')
            report['main'][oid] = {'ready': True, 'result_hash': done['result_hash'],
                                   'replacements': len(mapping)}
        except Exception as exc:
            report['main'][oid] = {'ready': False, 'reason': str(exc)}
        try:
            path = ROOT/'score_input_repairs'/oid/'migration.json'
            if path.exists():
                migration = read(path); source_path = path.parent/'source.json'
                if not migration['complete'] or migration['source_sha256'] != sha(source_path):
                    raise RuntimeError(f'Score migration incomplete: {len(migration["missing_slots"])} slots remain')
                source = read(source_path)
                generated = read(path.parent/'accepted.json') if (path.parent/'accepted.json').exists() else []
                _, mapping, missing = allocate(source['original'], source['scored'], source['reserves']+generated)
                if missing or mapping != migration['replacements']:
                    raise RuntimeError('Score replacement allocation differs from its audited source')
                tasks = migration['tasks']
            else:
                measured = {t['task_id']: t for p in sorted((ROOT/'artifacts').glob(f'score_{oid}_*/metrics.json'))
                            for t in read(p)}
                tasks = [{**t, 'candidates': measured[t['task_id']]['candidates']} for t in m['score_pool'][oid]]
            old = m['score_pool'][oid]
            if (len(tasks) != len(old) or len({t['task_id'] for t in tasks}) != len(tasks)
                    or Counter(t['split'] for t in tasks) != Counter(t['split'] for t in old)
                    or any(not qualified(t) for t in tasks)):
                raise RuntimeError('Score count, split, uniqueness or C*=1 eligibility failed')
            old_byid = {t['task_id']: t for t in old}
            masks = {}
            import numpy as np
            from experiment.ik_branch import require_branch_convention
            for t in tasks:
                if t['task_id'] in old_byid:
                    before = old_byid[t['task_id']]
                    geometry = lambda task: digest([task['pos0'], task['rot0'],
                        [(c['candidate_id'], c['se2']) for c in task['candidates']]])
                    if geometry(before) != geometry(t):
                        raise RuntimeError('A retained original score task changed geometry')
                for c in t['candidates']:
                    p = ROOT/c['mask_npz']
                    with np.load(p, allow_pickle=False) as z:
                        require_branch_convention(z, 'score repair mask')
                        if z['valid'].shape[1] != 80 or z['drag_valid'].shape != (len(z['valid'])-1, 80):
                            raise RuntimeError('Score masks do not use G10 with eight analytic branches')
                    masks[c['mask_npz']] = sha(p)
            report['score'][oid] = {'ready': True, 'n_tasks': len(tasks), 'input_hash': digest([tasks, masks])}
        except Exception as exc:
            report['score'][oid] = {'ready': False, 'reason': str(exc)}
    report['ready'] = all(r['ready'] for section in ('main', 'score') for r in report[section].values())
    save(ROOT/'input_repairs_validation.json', report)
    print('Data readiness:', report['ready'], flush=True)
    for kind in ('main', 'score'):
        for oid, r in report[kind].items():
            if not r['ready']:
                print(kind, oid, r['reason'], flush=True)
    return report


if __name__ == '__main__':
    main()
