"""Consume explicitly audited derivative score inputs, preserving frozen files."""
from collections import Counter
from copy import deepcopy
import shutil


def install(root, oid):
    from new_experiment.ral_v2.analytic_rerun import studies
    from new_experiment.ral_v2.analytic_rerun.common import read, save, sha
    from repair_score_inputs import allocate, qualified
    original = studies.score_select
    path = root/'score_input_repairs'/oid/'migration.json'
    if not path.exists():
        return None

    def select(root, m, args, out):
        migration = read(path)
        source_path = path.parent/'source.json'
        if (migration['manifest_hash'] != m['manifest_hash'] or not migration['complete']
                or migration['source_sha256'] != sha(source_path)):
            raise RuntimeError('Score repair migration is incomplete or changed')
        source = read(source_path)
        generated = read(path.parent/'accepted.json') if (path.parent/'accepted.json').exists() else []
        _, mapping, missing = allocate(source['original'], source['scored'], source['reserves']+generated)
        if missing or mapping != migration['replacements']:
            raise RuntimeError('Score migration no longer matches independently reconstructed allocation')
        tasks = deepcopy(migration['tasks'])
        old = m['score_pool'][oid]
        if (len(tasks) != len(old) or len({t['task_id'] for t in tasks}) != len(tasks)
                or Counter(t['split'] for t in tasks) != Counter(t['split'] for t in old)
                or any(not qualified(t) for t in tasks)):
            raise RuntimeError('Score migration violates fixed count, split, uniqueness or eligibility')
        mask_hashes = {}
        for t in tasks:
            for c in t['candidates']:
                src = root/c['mask_npz']
                dest = out/'repair_masks'/src.name
                dest.parent.mkdir(parents=True, exist_ok=True)
                if dest.exists() and sha(src) != sha(dest):
                    raise RuntimeError('Conflicting score repair mask')
                if src != dest:
                    shutil.copy2(src, dest)
                c['mask_npz'] = str(dest.relative_to(root))
                mask_hashes[c['mask_npz']] = sha(dest)
        save(out/'input_migration.json', migration)
        save(out/'input_migration_masks.json', mask_hashes)
        save(out/'effective_score_metrics.json', tasks)
        # Canonical selector scans fresh metric shards. This is a derivative
        # input shard, with an identical exported copy in this job's output.
        save(root/f'artifacts/score_{oid}_input_repair/metrics.json', tasks)
        derived = deepcopy(m)
        derived['score_pool'][oid] = tasks
        derived['score_protocol'][oid]['task_ids'] = [t['task_id'] for t in tasks]
        derived['score_protocol'][oid]['input_migration_sha256'] = sha(path)
        return original(root, derived, args, out)

    studies.score_select = select
    return {'migration_sha256': sha(path), 'adapter_sha256': sha(root/'score_repair_adapter.py')}
