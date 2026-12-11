"""Fresh collision/IK replay of deterministic original and replacement cases."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import multiprocessing as mp
import math
import time
import numpy as np

ROOT = Path(__file__).resolve().parent


def one(oid):
    from new_experiment.ral_v2.analytic_rerun.common import activate, read, rows, digest
    activate(ROOT)
    from native_memory_policy import configure
    configure()
    from new_experiment.ral_v2.analytic_rerun.steps import graph
    from new_experiment.ral_v2.grasp_manifest import load_grasp_manifest
    from new_experiment.ral_v2.straight_bank import slice_mode_masks
    from new_experiment.ral_v2.supplement_connectivity import graph_metrics
    m = read(ROOT/'manifest.json')
    migration = read(ROOT/f'artifacts/freeze_{oid}/migration_audit.json')
    rs = {r['task_id']: r for r in rows(ROOT/f'data/{oid}/paired_audit_v1/tasks.jsonl')}
    original = sorted(migration['retained_original_required_ids'], key=lambda t: digest([oid, 'original', t]))
    replacement = sorted(migration['replacements'].values(), key=lambda t: digest([oid, 'replacement', t]))
    chosen = original[:1]+replacement[:1]
    # Include the final previously blocked slot as well when it differs.
    critical = {'mug': 'b084ef73455baf90', 'big_screwer': 'ef3362f04ffb997b'}.get(oid)
    if critical and critical in migration['replacements']:
        chosen.append(migration['replacements'][critical])
    chosen = list(dict.fromkeys(chosen))
    man = load_grasp_manifest(oid); result = []
    for tid in chosen:
        row = rs[tid]
        with np.load(ROOT/f'data/{oid}/paired_audit_v1'/row['npz'], allow_pickle=False) as f:
            z = {k: f[k] for k in f.files}
        for label in ['straight', 'witness']:
            full = 'G40' if len(man['G40_indices']) == 40 else 'G20'
            _, masks = graph(ROOT, m, oid, z[label+'_se2'], z['pos0'], z['rot0'], subset=full, cache=False)
            for subset in ['G10', 'G20', 'G40']:
                v, d = slice_mode_masks(masks['valid'], masks['drag_valid'], man[full+'_indices'], man[subset+'_indices'])
                gm = graph_metrics(v, d)
                cost = float('inf') if gm['c_star'] is None else gm['c_star']
                expected = row[label+'_scores'][subset]
                if cost != expected['c_star']:
                    raise ValueError(f'{oid}:{tid}:{label}:{subset}: fresh C={cost}, saved C={expected["c_star"]}')
                if gm['j_hgdp'] is not None and not math.isclose(gm['j_hgdp'], expected['j_shgdp'], rel_tol=1e-9, abs_tol=1e-8):
                    raise ValueError(f'{oid}:{tid}:{label}:{subset}: fresh J differs')
                if int((v[0]&v[-1]).sum()) != row['shared_endpoint_modes_by_subset'][subset]:
                    raise ValueError(f'{oid}:{tid}:{subset}: endpoint overlap differs')
                result.append({'task_id': tid, 'trajectory': label, 'subset': subset, 'c_star': cost})
        print('Fresh replay passed', oid, tid, flush=True)
    return {'object_id': oid, 'tasks': len(chosen), 'trajectory_subset_checks': result}


def main():
    from new_experiment.ral_v2.analytic_rerun.common import read, save
    m = read(ROOT/'manifest.json'); report = {'passed': False, 'started_at': time.time(), 'objects': []}
    try:
        with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn')) as pool:
            for value in pool.map(one, m['objects']):
                report['objects'].append(value)
                save(ROOT/'independent_live_audit.json', report)
        report['passed'] = True
    except Exception as exc:
        report['error'] = str(exc)
        raise
    finally:
        report['finished_at'] = time.time()
        save(ROOT/'independent_live_audit.json', report)


if __name__ == '__main__':
    main()
