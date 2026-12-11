"""Final incremental audit, retaining the previously passed numerical audit."""
from pathlib import Path
from collections import Counter
import time
import numpy as np

from new_experiment.ral_v2.analytic_rerun.common import read, save, sha, digest
from new_experiment.ral_v2.analytic_rerun.__main__ import verify_sources
from model_binding import validate
from run_v3 import fingerprint
from timing_sampling import effective_selection

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent


def main():
    started = time.time()
    manifest, jobs = read(ROOT / 'manifest.json'), read(ROOT / 'jobs.json')
    assert digest(jobs) == manifest['jobs_hash']
    verify_sources(ROOT, manifest)
    validate(ROOT)
    binding_sha = sha(ROOT / 'model_binding.json')
    complete, status = read(ROOT / 'COMPLETE.json'), read(ROOT / 'status.json')
    assert complete['jobs'] == len(jobs) == status['completed'] == 1658
    assert status['complete'] and not status['failed'] and not status['running']
    previous_path = ROOT / 'numerical_completion_audit/COMPLETE.json'
    previous = read(previous_path)
    assert previous['jobs_verified'] == 1559 and previous['task_method_seed_trials_verified'] == 15120
    assert previous['model_binding_sha256'] == binding_sha
    done = {key: read(ROOT / job['output'] / 'done.json') for key, job in jobs.items()}
    exports, audited_models = {}, []
    for key, record in done.items():
        job = jobs[key]
        assert record['fingerprint'] == fingerprint(manifest, job,
            {dep: done[dep]['result_hash'] for dep in job['deps']}), key
        assert record['result_hash'] == digest(record['exports']), key
        if job['stage'] not in ('timing', 'fig7', 'summary'):
            continue
        for rel, expected in record['exports'].items():
            assert rel not in exports or exports[rel] == expected
            exports[rel] = expected
        if job['stage'] in ('timing', 'fig7'):
            assert record['host_profile'] == 'a6000', key
        path = ROOT / job['output'] / 'new_ebm_audit.json'
        audit = read(path)
        assert audit['policy_sha256'] == binding_sha and not audit['old_model_fallback_allowed'], key
        assert str(path.relative_to(ROOT)) in record['exports']
        assert all(c['completed_epochs'] == 80 for c in audit['checkpoints'].values())
        audited_models.append(key)
    for index, (rel, expected) in enumerate(exports.items()):
        assert (ROOT / rel).is_file() and sha(ROOT / rel) == expected, rel
        if index % 1000 == 0:
            save(OUT / 'progress.json', dict(phase='hashing_new_exports', checked=index,
                 total=len(exports), updated_at=time.time()))
    amendment = read(ROOT / 'timing_sampling_amendment.json')
    timing, fig7, skips = {}, {}, []
    for oid in manifest['objects']:
        cohort = read(ROOT / 'data' / oid / 'paired_cohorts.json')
        for kind in ('refinement', 'repair'):
            base = ROOT / f'artifacts/timing_{oid}_{kind}'
            records, protocol = read(base / 'timing_rows.json'), read(base / 'timing_protocol.json')
            expected = effective_selection(ROOT, manifest, oid, kind, amendment)
            selected = [row for row in records if row.get('timing_curve_sample')]
            identity = lambda row: (row['task_id'], row['seed'], row['method'])
            assert len(selected) == 60 and {identity(x) for x in selected} == {identity(x) for x in expected}
            assert len(records) == (210 if kind == 'refinement' else 60)
            assert len({identity(x) for x in records}) == len(records)
            assert protocol['workers'] == 10 and protocol['hgdp_timing_reused']
            assert protocol['host'] == 'a6000' and protocol['hostname'] == 'WRS-A6000'
            for row in records:
                assert row['workers'] == 10 and row['host'] == 'a6000'
                assert row['measurement'] == 'exclusive_single_host_end_to_end_v2'
                assert row['platform_policy_sha256'] == sha(ROOT / 'deadline_policy.json')
                assert row['timing_sampling_sha256'] == sha(ROOT / 'timing_sampling_amendment.json')
            soft = [row for row in records if row['method'] == 'cma_j_esdp']
            if kind == 'refinement':
                assert {(row['task_id'], row['seed']) for row in soft} == {
                    (tid, seed) for tid in cohort['refinement_test'] for seed in (0, 1, 2)}
            timing[f'{oid}_{kind}'] = dict(n_records=len(records), n_curve_records=len(selected),
                new_ebm_records=len(soft), reused_hgdp_records=len(records) - len(soft))
        rows = [row for path in sorted((ROOT / 'artifacts').glob(f'fig7_{oid}_*/rows.json')) for row in read(path)]
        assert len(rows) == 180 and {(row['task_id'], row['seed']) for row in rows} == {
            (tid, seed) for tid in cohort['refinement_test'] for seed in (0, 1, 2)}
        for row in rows:
            if row.get('skip'):
                assert row['skip'] == 'initial_c_star_not_positive'
                assert row['task_id'] in ('6bb076bfbd94193e', '4aee860bd0e5972c')
                skips.append(dict(object_id=oid, task_id=row['task_id'], seed=row['seed'], reason=row['skip']))
            else:
                assert row['env'] == 'wall'
                assert row['downstream_scene_policy_sha256'] == sha(ROOT / 'downstream_wall_amendment.json')
        fig7[oid] = dict(n_original=len(rows), n_retained=sum(not row.get('skip') for row in rows))
    assert len(skips) == 6
    results = read(ROOT / 'artifacts/summary/results.json')
    assert results['complete'] and results['manifest_hash'] == manifest['manifest_hash']
    for oid in manifest['objects']:
        for key in ('n_original', 'n_retained'):
            assert results['fig7_success'][oid][key] == fig7[oid][key]
    table = read(ROOT / 'table_I_ready/results.json')
    for oid in manifest['objects']:
        for kind in ('repair', 'refinement'):
            for method, values in results['optimization'][oid][kind].items():
                for metric, value in values.items():
                    assert np.isclose(value, table['objects'][oid][kind][method][metric], atol=1e-12, rtol=0)
    overlap = read(ROOT / 'timing_resource_audit/background_overlap_20261127_1302.json')
    review = dict(status='Historical external CPU-load overlap remains flagged; no material bias established.',
                  source='timing_resource_audit/background_overlap_20261127_1302.json',
                  affected=overlap['overlap_requires_review'],
                  restriction='Campaign-level exclusive scheduling does not prove machine-wide isolation.')
    result = dict(completed_at=time.time(), elapsed_s=time.time()-started,
        all_required_computations_and_summary_complete=True, jobs_verified=len(done),
        stages=dict(Counter(job['stage'] for job in jobs.values())),
        all_done_dependency_fingerprints_and_result_hashes_verified=True,
        previous_numerical_audit=dict(path=str(previous_path.relative_to(ROOT)),sha256=sha(previous_path),
            jobs=1559,unique_export_hashes=previous['unique_export_hashes_verified'],main_trials=15120),
        new_jobs_verified=99, new_unique_export_hashes_verified=len(exports),
        new_model_audits_verified=len(audited_models), model_binding_sha256=binding_sha,
        all_14_checkpoints_verified=True,timing=timing,fig7=fig7,fig7_explicit_exclusions=skips,
        main_table_matches_previously_published_values=True,timing_resource_review=review,
        exports={str(path.relative_to(ROOT)):sha(path) for path in
            [ROOT/'COMPLETE.json',ROOT/'status.json',ROOT/'artifacts/summary/done.json',
             ROOT/'artifacts/summary/results.json',ROOT/'artifacts/summary/timing_rows.json',
             ROOT/'artifacts/summary/curves.json',Path(__file__)]})
    save(OUT / 'COMPLETE.json', result)
    print('PASS',len(done),'jobs;',len(exports),'new unique export hashes;',len(audited_models),'new model audits')
    print('NOTE',review['status'])


if __name__ == '__main__':
    main()
