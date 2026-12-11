"""Canonical study functions in a separate, audited resource-recheck namespace."""
from pathlib import Path
import argparse
import sys
import time
import socket
import json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parents[1]))


def run(index, attempt, preflight=False):
    from new_experiment.ral_v2.analytic_rerun.common import activate, read, save, sha, digest, rows, campaign_manifest
    activate(ROOT)
    from new_experiment.ral_v2.analytic_rerun.steps import arrays
    import torch
    import numpy as np
    torch.set_num_threads(1)
    from new_experiment.ral_v2.analytic_rerun.__main__ import verify_sources
    from model_binding import install as bind
    from native_memory_policy import configure, install_timing_initializer
    from deadline_protocol import install as platform
    from wall_scene import install as wall
    from isolated_provenance import install as provenance
    from new_experiment.ral_v2.analytic_rerun import studies
    protocol = read(HERE/'protocol_v3.json')
    assert sha(ROOT/'manifest.json') == protocol['parent_manifest_sha256']
    assert sha(ROOT/'jobs.json') == protocol['parent_jobs_sha256']
    for rel, expected in protocol['execution_code_sha256'].items():
        assert sha(ROOT/rel) == expected, rel
    assert sha(ROOT/'model_binding.json') == protocol['model_binding_sha256']
    manifest = campaign_manifest(ROOT)
    verify_sources(ROOT, manifest)
    spec = protocol['jobs'][index]
    original = read(ROOT/'jobs.json')[spec['id']]
    assert original == spec['original_job']
    old_done = ROOT/original['output']/'done.json'
    assert sha(old_done) == spec['original_done_sha256']
    assert socket.gethostname() == protocol['hostname']
    if preflight:
        from model_binding import validate
        validate(ROOT)
        configure()
        assert callable(studies.timing) and callable(studies.fig7) and callable(arrays)
        print('PASS: actual imports, canonical manifest/source validation, all 14 model hashes and native-memory setup.',flush=True)
        return
    out = HERE/'attempts'/spec['id']/f'{attempt:03d}'
    out.mkdir(parents=True, exist_ok=True)
    job = dict(original, output=str(out.relative_to(ROOT)))
    started = time.time()
    native = configure()
    bind(ROOT, job)
    platform_audit = platform(ROOT, job)
    wall_audit = wall(ROOT, job)
    frozen_identity = provenance(ROOT)
    if job['stage'] == 'timing':
        install_timing_initializer()
        # Both methods are freshly measured here. The campaign's HGDP reuse
        # installer is deliberately not invoked for this paired resource check.
    timing_redirect = None
    if job['stage'] == 'fig7' and job['args']['object_id'] == 'bunny':
        ticket = read(HERE/'accepted/timing_bunny_refinement.json')
        timing_done = ROOT/ticket['output']/'study_done.json'
        assert sha(timing_done) == ticket['study_done_sha256']
        target = ROOT/ticket['output']/'timing_rows.json'
        expected = read(timing_done)['exports'][str(target.relative_to(ROOT))]
        assert sha(target) == expected
        prior = studies.rows
        source = ROOT/'artifacts/timing_bunny_refinement/timing_rows.json'
        def redirected(path):
            return read(target) if Path(path).resolve() == source.resolve() else prior(path)
        studies.rows = redirected
        timing_redirect = dict(source=str(source.relative_to(ROOT)),
            replacement=str(target.relative_to(ROOT)), replacement_sha256=sha(target),
            rule='Fresh K3 times, only after all ESDP control arrays and verified prefix outcomes match the frozen source.')
    save(out/'execution_overlay.json', dict(
        resource_recheck_protocol_sha256=sha(HERE/'protocol_v3.json'), original_job=original,
        native_memory=native, platform=platform_audit, wall=wall_audit,
        frozen_source_identity=frozen_identity, timing_source_redirect=timing_redirect,
        fresh_hgdp_measurement=job['stage']=='timing', old_output_never_written=True))
    getattr(studies, job['stage'])(ROOT, manifest, job['args'], out)
    comparison = {}
    if job['stage'] == 'timing':
        previous = read(ROOT/original['output']/'timing_rows.json')
        fresh = read(out/'timing_rows.json')
        key = lambda row: (row['task_id'],row['seed'],row['method'])
        old_by = {key(row):row for row in previous}
        new_by = {key(row):row for row in fresh}
        assert len(fresh) == len(previous) and set(old_by) == set(new_by)
        checked = []
        for identity, row in new_by.items():
            old = old_by[identity]
            assert row['ks_selected_id'] == old['ks_selected_id'], identity
            assert row['ks_n'] == old['ks_n'], identity
            assert row['ks_outcomes'] == old['ks_outcomes'], identity
            if row['method'] == 'cma_j_esdp':
                # Both runs use the same SSH/GPU, models, controls and seed.
                old_path = (ROOT/old['candidate_json']).with_suffix('.npz')
                new_path = (ROOT/row['candidate_json']).with_suffix('.npz')
                a, b = arrays(old_path), arrays(new_path)
                for field in ('ctrl0','initial_se2','soft_ctrl'):
                    assert np.array_equal(a[field], b[field]), (identity, field)
                checked.append(dict(task_id=row['task_id'],seed=row['seed'],
                    old_arrays_sha256=sha(old_path),new_arrays_sha256=sha(new_path)))
        comparison = dict(identities_match=True, all_prefix_selected_ids_and_graph_outcomes_match=True,
            n_records=len(fresh), esdp_control_arrays_bitwise_equal=checked,
            both_methods_fresh=True, hgdp_timing_reused=False)
    else:
        previous = read(ROOT/original['output']/'rows.json')
        fresh = read(out/'rows.json')
        assert {(x['task_id'],x['seed']) for x in previous} == {(x['task_id'],x['seed']) for x in fresh}
        old_by = {(x['task_id'],x['seed']):x for x in previous}
        for row in fresh:
            old = old_by[row['task_id'],row['seed']]
            assert row.get('skip') == old.get('skip')
            if not row.get('skip'):
                for field in ('selected_id','selected_c','tau0_c','ks'):
                    assert row[field] == old[field], (field,row['task_id'],row['seed'])
        comparison = dict(identities_match=True,n_records=len(fresh),
            selected_geometries_and_graph_counts_match=True,
            planning_outcomes_may_vary_under_existing_RRT_randomization=True)
    save(out/'input_comparison.json',comparison)
    exports = {str(p.relative_to(ROOT)):sha(p) for p in sorted(out.rglob('*'))
               if p.is_file() and p.name not in ('study_done.json','stdout.log')}
    save(out/'study_done.json',dict(job=spec['id'],stage=job['stage'],
        protocol_sha256=sha(HERE/'protocol_v3.json'), original_done_sha256=sha(old_done),
        host=socket.gethostname(), started_at=started, elapsed_s=time.time()-started,
        model_binding_sha256=sha(ROOT/'model_binding.json'), exports=exports,
        result_hash=digest(exports)))


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--index',type=int,required=True)
    parser.add_argument('--attempt',type=int,required=True)
    parser.add_argument('--preflight',action='store_true')
    args=parser.parse_args()
    run(args.index,args.attempt,args.preflight)
