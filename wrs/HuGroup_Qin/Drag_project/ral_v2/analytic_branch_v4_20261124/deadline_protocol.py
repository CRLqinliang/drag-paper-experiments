"""Explicit, user-authorized SSH timing platform amendment.

Frozen task identities, seeds, graphs, proposal budgets and ten-worker timing
algorithm stay unchanged. Completed numerical outputs are never rewritten.
"""
from copy import deepcopy
from pathlib import Path
import socket
import time

MEASUREMENT = 'exclusive_single_host_end_to_end_v2'


def read_fig7_rows(path):
    """The timing export is a JSON array; proposal/planning logs are JSONL."""
    from new_experiment.ral_v2.analytic_rerun.common import read, rows
    if Path(path).name == 'timing_rows.json':
        records = read(path)
        if not isinstance(records, list) or any(not isinstance(r, dict) for r in records):
            raise ValueError('Fig.7 timing export must be a JSON array of records')
        return records
    return rows(path)


def initialize_fig7_worker(oid):
    from native_memory_policy import configure
    configure()
    from new_experiment.ral_v2 import run_fig7_cd
    # Spawn imports a fresh canonical module, so this is its original initializer.
    run_fig7_cd._init_worker(oid)


def install_fig7_skip_audit(module):
    """Record the legacy pre-planning exclusion without changing eligibility."""
    original = module.run_object

    def run_object(oid, seed, ctx):
        skipped = [r for r in module._rows(oid)
                   if int(r['seed']) == seed and not float(r.get('initial_c_star', 1)) > 0]
        done = module._done() if skipped else set()
        for row in skipped:
            key = f"{oid}:{row['task_id']}:{seed}"
            if key in done:
                continue
            module._write({'key': key, 'object_id': oid, 'task_id': row['task_id'],
                'seed': seed, 'ks': module.KS, 'skip': 'initial_c_star_not_positive',
                'initial_c_star': row.get('initial_c_star'),
                'initial_hard_pass': row.get('initial_hard_pass'),
                'skip_basis': 'existing saved-initial-C-star prefilter in run_object',
                'downstream_planning_performed': False})
        return original(oid, seed, ctx)

    module.run_object = run_object


def platform_manifest(manifest):
    m = deepcopy(manifest)
    m['timing'].update(host='a6000', measurement=MEASUREMENT,
        amendment='deadline_policy.json', exclusive=True)
    return m


def install(root, job):
    from new_experiment.ral_v2.analytic_rerun import studies, report
    from new_experiment.ral_v2.analytic_rerun.common import read, save, sha
    policy = read(root/'deadline_policy.json')
    if not policy['enabled']:
        return {}
    from runtime_control import deadline_epoch
    deadline = deadline_epoch(root, policy)
    if deadline is not None and time.time() >= deadline:
        raise RuntimeError('User-authorized 24-hour computation limit reached')
    if job['stage'] in ('timing', 'fig7') and socket.gethostname() != policy['timing_hostname']:
        raise RuntimeError('All new timed observations must run on the authorized SSH host')
    if job['stage'] == 'fig7':
        from new_experiment.ral_v2 import run_fig7_cd
        run_fig7_cd._init_worker = initialize_fig7_worker
        install_fig7_skip_audit(run_fig7_cd)
        studies.rows = read_fig7_rows
    if job['stage'] == 'timing':
        original = studies.timing
        from new_experiment.ral_v2.analytic_rerun import protocol, timing as clock
        from timing_sampling import execution_samples, effective_selection, is_curve_sample
        amendment = read(root/'timing_sampling_amendment.json')
        original_samples = protocol.timing_samples
        original_replay = clock.replay_shortlists
        protocol.timing_samples = lambda root, manifest, oid, kind: execution_samples(
            root, manifest, oid, kind, amendment, original_samples)
        selected = effective_selection(root, read(root/'manifest.json'),
            job['args']['object_id'], job['args']['kind'], amendment)

        def replay(pool, blob, arrays, pos0, rot0, rcfg, row, **kwargs):
            if not is_curve_sample(row, selected):
                kwargs['ks'] = (3,)
            return original_replay(pool, blob, arrays, pos0, rot0, rcfg, row, **kwargs)

        clock.replay_shortlists = replay

        def timing(root, manifest, args, out):
            # Original internal resume identifier is retained until the stage
            # completes. Normalize it back on an interrupted, finalized rerun.
            target = out/'timing_rows.json'
            if target.exists():
                records = read(target)
                for row in records:
                    if row.get('measurement') == MEASUREMENT:
                        row['measurement'] = 'local_end_to_end_v1'
                save(target, records)
            exports = original(root, manifest, args, out)
            records = read(target)
            for row in records:
                row.update(host='a6000', hostname=socket.gethostname(),
                    measurement=MEASUREMENT, platform_policy_sha256=sha(root/'deadline_policy.json'),
                    timing_curve_sample=is_curve_sample(row, selected),
                    timing_sampling_sha256=sha(root/'timing_sampling_amendment.json'))
            save(target, records)
            save(out/'timing_curve_rows.json', [r for r in records if r['timing_curve_sample']])
            p = read(out/'timing_protocol.json')
            p.update(host='a6000', hostname=socket.gethostname(), measurement=MEASUREMENT,
                amendment='deadline_policy.json', workers=10,
                old_local_absolute_times_comparable=False,
                timing_sampling_amendment='timing_sampling_amendment.json',
                timing_curve_runs_per_method=30, full_fig7_timing_preserved=True)
            save(out/'timing_protocol.json', p)
            return exports

        studies.timing = timing
    if job['stage'] == 'summary':
        original_summary = report.summary

        def summary(root, manifest, args, out):
            from timing_sampling import effective_selection, is_curve_sample
            amendment = read(root/'timing_sampling_amendment.json')
            for oid in manifest['objects']:
                for kind in ('refinement', 'repair'):
                    base = root/f'artifacts/timing_{oid}_{kind}'
                    actual = read(base/'done.json')
                    records = read(base/'timing_rows.json')
                    if actual['host_profile'] != 'a6000' or any(
                        row.get('host') != 'a6000' or row.get('measurement') != MEASUREMENT
                        or row.get('platform_policy_sha256') != sha(root/'deadline_policy.json')
                        for row in records):
                        raise RuntimeError('Mixed or mislabeled timing platforms cannot be summarized')
                    selected = effective_selection(root, manifest, oid, kind, amendment)
                    curve = [r for r in records if r.get('timing_curve_sample')]
                    if len(curve) != 60 or {(r['task_id'],r['seed'],r['method']) for r in curve} != {
                        (r['task_id'],r['seed'],r['method']) for r in selected}:
                        raise RuntimeError('Incomplete paired 10-task x 3-seed timing cohort')
                for done_file in (root/'artifacts').glob(f'fig7_{oid}_*/done.json'):
                    if read(done_file)['host_profile'] != 'a6000':
                        raise RuntimeError('Fig.7 must use the same authorized timed platform')
            updated = platform_manifest(manifest)
            updated['timing'].update(records=amendment['records'],
                sampling_amendment=amendment,
                full_fig7_timing_preserved=True)
            original_read = report.read

            def read_curve(path):
                data = original_read(path)
                if Path(path).name == 'timing_rows.json' and Path(path).parent.name.startswith('timing_'):
                    return [r for r in data if r['timing_curve_sample']]
                return data

            report.read = read_curve
            try:
                return original_summary(root, updated, args, out)
            finally:
                report.read = original_read

        report.summary = summary
    return {'policy_sha256': sha(root/'deadline_policy.json'),
        'fig7_serialization_compatibility': job['stage'] == 'fig7',
        'fig7_prefilter_skip_audit': job['stage'] == 'fig7',
        'runtime_control':read(root/'runtime_control.json') if (root/'runtime_control.json').exists() else None,
        'timing_sampling_sha256': sha(root/'timing_sampling_amendment.json')
            if (root/'timing_sampling_amendment.json').exists() else None,
        'policy': policy, 'source_sha256': sha(root/'deadline_protocol.py'),
        'unchanged': ['all cohort identities', 'all seeds', 'all candidate budgets',
                      'ten timing workers', 'exclusive timed host'],
        'authorized_change': 'all new timing and Fig.7 measurements use the same SSH host'}


def pilot(root):
    """Two frozen observations, reused by the later complete timing stage."""
    from new_experiment.ral_v2.analytic_rerun.common import activate, read, save, sha
    activate(root)
    from new_experiment.ral_v2.analytic_rerun.__main__ import verify_sources
    from new_experiment.ral_v2.analytic_rerun import studies, protocol
    from native_memory_policy import configure, install_timing_initializer
    from isolated_provenance import install as install_provenance
    import torch
    torch.set_num_threads(1)
    manifest = read(root/'manifest.json')
    verify_sources(root, manifest)
    configure(); install_timing_initializer(); install_provenance(root)
    oid, kind = 'big_box', 'refinement'
    out = root/f'artifacts/timing_{oid}_{kind}'
    out.mkdir(parents=True, exist_ok=True)
    original = protocol.timing_samples
    samples = original(root, manifest, oid, kind)
    selected = [next(r for r in samples if r['method'] == name)
                for name in ('cma_j_esdp', 'cma_hard')]
    protocol.timing_samples = lambda *args: selected
    start = time.time()
    try:
        studies.timing(root, manifest, {'object_id': oid, 'kind': kind}, out)
    finally:
        protocol.timing_samples = original
    records = read(out/'timing_rows.json')
    if len(records) != 2:
        raise RuntimeError('Calibration must contain both frozen method identities')
    # Do not call these final published timings before the full cohort gate.
    result = {'complete': True, 'hostname': socket.gethostname(), 'workers': 10,
        'exclusive': True, 'started_at': start, 'elapsed_s': time.time()-start,
        'observations': records, 'reused_in_full_stage': True,
        'manifest_hash': manifest['manifest_hash'],
        'policy_sha256': sha(root/'deadline_policy.json')}
    files = [str(p.relative_to(root)) for p in out.rglob('*')
             if p.is_file() and p.name != 'done.json']
    result['files'] = files
    save(root/'ssh_timing_calibration.json', result)


if __name__ == '__main__':
    import sys
    pilot(Path(sys.argv[1]).resolve())
