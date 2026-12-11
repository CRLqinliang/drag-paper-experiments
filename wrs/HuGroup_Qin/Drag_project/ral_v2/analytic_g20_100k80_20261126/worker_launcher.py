#!/home/lqin/miniconda3/envs/wrs/bin/python
"""Audited execution adapter; canonical worker and experiment definitions stay intact."""
import hashlib
import os
from pathlib import Path
import sys


def main():
    argv = sys.argv[1:]
    if argv[:3] != ['-m', 'new_experiment.ral_v2.analytic_rerun', 'worker']:
        os.execv('/home/lqin/miniconda3/envs/wrs/bin/python',
                 ['/home/lqin/miniconda3/envs/wrs/bin/python', *argv])
    root = Path(argv[argv.index('--root')+1]).resolve()
    request = argv[argv.index('--request')+1]
    from new_experiment.ral_v2.analytic_rerun.common import activate, read, save, sha
    activate(root)
    from native_memory_policy import configure as configure_native_memory
    native_memory = configure_native_memory()
    job = read(root/request)['job']
    from model_binding import install as install_model_binding
    install_model_binding(root, job)
    gate_path = root/'repair_first_gate.json'
    if gate_path.exists():
        gate = read(gate_path)
        if gate.get('enabled') and job['stage'] not in gate['allowed_stages']:
            raise RuntimeError('Data repair gate is closed: finish and validate repairs before further experiments')
    audit = {'scope': 'execution compatibility; frozen job/input definitions unchanged',
             'launcher_sha256': sha(Path(__file__)), 'patches': []}
    audit['panda_native_memory'] = native_memory
    audit['native_memory_policy_sha256'] = sha(root/'native_memory_policy.py')
    audit['patches'].append('headless Panda state lifetime uses reference counts, same policy as the comparison project')
    if (root/'deadline_policy.json').exists():
        from deadline_protocol import install as install_deadline_protocol
        audit['authorized_platform_amendment'] = install_deadline_protocol(root, job)
    if (root/'downstream_wall_amendment.json').exists():
        from wall_scene import install as install_wall_scene
        audit['downstream_wall_amendment'] = install_wall_scene(root, job)
    from reuse_hard_timing import install as install_hard_timing_reuse
    install_hard_timing_reuse(root, job)
    if job['stage'] == 'timing':
        from native_memory_policy import install_timing_initializer
        install_timing_initializer()
    from isolated_provenance import install as install_provenance
    audit['frozen_source_identity'] = install_provenance(root)
    audit['isolated_provenance_sha256'] = sha(root/'isolated_provenance.py')
    audit['patches'].append('retain Git identity when available; isolated copies record explicit frozen-source SHA256')
    if job['stage'] == 'optimize':
        from verification_heap import install as install_heap_cleanup
        install_heap_cleanup()
        audit['verification_heap_sha256'] = sha(root/'verification_heap.py')
        audit['patches'].append('recycle CPU verifier after 16 candidates and trim heap after untimed hard verification; candidate values and budgets unchanged')
        cgroup = Path('/proc/self/cgroup').read_text().strip().splitlines()
        unified = next((line.split(':',2)[2] for line in cgroup if line.startswith('0::')), None)
        if unified:
            group = Path('/sys/fs/cgroup')/unified.lstrip('/')
            limits = {name:(group/name).read_text().strip()
                      for name in ('memory.max','memory.swap.max')}
        else:
            limits = {}
        if limits.get('memory.max') != str(30*1024**3) or limits.get('memory.swap.max') != str(1024**3):
            raise RuntimeError('Optimization requires an independent 30 GiB memory / 1 GiB swap scope')
        audit.update(memory_scope_limits=limits, memory_scope=unified,
                     bounded_worker_sha256=sha(root/'bounded_worker.py'))
    if job['stage'] == 'freeze':
        from sampling_route_fix import install
        install(root, read(root/'manifest.json'), job['args']['object_id'])
        audit['patches'].append('P1 slots use zero-overlap sampler and retain finite witness requirements; ordinary sampler excludes P1 quotas')
        audit['sampling_route_fix_sha256'] = sha(root/'sampling_route_fix.py')
        if (root/'data_repair_protocol.json').exists():
            audit['data_repair_protocol'] = read(root/'data_repair_protocol.json')
            audit['data_repair_protocol_sha256'] = sha(root/'data_repair_protocol.json')
    if job['stage'] == 'ranking':
        os.nice(5)  # Fill spare CPU capacity while preserving sampler/training priority.
        import new_experiment.ral_v2.e02_candidates as candidates
        from ranking_replay import replay
        oid = job['args']['object_id']
        task = job['args']['task']
        metadata = read(root/'historical_ranking_metadata.json')
        record = metadata['objects'][oid]['tasks'][task['task_id']]
        historical_seed = metadata.get('recovered_seeds', {}).get(oid, {}).get(task['task_id'], task['seed'])
        audit['patches'].append('replay original recorded E02 directions/amplitudes; verify all frozen candidate hashes')
        audit.update(replay_sha256=sha(root/'ranking_replay.py'),
                     metadata_sha256=sha(root/'historical_ranking_metadata.json'),
                     historical_source=metadata['objects'][oid]['source'],
                     historical_source_sha256=metadata['objects'][oid]['source_sha256'],
                     manifest_inferred_seed=task['seed'], verified_historical_seed=historical_seed)

        def generate(initial_se2, cfg, *, object_radius, seed, strict=True):
            if seed != task['seed']:
                raise RuntimeError('Unexpected ranking seed')
            return replay(initial_se2, cfg, object_radius=object_radius, seed=historical_seed,
                          recorded=record, expected=task['candidate_hashes'])

        candidates.generate_compact_candidates = generate
        # Soft-score calls return Python floats. Their temporary CUDA graphs
        # are dead before CPU graph verification starts, so retaining their
        # allocator cache wastes VRAM across concurrent CPU-bound rankers.
        import torch
        from new_experiment.ral_v2 import run_e02_surrogate as scoring
        from new_experiment.ral_v2.analytic_rerun.common import locked
        original_soft_scores = scoring._soft_scores

        def soft_scores(*args, **kwargs):
            with locked(root/'.gpu_ranking_inference.lock'):
                try:
                    return original_soft_scores(*args, **kwargs)
                finally:
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                        torch.cuda.empty_cache()

        scoring._soft_scores = soft_scores
        audit['patches'].append('serialize short CUDA scoring calls and release dead allocator cache before CPU verification')
    if job['stage'] == 'score_select':
        from score_repair_adapter import install as install_score_repair
        audit['score_input_repair'] = install_score_repair(root, job['args']['object_id'])
        from new_experiment.experiments.e08_downstream_robot import run_fixed_m
        original = run_fixed_m.run

        def run(options):
            # The canonical caller uses zero to mean no per-process task cap.
            # This legacy function requires None for that exact behavior.
            if options.max_new_tasks == 0:
                options.max_new_tasks = None
            return original(options)

        run_fixed_m.run = run
        audit['patches'].append('legacy max_new_tasks=0 converted to None: finish all original tasks')
    save(root/job['output']/'execution_overlay.json', audit)
    from new_experiment.ral_v2.analytic_rerun.__main__ import main as canonical
    sys.argv = [sys.argv[0], *argv[2:]]
    canonical()


if __name__ == '__main__':
    main()
