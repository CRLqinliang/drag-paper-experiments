"""Explicit all-wall downstream amendment; frozen numerical studies stay intact."""
from copy import deepcopy
from pathlib import Path
import os

SCENE = 'training_wall_scene_all_objects_v1'
CHANGED_OBJECTS = ('bottle', 'bunny', 'big_screwer', 'mug', 'pitcher')
STAGES = ('fig7', 'score_select', 'downstream')


def affected(job):
    return job['stage'] in STAGES and job['args'].get('object_id') in CHANGED_OBJECTS


def fingerprint(manifest, job, dependencies, original, policy_sha):
    from new_experiment.ral_v2.analytic_rerun.common import digest
    base = original(manifest, job, dependencies)
    return digest({'original': base, 'downstream_scene': SCENE, 'policy_sha256': policy_sha}) if affected(job) else base


def install_factory():
    """Use the exact collection robot, wall, base height and collision pairs.

    Legacy planning entry points import their robot constructor inside their
    factory. Replacing that dependency preserves their home configurations and
    all planner settings while unifying the physical scene with collection.
    """
    from wrs.HuGroup_Qin.robot_sim import nova2_wrsv3gripper_regrasp_env_without_wall as legacy
    from wrs.HuGroup_Qin.robot_sim import nova2_wrsv3gripper_drag_env_with_wall as training
    legacy.nova2_gripper_v3 = training.nova2_gripper_v3


def initialize_fig7_worker(oid):
    # Spawn imports a fresh interpreter, so install the scene there too.
    from native_memory_policy import configure
    configure()
    install_factory()
    from new_experiment.ral_v2 import run_fig7_cd as module
    module._prefer_kill()
    os.environ.update(OMP_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='', STAY_PRUNE='0')
    robot, cm, gmap, mi, rcfg = module._robot(oid)
    module._W.update(robot=robot, cm=cm, gmap=gmap, mi=mi, rcfg=rcfg)


def refresh_score_masks(root, manifest, oid, out):
    """Keep the repaired fixed pool, but recompute every mask in its new scene."""
    import numpy as np
    from new_experiment.ral_v2.analytic_rerun.common import read, save, savez, digest
    from new_experiment.ral_v2.analytic_rerun.steps import graph
    from new_experiment.core.cstar1_skeletons import enumerate_cstar1_skeletons
    from new_experiment.core.mode_index import ModeIndex
    from experiment.ik_branch import BRANCH_CONVENTION
    records = []
    for task in manifest['score_pool'][oid]:
        candidates = []
        for candidate in task['candidates']:
            metrics, masks = graph(root, manifest, oid, candidate['se2'], task['pos0'],
                                  task['rot0'], subset='G10', downstream=True)
            skeletons = enumerate_cstar1_skeletons(masks['valid'], masks['drag_valid'], ModeIndex(10,8)) if metrics['c_star'] == 1 else []
            path = out/'wall_masks'/(digest([task['task_id'],candidate['candidate_id']])[:24]+'.npz')
            savez(path, valid=masks['valid'], drag_valid=masks['drag_valid'],
                  branch_convention=np.array(BRANCH_CONVENTION))
            candidates.append(dict(candidate, **metrics, mask_npz=str(path.relative_to(root)),
                subset_scores={'G10': {'c_star': float('inf') if metrics['c_star'] is None else metrics['c_star'],
                                      'j_shgdp': float('inf') if metrics['j_hgdp'] is None else metrics['j_hgdp']}},
                skeleton_stats={'G10': {'n_skel_total': len(skeletons)}}))
        records.append({'task_id':task['task_id'], 'split':task['split'], 'candidates':candidates})
    save(out/'wall_score_metrics.json',records)
    # Canonical selector scans these shards in lexical order; the explicit wall
    # shard supersedes the earlier raw and repaired input shards for these IDs.
    save(root/f'artifacts/score_{oid}_zz_wall_scene/metrics.json',records)
    save(out/'wall_score_mask_audit.json',{'scene':SCENE,'task_count':len(records),
        'candidate_count':sum(len(t['candidates']) for t in records),
        'task_ids':[t['task_id'] for t in records], 'candidate_geometry_changed':False})


def install(root, job):
    from new_experiment.ral_v2.analytic_rerun.common import read, sha, digest
    policy_file = Path(root)/'downstream_wall_amendment.json'
    if not policy_file.exists():
        return None
    policy = read(policy_file)
    if not policy['enabled'] or job['stage'] not in (*STAGES, 'summary'):
        return None
    if sha(Path(__file__)) != policy['adapter_sha256']:
        raise RuntimeError('All-wall scene adapter differs from its frozen amendment')
    if job['stage'] == 'summary':
        # Scene transitions must not quietly aggregate earlier no-wall results.
        from new_experiment.ral_v2.analytic_rerun import report
        original = report.summary
        def checked_summary(root, manifest, args, out):
            jobs = read(Path(root)/'jobs.json')
            for item in jobs.values():
                if affected(item):
                    audit = read(Path(root)/item['output']/'execution_overlay.json')
                    scene = audit.get('downstream_wall_amendment') or {}
                    if scene.get('policy_sha256') != sha(policy_file):
                        raise RuntimeError('Missing all-wall provenance: '+item['id'])
            return original(root, manifest, args, out)
        report.summary = checked_summary
    else:
        install_factory()
        from new_experiment.ral_v2.analytic_rerun import studies
        if affected(job):
            original = getattr(studies, job['stage'])
            def in_wall_scene(root, manifest, args, out):
                amended = deepcopy(manifest)
                amended['manifest_hash'] = digest([manifest['manifest_hash'], SCENE, sha(policy_file)])
                amended['downstream_scene'] = SCENE
                if job['stage'] == 'score_select':
                    refresh_score_masks(root, amended, args['object_id'], out)
                return original(root, amended, args, out)
            setattr(studies, job['stage'], in_wall_scene)
        if job['stage'] == 'fig7':
            from new_experiment.ral_v2 import run_fig7_cd as module
            module._init_worker = initialize_fig7_worker
            original_write = module._write
            def write(row):
                return original_write(dict(row, env='wall', wall_y=.88,
                    downstream_scene=SCENE, downstream_scene_policy_sha256=sha(policy_file)))
            module._write = write
    return {'scene': SCENE, 'policy_sha256': sha(policy_file), 'adapter_sha256': sha(Path(__file__)),
            'scene_changed': affected(job), 'all_downstream_objects_have_wall': True,
            'physical_robot_scene': 'nova2_wrsv3gripper_drag_env_with_wall',
            'preserved': ['task identities', 'candidate trajectories', 'optimizer models',
                          'home configurations', 'planning random seeds', 'planning budgets']}
