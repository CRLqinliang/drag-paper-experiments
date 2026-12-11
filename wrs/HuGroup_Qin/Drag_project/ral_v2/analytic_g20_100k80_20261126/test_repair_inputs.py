import importlib.util
from pathlib import Path


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(name+'.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


repair = load('repair_score_inputs')


def row(tid, split='e08_test', costs=(1, 1)):
    return {'task_id': tid, 'split': split, 'candidates': [
        {'c_star': c, 'skeleton_stats': {'G10': {'n_skel_total': 1}}} for c in costs]}


def test_score_repair_keeps_valid_geometry_and_consumes_same_split_once():
    original = [row('valid'), row('bad_cal', 'e08_calibration'), row('bad_test'), row('bad_test2')]
    measured = {t['task_id']: t for t in original}
    for tid in ('bad_cal', 'bad_test', 'bad_test2'):
        measured[tid] = row(tid, costs=(0, 1))
    reserves = [row('test'), row('cal', 'e08_calibration')]
    tasks, mapping, missing = repair.allocate(original, measured, reserves)
    assert mapping == {'bad_cal': 'cal', 'bad_test': 'test'}
    assert missing == [{'task_id': 'bad_test2', 'split': 'e08_test'}]
    assert tasks[0]['candidates'] is measured['valid']['candidates']
    assert [t['task_id'] for t in original] == ['valid', 'bad_cal', 'bad_test', 'bad_test2']


def test_infinite_C_and_empty_skeletons_cannot_satisfy_score_condition():
    assert not repair.qualified(row('x', costs=(1, float('inf'))))
    task = row('x')
    task['candidates'][1]['skeleton_stats']['G10']['n_skel_total'] = 0
    assert not repair.qualified(task)


def test_closed_gate_blocks_all_followup_stages_but_allows_freeze(tmp_path):
    import json
    scheduler = load('parallel_scheduler')
    (tmp_path/'repair_first_gate.json').write_text(json.dumps({'enabled': True, 'allowed_stages': ['freeze']}))
    for stage in ('optimize', 'score_select', 'downstream', 'timing', 'fig7', 'summary'):
        assert not scheduler.repair_gate_allows(tmp_path, {'stage': stage})
    assert scheduler.repair_gate_allows(tmp_path, {'stage': 'freeze'})


def test_collection_extension_preserves_rng_and_per_task_budget(tmp_path, monkeypatch):
    import json
    from new_experiment.ral_v2 import generate_paired_endpoints as g
    fix = load('sampling_route_fix')
    observed = []
    def original(object_id, n_refine, n_repair, seed, max_attempts, max_new_attempts,
                 max_iters, n_modes, n_candidates, local_proposal_prob, out_dir,
                 *, cell_targets=None, excluded_ids=(), accept_task=None):
        observed.append((seed, max_attempts, max_iters, n_modes, n_candidates, excluded_ids))
        return True
    monkeypatch.setattr(g, 'generate', original)
    monkeypatch.setattr(fix, 'pending', lambda *a: [{'kind': 'repair', 'stratum': 'cge1', 'policy_cell': None}])
    (tmp_path/'data_repair_protocol.json').write_text(json.dumps({'manifest_hash': 'frozen', 'main_collection_attempt_cap': 32000}))
    m = {'manifest_hash': 'frozen', 'task_migration': {'x': {'max_attempts': 8000}}}
    pool = tmp_path/'pool'; pool.mkdir(); (pool/'tasks.jsonl').write_text('')
    fix.install(tmp_path, m, 'x')
    g.generate('x', 70, 70, 123, 8000, 0, 80, 4, 24, .9, pool, excluded_ids={'old'})
    assert observed == [(123, 32000, 80, 4, 24, {'old'})]
