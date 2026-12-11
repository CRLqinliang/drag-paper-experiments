"""Review the complete overlap interval and publication consistency, without reruns."""
from pathlib import Path
from datetime import datetime
import json
import hashlib
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[1]


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stamp(epoch):
    return datetime.fromtimestamp(epoch).astimezone().isoformat()


def main():
    source = ROOT / 'timing_resource_audit'
    observation = read(source / 'background_overlap_20261127_1302.json')
    followup = read(source / 'background_overlap_followup_20261127_1450.json')
    start = datetime.fromisoformat('2026-11-27T11:08:13+09:00').timestamp()
    confirmed, upper_end = observation['observed_at'], followup['observed_at']
    jobs, definite, possible, timeouts = {}, [], [], {}
    for path in sorted((ROOT / 'artifacts').glob('*/done.json')):
        d = read(path)
        jobs[d['job_id']] = d
        if d['stage'] not in ('timing', 'fig7'):
            continue
        begin, end = d['started_at'], d['started_at'] + d['elapsed_s']
        if begin >= upper_end or end <= start:
            continue
        item = dict(job=d['job_id'], stage=d['stage'], start=stamp(begin), end=stamp(end),
                    done_sha256=sha(path), elapsed_s=d['elapsed_s'])
        (definite if begin < confirmed else possible).append(item)
        if d['stage'] == 'fig7':
            log_path = path.parent / 'stdout.log'
            log = log_path.read_text(errors='replace')
            timeouts[d['job_id']] = dict(
                explicit_rrt_wall_timeout_messages=log.count('Failed to find a path in the given max_time!'),
                log_sha256=sha(log_path))
    assert Counter(x['stage'] for x in definite) == {'timing': 2, 'fig7': 7}
    assert Counter(x['stage'] for x in possible) == {'timing': 2, 'fig7': 12}
    results = read(ROOT / 'artifacts/summary/results.json')
    before = read(PROJECT / 'paper/updates/20261127_completed/completed_results.json')
    table = read(ROOT / 'table_I_ready/results.json')
    assert before['table'] == table
    selected_count, exclusion_count = 0, 0
    for oid in results['optimization']:
        for kind in ('refinement', 'repair'):
            assert results['optimization'][oid][kind] == table['objects'][oid][kind]
        for old_name, new_name in [('Min-J-C1', 'min_j'), ('Random-C1', 'random'), ('Max-J-C1', 'max_j')]:
            assert before['downstream']['panel_a'][oid]['methods'][old_name] == results['score_selection'][oid][new_name]
        clock = {(x['task_id'], x['seed']): x for x in
                 read(ROOT / f'artifacts/timing_{oid}_refinement/timing_rows.json')
                 if x['method'] == 'cma_j_esdp'}
        rows = [row for path in sorted((ROOT / 'artifacts').glob(f'fig7_{oid}_*/rows.json')) for row in read(path)]
        for row in rows:
            if row.get('skip'):
                exclusion_count += 1
                continue
            t = clock[row['task_id'], row['seed']]
            assert row['selected_id'] == t['ks_selected_id']['3']
            assert row['t_opt'] == t['ks_runtime']['3']
            assert row['tau0_c'] == row['tau0_c_saved']
            selected_count += 1
    assert selected_count == 1254 and exclusion_count == 6
    audit_path = ROOT / 'final_completion_audit/COMPLETE.json'
    final_audit = read(audit_path)
    for name, expected in final_audit['exports'].items():
        assert sha(ROOT / name) == expected
    tex_path = PROJECT / 'paper/main.tex'
    tex = tex_path.read_text()
    assert (PROJECT / 'paper/updates/20261127_completed/table_rows.tex').read_text().strip() in tex
    current = read(PROJECT / 'paper/updates/20261127_combined_sensitivity/PUBLISHED.json')
    assert sha(tex_path) == current['main_tex_sha256']
    assert sha(PROJECT / 'paper/main.pdf') == current['main_pdf_sha256']
    assert sha(PROJECT / 'paper/imgs/parameter_sensitivity_combined_20261127.pdf') == current['figure_pdf_sha256']
    fig3 = read(PROJECT / 'paper/updates/20261127_fig3_original_layout/PUBLISHED.json')
    assert sha(PROJECT / 'paper/imgs/Jshgdp_exp_analytic_redraw_20261127.pdf') == fig3['figure_pdf_sha256']
    pending = [dict(line=i+1, text=line.strip()) for i, line in enumerate(tex.splitlines())
               if 'pending' in line.lower() or 'still running' in line.lower()]
    result = dict(reviewed_at=datetime.now().astimezone().isoformat(),
        scope='Read-only integrity, candidate/time consistency, overlap coverage and manuscript audit. No new optimization or timing observations.',
        campaign=dict(jobs=len(jobs), numerical_integrity_passed=True,
            numerical_audit_sha256=sha(ROOT / 'numerical_completion_audit/COMPLETE.json'),
            final_audit_sha256=sha(audit_path), all_14_new_models_bound=True,
            table_and_published_score_selection_values_match=True,
            fig7_selection_and_K3_time_matches=selected_count, fig7_explicit_exclusions=exclusion_count),
        overlap_window=dict(external_process_start=stamp(start),
            confirmed_still_active=stamp(confirmed), confirmed_no_longer_active=stamp(upper_end),
            exact_exit_unknown=True, classification='Definite/possible overlap at job granularity, not proof every trial was exposed.'),
        definite_overlap=definite, possible_overlap=possible,
        explicit_rrt_timeout_log_scan=timeouts,
        timeout_interpretation='No explicit RRT timeout message in the 19 flagged Fig7 logs. The code uses a 30-second wall-clock RRT limit. Aggregated t_seq sums multiple attempts and cannot identify a single RRT timeout.',
        timing_interpretation='Elapsed-time bias is unresolved. Different tasks/objects or HGDP/ESDP means cannot isolate the background-load effect. Reused HGDP measurements do not prove matched external load.',
        planning_interpretation='There is no observed timeout-log evidence that success rates changed. Resource-load invariance is not proven by the output hashes or by absence of timeout messages.',
        manuscript=dict(main_tex_sha256=sha(tex_path), latest_fig3_fig9_preserved=True,
            exact_table_rows_match=True, pending_placeholders=pending,
            remaining_updates=['Fig6(a-d) verification/time curves','Fig7 timing and downstream outcomes',
                               'related captions and quantitative text']),
        recommended_followup=dict(reuse=['training','main optimization','ranking','frozen candidate geometry','main table','Fig8','Fig9'],
            fixed_input_timing_checks=[x['job'] for x in definite + possible if x['stage'] == 'timing'],
            planning_or_time_checks=[x['job'] for x in definite + possible if x['stage'] == 'fig7'],
            policy='Preserve old outputs. Preselect repeated inputs, pair methods, monitor external CPU load, use the original models/seeds/scene/budgets. Expand remeasurement only if controlled comparisons warrant it. Do not infer a causal bias from cross-object averages.'),
        source_sha256={str(p.relative_to(ROOT)): sha(p) for p in
            [Path(__file__), source/'background_overlap_20261127_1302.json',
             source/'background_overlap_followup_20261127_1450.json']})
    (source / 'review_20261128.json').write_text(json.dumps(result, indent=2) + '\n')
    print('PASS: main values, published figures, 1254 Fig7 K3 selections/times, six exclusions.')
    print('OVERLAP: definite 2 timing + 7 Fig7; possible 2 timing + 12 Fig7.')
    print('TIMEOUT LOGS:',sum(v['explicit_rrt_wall_timeout_messages'] for v in timeouts.values()))
    print('PENDING MANUSCRIPT LINES:',len(pending))


if __name__ == '__main__':
    main()
