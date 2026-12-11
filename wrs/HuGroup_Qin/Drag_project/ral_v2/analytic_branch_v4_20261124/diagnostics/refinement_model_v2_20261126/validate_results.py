"""Read-only, independent audit of the fixed-pool diagnostic artifacts."""
from collections import defaultdict
from pathlib import Path
import hashlib
import json
import math


D = Path(__file__).resolve().parent
ROOT = D.parents[1]


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=True).encode()).hexdigest()


def audit():
    protocol = read(D / 'protocol.json')
    protocol_sha = sha(D / 'protocol.json')
    expected = {(c['object_id'], c['task_id'], c['seed']): c for c in protocol['cases']}
    errors = []
    records = {}
    details = defaultdict(list)
    max_score_errors = defaultdict(float)
    for rel, frozen in protocol['file_sha256'].items():
        if sha(ROOT / rel) != frozen:
            errors.append('Input changed: ' + rel)
    for path in sorted((D / 'cases').glob('*.json')):
        r = read(path)
        key = (r['object_id'], r['task_id'], r['seed'])
        if key not in expected or key in records:
            errors.append('Unexpected/duplicate identity: ' + str(key))
            continue
        records[key] = r
        case = expected[key]
        if r['protocol_sha256'] != protocol_sha or r['case_hash'] != digest(case):
            errors.append('Protocol/case identity mismatch: ' + str(key))
        blob = read(ROOT / case['candidate_json'])
        if [[c['candidate_id'], c['fingerprint']] for c in blob['soft']] != case['candidate_fingerprints']:
            errors.append('Candidate pool changed: ' + str(key))
        eligible = {c['candidate_id'] for c in blob['soft'] if c['eligible']}
        labels = r['verified_new_oracle_labels']
        initial = labels['tau0']['c_star']
        if initial != case['initial_c_star'] or r['refinement_eligible'] != (0 < initial <= 4):
            errors.append('Initial eligibility mismatch: ' + str(key))
        for c in blob['soft']:
            cid = c['candidate_id']
            for score, field in [('esdp', 'j_pr'), ('pos', 'j_pos'), ('best', 'j_best')]:
                original = c['j_pr'] if score == 'esdp' else c['terms'][field]
                error = abs(r['candidate_scores']['new'][cid][score] - original)
                max_score_errors[score] = max(max_score_errors[score], error)
                if not math.isfinite(error) or error > 2e-4:
                    errors.append('Score replay differs: ' + str((key, cid, score, error)))
        for name, ids in r['shortlists'].items():
            model, score = name.split('_', 1)
            values = r['candidate_scores'][model]
            ranked = sorted(eligible, key=lambda cid: (values[cid][score], cid))
            if ids != ranked[:10]:
                errors.append('Shortlist mismatch: ' + str((key, name)))
            if any(cid not in labels for cid in ['tau0', *ids]):
                errors.append('Missing hard label: ' + str((key, name)))
                continue
            valid = [labels[cid] for cid in ['tau0', *ids]
                     if labels[cid]['hard_pass'] and math.isfinite(labels[cid]['c_star'])]
            selected = min(valid, key=lambda v: (v['c_star'], v['j_shgdp'], v['candidate_id']), default=None)
            outcome = {'selected_id': selected['candidate_id'] if selected else None,
                       'hard_pass': selected is not None,
                       'c_star': selected['c_star'] if selected else None,
                       'zero_release': selected is not None and selected['c_star'] == 0,
                       'decreased': selected is not None and selected['c_star'] < initial}
            if outcome != r['outcomes'][name]:
                errors.append('Selection outcome differs: ' + str((key, name)))
        # A full-pool failure must never coexist with a newly verified eligible
        # zero-release candidate. That would indicate inconsistent hard labels.
        zeros = {cid for cid, label in labels.items() if cid in eligible
                 and label['hard_pass'] and label['c_star'] == 0}
        if zeros and not r['pool_has_C0']:
            errors.append('Full-pool availability contradiction: ' + str(key))
        full = case['full_pool_outcome']
        if full:
            label = labels[full['candidate_id']]
            if any(label[k] != full[k] for k in ('c_star', 'hard_pass', 'j_shgdp')):
                errors.append('Full-pool selected label differs: ' + str(key))
        original_selected = next((v for v in blob['verified'] if v['candidate_id'] == blob['selected_id']), None)
        new_selected_id = r['outcomes']['new_esdp']['selected_id']
        new_selected = labels.get(new_selected_id)
        if (original_selected is None) != (new_selected is None):
            errors.append('Original new-model selection availability differs: ' + str(key))
        elif original_selected is not None and any(original_selected[k] != new_selected[k]
                                                  for k in ('c_star', 'hard_pass', 'j_shgdp')):
            errors.append('Original new-model selected graph differs: ' + str(key))
        if r['refinement_eligible']:
            item = {'task_id': key[1], 'seed': key[2], 'pool_has_C0': r['pool_has_C0'],
                    'old_success': r['outcomes']['old_esdp']['zero_release'],
                    'new_success': r['outcomes']['new_esdp']['zero_release'],
                    'known_zero_count': len(zeros)}
            item['best_known_zero_rank'] = {}
            for name in ('old_esdp', 'new_esdp', 'new_pos', 'new_best'):
                model, score = name.split('_', 1)
                order = sorted(eligible, key=lambda cid: (r['candidate_scores'][model][cid][score], cid))
                item['best_known_zero_rank'][name] = min((order.index(cid) + 1 for cid in zeros), default=None)
            details[key[0]].append(item)
    objects = {}
    for oid in protocol['objects']:
        selected = [r for key, r in records.items() if key[0] == oid]
        valid = [r for r in selected if r['refinement_eligible']]
        n = len(valid)
        complete = len(selected) == sum(c['object_id'] == oid for c in protocol['cases'])
        item = {'complete': complete, 'completed': len(selected), 'analyzed': n,
                'excluded': len(selected) - n}
        if complete:
            names = selected[0]['outcomes']
            item['success_counts'] = {name: sum(r['outcomes'][name]['zero_release'] for r in valid) for name in names}
            item['pool_C0_count'] = sum(r['pool_has_C0'] for r in valid)
            item['old_only'] = sum(x['old_success'] and not x['new_success'] for x in details[oid])
            item['new_only'] = sum(x['new_success'] and not x['old_success'] for x in details[oid])
        objects[oid] = item
    summary = read(D / 'summary.json')
    for oid, item in objects.items():
        stored = summary['objects'][oid]
        if item['complete'] and stored['complete']:
            if item['analyzed'] != stored['n_analyzed'] or item['excluded'] != stored['n_excluded']:
                errors.append('Summary cohort counts differ: ' + oid)
            for name, count in item['success_counts'].items():
                if not math.isclose(count / item['analyzed'], stored['R0'][name], abs_tol=1e-14):
                    errors.append('Summary success rate differs: ' + str((oid, name)))
    return {'passed_for_available_records': not errors,
            'complete': len(records) == len(expected), 'completed': len(records), 'expected': len(expected),
            'protocol_sha256': protocol_sha, 'input_sha256_checked': len(protocol['file_sha256']),
            'max_new_score_replay_error': dict(max_score_errors), 'errors': errors,
            'missing': [list(k) for k in expected if k not in records],
            'objects': objects, 'case_details': dict(details),
            'rank_note': 'Ranks use only verified zero-release witnesses, not exhaustive labels of all 110 candidates.'}


if __name__ == '__main__':
    result = audit()
    (D / 'validation.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k not in ('missing', 'case_details')}, indent=2))
    if not result['passed_for_available_records']:
        raise SystemExit(1)
