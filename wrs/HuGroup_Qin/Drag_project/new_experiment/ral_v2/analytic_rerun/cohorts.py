"""Minimal, outcome-independent repair of frozen task slots."""
from copy import deepcopy

from .common import digest
from .protocol import input_kind


def requirements(original, cohorts, policy):
    old={r['task_id']:r for r in original}
    order=[]
    for key,ids in cohorts.items():
        if isinstance(ids,list) and key!='optimizer_seeds':
            order.extend(ids)
    cells={tid:cell for cell,ids in policy['selected'].items() for tid in ids}
    order.extend(cells)
    result=[]
    for tid in dict.fromkeys(order):
        if tid not in old:
            raise ValueError(f'Missing original audit/witness provenance: {tid}')
        r=old[tid]
        result.append({'task_id':tid,'kind':r['g20_input_kind'],
                       'stratum':r['g20_witness_stratum'],'policy_cell':cells.get(tid)})
    return result


def eligible(row, req):
    if row.get('g20_input_kind')!=req['kind']:
        return False
    if req['stratum'] is not None and row.get('g20_witness_stratum')!=req['stratum']:
        return False
    # Do not trust a stale categorical field when scores are available.
    score=row.get('straight_scores',{}).get('G20',{})
    if 'c_star' in score and input_kind(score['c_star'])!=req['kind']:
        return False
    if req.get('policy_cell'):
        from new_experiment.ral_v2.connectivity_policies import cell_of
        return cell_of(row)==req['policy_cell']
    return True


def reconcile(original, refreshed, cohorts, policy):
    reqs=requirements(original,cohorts,policy)
    byid={r['task_id']:r for r in refreshed}
    reserved={r['task_id'] for r in reqs}
    changes={};missing=[]
    available=[r for r in refreshed if r['task_id'] not in reserved]
    invalid=[r for r in reqs if r['task_id'] not in byid or not eligible(byid[r['task_id']],r)]
    # Allocate constrained policy slots first; never consume them unnecessarily.
    invalid.sort(key=lambda r:(r['policy_cell'] is None, r['task_id']))
    for req in invalid:
        match=next((r for r in available if eligible(r,req)),None)
        if match is None:
            missing.append(req)
        else:
            changes[req['task_id']]=match['task_id'];available.remove(match)
    return changes,missing


def apply_replacements(cohorts, policy, mapping, refreshed):
    c,p=deepcopy(cohorts),deepcopy(policy)
    for key,ids in c.items():
        if isinstance(ids,list) and key!='optimizer_seeds':
            c[key]=[mapping.get(t,t) for t in ids]
    if mapping:
        c['migration_parent_split_hash']=cohorts.get('split_hash')
        c['split_hash']=digest({k:v for k,v in c.items() if k!='split_hash'})
    byid={r['task_id']:r for r in refreshed}
    for cell,ids in p['selected'].items():
        p['selected'][cell]=[mapping.get(t,t) for t in ids]
    from new_experiment.ral_v2.connectivity_policies import endpoint_overlap,witness_release_cost,p_label
    for t in p.get('tasks',[]):
        t['task_id']=mapping.get(t['task_id'],t['task_id'])
        r=byid[t['task_id']]
        t.update(endpoint_mode_overlap=endpoint_overlap(r),witness_release_cost=witness_release_cost(r),
                 p_label=p_label(r),straight_type=r['g20_input_kind'])
    if p != policy:
        p['migration_parent_manifest_hash']=policy.get('manifest_hash')
        p['manifest_hash']=digest({k:v for k,v in p.items() if k!='manifest_hash'})
    return c,p
