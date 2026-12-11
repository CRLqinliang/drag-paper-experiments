import json,re,math
from pathlib import Path
from collections import Counter
root=Path('/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project')
tex=(root/'paper/main.tex').read_text()
for oid in ['bottle','bunny','big_screwer','mug','pitcher','long_bench','big_box']:
    r=root/'ral_v2'/oid
    coh=json.loads((r/'e02_g10gate_s2_cohorts.json').read_text()); did=set(coh['diagnostic_test'][:40])
    camp='paired_flat_v1_famgap' if oid in ('long_bench','big_box') else 'paired_flat_v1'
    opids=set()
    for kind in ['repair','refinement']:
        p=r/f'results/RAL_paired_{camp}_G20_{kind}/trials.jsonl'
        rows=[json.loads(l) for l in p.read_text().splitlines() if l.strip()]
        opids|={x['task_id'] for x in rows}
    dp=r/'results/RAL_E02_g10gate_s2_paired_flat_v1_G20/e02_candidates.jsonl'
    if oid in ('long_bench','big_box'):
        ds=list(r.glob('results/RAL_E02_g10gate_s2*G20/e02_candidates.jsonl'));dp=ds[0] if ds else dp
    rs=[json.loads(l) for l in dp.read_text().splitlines() if l.strip()]
    counts=Counter(x['endpoint_id'] for x in rs if x['endpoint_id'] in did)
    print(oid,'rank groups',len(counts),'group sizes',dict(Counter(counts.values())),'overlap opt',len(set(counts)&opids))
    ps=root/'paper/imgs_program/downstream_summary.json'; summary=json.loads(ps.read_text()); bp=root/summary['panel_a'][oid]['source']
    br=[json.loads(l) for l in bp.read_text().splitlines() if l.strip()]
    print(' A overlapTableI',len({x['task_id'] for x in br}&opids))
print('Refs missing',set(re.findall(r'\\(?:eqref|ref)\{([^}]+)\}',tex))-set(re.findall(r'\\label\{([^}]+)\}',tex)))
