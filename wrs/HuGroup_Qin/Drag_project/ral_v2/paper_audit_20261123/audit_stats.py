import json, numpy as np
from pathlib import Path
from collections import Counter,defaultdict
root=Path('/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project')
rs=[json.loads(l) for l in (root/'ral_v2/fig7_cd_ks3.jsonl').read_text().splitlines() if l.strip()]
def oks(d): return [i for g in d.get('draws',[]) for i in g if i.get('ok')]
def avg(d,k): return np.mean([i[k] for i in oks(d)])
valid=[r for r in rs if not r.get('skip')]
fall=[r for r in valid if r.get('fallback')]
print('Fig7 cohort',len(rs),len(valid),'skips',Counter(str(r.get('skip')) for r in rs),'fallback',len(fall))
print('Fallback direct success',sum(bool(oks(r['tau0'])) for r in fall))
per=defaultdict(lambda:np.zeros(4))
nums=Counter(); saves=[]; groups=defaultdict(list)
for r in valid:
    d=bool(oks(r['tau0'])); w=bool(r.get('winner') and oks(r['winner'])); o=d if r['executed_id']=='tau0' else w
    per[r['object_id']]+=np.array([d,o,w or (d and r.get('selected_id')=='tau0'),1])
    nums[(d,o)]+=1
    if r.get('executed_id')!='tau0' and d and w:
        a=avg(r['tau0'],'t_seq')+avg(r['tau0'],'t_arm')
        b=r['t_opt']+avg(r['winner'],'t_seq')+avg(r['winner'],'t_arm')
        groups[(int(r['tau0_c']),int(r['executed_c']))].append(a-b)
        if r['executed_c']<r['tau0_c']: saves.append(a-b)
print('Rates columns direct,with fallback,selected only', {k:(v[:3]/v[3]).tolist() for k,v in per.items()})
print('Macro',np.mean([v[:3]/v[3] for v in per.values()],axis=0).tolist(),'joint counts',dict(nums))
print('Reduced C savings','N',len(saves),'sum',sum(saves),'mean',np.mean(saves),'median',np.median(saves),'faster',sum(x>0 for x in saves))
print('Group savings', {str(k):{'n':len(v),'sum':sum(v),'mean':np.mean(v)} for k,v in groups.items()})
print('Partial orders',Counter((len(oks(r['tau0'])),len(oks(r['winner'])) if r.get('winner') else None) for r in valid))
a=json.loads((root/'paper/imgs_program/downstream_summary.json').read_text())
for oid,b in a['panel_a'].items():
    rows=[json.loads(l) for l in (root/b['source']).read_text().splitlines() if l.strip()]
    print('Fig8a',oid,'rows',len(rows),'config',Counter((r.get('evaluation_objective'),r.get('dense_drag_checked'),r.get('skeleton_budget'),r.get('scan_cap')) for r in rows))
