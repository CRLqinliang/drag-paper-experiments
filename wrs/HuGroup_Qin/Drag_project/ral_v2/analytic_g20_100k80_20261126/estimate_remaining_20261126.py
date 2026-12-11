import sys,time,json,statistics,heapq,collections,copy
from pathlib import Path
R=Path('/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Drag_project/ral_v2/analytic_branch_v4_20261124')
sys.path.insert(0,str(R))
import deadline_scheduler as sched
sched.CONTROL.expired=lambda:False
J=json.loads((R/'jobs.json').read_text());S=json.loads((R/'status.json').read_text());now=time.time()
completed=set();records={};groups=collections.defaultdict(list)
for k,j in J.items():
 p=R/j['output']/'done.json'
 if p.exists():
  d=json.loads(p.read_text());completed.add(k);records[k]=d
  a=j['args'];groups[(j['stage'],a.get('object_id',''),a.get('kind',''),a.get('method',''),d['host_profile'])].append(d['elapsed_s'])
def mean(v):return statistics.mean(v)
extra={}
for oid in json.loads((R/'manifest.json').read_text())['objects']:
 for kind in ('refinement','repair'):
  rows=json.loads((R/f'artifacts/timing_{oid}_{kind}/timing_rows.json').read_text())
  v=[x['ks_runtime']['110']-x['ks_runtime']['10'] for x in rows if x['method']=='cma_j_esdp' and '110' in x['ks_runtime']]
  extra[oid,kind]=mean(v)
base=mean([extra['big_box',k] for k in ('refinement','repair')]);expmean=mean([d['elapsed_s'] for k,d in records.items() if J[k]['stage']=='expand'])
hosts={k:dict(v,**sched.RESOURCE_DEFAULTS[k]) for k,v in json.loads((R/'hosts.json').read_text()).items()}
for k,v in json.loads((R/'parallel_resources.json').read_text()).items():hosts[k].update(v)
pairs=[]
for key,vals in groups.items():
 st,oid,kind,method,h=key
 other=groups.get((st,oid,kind,method,'a6000'))
 if h=='local' and other and st=='optimize':pairs.append(mean(vals)/mean(other))
speed=statistics.median(pairs)
def estimate(j,h,expand_speed,fig7_factor,downstream_s):
 st=j['stage'];a=j['args'];oid=a.get('object_id','');kind=a.get('kind','');method=a.get('method','')
 if st=='expand':
  src=J[a['optimization_job']]['args'];return expmean*extra[src['object_id'],src['kind']]/base/(expand_speed if h=='a6000' else 1)
 if st=='fig7':
  if j['id']=='fig7_big_box_060':return 60
  vals=[v for key,vs in groups.items() if key[0]==st and key[1]==oid for v in vs]
  baseline=mean(vals) if vals else mean([d['elapsed_s'] for k,d in records.items() if J[k]['stage']=='fig7'])*extra[oid,'refinement']/base
  return baseline*fig7_factor
 if st=='optimize':
  exact=groups.get((st,oid,kind,method,h))
  if exact:return mean(exact)
  otherkind=[v for key,vs in groups.items() if key[0]==st and key[1]==oid and key[3]==method and key[4]==h for v in vs]
  if otherkind:return mean(otherkind)
  otherhost='local' if h=='a6000' else 'a6000'
  vals=[v for key,vs in groups.items() if key[0]==st and key[1]==oid and key[3]==method and key[4]==otherhost for v in vs]
  if vals:return mean(vals)/(speed if h=='a6000' else 1/speed)
  vals=[v*extra[oid,kind]/extra[key[1],key[2]] for key,vs in groups.items() if key[0]==st and key[3]==method and key[4]==h for v in vs]
  if vals:return mean(vals)
  vals=[v*extra[oid,kind]/extra[key[1],key[2]] for key,vs in groups.items() if key[0]==st and key[3]==method and key[4]==otherhost for v in vs]
  return mean(vals)/(speed if h=='a6000' else 1/speed)
 if st=='downstream':return downstream_s
 return j['seconds']
def simulate(expand_speed,fig7_factor,downstream_s):
 done=set(completed);active={};q=[];t=0;finishstage=collections.defaultdict(float)
 for k,h in S['running'].items():
  duration=estimate(J[k],h,expand_speed,fig7_factor,downstream_s)
  p=R/J[k]['output']/'execution_overlay.json';elapsed=now-p.stat().st_mtime if p.exists() else 0
  left=max(duration-elapsed,.15*duration);active[k]=h;heapq.heappush(q,(left,k))
 timed={k for k,j in J.items() if j['stage'] in ('timing','fig7')}
 sched.CONTROL.phase=lambda:'throughput' if timed<=done else 'ssh_timing'
 while len(done)<len(J):
  ready=[j for k,j in J.items() if k not in done and k not in active and all(d in done for d in j['deps'])];ready.sort(key=sched.CONTROL.sort_key)
  for j in ready:
   choices=[]
   for h,host in hosts.items():
    busy=[J[k] for k,hh in active.items() if hh==h]
    if sched.can_place(j,h,host,busy):
     load=sum(x['cpu'] for x in busy)/host['cpu'];choices.append((load+j['seconds']/(1.3 if h=='a6000' else 1)/1e5,h))
   if choices:
    h=min(choices)[1];active[j['id']]=h;heapq.heappush(q,(t+estimate(j,h,expand_speed,fig7_factor,downstream_s),j['id']))
  if not q:raise RuntimeError('Simulation stalled')
  t,k=heapq.heappop(q);done.add(k);del active[k];finishstage[J[k]['stage']]=t/3600
 return {'total_hours':round(t/3600,1),'stage_finish_hours':{k:round(v,1) for k,v in finishstage.items()}}
print('observed_expand_mean_h',round(expmean/3600,2),'observed_host_speed_ratio_median',round(speed,2))
for name,args in [('optimistic',(2.4,.8,1800)),('central',(1.8,1.2,7200)),('conservative',(1.4,2,14400))]:
 print(name,simulate(*args))
