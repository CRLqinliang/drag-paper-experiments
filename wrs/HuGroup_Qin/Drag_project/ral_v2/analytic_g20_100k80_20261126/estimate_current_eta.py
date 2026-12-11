"""Read-only ETA simulation using the live v3 DAG and empirical task durations."""
from pathlib import Path
from collections import defaultdict,Counter
import statistics as stat
import heapq,time
import run_v3 as scheduler
from new_experiment.ral_v2.analytic_rerun.common import read,save

R=Path(__file__).resolve().parent;O=R.parent/'analytic_branch_v4_20261124'
J=read(R/'jobs.json');S=read(R/'status.json');now=time.time();G={'new':defaultdict(list),'old':defaultdict(list)};D={}
def attrs(j):
 a=j['args']
 if j['stage']=='expand':a=J[a['optimization_job']]['args']
 return j['stage'],a.get('object_id',''),a.get('kind',''),a.get('method','')
for label,root in [('new',R),('old',O)]:
 for k,j in J.items():
  p=root/j['output']/'done.json'
  if not p.exists():continue
  d=read(p)
  if label=='new':D[k]=d
  if label=='new' and d.get('reused_from'):continue
  G[label][(*attrs(j),d['host_profile'])].append(d['elapsed_s'])
H={k:dict(v,name=k) for k,v in read(R/'hosts.json').items()}
for k,v in read(R/'parallel_resources.json').items():H[k].update(v)
H['local'].update(gpu=1,ranking_limit=1);H['a6000'].update(ranking_limit=2)
def get(label,stage,oid='',kind='',method='',host='a6000'):
 return G[label].get((stage,oid,kind,method,host),[])
def avg(v,default):return stat.mean(v) if v else default
# Calibrate host differences and changes in runtime using matching historical ESDP cells.
ratios=[];scales=defaultdict(list)
for key,v in G['new'].items():
 stage,oid,kind,method,host=key
 if stage!='optimize' or method!='cma_j_esdp':continue
 old=G['old'].get(key,[])
 if old:scales[host].append(stat.mean(v)/stat.mean(old))
 other=get('new',stage,oid,kind,method,'a6000')
 if host=='local' and other:ratios.append(stat.mean(v)/stat.mean(other))
speed=stat.median(ratios) if ratios else 1.5
hostscale={h:stat.median(scales[h]) if scales[h] else 1. for h in H}
extra={};timing={}
for oid in read(R/'manifest.json')['objects']:
 for kind in ('refinement','repair'):
  rows=read(R/f'baseline_timing/{oid}_{kind}.json')
  extra[oid,kind]=avg([r['ks_runtime']['110']-r['ks_runtime'].get('10',r['ks_runtime']['3']) for r in rows if r['method']=='cma_j_esdp' and '110' in r['ks_runtime']],10.)
  p=O/f'artifacts/timing_{oid}_{kind}/done.json'
  hard=sum(r['ks_runtime'].get('110',0) for r in rows if r['method']=='cma_hard')
  # Old full job elapsed minus the now-reused hard runs; ESDP timing still includes all Fig7 observations.
  timing[oid,kind]=max(300.,read(p)['elapsed_s']-hard) if p.exists() else 2700.
expbase=[]
for key,vs in G['new'].items():
 stage,oid,kind,method,host=key
 if stage=='expand':expbase.extend(x/extra[oid,kind]/(speed if host=='local' else 1.) for x in vs)
expbase=avg(expbase,400.)

def base_duration(j,h):
 stage,oid,kind,method=attrs(j)
 v=get('new',stage,oid,kind,method,h)
 if v:return stat.mean(v)
 if stage=='optimize':
  if method.startswith('cma_j_'):
   newes=get('new',stage,oid,kind,'cma_j_esdp',h)
   if not newes:
    other=get('new',stage,oid,kind,'cma_j_esdp','local' if h=='a6000' else 'a6000')
    if other:newes=[stat.mean(other)/(speed if h=='a6000' else 1/speed)]
   old=get('old',stage,oid,kind,method,h);oldes=get('old',stage,oid,kind,'cma_j_esdp',h)
   if newes:
    factor=stat.mean(old)/stat.mean(oldes) if old and oldes else {'cma_j_pos':1.1,'cma_j_best':.9,'cma_j_esdp_without_beta':1.05}.get(method,1.)
    return stat.mean(newes)*factor
   if old:return stat.mean(old)*hostscale[h]
   other=get('old',stage,oid,kind,method,'local' if h=='a6000' else 'a6000')
   if other:return stat.mean(other)*hostscale['local' if h=='a6000' else 'a6000']/(speed if h=='a6000' else 1/speed)
  old=get('old',stage,oid,kind,method,h)
  if old:return stat.mean(old)
  vals=[x for key,v in G['new'].items() if key[0]==stage and key[3]==method and key[4]==h for x in v]
  if vals:return stat.mean(vals)
  return 300. if method=='random_hgdp' else 1800.
 if stage=='expand':
  old=get('old',stage,oid,kind,method,'local')
  if old:return stat.mean(old)/(speed if h=='a6000' else 1.)
  return expbase*extra[oid,kind]*(speed if h=='local' else 1.)
 if stage=='timing':return timing[oid,kind]
 if stage=='fig7':
  vals=[x for key,v in G['old'].items() if key[0]==stage and key[1]==oid for x in v]
  if vals:return stat.mean(vals)
  allv=[x for key,v in G['old'].items() if key[0]==stage for x in v]
  known=avg([extra[key[1],'refinement'] for key in G['old'] if key[0]==stage],extra[oid,'refinement'])
  return avg(allv,240.)*extra[oid,'refinement']/known
 if stage=='downstream':return 7200.
 return 60. if stage=='summary' else 15.

# All imports now available on disk count as finished, including the 5 audited manual repairs.
completed=set(D)
for k,j in J.items():
 if j['stage']=='optimize' and j['args']['method'] in ('random_hgdp','cma_hard') and (O/j['output']/'done.json').exists():completed.add(k)

def simulate(factor):
 done=set(completed);active={};q=[];t=0.;stages=defaultdict(float);work=defaultdict(float)
 def duration(j,h):
  result=base_duration(j,h)
  if j['stage'] in ('fig7','downstream'):result*=factor['planning']
  elif j['stage']=='timing':result*=factor['timing']
  else:result*=factor['numerical']
  return result
 for k,h in S['running'].items():
  if k in done:continue
  j=J[k];dt=duration(j,h);p=R/j['output']/'execution_overlay.json'
  elapsed=max(0,now-p.stat().st_mtime) if p.exists() else 0
  remaining=max(dt-elapsed,.15*dt)
  active[k]=h;heapq.heappush(q,(remaining,k));work[j['stage']]+=remaining
 while len(done)<len(J):
  ready=sorted([j for k,j in J.items() if k not in done and k not in active and all(d in done for d in j['deps'])],key=scheduler.priority)
  for j in ready:
   choices=[]
   for h,host in H.items():
    busy=[J[k] for k,v in active.items() if v==h]
    if scheduler.fits(j,h,host,busy):
     load=sum(scheduler.costs(v,host)['cpu'] for v in busy)/host['cpu']
     choices.append((load+(0 if h=='a6000' and j['gpu'] else .05),h))
   if choices:
    h=min(choices)[1];dt=duration(j,h);active[j['id']]=h;heapq.heappush(q,(t+dt,j['id']));work[j['stage']]+=dt
  if not q:raise RuntimeError('ETA simulation stalled')
  t,k=heapq.heappop(q);done.add(k);del active[k];stages[J[k]['stage']]=t/3600
 return {'remaining_hours':round(t/3600,1),'stage_finish_hours_from_now':{k:round(v,1) for k,v in stages.items()},'aggregate_remaining_job_hours':{k:round(v/3600,1) for k,v in work.items()}}
scenarios={name:simulate(factors) for name,factors in {'optimistic':{'numerical':.8,'timing':.8,'planning':.6},'central':{'numerical':1.,'timing':1.,'planning':1.3},'conservative':{'numerical':1.3,'timing':1.4,'planning':2.5}}.items()}
result={'generated_at':now,'reported_completed':S['completed'],'on_disk_done':len(D),'total':len(J),'host_speed_ratio':speed,'new_vs_old_esdp_scale':hostscale,'scenarios':scenarios,'caveats':['Estimated durations for objectives without fresh completions use historical method ratios and new ESDP cell runtimes','No fresh timing or Fig7 duration samples yet; these use old same-host timings, with hard timing subtracted and wall-planning multipliers','Assumes unchanged live scheduler priorities/capacity, no new failures, and safe collection of completed manual Fig8(a) jobs','Not a statistical confidence interval; scenario range only']}
save(R/'remaining_time_estimate_current.json',result)
print(result)
