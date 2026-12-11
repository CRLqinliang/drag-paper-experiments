from __future__ import annotations

import argparse
import os
from pathlib import Path
import socket
import sys
import time

from .common import PROJECT, OBJECTS, activate, campaign_manifest, digest, read, save, sha


def verify_sources(root,m):
    from .common import locked
    stamp=root/'.verification'/f'{socket.gethostname()}.json'
    with locked(stamp.with_suffix('.lock')):
        verified=read(stamp) if stamp.exists() else {}
        groups=[('code',PROJECT,m['code_sha256']),('asset',PROJECT.parent,m['asset_sha256']),
                ('runtime',PROJECT.parents[2],m.get('runtime_sha256',{})),
                ('input',root,m['frozen_files'])]
        for kind,base,entries in groups:
            for rel,expected in entries.items():
                path=base/rel;st=path.stat()
                signature=[expected,st.st_size,st.st_mtime_ns]
                key=kind+':'+rel
                if verified.get(key)==signature:continue
                if sha(path)!=expected:
                    raise RuntimeError(f'Frozen {kind} changed: {rel}. Initialize a new campaign.')
                verified[key]=signature
        save(stamp,verified)


def worker(root,request):
    root=activate(root)
    import torch
    torch.set_num_threads(1)
    m=campaign_manifest(root)
    if digest(read(root/'jobs.json'))!=m['jobs_hash']:
        raise RuntimeError('Frozen task DAG changed')
    req=read(root/request)
    job=req['job']
    if job!=read(root/'jobs.json').get(job['id']):
        raise RuntimeError('Worker request does not match the frozen job definition')
    verify_sources(root,m)
    from . import steps,studies,report
    functions={'labels':steps.labels,'dataset':steps.dataset,'train':steps.train,'audit':steps.audit,
               'freeze':steps.freeze,'optimize':steps.optimize,'expand':steps.expand,'merge':steps.merge,
               'ranking':studies.ranking,'score':studies.score,'score_select':studies.score_select,
               'downstream':studies.downstream,'sensitivity':studies.sensitivity,'timing':studies.timing,
               'illustrations':studies.illustrations,'fig7':studies.fig7,'summary':report.summary}
    out=root/job['output'];out.mkdir(parents=True,exist_ok=True)
    t0=time.time()
    exports=functions[job['stage']](root,m,job['args'],out)
    files={}
    for p in [out,*exports]:
        for f in (sorted(p.rglob('*')) if p.is_dir() else [p]):
            if f.is_file() and f.name not in ('done.json','stdout.log'):
                files[str(f.relative_to(root))]=sha(f)
    result={'fingerprint':req['fingerprint'],'job_id':job['id'],'stage':job['stage'],
            'manifest_hash':m['manifest_hash'],'branch_convention':m['branch_convention'],
            'host':socket.gethostname(),'host_profile':req['host'],'started_at':t0,
            'elapsed_s':time.time()-t0,'exports':files,'result_hash':digest(files)}
    save(out/'done.json',result)
    print(f'Completed {job["id"]}: {len(files)} files in {result["elapsed_s"]:.1f}s',flush=True)


def main():
    parser=argparse.ArgumentParser(description='Analytic-branch paper rerun, isolated and resumable')
    subs=parser.add_subparsers(dest='command',required=True)
    init=subs.add_parser('init',help='Freeze historical geometry/data and build the two-host task DAG')
    init.add_argument('--root',type=Path,required=True)
    init.add_argument('--objects',nargs='+',choices=OBJECTS,default=list(OBJECTS))
    init.add_argument('--chunk-size',type=int,default=5000)
    init.add_argument('--task-batch',type=int,default=5)
    run=subs.add_parser('run',help='Execute pending jobs on local + SSH, resume exact completed artifacts')
    run.add_argument('--root',type=Path,required=True)
    run.add_argument('--hosts',nargs='+',choices=('local','a6000'))
    run.add_argument('--stages',nargs='+',help='Run these stages and their dependencies, preserving the frozen DAG')
    run.add_argument('--max-jobs',type=int)
    run.add_argument('--no-deploy',action='store_true')
    status=subs.add_parser('status')
    status.add_argument('--root',type=Path,required=True)
    prep=subs.add_parser('prepare',help='Deploy code/frozen inputs and check both hosts without running experiments')
    prep.add_argument('--root',type=Path,required=True)
    probe=subs.add_parser('probe',help=argparse.SUPPRESS)
    probe.add_argument('--root',type=Path,required=True)
    probe.add_argument('--require-gpu',action='store_true')
    w=subs.add_parser('worker',help=argparse.SUPPRESS)
    w.add_argument('--root',type=Path,required=True);w.add_argument('--request',required=True)
    args=parser.parse_args()
    if args.command=='init':
        from .plan import initialize,describe
        initialize(args.root,args.objects,chunk_size=args.chunk_size,task_batch=args.task_batch)
        print(__import__('json').dumps(describe(args.root),indent=2))
    elif args.command=='run':
        from .scheduler import run
        run(args.root,selected_hosts=args.hosts,stages=args.stages,max_jobs=args.max_jobs,deploy_first=not args.no_deploy)
    elif args.command=='status':
        from .plan import describe
        print(__import__('json').dumps(describe(args.root),indent=2))
        if (args.root/'status.json').exists():print((args.root/'status.json').read_text())
    elif args.command=='probe':
        root=activate(args.root);m=campaign_manifest(root);verify_sources(root,m)
        import torch,platform,importlib.metadata as md
        from new_experiment.ral_v2.attach_full40_masks import _load_robot_and_object
        _load_robot_and_object(m['objects'][0])
        if args.require_gpu and not torch.cuda.is_available():raise RuntimeError('CUDA is unavailable')
        payload={'host':socket.gethostname(),'cpu_threads':os.cpu_count(),'platform':platform.platform(),
                 'cuda':torch.cuda.is_available(), 'torch':torch.__version__,
                 'packages':{k:md.version(k) for k in ('numpy','scipy','cma')},
                 'manifest_hash':m['manifest_hash']}
        if payload['cuda']:payload['gpu']=torch.cuda.get_device_name(0)
        print(__import__('json').dumps(payload,sort_keys=True))
    elif args.command=='prepare':
        import subprocess,shlex
        from .scheduler import deploy,remote_root
        root=args.root.resolve();hosts=read(root/'hosts.json');deploy(root,hosts)
        for name,h in hosts.items():
            rroot=remote_root(root,h) if h.get('ssh') else root
            argv=[h['python'],'-m','new_experiment.ral_v2.analytic_rerun','probe','--root',str(rroot)]
            if name=='a6000':argv.append('--require-gpu')
            env=dict(os.environ,PYTHONPATH=str(PROJECT.parents[2])+':'+str(PROJECT))
            if h.get('ssh'):
                argv=['ssh','-o','BatchMode=yes',h['ssh'],shlex.join(['env',
                      f'PYTHONPATH={Path(h["project"]).parents[2]}:{h["project"]}',*argv])]
            r=subprocess.run(argv,env=env,cwd=PROJECT,check=True,text=True,stdout=subprocess.PIPE)
            save(root/'preflight'/f'{name}.json',__import__('json').loads(r.stdout.strip().splitlines()[-1]))
            print(name,r.stdout.strip(),flush=True)
    elif args.command=='worker':
        worker(args.root,args.request)


if __name__=='__main__':main()
