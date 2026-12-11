"""One coordinator, bounded subprocesses, and incremental per-job SSH transfers."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import tempfile
import time

from .common import PROJECT, campaign_manifest, digest, locked, read, save, sha


def run_checked(argv, **kwargs):
    p = subprocess.run(argv, check=True, text=True, **kwargs)
    return p.stdout


def remote_root(root, host):
    return Path(host['project']) / Path(root).relative_to(PROJECT)


def transfer(host, source, dest, files, *, pull=False):
    """No deletion and no shell interpolation of paths or file lists."""
    if not files:
        return
    with tempfile.NamedTemporaryFile('w', suffix='.files', delete=False) as stream:
        for path in sorted(set(files)):
            p = Path(path)
            if p.is_absolute() or '..' in p.parts or '\n' in str(p):
                raise ValueError(f'Unsafe transfer path: {path}')
            stream.write(str(p) + '\n')
        name = stream.name
    try:
        src = f"{host['ssh']}:{str(source).rstrip('/')}/" if pull else str(source).rstrip('/') + '/'
        dst = str(dest).rstrip('/') + '/' if pull else f"{host['ssh']}:{str(dest).rstrip('/')}/"
        run_checked(['rsync', '-a', '--protect-args', '--relative', '--files-from', name, src, dst],
                    stdout=subprocess.DEVNULL)
    finally:
        os.unlink(name)


def deploy(root, hosts):
    m = campaign_manifest(root)
    for host in hosts.values():
        if not host.get('ssh'):
            continue
        # Code and lightweight assets, never historical results or checkpoints.
        run_checked(['ssh', '-o', 'BatchMode=yes', host['ssh'],
                     shlex.join(['mkdir', '-p', str(Path(host['project']).parent)])])
        files = ['Drag_project/' + f for f in m['code_sha256']]
        files.extend(m['asset_sha256'])
        # Robot scene files reference mesh files relative to HuGroup_Qin.
        files.extend(str(p.relative_to(PROJECT.parent))
                     for p in (PROJECT.parent / 'robot_sim/meshes').rglob('*') if p.is_file())
        transfer(host, PROJECT.parent, Path(host['project']).parent, files)
        transfer(host, PROJECT.parents[2], Path(host['project']).parents[2], m.get('runtime_sha256',{}))
        wrs_root = PROJECT.parents[1]
        for name in ('__init__.py', 'basis', 'modeling', 'robot_sim', 'motion', 'manipulation',
                     'grasping', 'drivers', 'vision', 'visualization'):
            source = wrs_root / name
            if source.exists():
                run_checked(['rsync', '-a', '--protect-args', '--exclude=__pycache__',
                             str(source), f"{host['ssh']}:{Path(host['project']).parents[1]}/"],
                            stdout=subprocess.DEVNULL)
        rroot = remote_root(root, host)
        run_checked(['ssh', '-o', 'BatchMode=yes', host['ssh'], shlex.join(['mkdir', '-p', str(rroot)])])
        transfer(host, root, rroot, [*m['frozen_files'], 'manifest.json', 'jobs.json', 'hosts.json'])


def ancestors(jobs, key):
    seen = set()
    def visit(k):
        for dep in jobs[k]['deps']:
            if dep not in seen:
                seen.add(dep)
                visit(dep)
    visit(key)
    return seen


def job_fingerprint(m, job, dependency_hashes):
    return digest({'manifest': m['manifest_hash'], 'job': job,
                   'dependencies': dependency_hashes})


def fits(host, job, active):
    if job.get('host') and job['host'] != host['name']:
        return False
    if job['exclusive'] and active or any(j['exclusive'] for j in active):
        return False
    return all(sum(j[key] for j in active) + job[key] <= host[limit]
               for key, limit in [('cpu', 'cpu'), ('gpu', 'gpu'), ('memory_gb', 'memory_gb')])


def valid_done(root, job, fingerprint, *, verify=True):
    p = Path(root) / job['output'] / 'done.json'
    if not p.exists():
        return None
    d = read(p)
    if d.get('fingerprint') != fingerprint:
        raise RuntimeError(f'{job["id"]}: completed artifact belongs to another protocol')
    if verify:
        for rel, expected in d['exports'].items():
            f = Path(root) / rel
            if not f.is_file() or sha(f) != expected:
                raise RuntimeError(f'{job["id"]}: missing or changed result {rel}')
    return d


def execute_host(root, jobs, job, host, fingerprint):
    output = Path(root) / job['output']
    output.mkdir(parents=True, exist_ok=True)
    request = {'job': job, 'fingerprint': fingerprint, 'host': host['name']}
    request_rel = f'requests/{job["id"]}.json'
    save(Path(root) / request_rel, request)
    rroot = remote_root(root, host) if host.get('ssh') else Path(root)
    if host.get('ssh'):
        inputs = [request_rel]
        for dep in ancestors(jobs, job['id']):
            d = read(Path(root) / jobs[dep]['output'] / 'done.json')
            inputs.extend(d['exports'])
        transfer(host, root, rroot, inputs)
    env = os.environ.copy()
    env['PYTHONPATH'] = str(PROJECT.parents[2]) + ':' + str(PROJECT)
    argv = [host['python'], '-m', 'new_experiment.ral_v2.analytic_rerun', 'worker',
            '--root', str(rroot), '--request', request_rel]
    if host.get('ssh'):
        prefix = ['env', f'PYTHONPATH={Path(host["project"]).parents[2]}:{host["project"]}',
                  'OMP_NUM_THREADS=1', 'OPENBLAS_NUM_THREADS=1']
        argv = ['ssh', '-o', 'BatchMode=yes', host['ssh'], shlex.join(prefix + argv)]
    with (output / 'stdout.log').open('a') as log:
        p = subprocess.run(argv, env=env, cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT)
    if p.returncode:
        raise RuntimeError(f'{job["id"]} exited {p.returncode}, see {output}/stdout.log')
    if host.get('ssh'):
        raw = run_checked(['ssh', '-o', 'BatchMode=yes', host['ssh'],
                           shlex.join(['cat', str(rroot / job['output'] / 'done.json')])],
                          stdout=subprocess.PIPE)
        done = json.loads(raw)
        if done['fingerprint'] != fingerprint:
            raise RuntimeError('SSH result fingerprint mismatch')
        transfer(host, rroot, root,
                 [*done['exports'], job['output'] + '/done.json'], pull=True)
    return valid_done(root, job, fingerprint)


def select_jobs(jobs, m, stages=None):
    selected=set(jobs) if stages is None else {k for k,j in jobs.items() if j['stage'] in stages}
    if not selected:
        raise ValueError('No jobs match the requested stages')
    for key in list(selected):
        selected.update(ancestors(jobs,key))
    issues=[r for r in m.get('unresolved_inputs',[]) if any(
        j['stage']==r['study'] and j['args'].get('object_id',r['object_id'])==r['object_id']
        for k,j in jobs.items() if k in selected)]
    if issues:
        raise RuntimeError('Unresolved original experiment inputs. See input_audit.json. '
            'Use --stages audit (or labels/train) for unaffected work. '
            'No experiments were started. '+str(issues))
    return {k:j for k,j in jobs.items() if k in selected}


def run(root, *, selected_hosts=None, stages=None, max_jobs=None, poll_seconds=2, deploy_first=True):
    root = Path(root).resolve()
    m = campaign_manifest(root)
    jobs = read(root / 'jobs.json')
    if digest(jobs)!=m['jobs_hash']:
        raise RuntimeError('Frozen job DAG changed')
    jobs=select_jobs(jobs,m,stages)
    hosts = read(root / 'hosts.json')
    hosts = {k: dict(v, name=k) for k, v in hosts.items()
             if selected_hosts is None or k in selected_hosts}
    if not hosts:
        raise ValueError('No execution hosts selected')
    with locked(root / 'coordinator.lock', blocking=False):
        if deploy_first:
            deploy(root, hosts)
        done, failed, running = {}, {}, {}
        # Topological restoration validates the actual artifacts, not file existence.
        changed = True
        while changed:
            changed = False
            for key, job in jobs.items():
                if key in done or not all(d in done for d in job['deps']):
                    continue
                fp = job_fingerprint(m, job, {d: done[d]['result_hash'] for d in job['deps']})
                d = valid_done(root, job, fp)
                if d:
                    done[key] = d
                    changed = True
        started = 0
        with ThreadPoolExecutor(max_workers=sum(h['cpu'] for h in hosts.values())) as executor:
            while True:
                for key, info in list(running.items()):
                    future, hostname = info
                    if not future.done():
                        continue
                    del running[key]
                    try:
                        done[key] = future.result()
                        print(f'DONE {key} [{hostname}] {len(done)}/{len(jobs)}', flush=True)
                    except Exception as exc:
                        failed[key] = str(exc)
                        print(f'FAILED {key}: {exc}', flush=True)
                ready = [j for k, j in jobs.items() if k not in done and k not in failed and k not in running
                         and all(d in done for d in j['deps'])]
                # Start the long critical-path work first. Faster hosts receive
                # more work dynamically, rather than fixed object assignments.
                ready.sort(key=lambda j: (-j['priority'], -j['seconds'], j['id']))
                for job in ready:
                    if max_jobs is not None and started >= max_jobs:
                        break
                    choices = []
                    for name, host in hosts.items():
                        active = [jobs[k] for k, (_, h) in running.items() if h == name]
                        if fits(host, job, active):
                            load = sum(j['cpu'] for j in active) / host['cpu']
                            choices.append((load + job['seconds']/host['speed']/1e5, name, host))
                    if not choices:
                        continue
                    _, name, host = min(choices)
                    fp = job_fingerprint(m, job, {d: done[d]['result_hash'] for d in job['deps']})
                    running[job['id']] = (executor.submit(execute_host, root, jobs, job, host, fp), name)
                    started += 1
                    print(f'START {job["id"]} [{name}] cpu={job["cpu"]} gpu={job["gpu"]}', flush=True)
                save(root / 'status.json', {'complete': len(done) == len(jobs), 'completed': len(done),
                     'total': len(jobs), 'running': {k: h for k, (_, h) in running.items()},
                     'failed': failed, 'updated_at': time.time(), 'pid': os.getpid()})
                if not running:
                    break
                time.sleep(poll_seconds)
        if failed:
            raise RuntimeError(f'{len(failed)} jobs failed. Fix and resume the same campaign.')
        if max_jobs is None and len(done) != len(jobs):
            pending = [k for k in jobs if k not in done]
            raise RuntimeError(f'No eligible host/dependency for {len(pending)} pending jobs: {pending[:5]}')
