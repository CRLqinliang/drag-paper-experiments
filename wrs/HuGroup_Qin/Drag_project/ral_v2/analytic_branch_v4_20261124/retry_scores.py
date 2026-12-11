"""Retry unchanged, dependency-free score jobs without stopping active training.

This operational helper is outside the frozen experiment source. The primary
coordinator validates and restores these artifacts on its automatic resume.
"""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

from new_experiment.ral_v2.analytic_rerun.common import campaign_manifest, locked, read, save
from new_experiment.ral_v2.analytic_rerun.scheduler import execute_host, fits, job_fingerprint, valid_done


def main():
    root = Path(__file__).resolve().parent
    manifest = campaign_manifest(root)
    jobs = read(root / 'jobs.json')
    hosts = {k: dict(v, name=k) for k, v in read(root / 'hosts.json').items()}
    selected = {k: j for k, j in jobs.items() if j['stage'] == 'score'}
    if any(j['deps'] for j in selected.values()):
        raise RuntimeError('Recovery is restricted to dependency-free score jobs')
    fingerprints = {k: job_fingerprint(manifest, j, {}) for k, j in selected.items()}
    done, failed, active = {}, {}, {}
    with locked(root / 'score_recovery.lock', blocking=False), ThreadPoolExecutor(max_workers=4) as pool:
        while True:
            for key in list(active):
                future, hostname = active[key]
                if not future.done():
                    continue
                del active[key]
                try:
                    done[key] = future.result()['result_hash']
                    print('DONE', key, hostname, flush=True)
                except Exception as exc:
                    failed[key] = str(exc)
                    print('FAILED', key, repr(exc), flush=True)
            primary = read(root / 'status.json')
            # Complete recovery during preprocessing/training. Do not introduce
            # extra workers into later optimization or exclusive timing stages.
            safe = all(jobs[k]['stage'] in {'freeze', 'train', 'audit', 'dataset', 'labels'}
                       for k in primary['running'])
            for key, job in selected.items():
                if key in done or key in failed or key in active:
                    continue
                existing = valid_done(root, job, fingerprints[key])
                if existing:
                    done[key] = existing['result_hash']
                    continue
                if not safe or len(active) >= 4:
                    continue
                for hostname in ('local', 'a6000'):
                    own = [jobs[k] for k, (_, h) in active.items() if h == hostname]
                    if len(own) >= 2:
                        continue
                    busy = [jobs[k] for k, h in primary['running'].items() if h == hostname]
                    if fits(hosts[hostname], job, busy + own):
                        active[key] = (pool.submit(execute_host, root, jobs, job, hosts[hostname], fingerprints[key]), hostname)
                        print('START', key, hostname, flush=True)
                        break
            save(root / 'score_recovery_status.json', {
                'complete': len(done) == len(selected), 'completed': len(done), 'total': len(selected),
                'running': {k: h for k, (_, h) in active.items()}, 'failed': failed,
                'updated_at': time.time(), 'protocol_changed': False,
                'note': 'Primary coordinator restores verified artifacts on automatic resume.'})
            if len(done) + len(failed) == len(selected) and not active:
                break
            time.sleep(2)
    if failed:
        raise RuntimeError(json.dumps(failed))


if __name__ == '__main__':
    main()
