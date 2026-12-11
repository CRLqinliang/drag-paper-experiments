"""Independent root-label checks, writing only to this directory."""
from pathlib import Path
import argparse
import collections
import concurrent.futures
import hashlib
import json
import multiprocessing
import time
import numpy as np
from branch_roots import classify, provenance_solver, distinct_collisions, wrap

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
OIDS = ('bottle', 'bunny', 'big_screwer', 'mug', 'pitcher', 'long_bench', 'big_box')


def save(name, obj):
    tmp = OUT / (name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    tmp.replace(OUT / name)


def old_ids(qs):
    b = wrap(qs[:, [0, 2, 4]]) >= 0
    return (b[:, 0].astype(int) << 2) | (b[:, 1].astype(int) << 1) | b[:, 2]


def measure(m, solve, pos, rot, check_original=False, seed=None):
    qs, truth, rows = solve(pos, rot, seed)
    labels, values, ambiguous = classify(m, pos, rot, qs)
    c = collections.Counter(targets=1, solutions=len(qs), nonempty_targets=bool(len(qs)),
                            ambiguous_solutions=int(ambiguous.sum()),
                            regular_solutions=int((~ambiguous).sum()),
                            root_mismatches=int(np.sum((labels != truth) & ~ambiguous)),
                            old_collision_targets=bool(distinct_collisions(qs, old_ids(qs))),
                            new_collision_targets=bool(distinct_collisions(qs, labels)))
    c.update({f'branch_{b}_solutions': int(np.sum(truth == b)) for b in range(8)})
    if check_original:
        original = m.ik(tgt_pos=pos, tgt_rotmat=rot, seed_jnt_values=seed, option='multiple')
        original = np.empty((0, 6)) if original is None else original
        c['original_equivalence_checks'] = 1
        c['original_equivalence_failures'] = int(not np.array_equal(original, qs))
    return c, qs, labels, truth, values


def live(oid):
    import torch
    from new_experiment.ral_v2.attach_full40_masks import _load_robot_and_object
    from experiment.pipelines.core.shared import real_pose_seq_from_se2_torch
    from data_collection.feasiblegrasp4drag_family_aware import collect_branches_at_pose
    torch.set_num_threads(1)
    robot, obj, grasps, *_ = _load_robot_and_object(oid)
    m = robot.manipulator
    solve = provenance_solver(m)
    gids = json.loads((ROOT / 'ral_v2' / oid / 'grasp_manifest.json').read_text())['G20_indices']
    camp = 'paired_flat_v1_famgap' if oid in ('long_bench', 'big_box') else 'paired_flat_v1'
    counts = collections.Counter()
    cache = {}
    examples = []
    ambiguous_examples = []
    t0 = time.perf_counter()
    for kind in ('refinement', 'repair'):
        base = ROOT / 'ral_v2' / oid / f'results/RAL_paired_{camp}_G20_{kind}'
        rows = [json.loads(x) for x in (base / 'trials.jsonl').read_text().splitlines() if x.strip()]
        rows = [r for r in rows if r.get('method') == 'cma_j_esdp' and int(r.get('seed', -1)) == 0]
        assert len(rows) == 60
        for r in sorted(rows, key=lambda r: r['task_id']):
            with np.load(base / r['trajectory_npz']) as z, np.load(ROOT / 'ral_v2' / oid / 'paired_straight_bank_v1' / (r['task_id'] + '.npz')) as bank:
                for role in ('initial', 'final'):
                    if role == 'final' and r.get('selected_id') is None:
                        continue
                    se2 = z[f'{role}_se2']
                    pos, rot = real_pose_seq_from_se2_torch(torch.as_tensor(se2, dtype=torch.float32), torch.as_tensor(bank['pos0'], dtype=torch.float32), torch.as_tensor(bank['rot0'], dtype=torch.float32))
                    pos, rot = pos.numpy().astype(float), rot.numpy().astype(float)
                    counts['trajectories'] += 1
                    for l in np.unique(np.rint(np.linspace(0, len(se2) - 1, 11)).astype(int)):
                        counts['pose_observations'] += 1
                        for gid in gids:
                            key = (gid, pos[l].tobytes(), rot[l].tobytes())
                            if key not in cache:
                                g = grasps[gid]
                                p, R = pos[l] + rot[l] @ g.ac_pos, rot[l] @ g.ac_rotmat
                                c, qs, labels, truth, vals = measure(m, solve, p, R, len(cache) < 100)
                                if c['ambiguous_solutions'] and len(ambiguous_examples) < 10:
                                    ambiguous_examples.append({'task_id': r['task_id'], 'role': role, 'grasp_id': gid, 'layer': int(l), 'q': qs.tolist(), 'root_ids': truth.tolist(), 'classified_ids': labels.tolist(), 'values': vals.tolist()})
                                if c['old_collision_targets']:
                                    good = collect_branches_at_pose(robot, g, pos[l], rot[l], obj)
                                    new_good, _, amb = classify(m, p, R, good)
                                    c['old_collision_free_targets'] = int(bool(distinct_collisions(good, old_ids(good))))
                                    c['new_collision_free_targets'] = int(bool(distinct_collisions(good, new_good)))
                                    old_pairs = distinct_collisions(good, old_ids(good))
                                    c['old_collision_free_pairs'] = len(old_pairs)
                                    c['old_pairs_resolved_by_new_labels'] = int(sum(new_good[a] >= 0 and new_good[b] >= 0 and new_good[a] != new_good[b] for a, b in old_pairs))
                                    c['old_pairs_with_ambiguous_new_label'] = int(sum(new_good[a] < 0 or new_good[b] < 0 for a, b in old_pairs))
                                    if c['old_collision_free_targets'] and len(examples) < 3:
                                        examples.append({'task_id': r['task_id'], 'role': role, 'grasp_id': gid, 'layer': int(l), 'old_ids': old_ids(good).tolist(), 'new_ids': new_good.tolist(), 'q': good.tolist()})
                                cache[key] = dict(c)
                            counts.update(cache[key])
            counts['tasks'] += 1
            if counts['tasks'] % 20 == 0:
                print(oid, counts['tasks'], 'targets', counts['targets'], 'mismatch', counts['root_mismatches'], 'new merges', counts['new_collision_targets'], 'seconds', round(time.perf_counter() - t0), flush=True)
    previous = json.loads((ROOT / 'ral_v2/branch_label_audit_20261124' / f'live_{oid}.json').read_text())
    assert counts['targets'] == previous['counts']['pose_grasp_observations']
    assert counts['old_collision_free_targets'] == previous['counts']['collision_free_duplicate_label']
    result = {'object_id': oid, 'counts': dict(counts), 'unique_targets': len(cache), 'examples': examples, 'ambiguous_examples': ambiguous_examples, 'elapsed_s': time.perf_counter() - t0,
              'scope': 'All 840 Table I tasks across seven objects, initial and accepted seed-0 final trajectories, eleven waypoint indices per trajectory, G20. Raw IK checked at every observation. Collision filtering repeated on old-label duplicate cases.'}
    save(f'live_{oid}.json', result)
    return result


def ideal_fk(m, q):
    """Exact DH constants underlying the analytic IK, including TCP and base."""
    qd = np.asarray(q) - [0, np.pi / 2, 0, np.pi / 2, 0, np.pi]
    T = np.eye(4)
    for th, a, d, alpha in zip(qd, [0, -.28, -.22501, 0, 0, 0], [.2234, 0, 0, .1175, .12, .088004], [np.pi / 2, 0, 0, np.pi / 2, -np.pi / 2, 0]):
        c, s, ca, sa = np.cos(th), np.sin(th), np.cos(alpha), np.sin(alpha)
        T = T @ np.array([[c, -s * ca, s * sa, a * c], [s, c * ca, -c * sa, a * s], [0, sa, ca, d], [0, 0, 0, 1]])
    R = m.jlc.rotmat @ T[:3, :3]
    p = m.jlc.pos + m.jlc.rotmat @ T[:3, 3]
    return p + R @ m.loc_tcp_pos, R @ m.loc_tcp_rotmat


def broad(n):
    from new_experiment.ral_v2.attach_full40_masks import _load_robot_and_object
    from wrs.robot_sim.manipulators.dobot_nova2.nova2 import Nova2
    import wrs.basis.robot_math as rm
    robot, *_ = _load_robot_and_object('bottle')
    m = robot.manipulator
    solve = provenance_solver(m)
    rng = np.random.default_rng(20261124)
    counts = collections.Counter()
    fk_errors = []
    bad_examples = []
    t0 = time.perf_counter()
    for i in range(n):
        q = rng.uniform(m.jnt_ranges[:, 0] + .001, m.jnt_ranges[:, 1] - .001)
        p, R = robot.fk(q)
        c, qs, labels, truth, vals = measure(m, solve, p, R, i < 500)
        counts.update(c)
        if i < 2000:
            for sol in qs:
                fp, fR = robot.fk(sol)
                fk_errors.append([float(np.max(np.abs(fp - p))), float(np.max(np.abs(fR - R)))])
        if i < 1000:
            shifted = qs + 2 * np.pi * rng.integers(-3, 4, size=qs.shape)
            changed, _, _ = classify(m, p, R, shifted)
            counts['wrap_invariance_checks'] += len(qs)
            counts['wrap_invariance_failures'] += int(np.sum(changed != labels))
        if i < 500:
            seed = rng.uniform(m.jnt_ranges[:, 0], m.jnt_ranges[:, 1])
            c2, q2, l2, t2, _ = measure(m, solve, p, R, True, seed)
            counts['seed_invariance_checks'] += 1
            counts['seed_invariance_failures'] += int(sorted(t2.tolist()) != sorted(truth.tolist()))
            counts['seeded_root_mismatches'] += c2['root_mismatches']
            counts['seeded_original_equivalence_failures'] += c2['original_equivalence_failures']
        if c['root_mismatches'] or c['new_collision_targets']:
            if len(bad_examples) < 5:
                bad_examples.append({'q': qs.tolist(), 'labels': labels.tolist(), 'truth': truth.tolist(), 'values': vals.tolist()})
        if (i + 1) % 2000 == 0:
            print('broad', i + 1, 'solutions', counts['solutions'], 'mismatch', counts['root_mismatches'], 'seconds', round(time.perf_counter() - t0), flush=True)

    # A separately posed arm with a rotated/translated TCP checks frame handling.
    moved = Nova2(pos=np.array([.3, -.2, .1]), rotmat=rm.rotmat_from_euler(.3, -.4, .8), enable_cc=False)
    moved.loc_tcp_pos = np.array([.03, -.02, .13])
    moved.loc_tcp_rotmat = rm.rotmat_from_euler(.2, .1, -.3)
    moved_solve = provenance_solver(moved)
    frame_counts = collections.Counter()
    for i in range(1000):
        q = rng.uniform(moved.jnt_ranges[:, 0] + .001, moved.jnt_ranges[:, 1] - .001)
        p, R = moved.fk(q)
        c, *_ = measure(moved, moved_solve, p, R, i < 20)
        frame_counts.update(c)

    # Exact-DH generated boundary paths: FK rounding in the simulator must not
    # turn an intended exact singularity into a slightly different target.
    boundary = []
    qbase = np.array([.7, .4, .8, -.6, .9, -.5])
    for name, joint, centre in [('base_zero', 0, 0.), ('base_pi', 0, np.pi), ('elbow_zero', 2, 0.), ('wrist_zero', 4, 0.), ('wrist_pi', 4, np.pi)]:
        path = []
        for offset in [-1e-3, -1e-6, -1e-9, 0., 1e-9, 1e-6, 1e-3]:
            q = qbase.copy()
            q[joint] = centre + offset
            p, R = ideal_fk(m, q)
            source_label, source_values, source_amb = classify(m, p, R, q[None, :])
            c, qs, labels, truth, vals = measure(m, solve, p, R, True)
            idx = int(np.argmin(np.max(np.abs(wrap(qs - q)), axis=1))) if len(qs) else None
            path.append({'offset': offset, 'source_id': int(source_label[0]), 'source_values': source_values[0].tolist(), 'source_ambiguous': bool(source_amb[0]),
                         'counts': dict(c), 'closest_ik_periodic_error': None if idx is None else float(np.max(np.abs(wrap(qs[idx] - q))))})
        boundary.append({'name': name, 'path': path})

    # Shoulder fold found on an exact-DH joint-space path.
    from scipy.optimize import brentq
    def h(q1):
        q = qbase.copy()
        q[1] = q1
        p, R = ideal_fk(m, q)
        return classify(m, p, R, q[None, :])[1][0, 0]
    grid = np.linspace(-np.pi, np.pi, 101)
    bracket = next((a, b) for a, b in zip(grid[:-1], grid[1:]) if h(a) * h(b) < 0)
    centre = brentq(h, *bracket)
    path = []
    for offset in [-1e-3, -1e-6, -1e-9, 0., 1e-9, 1e-6, 1e-3]:
        q = qbase.copy()
        q[1] = centre + offset
        p, R = ideal_fk(m, q)
        ids, vals, amb = classify(m, p, R, q[None, :])
        c, *_ = measure(m, solve, p, R, True)
        path.append({'offset': offset, 'source_id': int(ids[0]), 'source_values': vals[0].tolist(), 'source_ambiguous': bool(amb[0]), 'counts': dict(c)})
    boundary.append({'name': 'shoulder_fold', 'q1_centre': centre, 'path': path})
    errors = np.asarray(fk_errors)
    result = {'random_targets': n, 'counts': dict(counts), 'frame_counts': dict(frame_counts), 'boundary_cases': boundary, 'bad_examples': bad_examples,
              'fk_checks': len(errors), 'fk_max_errors': errors.max(axis=0).tolist(), 'fk_p99_errors': np.quantile(errors, .99, axis=0).tolist(),
              'elapsed_s': time.perf_counter() - t0, 'seed': 20261124}
    save('broad.json', result)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['broad', 'live', 'summary'])
    ap.add_argument('--targets', type=int, default=20000)
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    if a.mode == 'broad':
        broad(a.targets)
    elif a.mode == 'live':
        with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers, mp_context=multiprocessing.get_context('spawn')) as ex:
            for r in ex.map(live, OIDS):
                print('DONE', r['object_id'], r['counts'], flush=True)
    else:
        rs = [json.loads((OUT / f'live_{oid}.json').read_text()) for oid in OIDS]
        counts = collections.Counter()
        for r in rs:
            counts.update(r['counts'])
        b = json.loads((OUT / 'broad.json').read_text())
        save('summary.json', {'live_counts': dict(counts), 'live_unique_targets': sum(r['unique_targets'] for r in rs), 'live_objects': rs, 'broad': b,
                              'source_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT / 'experiment/hard_check/branch_dp.py', ROOT / 'new_experiment/hard_check/branch_dp.py', ROOT / 'data_collection/feasiblegrasp4drag_family_aware.py', Path('/home/lqin/Desktop/wrs/wrs/robot_sim/manipulators/dobot_nova2/nova2.py')]}})
        print(json.dumps({'live': dict(counts), 'broad': b['counts'], 'frame': b['frame_counts']}, indent=2))


if __name__ == '__main__':
    main()
