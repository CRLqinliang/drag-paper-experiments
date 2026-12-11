"""Rebuild recorded E02 candidates without searching the proposal pool again."""
import numpy as np
import torch


def replay(initial_se2, cfg, *, object_radius, seed, recorded, expected):
    from new_experiment.common.pool_utils import CandidateBundle, make_repair_config, se2_hash
    from new_experiment.core.bspline import fit_initial_spline, resample_once
    rcfg = make_repair_config(cfg)
    ctrl0 = fit_initial_spline(np.asarray(initial_se2, dtype=np.float64), rcfg.n_ctrl, degree=rcfg.degree)
    rng = np.random.default_rng(seed)
    directions = []
    for _ in range(1 + max(m.get('direction_trial', 0) for m in recorded)):
        direction = rng.normal(size=(rcfg.n_ctrl-2, 3))
        direction /= float(np.linalg.norm(direction))
        direction[:, 2] /= float(object_radius)
        directions.append(direction)
    paths, parameters, deltas, hashes = [], [], [], []
    for meta in recorded:
        delta = np.zeros((rcfg.n_ctrl-2, 3), dtype=np.float64)
        if 'amplitude' in meta:
            delta = float(meta['amplitude']) * directions[int(meta['direction_trial'])]
        ctrl = ctrl0.copy()
        ctrl[1:-1] += delta
        sampled = resample_once(ctrl, **rcfg.resample_kwargs, degree=rcfg.degree)
        paths.append(sampled.se2)
        parameters.append(sampled.s_values)
        deltas.append(torch.as_tensor(delta, dtype=torch.float64))
        hashes.append(se2_hash(sampled.se2))
    if hashes != expected or [m['candidate_hash'] for m in recorded] != expected:
        raise RuntimeError('Recorded E02 reconstruction does not match every frozen candidate hash: '
                           f'{sum(a==b for a,b in zip(hashes,expected))}/{len(expected)}, '
                           f'reference_match={hashes[0]==expected[0]}')
    return CandidateBundle(se2_list=paths, s_values=parameters, deltas=deltas,
                           meta=recorded, ctrl0=torch.as_tensor(ctrl0, dtype=torch.float64))
