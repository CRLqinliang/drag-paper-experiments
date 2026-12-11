from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile

PROJECT = Path(__file__).resolve().parents[3]
OBJECTS = ('bottle', 'bunny', 'big_screwer', 'mug', 'pitcher', 'long_bench', 'big_box')
METHODS = ('cma_j_pos', 'cma_j_esdp_without_beta', 'cma_j_best', 'cma_j_esdp',
           'random_hgdp', 'cma_hard')
VERSION = 'analytic_branch_rerun_v4_paired_prefix_local_timing'
SEED_ZERO = 20261124


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=True).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]


def save(path, value):
    atomic_bytes(path, (json.dumps(value, sort_keys=True, indent=2, allow_nan=True) + '\n').encode())


def atomic_bytes(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + '.')
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(value)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def savez(path, **arrays):
    import io
    import numpy as np
    stream = io.BytesIO()
    np.savez_compressed(stream, **arrays)
    atomic_bytes(path, stream.getvalue())


@contextlib.contextmanager
def locked(path, blocking=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def activate(root):
    """Call before importing any legacy RAL modules, including in spawned pools."""
    root = Path(root).resolve()
    os.environ.update(DRAG_RAL_ROOT=str(root / 'data'), DRAG_CONFIG_DIR=str(root / 'configs'),
                      DRAG_CMA_SEED_ZERO=str(SEED_ZERO), MPLBACKEND='Agg',
                      OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                      NUMEXPR_NUM_THREADS='1', MPLCONFIGDIR='/tmp/drag_analytic_mpl')
    return root


def portable(value, project=PROJECT):
    if isinstance(value, dict):
        return {k: portable(v, project) for k, v in value.items()}
    if isinstance(value, list):
        return [portable(v, project) for v in value]
    if isinstance(value, str):
        # Existing YAMLs were written under the local checkout.
        marker = '/wrs/HuGroup_Qin/'
        if marker in value:
            suffix = value.split(marker, 1)[1]
            return '@HU@/' + suffix
        return value.replace(str(project), '@PROJECT@')
    return value


def resolve_tokens(value, root):
    if isinstance(value, dict):
        return {k: resolve_tokens(v, root) for k, v in value.items()}
    if isinstance(value, list):
        return [resolve_tokens(v, root) for v in value]
    if isinstance(value, str):
        return (value.replace('@RAL@', str(Path(root) / 'data'))
                .replace('@HU@', str(PROJECT.parent)).replace('@PROJECT@', str(PROJECT)))
    return value


def campaign_manifest(root):
    if (Path(root)/'SUPERSEDED.json').exists():
        raise RuntimeError('Superseded draft campaign. See SUPERSEDED.json for its replacement.')
    m = read(Path(root) / 'manifest.json')
    if m.get('version') != VERSION:
        raise RuntimeError('Superseded draft protocol. Initialize a new preserve-setup campaign.')
    expected = m.pop('manifest_hash')
    if digest(m) != expected:
        raise RuntimeError('Campaign manifest changed after initialization')
    m['manifest_hash'] = expected
    return m
