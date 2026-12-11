"""Experimental Nova2 analytic-root labels. No production functions are replaced.

Bits from high to low: shoulder +sqrt(D), elbow +acos, wrist +acos.
Singular/near-degenerate solutions have no unique three-bit label.
All target coordinates are converted exactly as Nova2.ik converts them.
"""
from __future__ import annotations

import ast
import copy
import inspect
import textwrap
import numpy as np


def classify(manipulator, target_pos, target_rot, qs, shoulder_tol=1e-8, sine_tol=1e-7):
    import wrs.basis.robot_math as rm
    pos, rot = rm.rel_pose(manipulator.jlc.pos, manipulator.jlc.rotmat,
                           np.asarray(target_pos), np.asarray(target_rot))
    rot = rot @ manipulator.loc_tcp_rotmat.T
    pos = pos - rot @ manipulator.loc_tcp_pos
    m, n = 0.088004 * rot[1, 2] - pos[1], 0.088004 * rot[0, 2] - pos[0]
    qs = np.asarray(qs, dtype=float).reshape(-1, 6)
    values = np.column_stack((n * np.cos(qs[:, 0]) + m * np.sin(qs[:, 0]),
                              np.sin(qs[:, 2]), np.sin(qs[:, 4])))
    ambiguous = np.any(np.abs(values) <= [shoulder_tol, sine_tol, sine_tol], axis=1)
    bits = values > 0
    ids = (bits[:, 0].astype(int) << 2) | (bits[:, 1].astype(int) << 1) | bits[:, 2]
    ids[ambiguous] = -1
    return ids, values, ambiguous


def provenance_solver(manipulator):
    """Instrument the actual IK AST to carry its original row through filtering.

    Joint computations, filters, seed wrapping, and ordering remain unchanged.
    Provenance is collected before filtering rather than inferred from q.
    """
    original = type(manipulator).ik
    module = ast.parse(textwrap.dedent(inspect.getsource(original)))
    fn = module.body[0]
    fn.name = 'ik_with_provenance'
    edits = []

    class Instrument(ast.NodeTransformer):
        def visit_Assign(self, node):
            names = [x.id for x in node.targets if isinstance(x, ast.Name)]
            if names == ['result']:
                extra = ast.parse('result_ids = np.arange(8)[~np.isnan(q).any(axis=1)]').body[0]
                edits.append('result')
                return [node, extra]
            if names == ['filtered_result']:
                edits.append('filtered_result')
                return [node, ast.parse('filtered_ids = result_ids[mask]').body[0]]
            return node

        def visit_Return(self, node):
            val = node.value
            if isinstance(val, ast.Subscript) and isinstance(val.value, ast.Name) and val.value.id == 'filtered_result':
                ids = copy.deepcopy(val)
                ids.value = ast.Name(id='filtered_ids', ctx=ast.Load())
                edits.append('return')
                return ast.Return(value=ast.Tuple(elts=[val, ids], ctx=ast.Load()))
            return node

    module = Instrument().visit(module)
    assert sorted(edits) == ['filtered_result', 'result', 'return', 'return'], edits
    ast.fix_missing_locations(module)
    namespace = dict(original.__globals__)
    exec(compile(module, '<instrumented actual Nova2.ik>', 'exec'), namespace)
    traced = namespace[fn.name].__get__(manipulator, type(manipulator))

    def solve(pos, rot, seed=None):
        result = traced(tgt_pos=pos, tgt_rotmat=rot, seed_jnt_values=seed, option='multiple')
        if result is None:
            return np.empty((0, 6)), np.empty(0, dtype=int), np.empty(0, dtype=int)
        qs, rows = result
        rows = np.asarray(rows, dtype=int)
        labels = ((rows < 4).astype(int) << 2) | (((rows % 2) == 0).astype(int) << 1) | (((rows // 2) % 2) == 0)
        return qs, labels, rows

    return solve


def wrap(q):
    return (q + np.pi) % (2 * np.pi) - np.pi


def distinct_collisions(qs, labels, tol=1e-3):
    pairs = []
    for i in range(len(qs)):
        for j in range(i):
            if labels[i] >= 0 and labels[i] == labels[j] and np.max(np.abs(wrap(qs[i] - qs[j]))) > tol:
                pairs.append([j, i])
    return pairs
