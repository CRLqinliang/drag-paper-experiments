import copy

import numpy as np
import pytest

from new_experiment.core.verified_graph import VerifiedGraph, GraphInputMismatch


def fixture():
    context = dict(num_modes=4, scene="wall-.88", branch="analytic",
                   grasps=[0, 3], tau_joint=.3, lambda_total=.25, oracle_sha="frozen")
    se2 = np.zeros((3, 3))
    pos, rot = np.zeros(3), np.eye(3)
    valid, drag = np.ones((3, 4), bool), np.ones((2, 4), bool)
    graph = VerifiedGraph.capture(context, se2, pos, rot, valid, drag, 0, .7, True)
    return context, se2, pos, rot, valid, drag, graph


def test_exact_handoff_and_immutable_independent_ownership():
    context, se2, pos, rot, valid, drag, graph = fixture()
    assert graph.require(context, se2.copy(), pos.copy(), rot.copy()) is graph
    valid[:] = False
    drag[:] = False
    assert graph.valid.all() and graph.drag.all()
    with pytest.raises(ValueError):
        graph.valid.setflags(write=True)
    with pytest.raises(ValueError):
        graph.drag[0, 0] = False


@pytest.mark.parametrize("field,value", [("scene", "no-wall"), ("branch", "old-sign"),
    ("grasps", [3, 0]), ("tau_joint", .31), ("lambda_total", .5),
    ("oracle_sha", "different"), ("num_modes", 8)])
def test_changed_semantics_require_new_check(field, value):
    context, se2, pos, rot, _, _, graph = fixture()
    changed = copy.deepcopy(context)
    changed[field] = value
    with pytest.raises(GraphInputMismatch):
        graph.require(changed, se2, pos, rot)


@pytest.mark.parametrize("index", [0, 1, 2])
def test_even_one_bit_of_a_pose_change_is_a_cache_miss(index):
    context, se2, pos, rot, _, _, graph = fixture()
    arrays = [se2.copy(), pos.copy(), rot.copy()]
    arrays[index].flat[0] = np.nextafter(arrays[index].flat[0], np.inf)
    with pytest.raises(GraphInputMismatch):
        graph.require(context, *arrays)


def test_bad_shape_and_non_boolean_masks_are_rejected():
    context, se2, pos, rot, valid, drag, _ = fixture()
    with pytest.raises(ValueError):
        VerifiedGraph.capture(context, se2, pos, rot, valid, drag[:1], 0, .7, True)
    with pytest.raises(ValueError):
        VerifiedGraph.capture(context, se2, pos, rot, valid.astype(int), drag, 0, .7, True)

